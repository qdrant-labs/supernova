//! Python bindings: `rust_fetch.Client`. Every transfer runs with the GIL
//! released, writing straight into the caller's buffer.

use std::sync::Arc;
use std::time::Duration;

use pyo3::buffer::PyBuffer;
use pyo3::create_exception;
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;

use std::sync::atomic::{AtomicBool, Ordering};

use crate::core::{Dest, FetchConfig, FetchError, Fetcher, ReadOpts, S3Auth, S3Settings, Span};
use crate::dense::{self, DenseError};
use crate::multivector;
use crate::sparse;

create_exception!(
    rust_fetch,
    UnsupportedLayout,
    PyValueError,
    "The parquet file is valid, but its dense column is not a layout the native decoder handles exactly (fall back to pyarrow)."
);
create_exception!(
    rust_fetch,
    CorruptParquet,
    PyOSError,
    "The native decoder found bytes that contradict the parquet footer or page headers."
);
create_exception!(
    rust_fetch,
    InvalidData,
    PyValueError,
    "The file decodes but its data is refused (e.g. a sparse row whose indices and values differ in length), or the output buffers do not fit it."
);

create_exception!(
    rust_fetch,
    NonFiniteValues,
    PyValueError,
    "A read asked to check that every decoded value is finite (`check_finite=True`) found a NaN or inf. The destination holds the whole decoded file."
);

fn dense_to_py(e: DenseError) -> PyErr {
    match e {
        DenseError::NonFinite(m) => NonFiniteValues::new_err(m),
        DenseError::Unsupported(m) => UnsupportedLayout::new_err(m),
        DenseError::Corrupt(m) => CorruptParquet::new_err(m),
        DenseError::Invalid(m) => InvalidData::new_err(m),
        // The file was rewritten mid-read: a per-file fallback (pyarrow
        // reads the current version), not a transport failure.
        DenseError::Fetch(e @ FetchError::Changed(_)) => UnsupportedLayout::new_err(e.to_string()),
        DenseError::Fetch(f) => to_py(f),
    }
}

/// One-shot flag raised once all column chunks of a `read_dense_into` /
/// `read_sparse_into` / `read_multivector_into` given it (`landed=`) have
/// downloaded and released their download slots, even if decoding is still
/// in progress.
/// Raised without the GIL; `wait()` releases the GIL while blocking.
/// Failed or cancelled reads leave the flag unset.
/// `set()` raises the flag from Python.
#[pyclass(frozen, module = "rust_fetch")]
struct Landed {
    l: Arc<crate::core::Landed>,
}

#[pymethods]
impl Landed {
    #[new]
    fn new() -> Self {
        Self { l: Arc::new(crate::core::Landed::default()) }
    }

    fn set(&self) {
        self.l.set();
    }

    fn is_set(&self) -> bool {
        self.l.is_set()
    }

    /// Block until the flag is raised, or `timeout` seconds (None: no
    /// limit); returns whether it is raised. The GIL is released while
    /// waiting; on the main thread, signal handlers run every 100 ms.
    #[pyo3(signature = (timeout=None))]
    fn wait(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<bool> {
        let deadline = match timeout {
            Some(t) if t.is_finite() && t >= 0.0 => Some(std::time::Instant::now() + Duration::from_secs_f64(t)),
            Some(t) if t.is_finite() => return Err(PyValueError::new_err("timeout must be >= 0")),
            _ => None,
        };
        let on_main = is_main_thread(py);
        loop {
            let step = Duration::from_millis(100);
            let d = match deadline {
                Some(at) => at.saturating_duration_since(std::time::Instant::now()).min(step),
                None => step,
            };
            let l = self.l.clone();
            if py.allow_threads(move || l.wait_for(d)) {
                return Ok(true);
            }
            if deadline.is_some_and(|at| std::time::Instant::now() >= at) {
                return Ok(false);
            }
            if on_main {
                py.check_signals()?;
            }
        }
    }

    fn __repr__(&self) -> String {
        format!("rust_fetch.Landed(set={})", self.l.is_set())
    }
}

/// Footer-derived plan for decoding one file's dense column; from
/// `Client.dense_plan`. Read-only.
#[pyclass(frozen, module = "rust_fetch")]
struct DensePlan {
    p: Arc<dense::DensePlan>,
}

#[pymethods]
impl DensePlan {
    #[getter]
    fn url(&self) -> &str {
        &self.p.url
    }
    #[getter]
    fn column(&self) -> &str {
        &self.p.column
    }
    #[getter]
    fn n_rows(&self) -> u64 {
        self.p.n_rows
    }
    #[getter]
    fn dim(&self) -> u64 {
        self.p.dim
    }
    /// "float32" or "float16" -- the stored width, copied bit-for-bit.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.p.dtype()
    }
    /// Bytes of the decoded [n_rows, dim] output.
    #[getter]
    fn nbytes(&self) -> u64 {
        self.p.nbytes()
    }
    /// Bytes fetched from storage (this column's chunks only).
    #[getter]
    fn column_bytes(&self) -> u64 {
        self.p.column_bytes()
    }
    #[getter]
    fn num_row_groups(&self) -> usize {
        self.p.chunks.len()
    }
    /// Bytes of the largest column chunk: the biggest staging buffer a read
    /// of this plan takes (0 for a file with no row groups).
    #[getter]
    fn max_chunk_bytes(&self) -> u64 {
        self.p.chunks.iter().map(|c| c.len).max().unwrap_or(0)
    }
    /// ETag of the object version this plan (and every read made with it)
    /// is pinned to; None if the store reports none.
    #[getter]
    fn etag(&self) -> Option<String> {
        self.p.etag.clone()
    }
    #[getter]
    fn codec(&self) -> &'static str {
        self.p.codec.name()
    }
    fn __repr__(&self) -> String {
        format!(
            "DensePlan(url={:?}, column={:?}, n_rows={}, dim={}, dtype={}, codec={}, row_groups={})",
            self.p.url, self.p.column, self.p.n_rows, self.p.dim, self.p.dtype(), self.p.codec.name(), self.p.chunks.len()
        )
    }
}

fn is_main_thread(py: Python<'_>) -> bool {
    (|| -> PyResult<bool> {
        let threading = py.import("threading")?;
        let cur = threading.call_method0("current_thread")?;
        let main = threading.call_method0("main_thread")?;
        Ok(cur.is(&main))
    })()
    .unwrap_or(false)
}

fn to_py(e: FetchError) -> PyErr {
    match e {
        FetchError::Invalid(m) => PyValueError::new_err(m),
        FetchError::NotFound(m) => PyFileNotFoundError::new_err(m),
        FetchError::Io(m) => PyOSError::new_err(m),
        e @ FetchError::Changed(_) => PyOSError::new_err(e.to_string()),
        FetchError::Cancelled => PyOSError::new_err("cancelled"),
    }
}

/// Borrow `obj` as a writable C-contiguous byte buffer. The returned PyBuffer
/// must outlive every use of the Dest (it pins the exporter's memory).
fn writable_dest(obj: &Bound<'_, PyAny>) -> PyResult<(PyBuffer<u8>, Dest)> {
    let buf = PyBuffer::<u8>::get(obj).map_err(|e| {
        PyTypeError::new_err(format!(
            "dest must expose a byte buffer (numpy uint8 array, bytearray, mmap, memoryview of those; \
             use arr.view(np.uint8) for other dtypes): {e}"
        ))
    })?;
    if buf.readonly() {
        return Err(PyValueError::new_err("dest buffer is read-only"));
    }
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("dest buffer must be C-contiguous"));
    }
    let dest = Dest { addr: buf.buf_ptr() as usize, len: buf.len_bytes() as u64 };
    Ok((buf, dest))
}

/// Thread-safe native downloader shared across calls within a process.
///
/// Client(region=None, concurrency=64, part_size=16 MiB, connect_timeout_s=5,
///        part_timeout_s=60, retries=5, endpoint=None, allow_http=None, threads=None,
///        anonymous=False, access_key_id=None, secret_access_key=None, session_token=None,
///        staging_pool_bytes=1 GiB, decode_threads=None, decode_backlog_bytes=1 GiB,
///        stall_timeout_s=10, slow_factor=0, slow_min_s=2)
///
/// Uses standard AWS credentials and automatic region resolution unless
/// overridden. Explicit credentials replace environment credentials;
/// anonymous mode sends unsigned requests.
///
/// `concurrency` limits concurrent GETs across all calls.
/// `staging_pool_bytes` caps retained staging memory (0 disables reuse).
/// `decode_threads` limits concurrent column-chunk decodes (None: usable
/// CPUs minus `threads`, with a minimum of half the usable CPUs).
/// `decode_backlog_bytes` caps downloaded bytes awaiting decoding;
/// further downloads wait when the backlog is full.
///
/// `stall_timeout_s` retries GETs that stop making progress, while
/// `part_timeout_s` limits the total duration of each attempt.
/// `slow_factor` and `slow_min_s` retry GETs exceeding both the minimum
/// duration and a multiple of recent comparable part latencies, provided
/// several newer parts have completed. Comparable parts are at least half
/// `part_size`. The final attempt is exempt.
/// `slow_factor=0` disables slow-part retries (the default), avoiding
/// redundant downloads on saturated links.
#[pyclass(frozen, module = "rust_fetch")]
struct Client {
    // ManuallyDrop: see `Drop for Client`.
    rt: std::mem::ManuallyDrop<tokio::runtime::Runtime>,
    f: Arc<Fetcher>,
    pid: u32,
    /// Set by `cancel()`: every in-flight and future call on this client
    /// stops (still joining its tasks) and raises OSError("cancelled").
    cancelled: Arc<AtomicBool>,
}

impl Drop for Client {
    fn drop(&mut self) {
        // A Client inherited across fork() has a runtime whose worker
        // threads do not exist in the child: dropping it there waits on
        // them forever (e.g. at interpreter exit). Leak it instead.
        if std::process::id() == self.pid {
            // SAFETY: dropped exactly once, here; never used again.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.rt) };
        }
    }
}

impl Client {
    /// Run `fut` on the runtime with the GIL released, polling Python's
    /// signal handlers every 100 ms. On a signal (Ctrl-C) the shared `stop`
    /// flag is raised so no new work starts, the future is STILL awaited to
    /// completion (every task joined -- nothing may write into the caller's
    /// buffer afterwards), and then the signal's exception is raised.
    fn wait<R, F>(&self, py: Python<'_>, stop: Arc<AtomicBool>, fut: F) -> PyResult<R>
    where
        F: std::future::Future<Output = R> + Send,
        R: Send,
    {
        let cancelled = self.cancelled.clone();
        if cancelled.load(Ordering::Relaxed) {
            stop.store(true, Ordering::Relaxed);
        }
        // Signal handlers only ever run on the main thread (PyErr_CheckSignals
        // is a no-op elsewhere), so only the main thread polls -- other
        // threads' transfers never wait on the GIL.
        let on_main = is_main_thread(py);
        let (r, sig) = py.allow_threads(|| {
            self.rt.block_on(async move {
                tokio::pin!(fut);
                let mut sig: Option<PyErr> = None;
                let mut tick = tokio::time::interval(Duration::from_millis(50));
                tick.tick().await;
                loop {
                    tokio::select! {
                        r = &mut fut => return (r, sig),
                        _ = tick.tick() => {
                            if cancelled.load(Ordering::Relaxed) {
                                stop.store(true, Ordering::Relaxed);
                            }
                            if on_main && sig.is_none() {
                                // A handler can panic (PanicException, or a
                                // nested rust_fetch call in a handler). A
                                // panic unwinding out of this block_on would
                                // drop the in-flight future WITHOUT joining
                                // its tasks -- catch it and treat it as a
                                // signal: stop, keep awaiting, then raise.
                                let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    Python::with_gil(|py| py.check_signals())
                                }));
                                let err = match polled {
                                    Ok(Ok(())) => None,
                                    Ok(Err(e)) => Some(e),
                                    Err(_) => Some(PyRuntimeError::new_err(
                                        "a Python signal handler panicked during a rust_fetch call",
                                    )),
                                };
                                if let Some(e) = err {
                                    sig = Some(e);
                                    stop.store(true, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
            })
        });
        match sig {
            Some(e) => Err(e),
            None => Ok(r),
        }
    }

    /// Read `spans`; when that takes more than one GET, HEAD first and pin
    /// every part to that ETag, so the result can never mix two versions of
    /// an object rewritten mid-read (a single GET is atomic already).
    fn pinned_read(
        &self,
        py: Python<'_>,
        url: &str,
        spans: &[Span],
        d: Dest,
        known: Option<Option<String>>,
    ) -> PyResult<u64> {
        let ps = self.f.cfg.part_size;
        let parts: u64 = spans.iter().map(|s| s.len.div_ceil(ps)).sum();
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        let f = self.f.clone();
        let fut = async move {
            // `known`: the ETag of a HEAD the caller already made (e.g. for
            // the size) -- pin to THAT version, even for a single part.
            let if_match = if let Some(e) = known {
                e
            } else if parts > 1 {
                tokio::select! {
                    r = f.head(url) => r?.1,
                    _ = crate::core::stopped(&st) => return Err(FetchError::Cancelled),
                }
            } else {
                None
            };
            f.read_spans_opts(url, spans, d, ReadOpts { stop: st, if_match }).await
        };
        self.wait(py, stop, fut)?.map_err(to_py)
    }

    fn check_pid(&self) -> PyResult<()> {
        if std::process::id() != self.pid {
            return Err(PyRuntimeError::new_err(
                "rust_fetch.Client was created in another process (before fork); create a new Client",
            ));
        }
        Ok(())
    }
}

#[pymethods]
impl Client {
    #[new]
    #[pyo3(signature = (region=None, concurrency=64, part_size=16<<20, connect_timeout_s=5.0,
                        part_timeout_s=60.0, retries=5, endpoint=None, allow_http=None, threads=None,
                        anonymous=false, access_key_id=None, secret_access_key=None, session_token=None,
                        staging_pool_bytes=crate::core::DEFAULT_STAGING_POOL_BYTES, decode_threads=None,
                        decode_backlog_bytes=crate::core::DEFAULT_DECODE_BACKLOG_BYTES,
                        stall_timeout_s=10.0, slow_factor=crate::core::DEFAULT_SLOW_FACTOR,
                        slow_min_s=crate::core::DEFAULT_SLOW_MIN.as_secs_f64()))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        region: Option<String>,
        concurrency: usize,
        part_size: u64,
        connect_timeout_s: f64,
        part_timeout_s: f64,
        retries: u32,
        endpoint: Option<String>,
        allow_http: Option<bool>,
        threads: Option<usize>,
        anonymous: bool,
        access_key_id: Option<String>,
        secret_access_key: Option<String>,
        session_token: Option<String>,
        staging_pool_bytes: u64,
        decode_threads: Option<usize>,
        decode_backlog_bytes: u64,
        stall_timeout_s: f64,
        slow_factor: f64,
        slow_min_s: f64,
    ) -> PyResult<Self> {
        let auth = S3Auth::from_args(anonymous, access_key_id, secret_access_key, session_token)
            .map_err(PyValueError::new_err)?;
        let secs = |name: &str, v: f64| -> PyResult<Duration> {
            if !(v >= 0.001 && v <= 86_400.0) {
                return Err(PyValueError::new_err(format!("{name} must be in [0.001, 86400] seconds, got {v}")));
            }
            Duration::try_from_secs_f64(v).map_err(|e| PyValueError::new_err(format!("{name}: {e}")))
        };
        let (connect_timeout, part_timeout) =
            (secs("connect_timeout_s", connect_timeout_s)?, secs("part_timeout_s", part_timeout_s)?);
        let stall_timeout = secs("stall_timeout_s", stall_timeout_s)?;
        let slow_min = secs("slow_min_s", slow_min_s)?;
        if !(slow_factor == 0.0 || (slow_factor > 1.0 && slow_factor <= 1000.0)) {
            return Err(PyValueError::new_err(format!(
                "slow_factor must be 0 (off) or in (1, 1000], got {slow_factor}"
            )));
        }
        if !(1..=65_536).contains(&concurrency) {
            return Err(PyValueError::new_err(format!("concurrency must be in [1, 65536], got {concurrency}")));
        }
        if !(1..=(16u64 << 30)).contains(&part_size) {
            return Err(PyValueError::new_err(format!("part_size must be in [1, 16 GiB], got {part_size}")));
        }
        if retries > 100 {
            return Err(PyValueError::new_err(format!("retries must be <= 100, got {retries}")));
        }
        let threads = threads
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8));
        if !(1..=1024).contains(&threads) {
            return Err(PyValueError::new_err(format!("threads must be in [1, 1024], got {threads}")));
        }
        let decode_threads = decode_threads.unwrap_or_else(|| crate::core::default_decode_threads(Some(threads)));
        if !(1..=1024).contains(&decode_threads) {
            return Err(PyValueError::new_err(format!("decode_threads must be in [1, 1024], got {decode_threads}")));
        }
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(threads)
            .thread_name("rust-fetch")
            .enable_all()
            .build()
            .map_err(|e| PyRuntimeError::new_err(format!("tokio runtime: {e}")))?;
        let cfg = FetchConfig {
            concurrency,
            part_size,
            retries,
            part_timeout,
            stall_timeout,
            slow_factor,
            slow_min,
            connect_timeout,
            staging_pool_bytes,
            decode_threads,
            decode_backlog_bytes,
            ..Default::default()
        };
        let f = Fetcher::new(cfg, S3Settings { region, endpoint, allow_http, auth }).map_err(to_py)?;
        Ok(Self {
            rt: std::mem::ManuallyDrop::new(rt),
            f: Arc::new(f),
            pid: std::process::id(),
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Stop every in-flight call on this client (and refuse new ones) as
    /// fast as safely possible: S3 parts are cancelled at once, local reads
    /// finish their current pread, every task is joined, and each call
    /// raises OSError("cancelled"). Irreversible. Callable from any thread.
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// (size, etag) from a HEAD; etag may be None if the store has none.
    fn head(&self, py: Python<'_>, url: String) -> PyResult<(u64, Option<String>)> {
        self.check_pid()?;
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        self.wait(py, stop, async move {
            tokio::select! {
                r = self.f.head(&url) => r,
                _ = crate::core::stopped(&st) => Err(FetchError::Cancelled),
            }
        })?
        .map_err(to_py)
    }

    /// Object size in bytes (HEAD).
    fn size(&self, py: Python<'_>, url: String) -> PyResult<u64> {
        self.check_pid()?;
        let stop = Arc::new(AtomicBool::new(false));
        let st = stop.clone();
        self.wait(py, stop, async move {
            tokio::select! {
                r = self.f.size(&url) => r,
                _ = crate::core::stopped(&st) => Err(FetchError::Cancelled),
            }
        })?
        .map_err(to_py)
    }

    /// Download bytes [offset, offset+length) of `url` into the start of
    /// `dest`. length=None means "to the end of the object" (costs a HEAD).
    /// Returns the number of bytes written. Raises on any failure; on failure
    /// `dest` contents are unspecified.
    #[pyo3(signature = (url, dest, offset=0, length=None))]
    fn read_into(
        &self,
        py: Python<'_>,
        url: String,
        dest: &Bound<'_, PyAny>,
        offset: u64,
        length: Option<u64>,
    ) -> PyResult<u64> {
        self.check_pid()?;
        let (buf, d) = writable_dest(dest)?;
        let mut known: Option<Option<String>> = None;
        let length = match length {
            Some(n) => n,
            None => {
                let stop = Arc::new(AtomicBool::new(false));
                let st = stop.clone();
                let (size, etag) = self
                    .wait(py, stop, async {
                        tokio::select! {
                            r = self.f.head(&url) => r,
                            _ = crate::core::stopped(&st) => Err(FetchError::Cancelled),
                        }
                    })?
                    .map_err(to_py)?;
                // The length came from this version: read exactly it.
                known = Some(etag);
                if offset > size {
                    return Err(PyValueError::new_err(format!(
                        "offset {offset} is past the end of {url} ({size} bytes)"
                    )));
                }
                size - offset
            }
        };
        if length > d.len {
            return Err(PyValueError::new_err(format!(
                "dest too small: need {length} bytes, buffer has {}",
                d.len
            )));
        }
        let spans = [Span { src: offset, len: length, dst: 0 }];
        let r = self.pinned_read(py, &url, &spans, d, known);
        drop(buf);
        r
    }

    /// Projected read: each (offset, length, dest_offset) copies object bytes
    /// [offset, offset+length) to dest[dest_offset : dest_offset+length].
    /// Destination ranges must not overlap. Returns total bytes written.
    /// `if_match`: an ETag (e.g. from `head`) every GET must match -- pins
    /// this read, even a single-GET one, to that object version (raises
    /// OSError "object changed during the read" otherwise).
    #[pyo3(signature = (url, dest, ranges, if_match=None))]
    fn read_ranges_into(
        &self,
        py: Python<'_>,
        url: String,
        dest: &Bound<'_, PyAny>,
        ranges: Vec<(u64, u64, u64)>,
        if_match: Option<String>,
    ) -> PyResult<u64> {
        self.check_pid()?;
        let (buf, d) = writable_dest(dest)?;
        let spans: Vec<Span> = ranges.into_iter().map(|(src, len, dst)| Span { src, len, dst }).collect();
        let r = self.pinned_read(py, &url, &spans, d, if_match.map(Some));
        drop(buf);
        r
    }

    /// Read the footer of `url` and plan decoding of top-level list column
    /// `column` (one GET for the file tail; `size` skips the HEAD). Raises
    /// UnsupportedLayout if the column is not a layout the native decoder
    /// reproduces exactly.
    #[pyo3(signature = (url, column, size=None))]
    fn dense_plan(&self, py: Python<'_>, url: String, column: String, size: Option<u64>) -> PyResult<DensePlan> {
        self.check_pid()?;
        let stop = Arc::new(AtomicBool::new(false));
        let p = self
            .wait(py, stop.clone(), dense::plan_dense(&self.f, &url, &column, size, stop))?
            .map_err(dense_to_py)?;
        Ok(DensePlan { p: Arc::new(p) })
    }

    /// Fetch `plan`'s column chunks and decode them into `dest` as a
    /// row-major [n_rows, dim] array of plan.dtype (dest: writable byte
    /// buffer of at least plan.nbytes bytes, e.g. arr.reshape(-1).view(np.uint8)).
    /// Up to `chunks_in_flight` row groups download at once; each decodes as
    /// soon as it has landed (within the client's decode_threads and
    /// decode_backlog_bytes). Returns bytes written. On any error dest
    /// contents are unspecified.
    /// `landed`: a `Landed` raised once every chunk has downloaded.
    /// `check_finite`: also check, as the chunks decode, that every value of
    /// the file is finite; a NaN/inf raises NonFiniteValues (naming the first
    /// such row) after the whole file has decoded into dest. Off by default.
    #[pyo3(signature = (plan, dest, chunks_in_flight=8, landed=None, check_finite=false))]
    fn read_dense_into(
        &self,
        py: Python<'_>,
        plan: &DensePlan,
        dest: &Bound<'_, PyAny>,
        chunks_in_flight: usize,
        landed: Option<&Landed>,
        check_finite: bool,
    ) -> PyResult<u64> {
        self.check_pid()?;
        let (buf, d) = writable_dest(dest)?;
        let (f, p) = (self.f.clone(), plan.p.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let landed = landed.map(|l| l.l.clone());
        let r = self.wait(
            py,
            stop.clone(),
            dense::read_dense(f, p, d, chunks_in_flight, check_finite, stop, landed),
        );
        drop(buf);
        r?.map_err(dense_to_py)
    }

    /// Read the footer of `url` and plan decoding of top-level sparse column
    /// `column` (struct<indices: list<int>, values: list<float>>): a HEAD,
    /// then one GET for the file tail; `size`, if given, must match the
    /// HEAD. The plan is pinned to that object version (its ETag). Raises
    /// UnsupportedLayout for a layout the native decoder does not reproduce
    /// exactly. `use_histograms`: size the output exactly from the footer's
    /// level histograms when present.
    #[pyo3(signature = (url, column, size=None, use_histograms=true))]
    fn sparse_plan(
        &self,
        py: Python<'_>,
        url: String,
        column: String,
        size: Option<u64>,
        use_histograms: bool,
    ) -> PyResult<SparsePlan> {
        self.check_pid()?;
        let stop = Arc::new(AtomicBool::new(false));
        let p = self
            .wait(py, stop.clone(), sparse::plan_sparse_remote(&self.f, &url, &column, size, use_histograms, stop))?
            .map_err(dense_to_py)?;
        Ok(SparsePlan { p: Arc::new(p) })
    }

    /// read_sparse_into(plan, indptr, indices, values, chunks_in_flight=8)
    ///     -> (nnz, n_cols, null_rows, null_lists)
    ///
    /// Fetch `plan`'s column chunks (pinned to plan.etag) and decode them
    /// into CSR, as `decode_sparse_into` does from a file image: `indptr` an
    /// int32 or int64 array of n_rows + 1, `indices` / `values` writable
    /// byte buffers of at least plan.capacity entries (4 bytes; the size of
    /// plan.value_dtype). Each chunk decodes as soon as it has downloaded,
    /// while later ones are still downloading; up to `chunks_in_flight`
    /// chunks download at once. Nonzeros are packed from the start. Raises
    /// InvalidData for refused data, UnsupportedLayout / CorruptParquet for
    /// a file the decoder does not reproduce or that contradicts its footer
    /// (and UnsupportedLayout if the object changed since the plan); on any
    /// error the outputs are unspecified.
    /// `landed`: a `Landed` raised once every chunk has downloaded.
    #[pyo3(signature = (plan, indptr, indices, values, chunks_in_flight=8, landed=None))]
    #[allow(clippy::too_many_arguments)]
    fn read_sparse_into(
        &self,
        py: Python<'_>,
        plan: &SparsePlan,
        indptr: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        chunks_in_flight: usize,
        landed: Option<&Landed>,
    ) -> PyResult<(u64, u64, u64, u64)> {
        self.check_pid()?;
        if plan.p.url.is_empty() {
            return Err(PyValueError::new_err(
                "plan has no url (made from footer bytes): use Client.sparse_plan, or decode_sparse_into for an image",
            ));
        }
        let csr = CsrBuffers::get(indptr, indices, values, None, "indptr, indices and values")?;
        let (f, p) = (self.f.clone(), plan.p.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let landed = landed.map(|l| l.l.clone());
        let r = self.wait(py, stop.clone(), sparse::read_sparse(f, p, csr.dest, chunks_in_flight, stop, landed));
        drop(csr);
        let r = r?.map_err(dense_to_py)?;
        Ok((r.nnz, r.n_cols, r.null_rows, r.null_lists))
    }

    /// Read the footer of `url` and plan decoding of top-level multivector
    /// column `column` (list<list<float>>: a document per row, a token
    /// vector per inner list): a HEAD, then one GET for the file tail;
    /// `size`, if given, must match the HEAD. The plan is pinned to that
    /// object version (its ETag). Raises UnsupportedLayout for a layout the
    /// native decoder does not reproduce exactly.
    #[pyo3(signature = (url, column, size=None))]
    fn multivector_plan(&self, py: Python<'_>, url: String, column: String, size: Option<u64>) -> PyResult<MultiVectorPlan> {
        self.check_pid()?;
        let stop = Arc::new(AtomicBool::new(false));
        let p = self
            .wait(py, stop.clone(), multivector::plan_multivector_remote(&self.f, &url, &column, size, stop))?
            .map_err(dense_to_py)?;
        Ok(MultiVectorPlan { p: Arc::new(p) })
    }

    /// read_multivector_into(plan, offsets, values, chunks_in_flight=8, widen=False, landed=None)
    ///     -> (n_tok, dim, null_docs, empty_docs)
    ///
    /// Fetch ETag-pinned column chunks and decode directly into caller buffers,
    /// overlapping downloads with parallel page decoding.
    ///
    /// `offsets`: int64 array of n_rows + 1 document offsets in tokens.
    /// `values`: writable buffer for at least plan.value_bound values.
    /// `widen`: convert FP16 values to FP32.
    /// `landed`: signals when all chunks have downloaded.
    ///
    /// Tokens are packed into `values[:n_tok * dim]`.
    /// Raises UnsupportedLayout or CorruptParquet for unsupported or invalid
    /// files. Output contents are unspecified on failure.
    #[pyo3(signature = (plan, offsets, values, chunks_in_flight=8, widen=false, landed=None))]
    #[allow(clippy::too_many_arguments)]
    fn read_multivector_into(
        &self,
        py: Python<'_>,
        plan: &MultiVectorPlan,
        offsets: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        chunks_in_flight: usize,
        widen: bool,
        landed: Option<&Landed>,
    ) -> PyResult<(u64, u64, u64, u64)> {
        self.check_pid()?;
        if plan.p.url.is_empty() {
            return Err(PyValueError::new_err(
                "plan has no url (made from footer bytes): use Client.multivector_plan, or decode_multivector_into for an image",
            ));
        }
        let mv = MvBuffers::get(offsets, values, None, "offsets and values")?;
        let (f, p) = (self.f.clone(), plan.p.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let landed = landed.map(|l| l.l.clone());
        let r = self.wait(
            py,
            stop.clone(),
            multivector::read_multivector(f, p, mv.dest, chunks_in_flight, widen, stop, landed),
        );
        drop(mv);
        let r = r?.map_err(dense_to_py)?;
        Ok((r.n_tok, r.dim, r.null_docs, r.empty_docs))
    }

    #[getter]
    fn concurrency(&self) -> usize {
        self.f.cfg.concurrency
    }

    #[getter]
    fn part_size(&self) -> u64 {
        self.f.cfg.part_size
    }

    #[getter]
    fn staging_pool_bytes(&self) -> u64 {
        self.f.staging.cap()
    }

    #[getter]
    fn decode_threads(&self) -> usize {
        self.f.cfg.decode_threads
    }

    #[getter]
    fn decode_backlog_bytes(&self) -> u64 {
        self.f.cfg.decode_backlog_bytes
    }

    /// Raise `staging_pool_bytes` to at least `n` (never lowers it), for a
    /// caller that sizes the pool from the chunks it reads; returns the cap.
    fn raise_staging_pool_bytes(&self, n: u64) -> u64 {
        self.f.staging.raise_cap(n)
    }

    /// (buffers, bytes) of idle staging buffers this client is holding.
    fn staging_retained(&self) -> (usize, u64) {
        self.f.staging.retained()
    }

    /// Cumulative decode counters of this client, by name: dense data pages
    /// decompressed straight into the output (`pages_in_place`), through a
    /// scratch buffer (`pages_via_scratch`) or read from an uncompressed chunk
    /// (`pages_uncompressed`); dense dictionary-encoded pages and their values
    /// (`dict_pages`, `dict_values`); the most chunk decodes ever running at
    /// once (`peak_decodes`, dense, sparse and multivector); the most backlog
    /// bytes ever reserved by landed chunks waiting to decode
    /// (`peak_backlog_bytes`); multivector data pages decoded (`mv_pages`),
    /// those holding a null or empty document (`mv_pages_general`), and the
    /// most multivector page groups ever decoding at once (`peak_page_decodes`).
    fn decode_stats(&self) -> std::collections::HashMap<&'static str, u64> {
        self.f.stats.snapshot().into_iter().collect()
    }
    /// Cumulative client request counters: GET attempts (`gets`, including
    /// `retries`), retry causes (`stalls`, `part_timeouts`, `slow_retries`,
    /// `errors`), exhausted part retries (`failed_parts`), and failed HEAD
    /// requests (`head_failures`).
    fn fetch_stats(&self) -> std::collections::HashMap<&'static str, u64> {
        self.f.fetch_stats.snapshot().into_iter().collect()
    }

    #[getter]
    fn stall_timeout_s(&self) -> f64 {
        self.f.cfg.stall_timeout.as_secs_f64()
    }

    #[getter]
    fn slow_factor(&self) -> f64 {
        self.f.cfg.slow_factor
    }

    #[getter]
    fn slow_min_s(&self) -> f64 {
        self.f.cfg.slow_min.as_secs_f64()
    }

    fn __repr__(&self) -> String {
        format!(
            "rust_fetch.Client(concurrency={}, part_size={}, retries={}, region={:?}, endpoint={:?}, auth={})",
            self.f.cfg.concurrency, self.f.cfg.part_size, self.f.cfg.retries, self.f.s3.region, self.f.s3.endpoint,
            self.f.s3.auth.mode()
        )
    }
}

/// chunk_spans(footer, leaves) -> [(data_page_offset, dictionary_page_offset | None, total_compressed_size)]
///
/// Column-chunk byte layout of leaf columns `leaves` in every row group
/// (row-group major), from the raw thrift footer bytes (without length and
/// magic). Raises UnsupportedLayout / CorruptParquet for any footer the
/// dense planner or pyarrow's ColumnChunkMetaData would refuse -- including
/// the malformed size statistics on which pyarrow's
/// `RowGroupMetaData.column()` aborts the process instead of raising.
#[pyfunction]
fn chunk_spans(py: Python<'_>, footer: &[u8], leaves: Vec<usize>) -> PyResult<Vec<(i64, Option<i64>, i64)>> {
    let footer = footer.to_vec();
    py.allow_threads(move || dense::chunk_spans(&footer, &leaves)).map_err(dense_to_py)
}

/// Footer-derived plan for decoding one file's sparse column; from
/// `sparse_plan`. Read-only.
#[pyclass(frozen, module = "rust_fetch")]
struct SparsePlan {
    p: Arc<sparse::SparsePlan>,
}

#[pymethods]
impl SparsePlan {
    /// The object the plan was read from ("" for one from `sparse_plan`).
    #[getter]
    fn url(&self) -> &str {
        &self.p.url
    }
    /// ETag of the object version the plan (and every read made with it)
    /// is pinned to; None if the store reports none or the plan came from
    /// footer bytes.
    #[getter]
    fn etag(&self) -> Option<String> {
        self.p.etag.clone()
    }
    #[getter]
    fn column(&self) -> &str {
        &self.p.column
    }
    #[getter]
    fn n_rows(&self) -> u64 {
        self.p.n_rows
    }
    #[getter]
    fn num_row_groups(&self) -> usize {
        self.p.row_groups.len()
    }
    /// Upper bound on the nonzeros: every index level in the footer.
    #[getter]
    fn nnz_bound(&self) -> u64 {
        self.p.nnz_bound
    }
    /// Exact nonzeros from the footer's level histograms, or None.
    #[getter]
    fn nnz_exact(&self) -> Option<u64> {
        self.p.nnz_exact
    }
    /// Entries the indices / values buffers must hold.
    #[getter]
    fn capacity(&self) -> u64 {
        self.p.capacity()
    }
    #[getter]
    fn value_dtype(&self) -> &'static str {
        self.p.value_dtype()
    }
    /// The indices' stored integer type (decoded as its 32-bit pattern).
    #[getter]
    fn index_dtype(&self) -> &'static str {
        self.p.index_dtype
    }
    #[getter]
    fn column_bytes(&self) -> u64 {
        self.p.column_bytes()
    }
    #[getter]
    fn codec(&self) -> &'static str {
        self.p.codec()
    }
    /// Bytes of the largest column chunk: the biggest staging buffer a
    /// `Client.read_sparse_into` of this plan takes.
    #[getter]
    fn max_chunk_bytes(&self) -> u64 {
        self.p.max_chunk_bytes()
    }
    /// Column chunks a `Client.read_sparse_into` fetches (two per row group).
    #[getter]
    fn num_chunks(&self) -> usize {
        self.p.num_chunks()
    }
    /// (offset, length) of every column chunk the decode reads.
    #[getter]
    fn spans(&self) -> Vec<(u64, u64)> {
        self.p
            .row_groups
            .iter()
            .flat_map(|r| [(r.indices.offset, r.indices.len), (r.values.offset, r.values.len)])
            .collect()
    }
    fn __repr__(&self) -> String {
        format!(
            "rust_fetch.SparsePlan(column={:?}, n_rows={}, row_groups={}, nnz_bound={}, nnz_exact={:?}, values={}, indices={})",
            self.p.column,
            self.p.n_rows,
            self.p.row_groups.len(),
            self.p.nnz_bound,
            self.p.nnz_exact,
            self.p.value_dtype(),
            self.p.index_dtype
        )
    }
}

/// sparse_plan(footer, column, file_size) -> SparsePlan
///
/// Plan decoding of top-level sparse column `column`
/// (struct<indices: list<int>, values: list<float>>) from the raw thrift
/// footer bytes (without length and magic). Raises UnsupportedLayout for a
/// layout the native decoder does not reproduce exactly. `use_histograms`:
/// size the output exactly from the footer's level histograms when present.
#[pyfunction]
#[pyo3(signature = (footer, column, file_size, use_histograms=true))]
fn sparse_plan(py: Python<'_>, footer: &[u8], column: String, file_size: u64, use_histograms: bool) -> PyResult<SparsePlan> {
    let footer = footer.to_vec();
    let p = py
        .allow_threads(move || sparse::plan_sparse(&footer, &column, file_size, use_histograms))
        .map_err(dense_to_py)?;
    Ok(SparsePlan { p: Arc::new(p) })
}

/// decode_sparse_into(plan, image, indptr, indices, values, threads=0)
///     -> (nnz, n_cols, null_rows, null_lists)
///
/// Decode `plan`'s column from `image` (a byte buffer of the file with at
/// least the plan's column chunks at their file offsets) into CSR, with the
/// GIL released: `indptr` an int32 or int64 array of n_rows + 1, `indices`
/// and `values` writable byte buffers of at least plan.capacity entries
/// (4 bytes; plan.value_dtype's size). Nonzeros are packed from the start.
/// n_cols = largest index (as uint32) + 1, so > 2^31 flags an index outside
/// [0, 2^31). Null struct rows and null lists decode as empty rows and are
/// counted. Raises InvalidData for refused data, UnsupportedLayout /
/// CorruptParquet otherwise; on error the outputs are unspecified.
#[pyfunction]
#[pyo3(signature = (plan, image, indptr, indices, values, threads=0))]
fn decode_sparse_into(
    py: Python<'_>,
    plan: &SparsePlan,
    image: &Bound<'_, PyAny>,
    indptr: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    threads: usize,
) -> PyResult<(u64, u64, u64, u64)> {
    let img = PyBuffer::<u8>::get(image)
        .map_err(|e| PyTypeError::new_err(format!("image must expose a byte buffer: {e}")))?;
    if !img.is_c_contiguous() {
        return Err(PyValueError::new_err("image buffer must be C-contiguous"));
    }
    let (img_addr, img_len) = (img.buf_ptr() as usize, img.len_bytes());
    let csr = CsrBuffers::get(indptr, indices, values, Some((img_addr, img_len)), "image, indptr, indices and values")?;
    let d = csr.dest;
    let p = plan.p.clone();
    let r = py.allow_threads(move || {
        // SAFETY: every buffer is pinned by its PyBuffer (alive until after
        // this closure), C-contiguous, the outputs writable, and none overlap.
        let image = unsafe { std::slice::from_raw_parts(img_addr as *const u8, img_len) };
        let ind = unsafe { std::slice::from_raw_parts_mut(d.indices.addr as *mut u8, d.indices.len as usize) };
        let val = unsafe { std::slice::from_raw_parts_mut(d.values.addr as *mut u8, d.values.len as usize) };
        let ip = if d.indptr_i64 {
            sparse::Indptr::I64(unsafe { std::slice::from_raw_parts_mut(d.indptr as *mut i64, d.indptr_len) })
        } else {
            sparse::Indptr::I32(unsafe { std::slice::from_raw_parts_mut(d.indptr as *mut i32, d.indptr_len) })
        };
        sparse::decode_sparse(&p, image, ip, ind, val, threads)
    });
    drop((img, csr));
    let r = r.map_err(dense_to_py)?;
    Ok((r.nnz, r.n_cols, r.null_rows, r.null_lists))
}

/// The CSR output buffers of a sparse decode, pinned for the call: `indptr`
/// an int64 or int32 array (by its buffer format), `indices` / `values`
/// writable byte buffers. Dropping it releases the buffers.
struct CsrBuffers {
    dest: sparse::CsrDest,
    _guards: (CsrPtr, PyBuffer<u8>, PyBuffer<u8>),
}

enum CsrPtr {
    I64(PyBuffer<i64>),
    I32(PyBuffer<i32>),
}

impl CsrBuffers {
    /// Borrow the three outputs, refusing any two of them (or one of them
    /// and `other`, an input's (address, length)) that overlap.
    fn get(
        indptr: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        other: Option<(usize, usize)>,
        names: &str,
    ) -> PyResult<Self> {
        let ptr = match PyBuffer::<i64>::get(indptr) {
            Ok(b) => CsrPtr::I64(b),
            Err(_) => CsrPtr::I32(PyBuffer::<i32>::get(indptr).map_err(|e| {
                PyTypeError::new_err(format!("indptr must be a C-contiguous int32 or int64 array: {e}"))
            })?),
        };
        let (p_addr, p_len, p_item, p_ro, p_c) = match &ptr {
            CsrPtr::I64(b) => (b.buf_ptr() as usize, b.item_count(), 8usize, b.readonly(), b.is_c_contiguous()),
            CsrPtr::I32(b) => (b.buf_ptr() as usize, b.item_count(), 4usize, b.readonly(), b.is_c_contiguous()),
        };
        if p_ro || !p_c {
            return Err(PyValueError::new_err("indptr must be writable and C-contiguous"));
        }
        let (ib, id) = writable_dest(indices)?;
        let (vb, vd) = writable_dest(values)?;
        let mut ranges = vec![(p_addr, p_len * p_item), (id.addr, id.len as usize), (vd.addr, vd.len as usize)];
        ranges.extend(other);
        for i in 0..ranges.len() {
            for j in i + 1..ranges.len() {
                let (a, b) = (ranges[i], ranges[j]);
                if a.1 > 0 && b.1 > 0 && a.0 < b.0 + b.1 && b.0 < a.0 + a.1 {
                    return Err(PyValueError::new_err(format!("{names} must not overlap")));
                }
            }
        }
        let dest = sparse::CsrDest { indptr: p_addr, indptr_len: p_len, indptr_i64: p_item == 8, indices: id, values: vd };
        Ok(Self { dest, _guards: (ptr, ib, vb) })
    }
}

/// Footer-derived plan for decoding one file's multivector column; from
/// `Client.multivector_plan` or `multivector_plan`. Read-only.
#[pyclass(frozen, module = "rust_fetch")]
struct MultiVectorPlan {
    p: Arc<multivector::MultiVectorPlan>,
}

#[pymethods]
impl MultiVectorPlan {
    /// The object the plan was read from ("" for one from `multivector_plan`).
    #[getter]
    fn url(&self) -> &str {
        &self.p.url
    }
    /// ETag of the object version the plan (and every read made with it)
    /// is pinned to; None if the store reports none or the plan came from
    /// footer bytes.
    #[getter]
    fn etag(&self) -> Option<String> {
        self.p.etag.clone()
    }
    #[getter]
    fn column(&self) -> &str {
        &self.p.column
    }
    #[getter]
    fn n_rows(&self) -> u64 {
        self.p.n_rows
    }
    /// The stored value type: "float32" or "float16".
    #[getter]
    fn value_dtype(&self) -> &'static str {
        self.p.value_dtype()
    }
    /// Upper bound on the values (n_tok * dim): every level in the footer.
    /// The values buffer must hold this many.
    #[getter]
    fn value_bound(&self) -> u64 {
        self.p.value_bound
    }
    #[getter]
    fn num_row_groups(&self) -> usize {
        self.p.chunks.len()
    }
    /// Column chunks a `Client.read_multivector_into` fetches (one per
    /// non-empty row group).
    #[getter]
    fn num_chunks(&self) -> usize {
        self.p.num_chunks()
    }
    /// Bytes of the largest column chunk: the biggest staging buffer a
    /// `Client.read_multivector_into` of this plan takes.
    #[getter]
    fn max_chunk_bytes(&self) -> u64 {
        self.p.max_chunk_bytes()
    }
    #[getter]
    fn column_bytes(&self) -> u64 {
        self.p.column_bytes()
    }
    #[getter]
    fn codec(&self) -> &'static str {
        self.p.codec()
    }
    /// (offset, length) of every column chunk the decode reads.
    #[getter]
    fn spans(&self) -> Vec<(u64, u64)> {
        self.p.chunks.iter().map(|c| (c.offset, c.len)).collect()
    }
    fn __repr__(&self) -> String {
        format!(
            "rust_fetch.MultiVectorPlan(column={:?}, n_rows={}, row_groups={}, value_bound={}, values={})",
            self.p.column,
            self.p.n_rows,
            self.p.chunks.len(),
            self.p.value_bound,
            self.p.value_dtype()
        )
    }
}

/// multivector_plan(footer, column, file_size) -> MultiVectorPlan
///
/// Plan decoding of top-level multivector column `column` (list<list<float>>)
/// from the raw thrift footer bytes (without length and magic). Raises
/// UnsupportedLayout for a layout the native decoder does not reproduce
/// exactly.
#[pyfunction]
fn multivector_plan(py: Python<'_>, footer: &[u8], column: String, file_size: u64) -> PyResult<MultiVectorPlan> {
    let footer = footer.to_vec();
    let p = py
        .allow_threads(move || multivector::plan_multivector(&footer, &column, file_size))
        .map_err(dense_to_py)?;
    Ok(MultiVectorPlan { p: Arc::new(p) })
}

/// decode_multivector_into(plan, image, offsets, values, widen=False, threads=0)
///     -> (n_tok, dim, null_docs, empty_docs)
///
/// Decode previously fetched column chunks into caller buffers with the GIL
/// released, parallelizing across page groups.
///
/// `offsets`: int64 array of n_rows + 1 document offsets in tokens.
/// `values`: writable buffer for at least plan.value_bound values.
/// `widen`: convert FP16 values to FP32.
/// `threads`: maximum decode threads (0 uses all cores).
///
/// Tokens are packed into `values[:n_tok * dim]`. Null and empty documents
/// contain zero tokens and are counted separately. Dimension is zero if
/// no tokens are present.
///
/// Raises UnsupportedLayout, CorruptParquet, or InvalidData.
/// Output contents are unspecified on failure.
#[pyfunction]
#[pyo3(signature = (plan, image, offsets, values, widen=false, threads=0))]
fn decode_multivector_into(
    py: Python<'_>,
    plan: &MultiVectorPlan,
    image: &Bound<'_, PyAny>,
    offsets: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    widen: bool,
    threads: usize,
) -> PyResult<(u64, u64, u64, u64)> {
    let img = PyBuffer::<u8>::get(image)
        .map_err(|e| PyTypeError::new_err(format!("image must expose a byte buffer: {e}")))?;
    if !img.is_c_contiguous() {
        return Err(PyValueError::new_err("image buffer must be C-contiguous"));
    }
    let (img_addr, img_len) = (img.buf_ptr() as usize, img.len_bytes());
    let mv = MvBuffers::get(offsets, values, Some((img_addr, img_len)), "image, offsets and values")?;
    let d = mv.dest;
    let p = plan.p.clone();
    let r = py.allow_threads(move || {
        // SAFETY: every buffer is pinned by its PyBuffer (alive until after
        // this closure), C-contiguous, the outputs writable, and none overlap.
        let image = unsafe { std::slice::from_raw_parts(img_addr as *const u8, img_len) };
        let offs = unsafe { std::slice::from_raw_parts_mut(d.offsets as *mut i64, d.offsets_len) };
        let vals = unsafe { std::slice::from_raw_parts_mut(d.values.addr as *mut u8, d.values.len as usize) };
        multivector::decode_multivector(&p, image, offs, vals, widen, threads)
    });
    drop((img, mv));
    let r = r.map_err(dense_to_py)?;
    Ok((r.n_tok, r.dim, r.null_docs, r.empty_docs))
}

/// The output buffers of a multivector decode, pinned for the call:
/// `offsets` an int64 array, `values` a writable byte buffer.
struct MvBuffers {
    dest: multivector::MvDest,
    _guards: (PyBuffer<i64>, PyBuffer<u8>),
}

impl MvBuffers {
    /// Borrow both outputs, refusing them if they overlap each other or
    /// `other` (an input's (address, length)).
    fn get(
        offsets: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        other: Option<(usize, usize)>,
        names: &str,
    ) -> PyResult<Self> {
        let ob = PyBuffer::<i64>::get(offsets)
            .map_err(|e| PyTypeError::new_err(format!("offsets must be a C-contiguous int64 array: {e}")))?;
        if ob.readonly() || !ob.is_c_contiguous() {
            return Err(PyValueError::new_err("offsets must be writable and C-contiguous"));
        }
        let (o_addr, o_len) = (ob.buf_ptr() as usize, ob.item_count());
        let (vb, vd) = writable_dest(values)?;
        let mut ranges = vec![(o_addr, o_len * 8), (vd.addr, vd.len as usize)];
        ranges.extend(other);
        for i in 0..ranges.len() {
            for j in i + 1..ranges.len() {
                let (a, b) = (ranges[i], ranges[j]);
                if a.1 > 0 && b.1 > 0 && a.0 < b.0 + b.1 && b.0 < a.0 + a.1 {
                    return Err(PyValueError::new_err(format!("{names} must not overlap")));
                }
            }
        }
        let dest = multivector::MvDest { offsets: o_addr, offsets_len: o_len, values: vd };
        Ok(Self { dest, _guards: (ob, vb) })
    }
}

/// One byte-buffer argument of `remap_sparse_into`, borrowed for the call.
fn remap_bytes(obj: &Bound<'_, PyAny>, name: &str, writable: bool) -> PyResult<PyBuffer<u8>> {
    let b = PyBuffer::<u8>::get(obj)
        .map_err(|e| PyTypeError::new_err(format!("{name} must expose a byte buffer: {e}")))?;
    if !b.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous")));
    }
    if writable && b.readonly() {
        return Err(PyValueError::new_err(format!("{name} must be writable")));
    }
    if b.len_bytes() % 4 != 0 || (b.buf_ptr() as usize) % 4 != 0 {
        return Err(PyValueError::new_err(format!("{name} must hold aligned 4-byte entries")));
    }
    Ok(b)
}

/// How many entries `remap_sparse_into` keeps for these token ids and this
/// lookup table, counted with the GIL released (see `remap::count_kept`):
/// the size to give its outputs. `indices`: a byte buffer of 4-byte token
/// ids as stored; `lut`: the int32 table `remap_sparse_into` takes.
#[pyfunction]
fn remap_sparse_count(py: Python<'_>, indices: &Bound<'_, PyAny>, lut: &Bound<'_, PyAny>)
    -> PyResult<u64> {
    let lt = PyBuffer::<i32>::get(lut)
        .map_err(|e| PyTypeError::new_err(format!("lut must be an int32 array: {e}")))?;
    if !lt.is_c_contiguous() {
        return Err(PyValueError::new_err("lut must be C-contiguous"));
    }
    let ix = remap_bytes(indices, "indices", false)?;
    let (lt_a, lt_n) = (lt.buf_ptr() as usize, lt.item_count());
    let (ix_a, ix_n) = (ix.buf_ptr() as usize, ix.len_bytes() / 4);
    let r = py.allow_threads(move || {
        // SAFETY: both buffers are pinned by their PyBuffer (alive until
        // after this closure), C-contiguous and aligned for their entry type.
        let lut = unsafe { std::slice::from_raw_parts(lt_a as *const i32, lt_n) };
        let indices = unsafe { std::slice::from_raw_parts(ix_a as *const u32, ix_n) };
        crate::remap::count_kept(indices, lut)
    });
    drop((lt, ix));
    r.map_err(PyValueError::new_err)
}

/// Remap a decoded sparse file's CSR into a query vocabulary, with the GIL
/// released (see `remap::remap_csr`). `indptr` / `out_indptr`: int64 arrays
/// of rows + 1; `indices`, `values`: byte buffers of 4-byte entries (token
/// ids as stored, float32 weights); `lut`: an int32 array mapping a token id
/// to its output column or a negative value; `out_indices` / `out_values`:
/// writable byte buffers of at least as many 4-byte entries as the remap
/// keeps (`remap_sparse_count`); entries of them past the `nnz` kept may be
/// overwritten.
/// Returns `(nnz, sorted_unique, finite, vmin, vmax)`. Raises ValueError for
/// arguments it refuses; the outputs are then unspecified.
#[pyfunction]
#[pyo3(signature = (indptr, indices, values, lut, out_indptr, out_indices, out_values, signed_ids=false))]
#[allow(clippy::too_many_arguments)]
fn remap_sparse_into(
    py: Python<'_>,
    indptr: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    values: &Bound<'_, PyAny>,
    lut: &Bound<'_, PyAny>,
    out_indptr: &Bound<'_, PyAny>,
    out_indices: &Bound<'_, PyAny>,
    out_values: &Bound<'_, PyAny>,
    signed_ids: bool,
) -> PyResult<(u64, bool, bool, f32, f32)> {
    let ip = PyBuffer::<i64>::get(indptr)
        .map_err(|e| PyTypeError::new_err(format!("indptr must be an int64 array: {e}")))?;
    let op = PyBuffer::<i64>::get(out_indptr)
        .map_err(|e| PyTypeError::new_err(format!("out_indptr must be an int64 array: {e}")))?;
    let lt = PyBuffer::<i32>::get(lut)
        .map_err(|e| PyTypeError::new_err(format!("lut must be an int32 array: {e}")))?;
    if !ip.is_c_contiguous() || !op.is_c_contiguous() || !lt.is_c_contiguous() {
        return Err(PyValueError::new_err("indptr, out_indptr and lut must be C-contiguous"));
    }
    if op.readonly() {
        return Err(PyValueError::new_err("out_indptr must be writable"));
    }
    let ix = remap_bytes(indices, "indices", false)?;
    let vl = remap_bytes(values, "values", false)?;
    let oi = remap_bytes(out_indices, "out_indices", true)?;
    let ov = remap_bytes(out_values, "out_values", true)?;
    // No output may overlap another buffer of the call.
    let span = |p: usize, n: usize| (p, p + n);
    let ins = [
        span(ip.buf_ptr() as usize, ip.len_bytes()),
        span(lt.buf_ptr() as usize, lt.len_bytes()),
        span(ix.buf_ptr() as usize, ix.len_bytes()),
        span(vl.buf_ptr() as usize, vl.len_bytes()),
    ];
    let outs = [
        span(op.buf_ptr() as usize, op.len_bytes()),
        span(oi.buf_ptr() as usize, oi.len_bytes()),
        span(ov.buf_ptr() as usize, ov.len_bytes()),
    ];
    let hit = |a: (usize, usize), b: (usize, usize)| a.0 < b.1 && b.0 < a.1 && a.0 != a.1 && b.0 != b.1;
    for (i, o) in outs.iter().enumerate() {
        if ins.iter().any(|x| hit(*o, *x)) || outs.iter().skip(i + 1).any(|x| hit(*o, *x)) {
            return Err(PyValueError::new_err("an output buffer overlaps another buffer"));
        }
    }
    let (ip_a, ip_n) = (ip.buf_ptr() as usize, ip.item_count());
    let (op_a, op_n) = (op.buf_ptr() as usize, op.item_count());
    let (lt_a, lt_n) = (lt.buf_ptr() as usize, lt.item_count());
    let (ix_a, ix_n) = (ix.buf_ptr() as usize, ix.len_bytes() / 4);
    let (vl_a, vl_n) = (vl.buf_ptr() as usize, vl.len_bytes() / 4);
    let (oi_a, oi_n) = (oi.buf_ptr() as usize, oi.len_bytes() / 4);
    let (ov_a, ov_n) = (ov.buf_ptr() as usize, ov.len_bytes() / 4);
    let r = py.allow_threads(move || {
        // SAFETY: every buffer is pinned by its PyBuffer (alive until after
        // this closure), C-contiguous and aligned for its entry type; the
        // outputs are writable and overlap nothing else.
        let indptr = unsafe { std::slice::from_raw_parts(ip_a as *const i64, ip_n) };
        let lut = unsafe { std::slice::from_raw_parts(lt_a as *const i32, lt_n) };
        let indices = unsafe { std::slice::from_raw_parts(ix_a as *const u32, ix_n) };
        let values = unsafe { std::slice::from_raw_parts(vl_a as *const f32, vl_n) };
        let out_indptr = unsafe { std::slice::from_raw_parts_mut(op_a as *mut i64, op_n) };
        let out_indices = unsafe { std::slice::from_raw_parts_mut(oi_a as *mut i32, oi_n) };
        let out_values = unsafe { std::slice::from_raw_parts_mut(ov_a as *mut f32, ov_n) };
        crate::remap::remap_csr(indptr, indices, values, lut, signed_ids, out_indptr,
                                out_indices, out_values)
    });
    drop((ip, op, lt, ix, vl, oi, ov));
    let r = r.map_err(PyValueError::new_err)?;
    Ok((r.nnz, r.sorted_unique, r.finite, r.vmin, r.vmax))
}

/// Write the point id of every encoded hit into `out`, with the GIL
/// released and the work spread over `threads` threads (0: one per core).
/// `keys`: the corpus file keys, indexed by file; `enc`: an int64 array of
/// encoded hits `file_index * max_rows + row`; `out`: a writable byte buffer
/// of exactly `len(enc) * 36` bytes, receiving one 36-byte id per hit (see
/// `point_ids`). Raises ValueError, writing nothing, for a negative hit or
/// one naming a file past the end of `keys`.
#[pyfunction]
#[pyo3(signature = (keys, enc, max_rows, out, threads=0))]
fn point_ids_into(
    py: Python<'_>,
    keys: Vec<String>,
    enc: &Bound<'_, PyAny>,
    max_rows: u64,
    out: &Bound<'_, PyAny>,
    threads: usize,
) -> PyResult<()> {
    let en = PyBuffer::<i64>::get(enc)
        .map_err(|e| PyTypeError::new_err(format!("enc must be an int64 array: {e}")))?;
    let ou = PyBuffer::<u8>::get(out)
        .map_err(|e| PyTypeError::new_err(format!("out must be a uint8 buffer: {e}")))?;
    if !en.is_c_contiguous() || !ou.is_c_contiguous() {
        return Err(PyValueError::new_err("enc and out must be C-contiguous"));
    }
    if ou.readonly() {
        return Err(PyValueError::new_err("out must be writable"));
    }
    // The buffer protocol lets a non-native byte order pass as an i64 buffer;
    // reading it as native would decode every hit wrongly.
    let foreign = if cfg!(target_endian = "little") { b">!".as_slice() } else { b"<".as_slice() };
    if en.format().to_bytes().first().is_some_and(|c| foreign.contains(c)) {
        return Err(PyValueError::new_err("enc must be in native byte order"));
    }
    let (en_a, en_n) = (en.buf_ptr() as usize, en.item_count());
    let (ou_a, ou_n) = (ou.buf_ptr() as usize, ou.item_count());
    if en_n > 0 && ou_n > 0 && en_a < ou_a + ou_n && ou_a < en_a + en_n * 8 {
        return Err(PyValueError::new_err("out overlaps enc"));
    }
    let r = py.allow_threads(move || {
        // SAFETY: both buffers are pinned by their PyBuffer (alive until
        // after this closure), C-contiguous and aligned for their entry type;
        // `out` is writable and does not overlap `enc`.
        let enc = unsafe { std::slice::from_raw_parts(en_a as *const i64, en_n) };
        let out = unsafe { std::slice::from_raw_parts_mut(ou_a as *mut u8, ou_n) };
        let keys: Vec<&[u8]> = keys.iter().map(|k| k.as_bytes()).collect();
        crate::point_ids::point_ids_into(&keys, enc, max_rows, out, threads)
    });
    drop((en, ou));
    r.map_err(PyValueError::new_err)
}

#[pymodule]
fn _rust_fetch(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(remap_sparse_into, m)?)?;
    m.add_function(wrap_pyfunction!(remap_sparse_count, m)?)?;
    m.add_function(wrap_pyfunction!(point_ids_into, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_spans, m)?)?;
    m.add_function(wrap_pyfunction!(sparse_plan, m)?)?;
    m.add_function(wrap_pyfunction!(decode_sparse_into, m)?)?;
    m.add_class::<SparsePlan>()?;
    m.add_function(wrap_pyfunction!(multivector_plan, m)?)?;
    m.add_function(wrap_pyfunction!(decode_multivector_into, m)?)?;
    m.add_class::<MultiVectorPlan>()?;
    m.add("InvalidData", m.py().get_type::<InvalidData>())?;
    m.add_class::<Client>()?;
    m.add_class::<DensePlan>()?;
    m.add_class::<Landed>()?;
    m.add("UnsupportedLayout", m.py().get_type::<UnsupportedLayout>())?;
    m.add("CorruptParquet", m.py().get_type::<CorruptParquet>())?;
    m.add("NonFiniteValues", m.py().get_type::<NonFiniteValues>())?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // True only in test builds with the `pool-poison` feature, so a test run
    // can report which build it exercised.
    m.add("_POOL_POISON", cfg!(feature = "pool-poison"))?;
    Ok(())
}
