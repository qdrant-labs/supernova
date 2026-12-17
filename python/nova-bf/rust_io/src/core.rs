//! Pure-Rust core: split byte ranges into parts, fetch them concurrently with
//! retries, and write every part straight into its slice of one destination
//! buffer. No Python here -- `python.rs` wraps this and releases the GIL.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::StreamExt;
use object_store::aws::{resolve_bucket_region, AmazonS3Builder, AmazonS3ConfigKey};
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    ClientOptions, GetOptions, GetRange, GetResultPayload, ObjectStore, RetryConfig,
};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

#[derive(Debug, thiserror::Error)]
pub enum FetchError {
    #[error("{0}")]
    Invalid(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("{0}")]
    Io(String),
    /// The object no longer matches the version the read started from
    /// (ETag precondition failed): it was overwritten mid-read.
    #[error("object changed during the read: {0}")]
    Changed(String),
    /// Stopped by the caller (a Python signal) before finishing.
    #[error("cancelled")]
    Cancelled,
}

/// A one-shot flag a read raises once every one of its column chunks has
/// downloaded ("landed": its bytes are in memory and its download slot is
/// free), while decodes may still be running. Raised from a tokio thread
/// without the GIL; a Python thread waits for it with the GIL released.
/// Never lowered.
#[derive(Debug, Default)]
pub struct Landed {
    set: Mutex<bool>,
    cv: Condvar,
}

impl Landed {
    pub fn set(&self) {
        let mut g = self.set.lock().unwrap_or_else(|e| e.into_inner());
        if !*g {
            *g = true;
            self.cv.notify_all();
        }
    }

    pub fn is_set(&self) -> bool {
        *self.set.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Wait up to `d` for the flag; returns whether it is raised.
    pub fn wait_for(&self, d: Duration) -> bool {
        let g = self.set.lock().unwrap_or_else(|e| e.into_inner());
        let (g, _) = self.cv.wait_timeout_while(g, d, |s| !*s).unwrap_or_else(|e| e.into_inner());
        *g
    }
}

/// Per-call options shared by every part of one read.
#[derive(Debug, Clone, Default)]
pub struct ReadOpts {
    /// Set by the caller to stop issuing work (checked before every attempt,
    /// after every permit acquire, and before spawning new parts). Parts
    /// already writing still finish -- everything is joined before return.
    pub stop: Arc<AtomicBool>,
    /// ETag every part must match (HTTP If-Match / local equivalent), so a
    /// multi-part read can never stitch two versions of an object together.
    pub if_match: Option<String>,
}

pub type Result<T> = std::result::Result<T, FetchError>;

/// A parsed object location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Location {
    S3 { bucket: String, key: String },
    File { path: String },
}

impl Location {
    pub fn parse(url: &str) -> Result<Self> {
        if let Some(rest) = url.strip_prefix("s3://").or_else(|| url.strip_prefix("s3a://")) {
            let (bucket, key) = rest
                .split_once('/')
                .ok_or_else(|| FetchError::Invalid(format!("{url}: expected s3://bucket/key")))?;
            if bucket.is_empty() || key.is_empty() {
                return Err(FetchError::Invalid(format!("{url}: expected s3://bucket/key")));
            }
            // object_store's Path normalises away empty segments, so a key
            // like "/x" or "a//b" would silently read a DIFFERENT object.
            if key.starts_with('/') || key.ends_with('/') || key.contains("//") {
                return Err(FetchError::Invalid(format!("{url}: empty path segment in key")));
            }
            Ok(Location::S3 { bucket: bucket.to_string(), key: key.to_string() })
        } else if let Some(rest) = url.strip_prefix("file://") {
            if !rest.starts_with('/') {
                return Err(FetchError::Invalid(format!("{url}: file:// URLs must be absolute")));
            }
            Ok(Location::File { path: rest.to_string() })
        } else if url.starts_with('/') {
            Ok(Location::File { path: url.to_string() })
        } else {
            Err(FetchError::Invalid(format!(
                "{url}: unsupported URL (expected s3://bucket/key, file:///abs/path or /abs/path)"
            )))
        }
    }
}

/// How S3 requests are authenticated.
#[derive(Clone, Default, PartialEq, Eq)]
pub enum S3Auth {
    /// The standard AWS_* env vars / instance profile (the default).
    #[default]
    Env,
    /// Unsigned requests (public buckets). No credentials are looked up, so
    /// none in the environment can leak into this client.
    Anonymous,
    /// These credentials only. The env's AWS_ACCESS_KEY_ID /
    /// AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN are ignored, so an env
    /// session token can never be paired with these keys.
    Static { key_id: String, secret: String, token: Option<String> },
}

impl S3Auth {
    /// The auth for a client's constructor arguments: nothing set = env,
    /// `anonymous` alone, or a key + secret (+ optional token). Every other
    /// combination, and any empty/blank value, is an error (pyarrow treats
    /// blank keys as unsigned while object_store would sign with them).
    pub fn from_args(
        anonymous: bool,
        key_id: Option<String>,
        secret: Option<String>,
        token: Option<String>,
    ) -> std::result::Result<Self, String> {
        for (name, v) in [("access_key_id", &key_id), ("secret_access_key", &secret), ("session_token", &token)] {
            if v.as_deref().is_some_and(|v| v.trim().is_empty()) {
                return Err(format!("{name} is empty"));
            }
        }
        match (anonymous, key_id, secret, token) {
            (false, None, None, None) => Ok(S3Auth::Env),
            (true, None, None, None) => Ok(S3Auth::Anonymous),
            (false, Some(key_id), Some(secret), token) => Ok(S3Auth::Static { key_id, secret, token }),
            (true, ..) => Err("anonymous=True cannot be combined with credentials".into()),
            _ => Err("access_key_id and secret_access_key must be given together (session_token needs both)".into()),
        }
    }

    pub fn mode(&self) -> &'static str {
        match self {
            S3Auth::Env => "env",
            S3Auth::Anonymous => "anonymous",
            S3Auth::Static { .. } => "static",
        }
    }
}

// Never print secrets (S3Settings is Debug).
impl std::fmt::Debug for S3Auth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.mode())
    }
}

/// Settings for the S3 backend; `None` means "from the environment".
#[derive(Debug, Clone, Default)]
pub struct S3Settings {
    pub region: Option<String>,
    pub endpoint: Option<String>,
    pub allow_http: Option<bool>,
    pub auth: S3Auth,
}

/// An S3 builder configured from `env` (AWS_* pairs, as `from_env` reads
/// them) and `auth`. Pure in `env`, so tests need not touch the process env.
fn s3_builder<I>(auth: &S3Auth, env: I) -> AmazonS3Builder
where
    I: IntoIterator<Item = (String, String)>,
{
    let mut b = AmazonS3Builder::new();
    for (k, v) in env {
        if !k.starts_with("AWS_") {
            continue;
        }
        let Ok(key) = k.to_ascii_lowercase().parse::<AmazonS3ConfigKey>() else { continue };
        let is_cred = matches!(
            key,
            AmazonS3ConfigKey::AccessKeyId
                | AmazonS3ConfigKey::SecretAccessKey
                | AmazonS3ConfigKey::Token
                | AmazonS3ConfigKey::SkipSignature
        );
        if is_cred && *auth != S3Auth::Env {
            continue;
        }
        b = b.with_config(key, v);
    }
    match auth {
        S3Auth::Env => b,
        S3Auth::Anonymous => b.with_skip_signature(true),
        S3Auth::Static { key_id, secret, token } => {
            let b = b.with_skip_signature(false).with_access_key_id(key_id).with_secret_access_key(secret);
            match token {
                Some(t) => b.with_token(t),
                None => b,
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct FetchConfig {
    /// Max in-flight GETs across ALL calls on this fetcher.
    pub concurrency: usize,
    pub part_size: u64,
    /// Extra attempts per part after the first.
    pub retries: u32,
    /// Wall-clock cap on one attempt of one part (request + body).
    pub part_timeout: Duration,
    /// Longest an attempt may go without progress: waiting for the response
    /// to start, or for the next piece of its body. A connection that stops
    /// delivering mid-body is abandoned and the part retried after this,
    /// rather than holding its read until `part_timeout`.
    pub stall_timeout: Duration,
    /// The slow-attempt rule: an attempt still running after
    /// max(`slow_min`, `slow_factor` x the typical time of recent comparable
    /// parts) is abandoned and the part retried, once enough parts that
    /// started after it have already finished (see `RecentParts`). Bytes may
    /// still be arriving, so `stall_timeout` would not fire. 0 (the default)
    /// disables it: under a saturated link a cut re-downloads its part from
    /// the start without freeing capacity, so the rule is opt-in.
    pub slow_factor: f64,
    /// No attempt is cut as slow before this much time.
    pub slow_min: Duration,
    pub connect_timeout: Duration,
    pub backoff_base: Duration,
    pub backoff_max: Duration,
    /// Most bytes of idle staging buffers the fetcher keeps between reads
    /// (see `StagingPool`); 0 keeps none.
    pub staging_pool_bytes: u64,
    /// Maximum concurrent column-chunk decodes across all reads.
    pub decode_threads: usize,
    /// Maximum downloaded bytes awaiting decoding across all reads.
    /// Downloads wait when this limit is reached.
    pub decode_backlog_bytes: u64,
}

impl Default for FetchConfig {
    fn default() -> Self {
        Self {
            concurrency: 64,
            part_size: 16 << 20,
            retries: 5,
            part_timeout: Duration::from_secs(60),
            stall_timeout: Duration::from_secs(10),
            slow_factor: DEFAULT_SLOW_FACTOR,
            slow_min: DEFAULT_SLOW_MIN,
            connect_timeout: Duration::from_secs(5),
            backoff_base: Duration::from_millis(100),
            backoff_max: Duration::from_secs(5),
            staging_pool_bytes: DEFAULT_STAGING_POOL_BYTES,
            decode_threads: default_decode_threads(None),
            decode_backlog_bytes: DEFAULT_DECODE_BACKLOG_BYTES,
        }
    }
}

/// Default `FetchConfig::slow_factor`.
pub const DEFAULT_SLOW_FACTOR: f64 = 0.0;

/// Default `FetchConfig::slow_min`.
pub const DEFAULT_SLOW_MIN: Duration = Duration::from_secs(2);

/// Default cap on retained staging buffers (1 GiB).
pub const DEFAULT_STAGING_POOL_BYTES: u64 = 1 << 30;

/// Default cap on downloaded-but-not-yet-decoded chunk bytes (1 GiB).
pub const DEFAULT_DECODE_BACKLOG_BYTES: u64 = 1 << 30;

/// Decode threads for a standalone reader: usable CPUs minus network
/// threads, with a minimum of half the usable CPUs.
pub fn default_decode_threads(net_threads: Option<usize>) -> usize {
    let cpus = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    cpus.saturating_sub(net_threads.unwrap_or(0)).max(cpus / 2).max(1)
}

/// Backlog accounting is in KiB so a chunk's share fits one `acquire_many`.
const BACKLOG_UNIT: u64 = 1 << 10;

/// Reusable download buffers that avoid repeated allocation and page faults.
///
/// Buffers are exclusively owned between `take` and `give` and may contain
/// stale data. Callers must overwrite bytes before reading them.
/// Returned buffers are freed if retaining them would exceed `cap`.
/// The cap can be raised as chunk sizes become known.
pub struct StagingPool {
    cap: AtomicU64,
    idle: Mutex<Vec<Vec<u8>>>,
}

impl StagingPool {
    pub fn new(cap: u64) -> Self {
        Self { cap: AtomicU64::new(cap), idle: Mutex::new(Vec::new()) }
    }

    /// Return a buffer of at least `need` bytes, owned until `give`.
    /// Reuse the smallest fitting buffer or grow the largest available.
    /// Only newly added bytes are zero-filled.
    pub fn take(&self, need: usize) -> Vec<u8> {
        let picked = {
            let mut idle = self.idle.lock().unwrap();
            let fit = idle.iter().enumerate().filter(|(_, b)| b.len() >= need).min_by_key(|(_, b)| b.len());
            let i = fit.or_else(|| idle.iter().enumerate().max_by_key(|(_, b)| b.len())).map(|(i, _)| i);
            i.map(|i| idle.swap_remove(i))
        };
        let mut buf = picked.unwrap_or_default();
        if buf.len() < need {
            buf.reserve_exact(need - buf.len());
            buf.resize(need, 0);
        }
        // Test builds hand out buffers full of a marker byte, so any read of
        // bytes the caller did not write (stale or never fetched) shows up.
        #[cfg(any(test, feature = "pool-poison"))]
        buf.fill(0xAA);
        buf
    }

    /// Return a buffer taken with `take`. Freed (outside the lock) when
    /// keeping it would put the idle total over the cap.
    pub fn give(&self, buf: Vec<u8>) {
        let mut idle = self.idle.lock().unwrap();
        let held: u64 = idle.iter().map(|b| b.capacity() as u64).sum();
        if held + buf.capacity() as u64 <= self.cap.load(Ordering::Relaxed) {
            idle.push(buf);
        } else {
            drop(idle);
            drop(buf);
        }
    }

    /// (idle buffers, their total capacity in bytes).
    pub fn retained(&self) -> (usize, u64) {
        let idle = self.idle.lock().unwrap();
        (idle.len(), idle.iter().map(|b| b.capacity() as u64).sum())
    }

    pub fn cap(&self) -> u64 {
        self.cap.load(Ordering::Relaxed)
    }

    /// Raise the cap to at least `n` (never lowers it); returns the cap now.
    pub fn raise_cap(&self, n: u64) -> u64 {
        self.cap.fetch_max(n, Ordering::Relaxed).max(n)
    }
}

/// One contiguous request: `len` bytes from object offset `src` into
/// destination offset `dst`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub src: u64,
    pub len: u64,
    pub dst: u64,
}

/// Raw destination. The caller guarantees the memory stays alive and is not
/// otherwise written for the duration of `fetch_spans` (python.rs holds a
/// PyBuffer view across the call; the Rust tests hold a Vec).
#[derive(Debug, Clone, Copy)]
pub struct Dest {
    pub addr: usize,
    pub len: u64,
}

/// Validate spans against the destination and split them into parts of at
/// most `part_size`. Rejects out-of-bounds and overlapping destination ranges
/// (overlap would be a data race between concurrent part writers).
pub fn plan_parts(spans: &[Span], dest_len: u64, part_size: u64) -> Result<Vec<Span>> {
    if part_size == 0 {
        return Err(FetchError::Invalid("part_size must be > 0".into()));
    }
    let mut sorted: Vec<Span> = spans.iter().copied().filter(|s| s.len > 0).collect();
    sorted.sort_by_key(|s| s.dst);
    let mut prev_end = 0u64;
    for s in &sorted {
        let end = s.dst.checked_add(s.len).ok_or_else(|| FetchError::Invalid("range overflow".into()))?;
        s.src.checked_add(s.len).ok_or_else(|| FetchError::Invalid("range overflow".into()))?;
        if end > dest_len {
            return Err(FetchError::Invalid(format!(
                "destination too small: need {end} bytes, buffer has {dest_len}"
            )));
        }
        if s.dst < prev_end {
            return Err(FetchError::Invalid(format!(
                "destination ranges overlap at dest offset {}",
                s.dst
            )));
        }
        prev_end = end;
    }
    let mut parts = Vec::new();
    // Keep caller order (usually ascending source offset) for issue order.
    for s in spans.iter().filter(|s| s.len > 0) {
        let mut off = 0;
        while off < s.len {
            let n = part_size.min(s.len - off);
            parts.push(Span { src: s.src + off, len: n, dst: s.dst + off });
            off += n;
        }
    }
    Ok(parts)
}

#[derive(Debug)]
enum PartErr {
    Fatal(FetchError),
    Retryable(String),
    /// No progress for `stall_timeout` (retryable).
    Stalled(String),
    /// Far slower than comparable recent parts (retryable; see `slow_watch`).
    Slow(String),
}

fn classify(e: object_store::Error) -> PartErr {
    use object_store::Error as E;
    match e {
        E::NotFound { path, .. } => PartErr::Fatal(FetchError::NotFound(path)),
        E::Precondition { .. } => PartErr::Fatal(FetchError::Changed(e.to_string())),
        E::PermissionDenied { .. } | E::Unauthenticated { .. }
        | E::NotSupported { .. } | E::InvalidPath { .. } => {
            PartErr::Fatal(FetchError::Io(e.to_string()))
        }
        other => {
            // Skip retries for invalid ranges (HTTP 416), checking error
            // messages at their source to avoid false matches.
            let mut unsatisfiable = false;
            let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(&other);
            while let Some(e) = cur {
                let m = e.to_string();
                if m.starts_with("Server returned non-2xx status code: 416")
                    || m.starts_with("Requested range was invalid")
                {
                    unsatisfiable = true;
                    break;
                }
                // A local permission error never clears up on retry.
                if e.downcast_ref::<std::io::Error>()
                    .is_some_and(|io| io.kind() == std::io::ErrorKind::PermissionDenied)
                {
                    unsatisfiable = true;
                    break;
                }
                cur = e.source();
            }
            if unsatisfiable {
                PartErr::Fatal(FetchError::Io(other.to_string()))
            } else {
                PartErr::Retryable(other.to_string())
            }
        }
    }
}

/// Resolves once `stop` is raised (polled; the flag is a plain atomic).
pub async fn stopped(stop: &AtomicBool) {
    while !stop.load(Ordering::Relaxed) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Handle for a local read that must complete before its buffer is released,
/// even if the attempt times out.
type LocalRead = tokio::task::JoinHandle<std::io::Result<()>>;

async fn fetch_part_once(
    store: &Arc<dyn ObjectStore>,
    path: &Path,
    part: Span,
    dest: Dest,
    if_match: Option<String>,
    stall: Duration,
) -> std::result::Result<Option<LocalRead>, PartErr> {
    let want_etag = if_match.clone();
    let opts = GetOptions {
        range: Some(GetRange::Bounded(part.src..part.src + part.len)),
        if_match,
        ..Default::default()
    };
    let stalled = |what: &str| {
        PartErr::Stalled(format!(
            "no {what} for [{}, {}) within {stall:?}",
            part.src,
            part.src + part.len
        ))
    };
    let res = tokio::time::timeout(stall, store.get_opts(path, opts))
        .await
        .map_err(|_| stalled("response"))?
        .map_err(classify)?;
    if let (Some(want), Some(got)) = (&want_etag, &res.meta.e_tag) {
        if want != got {
            return Err(PartErr::Fatal(FetchError::Changed(format!("etag {got} != {want}"))));
        }
    }
    let base = dest.addr + part.dst as usize;
    match res.payload {
        // Local files: pread straight into the destination slice (object_store's
        // own stream would copy through 8 KiB Vecs, one spawn_blocking each).
        GetResultPayload::File(file, _) => {
            let len = part.len as usize;
            let src = part.src;
            Ok(Some(tokio::task::spawn_blocking(move || {
                use std::os::unix::fs::FileExt;
                // SAFETY: [base, base+len) lies inside dest (plan_parts checked)
                // and is written by this part only.
                let slice = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, len) };
                file.read_exact_at(slice, src)
            })))
        }
        GetResultPayload::Stream(mut stream) => {
            // Writes happen synchronously between awaits, so cancelling this
            // future (timeout) can never leave a write in flight.
            let mut written: u64 = 0;
            while let Some(chunk) =
                tokio::time::timeout(stall, stream.next()).await.map_err(|_| stalled("body bytes"))?
            {
                let chunk = chunk.map_err(classify)?;
                let n = chunk.len() as u64;
                if written + n > part.len {
                    return Err(PartErr::Retryable(format!(
                        "server returned more bytes than requested for [{}, {})",
                        part.src,
                        part.src + part.len
                    )));
                }
                // SAFETY: bounds checked above; this part owns this slice.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        chunk.as_ptr(),
                        (base + written as usize) as *mut u8,
                        chunk.len(),
                    );
                }
                written += n;
            }
            if written != part.len {
                // S3 truncates a range that runs past EOF -- a short body that
                // completed cleanly means the object is too small: don't retry.
                return Err(PartErr::Fatal(FetchError::Io(format!(
                    "object shorter than requested range [{}, {}): got {} of {} bytes",
                    part.src,
                    part.src + part.len,
                    written,
                    part.len
                ))));
            }
            Ok(None)
        }
    }
}

async fn finish_local(h: LocalRead, part: Span) -> std::result::Result<(), PartErr> {
    h.await
        .map_err(|e| PartErr::Retryable(format!("read task failed: {e}")))?
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                PartErr::Fatal(FetchError::Io(format!(
                    "object shorter than requested range [{}, {})",
                    part.src,
                    part.src + part.len
                )))
            } else if e.kind() == std::io::ErrorKind::PermissionDenied {
                PartErr::Fatal(FetchError::Io(e.to_string()))
            } else {
                PartErr::Retryable(e.to_string())
            }
        })
}

fn jitter(max: Duration) -> Duration {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(0);
    let m = max.as_nanos().max(1) as u64;
    Duration::from_nanos((nanos as u64).wrapping_mul(2654435761) % m)
}

/// Window of recent completed S3 attempts.
const SLOW_WINDOW: usize = 64;
/// Minimum samples required to detect slow requests.
const SLOW_MIN_SAMPLES: usize = 8;
/// Minimum later-started requests that must finish before flagging a slow request.
const SLOW_MIN_OVERTAKERS: usize = 4;

/// Recent completed S3 part attempts, stored as (start, seconds per byte).
/// Only parts at least half the configured part size are tracked, since
/// shorter requests are dominated by request latency.
#[derive(Debug, Default)]
pub struct RecentParts {
    q: Mutex<VecDeque<(tokio::time::Instant, f64)>>,
}

impl RecentParts {
    fn comparable(cfg: &FetchConfig, len: u64) -> bool {
        len > 0 && len.saturating_mul(2) >= cfg.part_size
    }

    fn record(&self, cfg: &FetchConfig, started: tokio::time::Instant, len: u64, took: Duration) {
        if cfg.slow_factor <= 0.0 || !Self::comparable(cfg, len) {
            return;
        }
        let mut q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() == SLOW_WINDOW {
            q.pop_front();
        }
        q.push_back((started, took.as_secs_f64() / len as f64));
    }

    /// How long an attempt of `len` bytes started at `started` may run
    /// before it counts as slow: `factor` x the median recent time for that
    /// many bytes. None while the window has too few samples, or too few of
    /// them started after this attempt.
    fn limit(&self, started: tokio::time::Instant, len: u64, factor: f64) -> Option<Duration> {
        let q = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if q.len() < SLOW_MIN_SAMPLES || q.iter().filter(|(s, _)| *s >= started).count() < SLOW_MIN_OVERTAKERS {
            return None;
        }
        let mut v: Vec<f64> = q.iter().map(|&(_, r)| r).collect();
        drop(q);
        let mid = v.len() / 2;
        let (_, m, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        Duration::try_from_secs_f64(*m * len as f64 * factor).ok()
    }
}

/// Resolves when an attempt of `len` bytes started at `started` has run
/// past the slow limit (see `FetchConfig::slow_factor`); never resolves when
/// the rule is off, for the last attempt, or for a part too short to compare.
async fn slow_watch(cfg: &FetchConfig, recent: &RecentParts, len: u64, started: tokio::time::Instant, last: bool) {
    if last || cfg.slow_factor <= 0.0 || !RecentParts::comparable(cfg, len) {
        return std::future::pending().await;
    }
    tokio::time::sleep_until(started + cfg.slow_min).await;
    let tick = (cfg.slow_min / 4).clamp(Duration::from_millis(20), Duration::from_millis(250));
    loop {
        if let Some(limit) = recent.limit(started, len, cfg.slow_factor) {
            if started.elapsed() >= limit.max(cfg.slow_min) {
                return;
            }
        }
        tokio::time::sleep(tick).await;
    }
}

async fn fetch_part(
    store: Arc<dyn ObjectStore>,
    path: Path,
    part: Span,
    dest: Dest,
    cfg: Arc<FetchConfig>,
    sem: Arc<Semaphore>,
    opts: ReadOpts,
    stats: Arc<FetchStats>,
) -> Result<()> {
    let stop = &opts.stop;
    let mut last = String::new();
    // A part cut as slow keeps its GET permit and retries without backoff:
    // the permit queue is FIFO, so giving it up would put the retry behind
    // every part already waiting, while this part is the one holding up its
    // file. Other failures back off and queue again as usual.
    let mut kept: Option<tokio::sync::OwnedSemaphorePermit> = None;
    for attempt in 0..=cfg.retries {
        if stop.load(Ordering::Relaxed) {
            return Err(FetchError::Cancelled);
        }
        if attempt > 0 && kept.is_none() {
            let exp = cfg.backoff_base.saturating_mul(1u32 << (attempt - 1).min(16));
            let d = exp.min(cfg.backoff_max);
            tokio::select! {
                _ = tokio::time::sleep(d / 2 + jitter(d / 2 + Duration::from_nanos(1))) => {}
                _ = stopped(stop) => return Err(FetchError::Cancelled),
            }
        }
        let (outcome, permit) = {
            let permit = match kept.take() {
                Some(p) => p,
                None => tokio::select! {
                    p = sem.clone().acquire_owned() => p.map_err(|_| FetchError::Io("fetcher closed".into()))?,
                    _ = stopped(stop) => return Err(FetchError::Cancelled),
                },
            };
            // Re-check after waiting for a slot: parts queued behind a
            // failure must not each go on to issue a GET.
            if stop.load(Ordering::Relaxed) {
                return Err(FetchError::Cancelled);
            }
            FetchStats::add(&stats.gets, 1);
            if attempt > 0 {
                FetchStats::add(&stats.retries, 1);
            }
            // Race the attempt against the stop flag. Cancelling is safe at
            // any await point: a stream part writes only synchronously
            // between awaits, and a local part spawns its pread and returns
            // the handle within one poll -- that handle is then awaited
            // below, outside the race, to completion.
            // The slow rule races the attempt the same way; the last attempt
            // is never cut as slow, so the rule can delay a part but never
            // fail it.
            let started = tokio::time::Instant::now();
            let attempt_fut = tokio::time::timeout(
                cfg.part_timeout,
                fetch_part_once(&store, &path, part, dest, opts.if_match.clone(), cfg.stall_timeout),
            );
            let attempt = tokio::select! {
                r = attempt_fut => r,
                _ = slow_watch(&cfg, &stats.recent, part.len, started, attempt == cfg.retries) => {
                    Ok(Err(PartErr::Slow(format!(
                        "[{}, {}) far slower than recent parts after {:?}",
                        part.src,
                        part.src + part.len,
                        started.elapsed()
                    ))))
                }
                _ = stopped(stop) => return Err(FetchError::Cancelled),
            };
            let outcome = match attempt {
                // The local read is awaited to completion, never abandoned.
                Ok(Ok(Some(local))) => Ok(finish_local(local, part).await),
                Ok(Ok(None)) => {
                    stats.recent.record(&cfg, started, part.len, started.elapsed());
                    Ok(Ok(()))
                }
                Ok(Err(e)) => Ok(Err(e)),
                Err(elapsed) => Err(elapsed),
            };
            (outcome, permit)
        };
        if matches!(outcome, Ok(Err(PartErr::Slow(_)))) {
            kept = Some(permit);
        } else {
            drop(permit);
        }
        match outcome {
            Ok(Ok(())) => return Ok(()),
            Ok(Err(PartErr::Fatal(e))) => return Err(e),
            Ok(Err(PartErr::Retryable(msg))) => {
                FetchStats::add(&stats.errors, 1);
                last = msg
            }
            Ok(Err(PartErr::Stalled(msg))) => {
                FetchStats::add(&stats.stalls, 1);
                last = msg
            }
            Ok(Err(PartErr::Slow(msg))) => {
                FetchStats::add(&stats.slow_retries, 1);
                last = msg
            }
            Err(_) => {
                FetchStats::add(&stats.part_timeouts, 1);
                last = format!("attempt timed out after {:?}", cfg.part_timeout)
            }
        }
    }
    FetchStats::add(&stats.failed_parts, 1);
    Err(FetchError::Io(format!(
        "bytes [{}, {}) failed after {} attempts: {}",
        part.src,
        part.src + part.len,
        cfg.retries + 1,
        last
    )))
}

/// Fetches all spans into `dest`, returning bytes written.
///
/// Joins all tasks before returning, including on error, to prevent
/// writes after `dest` is released. A shared flag cancels further attempts.
pub async fn fetch_spans(
    store: Arc<dyn ObjectStore>,
    path: Path,
    spans: &[Span],
    dest: Dest,
    cfg: Arc<FetchConfig>,
    sem: Arc<Semaphore>,
    opts: ReadOpts,
    stats: Arc<FetchStats>,
) -> Result<u64> {
    let parts = plan_parts(spans, dest.len, cfg.part_size)?;
    let total: u64 = parts.iter().map(|p| p.len).sum();
    let stop = opts.stop.clone();
    // Spawn lazily: a few more tasks than can run at once, so memory tracks
    // `concurrency`, not the number of parts.
    let window = cfg.concurrency.saturating_mul(2).max(1);
    let mut pending = parts.into_iter();
    let mut set = JoinSet::new();
    let mut first_err: Option<FetchError> = None;
    loop {
        while set.len() < window && !stop.load(Ordering::Relaxed) {
            let Some(part) = pending.next() else { break };
            set.spawn(fetch_part(
                store.clone(),
                path.clone(),
                part,
                dest,
                cfg.clone(),
                sem.clone(),
                opts.clone(),
                stats.clone(),
            ));
        }
        let Some(joined) = set.join_next().await else { break };
        let r = joined.unwrap_or_else(|e| Err(FetchError::Io(format!("part task panicked: {e}"))));
        if let Err(e) = r {
            // A Cancelled part only echoes an earlier error / caller stop.
            if first_err.is_none() && !matches!(e, FetchError::Cancelled) {
                first_err = Some(e);
            }
            stop.store(true, Ordering::Relaxed);
        }
    }
    match first_err {
        Some(e) => Err(e),
        None if stop.load(Ordering::Relaxed) || pending.next().is_some() => Err(FetchError::Cancelled),
        None => Ok(total),
    }
}

/// Long-lived fetcher: config, a shared GET semaphore, a cache of object
/// stores (one per bucket; each owns a reqwest connection pool), and the
/// staging buffers dense reads reuse.
pub struct Fetcher {
    pub cfg: Arc<FetchConfig>,
    pub s3: S3Settings,
    sem: Arc<Semaphore>,
    stores: Mutex<HashMap<String, Arc<dyn ObjectStore>>>,
    /// Staging buffers reused across this fetcher's dense reads.
    pub staging: StagingPool,
    /// `cfg.decode_threads` permits: one per running chunk decode.
    pub(crate) decode: Arc<Semaphore>,
    /// `cfg.decode_backlog_bytes` in KiB permits (see `backlog_units`).
    pub(crate) backlog: Arc<Semaphore>,
    backlog_cap: u32,
    /// Decompression scratch buffers reused by chunk decodes (at most one per
    /// decode thread is kept), so pages do not each allocate and fault in
    /// fresh memory.
    scratch: Mutex<Vec<Vec<u8>>>,
    /// Running counters of this fetcher's decode work.
    pub stats: DecodeStats,
    /// Running counters of this fetcher's requests.
    pub fetch_stats: Arc<FetchStats>,
}

/// Cumulative counters of a fetcher's requests, for diagnostics (relaxed
/// atomics, read only as a snapshot). Every failed attempt is counted once,
/// under the reason it failed.
#[derive(Debug, Default)]
pub struct FetchStats {
    /// GET attempts issued, retries included.
    pub gets: AtomicU64,
    /// GET attempts that were retries of a part.
    pub retries: AtomicU64,
    /// Attempts abandoned for no progress within `stall_timeout`.
    pub stalls: AtomicU64,
    /// Attempts abandoned at `part_timeout`.
    pub part_timeouts: AtomicU64,
    /// Attempts abandoned for running far slower than recent comparable
    /// parts (`FetchConfig::slow_factor`).
    pub slow_retries: AtomicU64,
    /// Attempts that failed with any other retryable error.
    pub errors: AtomicU64,
    /// Parts that failed every attempt.
    pub failed_parts: AtomicU64,
    /// HEAD attempts that failed and were retried, or timed out.
    pub head_failures: AtomicU64,
    /// Recent completed parts, for the slow rule (not a counter).
    pub(crate) recent: RecentParts,
}

impl FetchStats {
    #[inline]
    pub(crate) fn add(c: &AtomicU64, n: u64) {
        c.fetch_add(n, Ordering::Relaxed);
    }

    /// Every counter by name.
    pub fn snapshot(&self) -> Vec<(&'static str, u64)> {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
        vec![
            ("gets", g(&self.gets)),
            ("retries", g(&self.retries)),
            ("stalls", g(&self.stalls)),
            ("part_timeouts", g(&self.part_timeouts)),
            ("slow_retries", g(&self.slow_retries)),
            ("errors", g(&self.errors)),
            ("failed_parts", g(&self.failed_parts)),
            ("head_failures", g(&self.head_failures)),
        ]
    }
}

/// Cumulative counters of a fetcher's decode work, for diagnostics (relaxed
/// atomics: cheap, and only ever read as a snapshot).
#[derive(Debug, Default)]
pub struct DecodeStats {
    /// Dense and multivector data pages whose PLAIN values were decompressed straight into
    /// the output.
    pub pages_in_place: AtomicU64,
    /// Dense and multivector data pages decompressed into a scratch buffer first.
    pub pages_via_scratch: AtomicU64,
    /// Dense and multivector data pages of an uncompressed chunk, read straight from its bytes.
    pub pages_uncompressed: AtomicU64,
    /// Dense and multivector dictionary-encoded data pages, and the values in them.
    pub dict_pages: AtomicU64,
    pub dict_values: AtomicU64,
    /// Chunk decodes running now, and the most ever running at once.
    pub(crate) decodes_running: AtomicU64,
    pub peak_decodes: AtomicU64,
    /// Most backlog bytes (landed chunks waiting to start decoding) ever
    /// reserved at once.
    pub peak_backlog_bytes: AtomicU64,
    /// Multivector data pages decoded, and those of them holding a null or
    /// empty document (decoded through the general level walk).
    pub mv_pages: AtomicU64,
    pub mv_pages_general: AtomicU64,
    /// Multivector page groups decoding now, and the most ever at once (one
    /// column chunk's page groups decode on several threads).
    pub(crate) page_decodes_running: AtomicU64,
    pub peak_page_decodes: AtomicU64,
    /// Dense finite check (`read_dense(.., check_finite=true)`)
    pub finite_pages_scanned: AtomicU64,
    pub finite_values_scanned: AtomicU64,
    pub finite_dict_pages_skipped: AtomicU64,
    pub finite_dicts_nonfinite: AtomicU64,
}

impl DecodeStats {
    /// Add `n` to counter `c`.
    #[inline]
    pub(crate) fn add(c: &AtomicU64, n: u64) {
        c.fetch_add(n, Ordering::Relaxed);
    }

    /// Every counter by name.
    pub fn snapshot(&self) -> Vec<(&'static str, u64)> {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
        vec![
            ("pages_in_place", g(&self.pages_in_place)),
            ("pages_via_scratch", g(&self.pages_via_scratch)),
            ("pages_uncompressed", g(&self.pages_uncompressed)),
            ("dict_pages", g(&self.dict_pages)),
            ("dict_values", g(&self.dict_values)),
            ("peak_decodes", g(&self.peak_decodes)),
            ("peak_backlog_bytes", g(&self.peak_backlog_bytes)),
            ("mv_pages", g(&self.mv_pages)),
            ("mv_pages_general", g(&self.mv_pages_general)),
            ("peak_page_decodes", g(&self.peak_page_decodes)),
            ("finite_pages_scanned", g(&self.finite_pages_scanned)),
            ("finite_values_scanned", g(&self.finite_values_scanned)),
            ("finite_dict_pages_skipped", g(&self.finite_dict_pages_skipped)),
            ("finite_dicts_nonfinite", g(&self.finite_dicts_nonfinite)),
        ]
    }
}

impl Fetcher {
    pub fn new(cfg: FetchConfig, s3: S3Settings) -> Result<Self> {
        if cfg.concurrency == 0 {
            return Err(FetchError::Invalid("concurrency must be > 0".into()));
        }
        if cfg.part_size == 0 {
            return Err(FetchError::Invalid("part_size must be > 0".into()));
        }
        if cfg.decode_threads == 0 {
            return Err(FetchError::Invalid("decode_threads must be > 0".into()));
        }
        let backlog_cap = cfg.decode_backlog_bytes.div_ceil(BACKLOG_UNIT).clamp(1, u32::MAX as u64) as u32;
        Ok(Self {
            sem: Arc::new(Semaphore::new(cfg.concurrency)),
            staging: StagingPool::new(cfg.staging_pool_bytes),
            decode: Arc::new(Semaphore::new(cfg.decode_threads)),
            backlog: Arc::new(Semaphore::new(backlog_cap as usize)),
            backlog_cap,
            scratch: Mutex::new(Vec::new()),
            stats: DecodeStats::default(),
            fetch_stats: Arc::default(),
            cfg: Arc::new(cfg),
            s3,
            stores: Mutex::new(HashMap::new()),
        })
    }

    /// Backlog permits a downloaded chunk of `len` bytes holds until it
    /// starts decoding. A chunk larger than the whole backlog takes all of
    /// it, so it still runs instead of waiting forever.
    pub(crate) fn backlog_units(&self, len: u64) -> u32 {
        len.div_ceil(BACKLOG_UNIT).min(self.backlog_cap as u64) as u32
    }

    /// Backlog permits in use right now (tests and diagnostics).
    pub fn backlog_in_use(&self) -> u64 {
        (self.backlog_cap as u64 - self.backlog.available_permits() as u64) * BACKLOG_UNIT
    }

    /// Tests: serve local paths from `store` instead of the filesystem.
    #[cfg(test)]
    pub(crate) fn set_local_store(&self, store: Arc<dyn ObjectStore>) {
        self.stores.lock().unwrap().insert("file://".into(), store);
    }

    /// A scratch buffer for one decode; hand it back with `give_scratch`.
    pub(crate) fn take_scratch(&self) -> Vec<u8> {
        self.scratch.lock().unwrap().pop().unwrap_or_default()
    }

    /// Keep `v` for the next decode, unless enough are kept already or it
    /// grew unusually large (one odd file must not pin that memory).
    pub(crate) fn give_scratch(&self, v: Vec<u8>) {
        const KEEP_MAX: usize = 64 << 20;
        let mut kept = self.scratch.lock().unwrap();
        if kept.len() < self.cfg.decode_threads && v.capacity() <= KEEP_MAX {
            kept.push(v);
        }
    }

    fn client_options(&self) -> ClientOptions {
        let mut o = ClientOptions::new()
            .with_connect_timeout(self.cfg.connect_timeout)
            // The per-attempt deadline is enforced in fetch_part; keep reqwest's
            // own total timeout out of the way (it would cap large parts).
            .with_timeout(self.cfg.part_timeout + Duration::from_secs(5))
            .with_pool_idle_timeout(Duration::from_secs(60))
            .with_pool_max_idle_per_host(self.cfg.concurrency.max(1) * 2);
        if let Some(h) = self.s3.allow_http {
            o = o.with_allow_http(h);
        }
        o
    }

    /// Everything about a bucket's store except region resolution; pure in
    /// `env` so tests can check that this fetcher's auth is what is applied.
    fn s3_base_builder<I>(&self, bucket: &str, env: I) -> AmazonS3Builder
    where
        I: IntoIterator<Item = (String, String)>,
    {
        let mut b = s3_builder(&self.s3.auth, env)
            .with_bucket_name(bucket)
            .with_client_options(self.client_options())
            // Retries are ours (per part, covering the body too).
            .with_retry(RetryConfig { max_retries: 0, ..Default::default() });
        if let Some(e) = &self.s3.endpoint {
            b = b.with_endpoint(e);
        }
        if let Some(h) = self.s3.allow_http {
            b = b.with_allow_http(h);
        }
        b
    }

    async fn s3_store(&self, bucket: &str) -> Result<Arc<dyn ObjectStore>> {
        let key = format!("s3://{bucket}");
        if let Some(s) = self.stores.lock().unwrap().get(&key) {
            return Ok(s.clone());
        }
        let env = std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)));
        let mut b = self.s3_base_builder(bucket, env);
        let env_region = std::env::var("AWS_REGION").ok().or_else(|| std::env::var("AWS_DEFAULT_REGION").ok());
        let env_endpoint = std::env::var("AWS_ENDPOINT_URL").ok().or_else(|| std::env::var("AWS_ENDPOINT").ok());
        if let Some(r) = &self.s3.region {
            b = b.with_region(r);
        } else if env_region.is_none() && self.s3.endpoint.is_none() && env_endpoint.is_none() {
            // No region anywhere: ask S3 where the bucket lives instead of
            // silently defaulting to us-east-1 (which 301s for other regions).
            let r = resolve_bucket_region(bucket, &self.client_options())
                .await
                .map_err(|e| FetchError::Io(format!("resolving region of bucket {bucket}: {e}")))?;
            b = b.with_region(r);
        }
        let store: Arc<dyn ObjectStore> =
            Arc::new(b.build().map_err(|e| FetchError::Invalid(format!("S3 config: {e}")))?);
        self.stores.lock().unwrap().insert(key, store.clone());
        Ok(store)
    }

    fn local_store(&self) -> Arc<dyn ObjectStore> {
        let mut m = self.stores.lock().unwrap();
        m.entry("file://".into()).or_insert_with(|| Arc::new(LocalFileSystem::new())).clone()
    }

    pub async fn resolve(&self, url: &str) -> Result<(Arc<dyn ObjectStore>, Path)> {
        match Location::parse(url)? {
            Location::S3 { bucket, key } => {
                let path = Path::parse(&key).map_err(|e| FetchError::Invalid(format!("{url}: {e}")))?;
                Ok((self.s3_store(&bucket).await?, path))
            }
            Location::File { path } => {
                let p = Path::from_absolute_path(&path)
                    .map_err(|e| FetchError::Invalid(format!("{url}: {e}")))?;
                Ok((self.local_store(), p))
            }
        }
    }

    pub async fn size(&self, url: &str) -> Result<u64> {
        Ok(self.head(url).await?.0)
    }

    /// (size, ETag) from a HEAD, with the same retry policy as parts.
    pub async fn head(&self, url: &str) -> Result<(u64, Option<String>)> {
        let (store, path) = self.resolve(url).await?;
        let mut last = String::new();
        for attempt in 0..=self.cfg.retries {
            if attempt > 0 {
                tokio::time::sleep(self.cfg.backoff_base.saturating_mul(1u32 << (attempt - 1).min(16)).min(self.cfg.backoff_max)).await;
            }
            // A HEAD has no body: no response within the stall limit is a stall.
            let limit = self.cfg.part_timeout.min(self.cfg.stall_timeout);
            match tokio::time::timeout(limit, store.head(&path)).await {
                Ok(Ok(meta)) => return Ok((meta.size, meta.e_tag)),
                Ok(Err(e)) => match classify(e) {
                    PartErr::Fatal(FetchError::NotFound(_)) => return Err(FetchError::NotFound(url.to_string())),
                    PartErr::Fatal(e) => return Err(FetchError::Io(format!("{url}: {e}"))),
                    PartErr::Retryable(m) | PartErr::Stalled(m) | PartErr::Slow(m) => last = m,
                },
                Err(_) => last = format!("HEAD timed out after {limit:?}"),
            }
            FetchStats::add(&self.fetch_stats.head_failures, 1);
        }
        Err(FetchError::Io(format!("{url}: HEAD failed after {} attempts: {last}", self.cfg.retries + 1)))
    }

    pub async fn read_spans(&self, url: &str, spans: &[Span], dest: Dest) -> Result<u64> {
        self.read_spans_opts(url, spans, dest, ReadOpts::default()).await
    }

    pub async fn read_spans_opts(&self, url: &str, spans: &[Span], dest: Dest, opts: ReadOpts) -> Result<u64> {
        // Resolution may look the bucket's region up over the network:
        // raced with stop (dropping it is safe -- nothing written yet).
        let (store, path) = tokio::select! {
            r = self.resolve(url) => r?,
            _ = stopped(&opts.stop) => return Err(FetchError::Cancelled),
        };
        fetch_spans(store, path, spans, dest, self.cfg.clone(), self.sem.clone(), opts, self.fetch_stats.clone())
            .await
            .map_err(|e| match e {
                FetchError::NotFound(_) => FetchError::NotFound(url.to_string()),
                FetchError::Io(m) => FetchError::Io(format!("{url}: {m}")),
                other => other,
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use object_store::PutPayload;

    fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    const ENV_CREDS: &[(&str, &str)] = &[
        ("AWS_ACCESS_KEY_ID", "ENVKEY"),
        ("AWS_SECRET_ACCESS_KEY", "ENVSECRET"),
        ("AWS_SESSION_TOKEN", "ENVTOKEN"),
        ("AWS_REGION", "eu-west-2"),
        ("HOME", "/x"),
    ];

    #[test]
    fn s3_auth_env_keeps_env_credentials() {
        let mut e = env(ENV_CREDS);
        e.push(("AWS_SKIP_SIGNATURE".into(), "true".into()));
        let b = s3_builder(&S3Auth::Env, e);
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::AccessKeyId).as_deref(), Some("ENVKEY"));
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::SecretAccessKey).as_deref(), Some("ENVSECRET"));
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::Token).as_deref(), Some("ENVTOKEN"));
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::Region).as_deref(), Some("eu-west-2"));
        // Env mode is from_env: an env AWS_SKIP_SIGNATURE is honoured as before.
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::SkipSignature).as_deref(), Some("true"));
    }

    #[test]
    fn s3_auth_static_never_pairs_with_env_token() {
        let auth = S3Auth::Static { key_id: "K".into(), secret: "S".into(), token: None };
        let mut e = env(ENV_CREDS);
        e.push(("AWS_SKIP_SIGNATURE".into(), "true".into()));
        let b = s3_builder(&auth, e);
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::AccessKeyId).as_deref(), Some("K"));
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::SecretAccessKey).as_deref(), Some("S"));
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::Token), None);
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::SkipSignature).as_deref(), Some("false"));
        // Non-credential env settings still apply.
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::Region).as_deref(), Some("eu-west-2"));
        let auth = S3Auth::Static { key_id: "K".into(), secret: "S".into(), token: Some("T".into()) };
        let b = s3_builder(&auth, env(ENV_CREDS));
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::Token).as_deref(), Some("T"));
    }

    #[test]
    fn s3_auth_anonymous_skips_signing_and_drops_env_keys() {
        let mut e = env(ENV_CREDS);
        e.push(("AWS_TOKEN".into(), "ALIASTOKEN".into()));
        let b = s3_builder(&S3Auth::Anonymous, e);
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::SkipSignature).as_deref(), Some("true"));
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::AccessKeyId), None);
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::SecretAccessKey), None);
        assert_eq!(b.get_config_value(&AmazonS3ConfigKey::Token), None);
        // An env secret alone must not break build() (MissingAccessKeyId).
        let b = s3_builder(&S3Auth::Anonymous, env(&[("AWS_SECRET_ACCESS_KEY", "X"), ("AWS_REGION", "us-east-1")]));
        b.with_bucket_name("b").build().expect("anonymous build with an env secret");
    }

    #[test]
    fn s3_auth_from_args() {
        let s = |v: &str| Some(v.to_string());
        assert_eq!(S3Auth::from_args(false, None, None, None), Ok(S3Auth::Env));
        assert_eq!(S3Auth::from_args(true, None, None, None), Ok(S3Auth::Anonymous));
        assert_eq!(
            S3Auth::from_args(false, s("K"), s("S"), s("T")),
            Ok(S3Auth::Static { key_id: "K".into(), secret: "S".into(), token: s("T") })
        );
        assert_eq!(
            S3Auth::from_args(false, s("K"), s("S"), None),
            Ok(S3Auth::Static { key_id: "K".into(), secret: "S".into(), token: None })
        );
        for bad in [
            (true, s("K"), s("S"), None),
            (true, None, None, s("T")),
            (false, s("K"), None, None),
            (false, None, s("S"), None),
            (false, None, None, s("T")),
            (false, s(""), s("S"), None),
            (false, s("K"), s("  "), None),
            (false, s("K"), s("S"), s("")),
        ] {
            assert!(S3Auth::from_args(bad.0, bad.1.clone(), bad.2.clone(), bad.3.clone()).is_err(), "{:?}", bad.0);
        }
    }

    #[test]
    fn fetcher_applies_its_own_auth_to_bucket_stores() {
        let mk = |auth| Fetcher::new(FetchConfig::default(), S3Settings { auth, ..Default::default() }).unwrap();
        let get = |f: &Fetcher, k| f.s3_base_builder("b", env(ENV_CREDS)).get_config_value(&k);
        let anon = mk(S3Auth::Anonymous);
        assert_eq!(get(&anon, AmazonS3ConfigKey::SkipSignature).as_deref(), Some("true"));
        assert_eq!(get(&anon, AmazonS3ConfigKey::AccessKeyId), None);
        let st = mk(S3Auth::Static { key_id: "K".into(), secret: "S".into(), token: None });
        assert_eq!(get(&st, AmazonS3ConfigKey::AccessKeyId).as_deref(), Some("K"));
        assert_eq!(get(&st, AmazonS3ConfigKey::Token), None);
        let envf = mk(S3Auth::Env);
        assert_eq!(get(&envf, AmazonS3ConfigKey::AccessKeyId).as_deref(), Some("ENVKEY"));
        assert_eq!(get(&envf, AmazonS3ConfigKey::Bucket).as_deref(), Some("b"));
    }

    #[test]
    fn s3_auth_debug_hides_secrets() {
        let auth = S3Auth::Static { key_id: "K".into(), secret: "SECRET".into(), token: Some("TOK".into()) };
        let s = format!("{:?}", S3Settings { auth, ..Default::default() });
        assert!(!s.contains("SECRET") && !s.contains("TOK"), "{s}");
    }

    fn data(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(2654435761) >> 7) as u8).collect()
    }

    async fn mem_store(bytes: &[u8]) -> (Arc<dyn ObjectStore>, Path) {
        let s: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let p = Path::from("a/b.bin");
        s.put(&p, PutPayload::from(bytes.to_vec())).await.unwrap();
        (s, p)
    }

    fn cfg(part: u64, conc: usize) -> (Arc<FetchConfig>, Arc<Semaphore>) {
        let c = FetchConfig { part_size: part, concurrency: conc, retries: 1, ..Default::default() };
        (Arc::new(c), Arc::new(Semaphore::new(conc)))
    }

    #[test]
    fn parse_urls() {
        assert_eq!(
            Location::parse("s3://b/k/x.parquet").unwrap(),
            Location::S3 { bucket: "b".into(), key: "k/x.parquet".into() }
        );
        assert_eq!(Location::parse("file:///tmp/x").unwrap(), Location::File { path: "/tmp/x".into() });
        assert_eq!(Location::parse("/tmp/x").unwrap(), Location::File { path: "/tmp/x".into() });
        assert!(Location::parse("s3://b").is_err());
        assert!(Location::parse("s3://b/").is_err());
        assert!(Location::parse("gs://b/k").is_err());
        assert!(Location::parse("rel/path").is_err());
    }

    #[test]
    fn plan_splits_and_validates() {
        let p = plan_parts(&[Span { src: 10, len: 25, dst: 0 }], 25, 10).unwrap();
        assert_eq!(
            p,
            vec![
                Span { src: 10, len: 10, dst: 0 },
                Span { src: 20, len: 10, dst: 10 },
                Span { src: 30, len: 5, dst: 20 }
            ]
        );
        assert!(plan_parts(&[Span { src: 0, len: 26, dst: 0 }], 25, 10).is_err());
        assert!(plan_parts(
            &[Span { src: 0, len: 10, dst: 0 }, Span { src: 50, len: 10, dst: 5 }],
            100,
            4
        )
        .is_err());
        assert!(plan_parts(&[Span { src: 0, len: 1, dst: 0 }], 1, 0).is_err());
        assert!(plan_parts(&[Span { src: 0, len: 0, dst: 100 }], 1, 4).unwrap().is_empty());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn full_and_partial_reads_are_byte_exact() {
        let src = data(1_000_003);
        let (store, path) = mem_store(&src).await;
        for &(part, conc) in &[(1u64, 3usize), (7, 1), (4096, 8), (65536, 64), (1 << 20, 2), (5_000_000, 4)] {
            if part == 1 && src.len() > 100_000 {
                // 1-byte parts over 1 MB is just slow; exercise them on a slice.
                let mut out = vec![0u8; 1000];
                let (c, s) = cfg(part, conc);
                let n = fetch_spans(store.clone(), path.clone(), &[Span { src: 777, len: 1000, dst: 0 }],
                    Dest { addr: out.as_mut_ptr() as usize, len: 1000 }, c, s, ReadOpts::default(), Default::default()).await.unwrap();
                assert_eq!(n, 1000);
                assert_eq!(&out[..], &src[777..1777]);
                continue;
            }
            let mut out = vec![0u8; src.len()];
            let (c, s) = cfg(part, conc);
            let n = fetch_spans(store.clone(), path.clone(), &[Span { src: 0, len: src.len() as u64, dst: 0 }],
                Dest { addr: out.as_mut_ptr() as usize, len: out.len() as u64 }, c.clone(), s.clone(), ReadOpts::default(), Default::default()).await.unwrap();
            assert_eq!(n as usize, src.len());
            assert_eq!(out, src, "part={part} conc={conc}");
            // Multiple spans scattered into one buffer.
            let spans = [
                Span { src: 999_000, len: 1003, dst: 0 },
                Span { src: 3, len: 70_000, dst: 2000 },
                Span { src: 500_000, len: 1, dst: 1003 },
            ];
            let mut out = vec![0xAAu8; 80_000];
            fetch_spans(store.clone(), path.clone(), &spans,
                Dest { addr: out.as_mut_ptr() as usize, len: out.len() as u64 }, c, s, ReadOpts::default(), Default::default()).await.unwrap();
            assert_eq!(&out[..1003], &src[999_000..]);
            assert_eq!(out[1003], src[500_000]);
            assert!(out[1004..2000].iter().all(|&b| b == 0xAA));
            assert_eq!(&out[2000..72_000], &src[3..70_003]);
            assert!(out[72_000..].iter().all(|&b| b == 0xAA));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn past_eof_and_missing_are_errors() {
        let src = data(1000);
        let (store, path) = mem_store(&src).await;
        let (c, s) = cfg(300, 4);
        let mut out = vec![0u8; 2000];
        let e = fetch_spans(store.clone(), path.clone(), &[Span { src: 0, len: 1500, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 2000 }, c.clone(), s.clone(), ReadOpts::default(), Default::default()).await;
        assert!(e.is_err(), "reading past EOF must fail, got {e:?}");
        let e = fetch_spans(store.clone(), Path::from("nope"), &[Span { src: 0, len: 10, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 2000 }, c, s, ReadOpts::default(), Default::default()).await;
        assert!(matches!(e, Err(FetchError::NotFound(_))), "{e:?}");
    }

    /// Fails the first `fail_first` GETs outright, then the next
    /// `break_streams` GETs mid-body (half the bytes, then an error), then
    /// behaves -- exercises both request-level and body-level retries.
    #[derive(Debug)]
    struct Flaky {
        inner: InMemory,
        fail_first: std::sync::atomic::AtomicUsize,
        break_streams: std::sync::atomic::AtomicUsize,
        delay_first: std::sync::atomic::AtomicUsize,
        /// Bodies that deliver their first half, then never another byte.
        stall_streams: std::sync::atomic::AtomicUsize,
        /// Bodies delivered in 16 pieces, `trickle_step_ms` apart: bytes keep
        /// arriving, slowly.
        trickle_streams: std::sync::atomic::AtomicUsize,
        trickle_step_ms: std::sync::atomic::AtomicU64,
    }

    impl std::fmt::Display for Flaky {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "Flaky")
        }
    }

    fn take(a: &std::sync::atomic::AtomicUsize) -> bool {
        use std::sync::atomic::Ordering::SeqCst;
        a.fetch_update(SeqCst, SeqCst, |v| v.checked_sub(1)).is_ok()
    }

    #[async_trait::async_trait]
    impl ObjectStore for Flaky {
        async fn put_opts(&self, l: &Path, p: PutPayload, o: object_store::PutOptions) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(&self, l: &Path, o: object_store::PutMultipartOptions) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<object_store::GetResult> {
            if take(&self.delay_first) {
                tokio::time::sleep(Duration::from_secs(3600)).await;
            }
            if take(&self.fail_first) {
                return Err(object_store::Error::Generic { store: "flaky", source: "injected 503".into() });
            }
            let mut r = self.inner.get_opts(l, o).await?;
            if take(&self.break_streams) {
                let GetResultPayload::Stream(s) = r.payload else { unreachable!() };
                let body: Vec<bytes::Bytes> = s.map(|c| c.unwrap()).collect().await;
                let all: Vec<u8> = body.concat();
                let half = bytes::Bytes::from(all[..all.len() / 2].to_vec());
                let items: Vec<object_store::Result<bytes::Bytes>> = vec![
                    Ok(half),
                    Err(object_store::Error::Generic { store: "flaky", source: "connection reset".into() }),
                ];
                r.payload = GetResultPayload::Stream(futures::stream::iter(items).boxed());
            } else if take(&self.stall_streams) {
                let GetResultPayload::Stream(s) = r.payload else { unreachable!() };
                let all: Vec<u8> = s.map(|c| c.unwrap()).collect::<Vec<_>>().await.concat();
                let half = bytes::Bytes::from(all[..all.len() / 2].to_vec());
                let head = futures::stream::iter(vec![Ok(half)]);
                r.payload = GetResultPayload::Stream(head.chain(futures::stream::pending()).boxed());
            } else if take(&self.trickle_streams) {
                let GetResultPayload::Stream(s) = r.payload else { unreachable!() };
                let all: Vec<u8> = s.map(|c| c.unwrap()).collect::<Vec<_>>().await.concat();
                let step = Duration::from_millis(self.trickle_step_ms.load(std::sync::atomic::Ordering::SeqCst));
                let pieces: Vec<bytes::Bytes> =
                    all.chunks(all.len().div_ceil(16).max(1)).map(bytes::Bytes::copy_from_slice).collect();
                r.payload = GetResultPayload::Stream(
                    futures::stream::iter(pieces)
                        .then(move |b| async move {
                            tokio::time::sleep(step).await;
                            Ok(b)
                        })
                        .boxed(),
                );
            }
            Ok(r)
        }
        async fn delete(&self, l: &Path) -> object_store::Result<()> { self.inner.delete(l).await }
        fn list(&self, p: Option<&Path>) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> { self.inner.list(p) }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<object_store::ListResult> { self.inner.list_with_delimiter(p).await }
        async fn copy(&self, a: &Path, b: &Path) -> object_store::Result<()> { self.inner.copy(a, b).await }
        async fn copy_if_not_exists(&self, a: &Path, b: &Path) -> object_store::Result<()> { self.inner.copy_if_not_exists(a, b).await }
    }

    fn flaky(fail: usize, brk: usize, delay: usize) -> Flaky {
        use std::sync::atomic::AtomicUsize;
        Flaky {
            inner: InMemory::new(),
            fail_first: AtomicUsize::new(fail),
            break_streams: AtomicUsize::new(brk),
            delay_first: AtomicUsize::new(delay),
            stall_streams: AtomicUsize::new(0),
            trickle_streams: AtomicUsize::new(0),
            trickle_step_ms: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Reads `n_parts` parts of 64 KiB through a store whose first `trickle`
    /// GETs deliver their body in 16 pieces `step_ms` apart; returns the
    /// stats and the wall time. Checks the bytes and the byte count.
    async fn read_with_trickle(
        n_parts: usize, trickle: usize, step_ms: u64, retries: u32, slow_min: Duration,
    ) -> (HashMap<&'static str, u64>, Duration) {
        read_with_trickle_backoff(n_parts, trickle, step_ms, retries, slow_min, Duration::from_millis(1)).await
    }

    async fn read_with_trickle_backoff(
        n_parts: usize, trickle: usize, step_ms: u64, retries: u32, slow_min: Duration, backoff: Duration,
    ) -> (HashMap<&'static str, u64>, Duration) {
        use std::sync::atomic::Ordering::SeqCst;
        let part = 64 << 10;
        let src = data(n_parts * part);
        let f = flaky(0, 0, 0);
        let p = Path::from("x");
        f.inner.put(&p, PutPayload::from(src.clone())).await.unwrap();
        let etag = f.inner.head(&p).await.unwrap().e_tag;
        f.trickle_streams.store(trickle, SeqCst);
        f.trickle_step_ms.store(step_ms, SeqCst);
        let store: Arc<dyn ObjectStore> = Arc::new(f);
        let c = Arc::new(FetchConfig {
            part_size: part as u64, concurrency: 4, retries,
            part_timeout: Duration::from_secs(3600), stall_timeout: Duration::from_secs(5),
            slow_factor: 4.0, slow_min, backoff_base: backoff, backoff_max: backoff,
            ..Default::default()
        });
        let stats = Arc::new(FetchStats::default());
        let mut out = vec![0u8; src.len()];
        let t0 = std::time::Instant::now();
        let n = fetch_spans(store, p, &[Span { src: 0, len: src.len() as u64, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: out.len() as u64 }, c, Arc::new(Semaphore::new(4)),
            ReadOpts { if_match: etag, ..Default::default() }, stats.clone()).await.unwrap();
        let took = t0.elapsed();
        assert_eq!(n as usize, src.len(), "bytes are counted once, not per attempt");
        assert_eq!(out, src);
        (stats.snapshot().into_iter().collect(), took)
    }

    /// A part whose bytes keep coming, far slower than its peers, is cut
    /// and retried once peers that started after it have finished, instead
    /// of riding out its slow transfer (16 s here).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_trickling_part_is_retried_as_slow() {
        let (snap, took) = read_with_trickle(64, 1, 1000, 3, Duration::from_millis(200)).await;
        assert!(took < Duration::from_secs(5), "slow part waited {took:?}");
        assert_eq!(snap["slow_retries"], 1, "{snap:?}");
        assert_eq!(snap["retries"], 1, "{snap:?}");
        assert_eq!(snap["gets"], 64 + 1, "{snap:?}");
        assert_eq!((snap["stalls"], snap["part_timeouts"], snap["errors"]), (0, 0, 0), "{snap:?}");
    }

    /// A part cut as slow retries at once, keeping its GET permit: with a
    /// backoff far longer than the whole read, the read still finishes fast.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_slow_cut_retries_without_backoff() {
        let (snap, took) = read_with_trickle_backoff(
            64, 1, 1000, 3, Duration::from_millis(200), Duration::from_secs(30)).await;
        assert!(took < Duration::from_secs(5), "slow retry waited {took:?}");
        assert_eq!((snap["slow_retries"], snap["retries"]), (1, 1), "{snap:?}");
    }

    /// When every part is equally slow (a slow link), none is cut as slow.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn uniformly_slow_parts_are_not_retried() {
        let (snap, _) = read_with_trickle(24, 1000, 15, 3, Duration::from_millis(50)).await;
        assert_eq!((snap["slow_retries"], snap["retries"]), (0, 0), "{snap:?}");
    }

    /// The last attempt is never cut as slow: with no retries left the slow
    /// part completes, late.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn the_last_attempt_is_never_cut_as_slow() {
        let (snap, took) = read_with_trickle(32, 1, 50, 0, Duration::from_millis(100)).await;
        assert!(took >= Duration::from_millis(800), "{took:?}");
        assert_eq!((snap["slow_retries"], snap["retries"], snap["failed_parts"]), (0, 0, 0), "{snap:?}");
    }

    /// A body that stops mid-transfer, and a response that never starts, are
    /// each retried after `stall_timeout` instead of waiting out
    /// `part_timeout`; each stalled attempt is counted once.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn stalled_attempts_retry_after_stall_timeout() {
        use std::sync::atomic::Ordering::SeqCst;
        let src = data(100_000);
        let f = flaky(0, 0, 0);
        let p = Path::from("x");
        f.inner.put(&p, PutPayload::from(src.clone())).await.unwrap();
        let etag = f.inner.head(&p).await.unwrap().e_tag;
        f.stall_streams.store(2, SeqCst);
        f.delay_first.store(1, SeqCst);
        let store: Arc<dyn ObjectStore> = Arc::new(f);
        let c = Arc::new(FetchConfig {
            part_size: 10_000, concurrency: 4, retries: 3,
            part_timeout: Duration::from_secs(3600), stall_timeout: Duration::from_millis(200),
            backoff_base: Duration::from_millis(1),
            ..Default::default()
        });
        let stats = Arc::new(FetchStats::default());
        let mut out = vec![0u8; src.len()];
        let t0 = std::time::Instant::now();
        let n = fetch_spans(store, p, &[Span { src: 0, len: src.len() as u64, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: out.len() as u64 }, c, Arc::new(Semaphore::new(4)),
            ReadOpts { if_match: etag, ..Default::default() }, stats.clone()).await.unwrap();
        assert!(t0.elapsed() < Duration::from_secs(30), "stalls waited {:?}", t0.elapsed());
        assert_eq!(n as usize, src.len(), "bytes are counted once, not per attempt");
        assert_eq!(out, src);
        let snap: HashMap<_, _> = stats.snapshot().into_iter().collect();
        assert_eq!(snap["stalls"], 3, "{snap:?}");
        assert_eq!(snap["retries"], 3, "{snap:?}");
        assert_eq!(snap["gets"], 10 + 3, "{snap:?}");
        assert_eq!((snap["part_timeouts"], snap["errors"], snap["failed_parts"]), (0, 0, 0), "{snap:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_part_that_always_stalls_fails_and_is_counted() {
        let f = flaky(0, 0, 0);
        let p = Path::from("x");
        f.inner.put(&p, PutPayload::from(data(1000))).await.unwrap();
        f.stall_streams.store(1000, std::sync::atomic::Ordering::SeqCst);
        let store: Arc<dyn ObjectStore> = Arc::new(f);
        let c = Arc::new(FetchConfig {
            part_size: 1000, concurrency: 1, retries: 2,
            stall_timeout: Duration::from_millis(50), backoff_base: Duration::from_millis(1),
            ..Default::default()
        });
        let stats = Arc::new(FetchStats::default());
        let mut out = vec![0u8; 1000];
        let e = fetch_spans(store, p, &[Span { src: 0, len: 1000, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 1000 }, c, Arc::new(Semaphore::new(1)),
            ReadOpts::default(), stats.clone()).await.unwrap_err();
        let m = e.to_string();
        assert!(m.contains("failed after 3 attempts") && m.contains("no body bytes"), "{m}");
        let snap: HashMap<_, _> = stats.snapshot().into_iter().collect();
        assert_eq!((snap["stalls"], snap["failed_parts"], snap["gets"]), (3, 1, 3), "{snap:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn retries_request_and_body_failures_and_stalls() {
        let src = data(100_000);
        let f = flaky(0, 0, 0);
        let p = Path::from("x");
        f.inner.put(&p, PutPayload::from(src.clone())).await.unwrap();
        f.fail_first.store(5, std::sync::atomic::Ordering::SeqCst);
        f.break_streams.store(5, std::sync::atomic::Ordering::SeqCst);
        f.delay_first.store(2, std::sync::atomic::Ordering::SeqCst);
        let store: Arc<dyn ObjectStore> = Arc::new(f);
        let c = Arc::new(FetchConfig {
            part_size: 10_000, concurrency: 4, retries: 12,
            part_timeout: Duration::from_millis(300), backoff_base: Duration::from_millis(1),
            ..Default::default()
        });
        let mut out = vec![0u8; src.len()];
        let n = fetch_spans(store, p, &[Span { src: 0, len: src.len() as u64, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: out.len() as u64 }, c, Arc::new(Semaphore::new(4)), ReadOpts::default(), Default::default()).await.unwrap();
        assert_eq!(n as usize, src.len());
        assert_eq!(out, src);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn gives_up_after_retries_with_clear_error() {
        let f = flaky(1000, 0, 0);
        let p = Path::from("x");
        f.inner.put(&p, PutPayload::from(data(1000))).await.unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(f);
        let c = Arc::new(FetchConfig { part_size: 100, concurrency: 2, retries: 2, backoff_base: Duration::from_millis(1), ..Default::default() });
        let mut out = vec![0u8; 1000];
        let e = fetch_spans(store, p, &[Span { src: 0, len: 1000, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 1000 }, c, Arc::new(Semaphore::new(2)), ReadOpts::default(), Default::default()).await.unwrap_err();
        let m = e.to_string();
        assert!(m.contains("failed after 3 attempts") && m.contains("injected 503"), "{m}");
    }

    /// Counts GETs; the first one fails with a non-retryable error.
    #[derive(Debug)]
    struct DenyFirst {
        inner: InMemory,
        gets: std::sync::atomic::AtomicUsize,
    }

    impl std::fmt::Display for DenyFirst {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "DenyFirst")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for DenyFirst {
        async fn put_opts(&self, l: &Path, p: PutPayload, o: object_store::PutOptions) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(l, p, o).await
        }
        async fn put_multipart_opts(&self, l: &Path, o: object_store::PutMultipartOptions) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(l, o).await
        }
        async fn get_opts(&self, l: &Path, o: GetOptions) -> object_store::Result<object_store::GetResult> {
            if self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                return Err(object_store::Error::PermissionDenied { path: l.to_string(), source: "denied".into() });
            }
            self.inner.get_opts(l, o).await
        }
        async fn delete(&self, l: &Path) -> object_store::Result<()> { self.inner.delete(l).await }
        fn list(&self, p: Option<&Path>) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> { self.inner.list(p) }
        async fn list_with_delimiter(&self, p: Option<&Path>) -> object_store::Result<object_store::ListResult> { self.inner.list_with_delimiter(p).await }
        async fn copy(&self, a: &Path, b: &Path) -> object_store::Result<()> { self.inner.copy(a, b).await }
        async fn copy_if_not_exists(&self, a: &Path, b: &Path) -> object_store::Result<()> { self.inner.copy_if_not_exists(a, b).await }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn parts_queued_behind_a_fatal_error_issue_no_gets() {
        let store = Arc::new(DenyFirst { inner: InMemory::new(), gets: Default::default() });
        let p = Path::from("x");
        store.inner.put(&p, PutPayload::from(vec![7u8; 100 * 16])).await.unwrap();
        let cfg = Arc::new(FetchConfig { concurrency: 1, part_size: 16, retries: 3, ..Default::default() });
        let mut out = vec![0u8; 100 * 16];
        let e = fetch_spans(store.clone(), p, &[Span { src: 0, len: 1600, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 1600 }, cfg, Arc::new(Semaphore::new(1)),
            ReadOpts::default(), Default::default()).await.unwrap_err();
        assert!(matches!(e, FetchError::Io(_)), "{e:?}");
        let gets = store.gets.load(std::sync::atomic::Ordering::SeqCst);
        assert!(gets <= 2, "{gets} GETs issued after a fatal error on the first");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn etag_mismatch_is_changed_not_retried() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let p = Path::from("x");
        store.put(&p, PutPayload::from(vec![1u8; 64])).await.unwrap();
        let cfg = Arc::new(FetchConfig { part_size: 16, ..Default::default() });
        let mut out = vec![0u8; 64];
        let opts = ReadOpts { if_match: Some("\"not-the-etag\"".into()), ..Default::default() };
        let e = fetch_spans(store.clone(), p.clone(), &[Span { src: 0, len: 64, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 64 }, cfg.clone(), Arc::new(Semaphore::new(4)), opts, Default::default())
            .await.unwrap_err();
        assert!(matches!(e, FetchError::Changed(_)), "{e:?}");
        let etag = store.head(&p).await.unwrap().e_tag;
        let ok = ReadOpts { if_match: etag, ..Default::default() };
        fetch_spans(store, p, &[Span { src: 0, len: 64, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 64 }, cfg, Arc::new(Semaphore::new(4)), ok, Default::default())
            .await.unwrap();
        assert_eq!(out, vec![1u8; 64]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn caller_stop_returns_cancelled_and_issues_nothing() {
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let p = Path::from("x");
        store.put(&p, PutPayload::from(vec![1u8; 64])).await.unwrap();
        let opts = ReadOpts::default();
        opts.stop.store(true, Ordering::Relaxed);
        let mut out = vec![0u8; 64];
        let e = fetch_spans(store, p, &[Span { src: 0, len: 64, dst: 0 }],
            Dest { addr: out.as_mut_ptr() as usize, len: 64 }, Arc::new(FetchConfig::default()),
            Arc::new(Semaphore::new(4)), opts, Default::default()).await.unwrap_err();
        assert!(matches!(e, FetchError::Cancelled), "{e:?}");
    }

    #[test]
    fn staging_pool_best_fit_growth_and_cap() {
        let p = StagingPool::new(1000);
        let a = p.take(100);
        assert_eq!((a.len(), a.capacity()), (100, 100));
        assert!(a.iter().all(|&b| b == 0xAA), "test builds poison every buffer handed out");
        let b = p.take(300);
        p.give(a);
        p.give(b);
        assert_eq!(p.retained(), (2, 400));
        // Smallest that fits.
        let c = p.take(50);
        assert_eq!(c.len(), 100);
        p.give(c);
        // None fits: the largest grows, exactly.
        let d = p.take(500);
        assert_eq!((d.len(), d.capacity()), (500, 500));
        assert_eq!(p.retained(), (1, 100));
        p.give(d);
        assert_eq!(p.retained(), (2, 600));
        // Over the cap: freed, the idle set unchanged.
        p.give(vec![0u8; 401]);
        assert_eq!(p.retained(), (2, 600));
        p.give(vec![0u8; 400]);
        assert_eq!(p.retained(), (3, 1000));
        // Bigger than the cap on its own: never kept.
        let q = StagingPool::new(10);
        q.give(vec![0u8; 11]);
        assert_eq!(q.retained(), (0, 0));
        // Raising the cap keeps what it used to free; lowering is a no-op.
        assert_eq!(q.raise_cap(11), 11);
        assert_eq!(q.raise_cap(5), 11);
        assert_eq!(q.cap(), 11);
        q.give(vec![0u8; 11]);
        assert_eq!(q.retained(), (1, 11));
        assert_eq!(StagingPool::new(0).take(0).len(), 0);
    }
}
