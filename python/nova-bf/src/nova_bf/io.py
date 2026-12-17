"""Uniform parquet IO over local paths and ``s3://`` URIs, via pyarrow.fs.

One abstraction, no per-backend code in the compute/merge logic: a `Store` wraps
a pyarrow FileSystem + root, and lists/reads/writes parquet the same way whether
the root is a local directory or an S3 prefix. S3 uses the standard AWS
credential chain (env / profile / instance role); region from `AWS_REGION` or
pyarrow's per-bucket resolution.
"""

from __future__ import annotations

import logging
import os
import re
import threading

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq


@dataclass
class ParquetFile:
    read_path: str  # path handed to pyarrow (includes the bucket for s3)
    key: str        # loader-consistent filename used for id derivation
    size: int | None = None   # bytes, from the listing (content-ish identity)


# Parallel ranged-read tuning for LARGE parquet files (see Store.read_columns).
# A reader can only parallelize along a file's internal structure (row groups /
# column chunks). Files written with ~ONE row group cause the download to read
# one giant column chunk — so the read degenerates into a single sequential stream
# that no IO thread pool can speed up. Fetching the whole file as many
# concurrent byte ranges FIRST (the `aws s3 cp` strategy), then parsing from
# memory, sidesteps that regardless of parquet internals, on s3 and POSIX roots
# alike. OPT-IN via `Store(uri, ranged_get=True)` — wired to
# `params.io_ranged_get` in the compute config — and even then only for files
# of at least _RANGED_GET_MIN_BYTES (below that the normal reader is already
# fine). Costs one file's raw bytes of extra RAM while that file is parsed.
_RANGED_GET_BYTES = 64 * 1024 * 1024
_RANGED_GET_CONCURRENCY = 24
_RANGED_GET_MIN_BYTES = 256 * 1024 * 1024
# Process-wide pool for concurrent ranged GETs, capped at 512 threads.
# Per-file concurrency is limited separately. Threads are created on demand;
# NOVA_BF_FETCH_POOL_SIZE overrides the default at pool initialization.
_FETCH_POOL_SIZE_DEFAULT = 512
_FETCH_POOL: ThreadPoolExecutor | None = None
_FETCH_POOL_PID: int | None = None
_FETCH_POOL_LOCK = threading.Lock()

logger = logging.getLogger(__name__)


def _reset_fetch_pool_in_child() -> None:
    # A fork while another thread held the lock would otherwise deadlock the
    # child's first `_fetch_pool()`; the parent's pool threads don't exist there.
    global _FETCH_POOL_LOCK, _FETCH_POOL
    _FETCH_POOL_LOCK = threading.Lock()
    _FETCH_POOL = None


os.register_at_fork(after_in_child=_reset_fetch_pool_in_child)


def _fetch_pool_size() -> int:
    raw = os.environ.get("NOVA_BF_FETCH_POOL_SIZE", "").strip()
    try:
        size = int(raw) if raw else _FETCH_POOL_SIZE_DEFAULT
        if size < 1:
            raise ValueError(size)
    except ValueError:
        logger.warning("NOVA_BF_FETCH_POOL_SIZE=%r is not a positive integer; "
                       "using %d", raw, _FETCH_POOL_SIZE_DEFAULT)
        size = _FETCH_POOL_SIZE_DEFAULT
    return size


def _fetch_pool() -> ThreadPoolExecutor:
    """The process-wide ranged-GET pool, created on first use.
    
    Re-created after a fork, since a child inherits the executor
    object but not its threads."""
    global _FETCH_POOL, _FETCH_POOL_PID
    with _FETCH_POOL_LOCK:
        if _FETCH_POOL is None or _FETCH_POOL_PID != os.getpid():
            _FETCH_POOL = ThreadPoolExecutor(
                max_workers=_fetch_pool_size(), thread_name_prefix="nova-bf-fetch",
            )
            _FETCH_POOL_PID = os.getpid()
        return _FETCH_POOL


def _copy_range(dst: np.ndarray, buf) -> None:
    """Copy a fetched range without holding the GIL, avoiding GPU stalls.
    Validate length to prevent unintended NumPy broadcasting."""
    if len(buf) != dst.size:
        raise OSError(f"ranged read returned {len(buf)} bytes, expected {dst.size}")
    np.copyto(dst, np.frombuffer(buf, dtype=np.uint8))

# Native I/O defaults: Rust downloads and decodes dense vectors directly
# into (n, dim), preserving bitwise equivalence with dense_to_2d, and sparse
# vectors into CSR parts identical to sparse_to_coo_parts. Multivector
# columns (off by default) decode into the parts multivector_to_ragged gives.
# Other columns are downloaded in Rust and decoded by PyArrow.
# Unsupported layouts fall back to PyArrow.
# Settings come from run params and NOVA_BF_RUST_FETCH_* overrides.
# None selects automatic staging capacity or thread count.
_NATIVE_DEFAULTS = {"dense": True, "sparse": True, "multivector": True, "columns": True,
                    "overlap": "auto",
                    "concurrency": 128,
                    "part_mib": 16, "chunks": 8, "staging_mib": None, "threads": None,
                    "decode_threads": None, "backlog_mib": 1024}
_NATIVE_CFG = dict(_NATIVE_DEFAULTS)

# Reader concurrency used to size the staging pool automatically.
_NATIVE_READERS: dict = {"io_workers": None}

# Cap automatic Tokio workers to limit contention with compute threads.
_NATIVE_THREADS_MAX = 16

# rust_fetch.Client's limit on decode_threads (params.rust_fetch_decode_threads
# has the same bound).
_DECODE_THREADS_MAX = 1024

def configure_rust_fetch(dense: bool | None = None, columns: bool | None = None,
                         concurrency: int | None = None, part_mib: int | None = None,
                         chunks: int | None = None, staging_mib: int | None = None,
                         threads: int | None = None, io_workers: int | None = None,
                         sparse: bool | None = None, decode_threads: int | None = None,
                         backlog_mib: int | None = None, overlap: bool | str | None = None,
                         multivector: bool | None = None) -> None:
    """Set the run's rust_fetch settings (None = built-in default; for
    `staging_mib`, `threads` and `decode_threads` that is auto). `io_workers`
    is the scan's reader count, which sizes the auto staging cap.
    NOVA_BF_RUST_FETCH_* environment variables still take precedence."""
    # Refuse a bad decode override now, as a bad config value is, rather than
    # at the first read -- and before anything is applied, so a refused call
    # leaves the previous settings in place.
    for key, hi in (("decode_threads", _DECODE_THREADS_MAX), ("backlog_mib", None)):
        env = _NATIVE_ENV[key]
        raw = os.environ.get(env, "").strip()
        if raw:
            try:
                ok = int(raw) >= 1 and (hi is None or int(raw) <= hi)
            except ValueError:
                ok = False
            if not ok:
                want = f"an integer in [1, {hi}]" if hi else "a positive integer"
                raise ValueError(f"{env}={raw!r}: expected {want}")
    given = {"dense": dense, "sparse": sparse, "multivector": multivector, "columns": columns,
             "overlap": overlap,
             "concurrency": concurrency,
             "part_mib": part_mib, "chunks": chunks, "staging_mib": staging_mib,
             "threads": threads, "decode_threads": decode_threads, "backlog_mib": backlog_mib}
    for k, v in given.items():
        _NATIVE_CFG[k] = _NATIVE_DEFAULTS[k] if v is None else v
    _NATIVE_READERS["io_workers"] = io_workers


_NATIVE_ENV = {"dense": "NOVA_BF_RUST_FETCH_DENSE", "sparse": "NOVA_BF_RUST_FETCH_SPARSE",
               "multivector": "NOVA_BF_RUST_FETCH_MULTIVECTOR",
               "columns": "NOVA_BF_RUST_FETCH_COLUMNS", "overlap": "NOVA_BF_RUST_FETCH_OVERLAP",
               "concurrency": "NOVA_BF_RUST_FETCH_CONC", "part_mib": "NOVA_BF_RUST_FETCH_PART_MIB",
               "chunks": "NOVA_BF_RUST_FETCH_CHUNKS", "staging_mib": "NOVA_BF_RUST_FETCH_STAGING_MIB",
               "threads": "NOVA_BF_RUST_FETCH_THREADS",
               "decode_threads": "NOVA_BF_RUST_FETCH_DECODE_THREADS",
               "backlog_mib": "NOVA_BF_RUST_FETCH_BACKLOG_MIB"}


def _usable_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _native_threads() -> int:
    """The Client's tokio worker threads: NOVA_BF_RUST_FETCH_THREADS, else
    params.rust_fetch_threads, else min(usable CPUs, _NATIVE_THREADS_MAX)."""
    auto = min(_usable_cpus(), _NATIVE_THREADS_MAX)
    return _env_int(_NATIVE_ENV["threads"], _NATIVE_CFG["threads"] or auto)


def _native_decode_threads() -> int:
    """Column-chunk decodes the Client runs at once (all readers together):
    NOVA_BF_RUST_FETCH_DECODE_THREADS, else params.rust_fetch_decode_threads,
    else the usable CPUs minus the tokio workers, but at least half of them
    (the workers mostly wait on sockets)."""
    cpus = _usable_cpus()
    auto = min(max(1, cpus - _native_threads(), cpus // 2), _DECODE_THREADS_MAX)
    return _env_int(_NATIVE_ENV["decode_threads"], _NATIVE_CFG["decode_threads"] or auto,
                    hi=_DECODE_THREADS_MAX)


def _backlog_mib() -> int:
    """MiB of column chunks downloaded but not yet decoded the Client holds
    before further downloads wait: NOVA_BF_RUST_FETCH_BACKLOG_MIB, else
    params.rust_fetch_backlog_mib."""
    return _env_int(_NATIVE_ENV["backlog_mib"], _NATIVE_CFG["backlog_mib"])


def _staging_mib() -> int | None:
    """The explicit staging cap in MiB (NOVA_BF_RUST_FETCH_STAGING_MIB, else
    params.rust_fetch_staging_mib; 0 keeps no buffers), or None for auto."""
    env = _NATIVE_ENV["staging_mib"]
    raw = os.environ.get(env, "").strip()
    if raw:
        try:
            if int(raw) >= 0:
                return int(raw)
        except ValueError:
            pass
        _warn_once(f"env:{env}:{raw}", "%s=%r is not an integer >= 0; using %s", env, raw,
                   "auto" if _NATIVE_CFG["staging_mib"] is None else _NATIVE_CFG["staging_mib"])
    return _NATIVE_CFG["staging_mib"]


def _staging_cap_bytes(max_chunk_bytes: int, n_chunks: int, in_flight: int) -> int | None:
    """Size the staging pool to peak concurrent chunk memory across readers.

    A column chunk holds its staging buffer while it downloads (up to
    `in_flight` per read; a landed one keeps its slot until it has backlog
    room), while it waits for a decode thread (the backlog, shared by all
    readers: at most its bytes, or one chunk larger than it) and while it
    decodes (decode_threads chunks, shared). Never more than every reader's
    whole file.

    Column downloads (`read_columns_fetched`) land straight in their own
    file-sized image and take no staging buffer, so a reader's columns fetched
    beside its dense read (params.rust_fetch_overlap) do not count here; they
    hold their image and decoded table on top of this.

    Returns None if the cap is explicit or reader concurrency is unknown.
    The cap affects buffer reuse, not read or decode results.
    """
    readers = _NATIVE_READERS["io_workers"]
    if _staging_mib() is not None or not readers:
        return None
    every_chunk = readers * n_chunks * max_chunk_bytes
    downloading = readers * min(in_flight, n_chunks) * max_chunk_bytes
    waiting = max(_backlog_mib() << 20, max_chunk_bytes)
    decoding = min(_native_decode_threads(), readers * n_chunks) * max_chunk_bytes
    return min(every_chunk, downloading + waiting + decoding)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (1/0, true/false), got {raw!r}")


def rust_fetch_settings() -> dict:
    """The RESOLVED rust_fetch settings (environment over configuration)."""
    out = {}
    for k, v in _NATIVE_CFG.items():
        env = _NATIVE_ENV[k]
        if k == "threads":
            out[k] = _native_threads()
        elif k == "decode_threads":
            out[k] = _native_decode_threads()
        elif k == "staging_mib":
            mib = _staging_mib()
            out[k] = "auto" if mib is None else mib
        elif k == "overlap":
            # the setting (True, False or "auto"); a scan resolves auto from
            # its read-ahead (`rust_fetch_overlap_enabled`)
            out[k] = rust_fetch_overlap_setting()
        else:
            out[k] = _env_bool(env, v) if isinstance(v, bool) else _env_int(env, v)
    for k in ("stall_timeout_s", "slow_factor", "slow_min_s"):
        out[k] = _rust_fetch_client_setting(k)
    return out


SLOW_FACTOR_ENV = "NOVA_BF_RUST_FETCH_SLOW_FACTOR"


def rust_fetch_slow_override() -> dict:
    """``slow_factor`` for a new rust_fetch Client from $NOVA_BF_RUST_FETCH_SLOW_FACTOR
    (0 turns the slow-part retry off); empty when unset (the library's default).
    The benchmark harness reads the same variable, so both readers always agree."""
    v = os.environ.get(SLOW_FACTOR_ENV, "").strip()
    return {"slow_factor": float(v)} if v else {}


def rust_fetch_decode_stats() -> dict:
    """This process's rust_fetch decode counters (`Client.decode_stats`), summed
    over its clients (peaks: the largest), cumulative since each was made.
    Empty when no client exists or the build has no counters."""
    with _NATIVE_LOCK:
        clients = list(_NATIVE["clients"].values()) if _NATIVE["pid"] == os.getpid() else []
    out: dict = {}
    for c in clients:
        get = getattr(c, "decode_stats", None)
        if get is None:
            continue
        for k, v in get().items():
            out[k] = max(out.get(k, 0), v) if k.startswith("peak_") else out.get(k, 0) + v
    return out


def rust_fetch_fetch_stats() -> dict:
    """This process's rust_fetch download counters (`Client.fetch_stats`: GETs,
    retries, stalls, slow-part retries, part timeouts, errors, failed parts,
    HEAD failures), summed
    over its clients, cumulative since each was made. Empty when no client
    exists or the build has no counters."""
    with _NATIVE_LOCK:
        clients = list(_NATIVE["clients"].values()) if _NATIVE["pid"] == os.getpid() else []
    out: dict = {}
    for c in clients:
        get = getattr(c, "fetch_stats", None)
        for k, v in (get() if get is not None else {}).items():
            out[k] = out.get(k, 0) + v
    return out


def _rust_fetch_client_setting(name: str):
    """A download setting this process's rust_fetch clients run with
    (`stall_timeout_s`, `slow_factor`, `slow_min_s`: the library's defaults,
    not configured here), None before a client exists or with a build
    without it."""
    with _NATIVE_LOCK:
        clients = list(_NATIVE["clients"].values()) if _NATIVE["pid"] == os.getpid() else []
    for c in clients:
        v = getattr(c, name, None)
        if v is not None:
            return v() if callable(v) else v
    return None


_NATIVE: dict = {"pid": None, "clients": {}, "warned": set(), "orphans": []}
_NATIVE_LOCK = threading.Lock()


def _reset_native_lock_in_child() -> None:
    # Reset synchronization after fork to prevent inherited lock deadlocks
    # and clear in-flight state from threads that no longer exist.
    global _NATIVE_LOCK, _INFLIGHT_CV
    _NATIVE_LOCK = threading.Lock()
    _INFLIGHT_CV = threading.Condition()
    _INFLIGHT["n"] = 0


os.register_at_fork(after_in_child=_reset_native_lock_in_child)

# Track native calls to prevent Python 3.13 shutdown crashes.
# At exit, block new calls and wait for active Rust reads to finish.
_INFLIGHT = {"n": 0, "closing": False}
_INFLIGHT_CV = threading.Condition()


def _native_enter() -> bool:
    with _INFLIGHT_CV:
        if _INFLIGHT["closing"]:
            return False
        _INFLIGHT["n"] += 1
        return True


def _native_exit() -> None:
    with _INFLIGHT_CV:
        _INFLIGHT["n"] -= 1
        _INFLIGHT_CV.notify_all()


def _drain_native_at_exit(timeout_s: float = 60.0) -> None:
    with _INFLIGHT_CV:
        _INFLIGHT["closing"] = True
    # Cancel in-flight calls (S3 parts stop at once; a local pread finishes
    # its current part), then wait for them to come back out of Rust.
    if _NATIVE["pid"] == os.getpid():
        for client in list(_NATIVE["clients"].values()):
            try:
                client.cancel()
            except Exception:
                pass
    with _INFLIGHT_CV:
        _INFLIGHT_CV.wait_for(lambda: _INFLIGHT["n"] == 0, timeout=timeout_s)


import atexit  # noqa: E402

atexit.register(_drain_native_at_exit)

# Use PyArrow for custom S3 endpoints unsupported by the native client.
_ENDPOINT_ENV = ("AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT")


def rust_fetch_columns_enabled() -> bool:
    """Download (not decode) the pyarrow-read columns through the native
    transport -- see Store.read_columns_fetched. `params.rust_fetch_columns`,
    overridden by NOVA_BF_RUST_FETCH_COLUMNS."""
    return _env_bool("NOVA_BF_RUST_FETCH_COLUMNS", _NATIVE_CFG["columns"])


def rust_fetch_overlap_setting() -> bool | str:
    """`params.rust_fetch_overlap` overridden by NOVA_BF_RUST_FETCH_OVERLAP
    (1/0/auto): True, False or "auto"."""
    env = _NATIVE_ENV["overlap"]
    if os.environ.get(env, "").strip().lower() == "auto":
        return "auto"
    cfg = _NATIVE_CFG["overlap"]
    if cfg == "auto" and not os.environ.get(env, "").strip():
        return "auto"
    return _env_bool(env, bool(cfg))


def rust_fetch_overlap_enabled(read_ahead: bool | None = None) -> bool:
    """Overlap auxiliary column downloads with the native dense read.
    Explicit settings take precedence; "auto" follows resolved read-ahead
    (off if unresolved). Overlap enables earlier downloads of the next file
    with read-ahead; otherwise, it only increases memory usage."""
    setting = rust_fetch_overlap_setting()
    if setting == "auto":
        return bool(read_ahead)
    return bool(setting)


class Background:
    """`fn()` on its own thread, started at once; `result()` waits for it and
    returns its value or raises its exception. Each call gets a fresh thread
    (no pool to size or reset after fork); the caller always waits for it, so
    at most one runs per caller at a time."""

    def __init__(self, fn, name: str = "bf-read-cols"):
        import time

        self._fn, self._out, self._exc = fn, None, None
        self._t = threading.Thread(target=self._run, name=name, daemon=True)
        self.started = time.perf_counter()
        self._t.start()

    def _run(self) -> None:
        try:
            self._out = self._fn()
        except BaseException as e:  # noqa: BLE001 - handed to result()
            self._exc = e
        finally:
            self._fn = None

    def result(self):
        self._t.join()
        out, exc, self._out, self._exc = self._out, self._exc, None, None
        if exc is not None:
            try:
                raise exc
            finally:
                exc = None  # no reference cycle through this frame
        return out

    def discard(self) -> None:
        """Wait for it and drop its value or exception."""
        self._t.join()
        self._out = self._exc = None


def new_landed():
    """A one-shot "downloads landed" flag: `rust_fetch.Landed` (a native read
    raises it from its own threads, without the GIL, once its last column
    chunk has downloaded), or a `threading.Event` (same set / is_set / wait)
    when the installed rust_fetch has none."""
    try:
        import rust_fetch
        return rust_fetch.Landed()
    except (ImportError, AttributeError):
        return threading.Event()


def native_landed(landed):
    """`landed` when a native read can raise it itself (a `rust_fetch.Landed`),
    else None (the caller raises it once the read returns)."""
    return landed if landed is not None and type(landed).__name__ == "Landed" else None


class FileDownloads:
    """Tracks when all downloads for a file have landed, allowing read-ahead
    to begin while decoding, checks, and hand-off continue.

    `main` tracks the reader's sequential reads and is passed to the last
    read. Concurrent downloads register separate flags through `add()`
    before `main` is raised. `done()` checks whether all flags are raised;
    `wait()` blocks until then. `finish()` raises all flags on completion
    or failure."""

    def __init__(self):
        self.main = new_landed()
        self._parts: list = []

    def add(self):
        """A new flag for one more download of the file (raised by its own
        read, or by `finish`)."""
        part = new_landed()
        self._parts.append(part)
        return part

    def done(self) -> bool:
        return self.main.is_set() and all(p.is_set() for p in list(self._parts))

    def wait(self) -> None:
        # main first: every part is added before main can be raised
        self.main.wait()
        for p in list(self._parts):
            p.wait()

    def finish(self) -> None:
        for p in list(self._parts):
            p.set()
        self.main.set()


# Disable automatic read-ahead when compressed filter/ID columns exceed
# this size per file, avoiding the memory overhead of holding two files'
# auxiliary columns.
READ_AHEAD_AUTO_MAX_COLUMN_BYTES = 512 << 20


def columns_compressed_bytes(md, columns) -> int:
    """Compressed bytes of the top-level `columns` in footer `md` (all row
    groups, all leaves)."""
    want, tot = set(columns), 0
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        for j in range(rg.num_columns):
            cc = rg.column(j)
            if cc.path_in_schema.split(".")[0] in want:
                tot += cc.total_compressed_size
    return tot


# Fetch padding, range coalescing, and tail-read limits.
_FETCH_PAD = 4096
_FETCH_COALESCE = 8 << 10  # Match PyArrow's pre_buffer hole limit.
_FETCH_TAIL = 1 << 20

# Bounded cache of recently fetched column data.
import collections as _collections  # noqa: E402

_FETCH_KEEPALIVE: _collections.deque = _collections.deque(maxlen=4)


def _fetch_image(client, url: str, size: int, pin):
    """Fetch the Parquet footer into a sparse file-sized buffer.

    Returns (image, have_from), or None if footer validation fails.
    """
    if size < 12:
        return None
    image = _zeroed_image(size)
    if os.environ.get("NOVA_BF_RUST_FETCH_CANARY"):
        image.fill(0xA5)  # tests: make any read of an unfetched byte loud
    tail = min(size, _FETCH_TAIL)
    client.read_ranges_into(url, image, [(size - tail, tail, size - tail)], if_match=pin)
    if bytes(image[size - 4:]) != b"PAR1":
        return None
    flen = int.from_bytes(bytes(image[size - 8:size - 4]), "little")
    if flen + 8 > size:
        return None
    have_from = size - tail
    if flen + 8 > tail:
        start = size - 8 - flen
        client.read_ranges_into(url, image, [(start, size - tail - start, start)], if_match=pin)
        have_from = start
    return image, have_from


def _zeroed_image(size: int) -> np.ndarray:
    """Create a zero-initialized, writable uint8 array with lazy allocation.

    Uses anonymous mmap for large arrays to avoid allocating untouched pages
    and disables huge pages to minimize memory residency.
    """
    import mmap

    if size < (1 << 20):
        return np.zeros(size, dtype=np.uint8)
    m = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if hasattr(mmap, "MADV_NOHUGEPAGE"):
        m.madvise(mmap.MADV_NOHUGEPAGE)
    return np.frombuffer(m, dtype=np.uint8)


def _release_image(image: np.ndarray, table: pa.Table) -> None:
    """Release decoded image pages unless Arrow buffers still reference them."""
    import mmap

    base = image.ctypes.data
    end = base + image.nbytes
    for col in table.columns:
        for chunk in col.chunks:
            stack = [chunk]
            while stack:
                arr = stack.pop()
                for b in arr.buffers():
                    if b is not None and b.size and base <= b.address < end:
                        return
                stack.extend(getattr(arr, "children", None) or [])
                dct = getattr(arr, "dictionary", None)
                if dct is not None:
                    stack.append(dct)
    m = image.base
    m = getattr(m, "obj", m)  # np.frombuffer(mmap) -> memoryview -> mmap
    if isinstance(m, mmap.mmap) and hasattr(mmap, "MADV_DONTNEED"):
        m.madvise(mmap.MADV_DONTNEED)


def _leaf_count(t: pa.DataType) -> int:
    if isinstance(t, pa.BaseExtensionType):  # incl. C++ canonical (uuid, json, opaque)
        return _leaf_count(t.storage_type)
    if pa.types.is_struct(t):
        return sum(_leaf_count(t.field(i).type) for i in range(t.num_fields))
    if pa.types.is_map(t):
        return _leaf_count(t.key_type) + _leaf_count(t.item_type)
    if (pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t)
            or pa.types.is_list_view(t) or pa.types.is_large_list_view(t)):
        return _leaf_count(t.value_type)
    return 1


def _column_ranges(image: np.ndarray, size: int, columns: list[str], have_from: int | None = None):
    """Compute merged Parquet column fetch ranges, excluding the fetched footer.

    Returns None for unsupported or ambiguous metadata to trigger PyArrow fallback.
    """
    end = size if have_from is None else have_from
    try:
        pf = pq.ParquetFile(pa.BufferReader(pa.py_buffer(image)))
        md, arrow = pf.metadata, pf.schema_arrow
        names = arrow.names
        counts = [_leaf_count(f.type) for f in arrow]
        if sum(counts) != md.num_columns or len(set(names)) != len(names):
            return None
        want = set(columns)
        if not want <= set(names):
            return None
        leaves, j = [], 0
        for name, c in zip(names, counts):
            if name in want:
                leaves.extend(range(j, j + c))
            j += c
        # Chunk offsets come from rust_fetch, NOT pyarrow's RowGroupMetaData
        # .column(): on some malformed size statistics that accessor lets a
        # C++ exception reach std::terminate and aborts the whole process
        # (the plain pyarrow read raises a clean error on the same file).
        # chunk_spans refuses those footers, so we decline instead.
        import rust_fetch

        flen = int.from_bytes(bytes(image[size - 8:size - 4]), "little")
        if flen <= 0 or flen > size - 12:
            return None
        footer = bytes(image[size - 8 - flen:size - 8])
        spans = []
        for start, dpo, length in rust_fetch.chunk_spans(footer, leaves):
            if dpo is not None and 0 < dpo < start:
                start = dpo
            if start < 0 or length < 0 or start + length > size:
                return None
            s0, e0 = start, min(end, start + length + _FETCH_PAD)
            if s0 < e0:
                spans.append((s0, e0))
    except Exception:
        return None
    if not spans:
        return []
    spans.sort()
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1] + _FETCH_COALESCE:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e - s, s) for s, e in merged]


def rust_fetch_dense_enabled() -> bool:
    """`params.rust_fetch_dense`, overridden by NOVA_BF_RUST_FETCH_DENSE."""
    return _env_bool("NOVA_BF_RUST_FETCH_DENSE", _NATIVE_CFG["dense"])


def rust_fetch_sparse_enabled() -> bool:
    """`params.rust_fetch_sparse`, overridden by NOVA_BF_RUST_FETCH_SPARSE."""
    return _env_bool("NOVA_BF_RUST_FETCH_SPARSE", _NATIVE_CFG["sparse"])


def rust_fetch_multivector_enabled() -> bool:
    """`params.rust_fetch_multivector`, overridden by NOVA_BF_RUST_FETCH_MULTIVECTOR."""
    return _env_bool(_NATIVE_ENV["multivector"], _NATIVE_CFG["multivector"])


def _env_int(name: str, default: int, lo: int = 1, hi: int | None = None) -> int:
    raw = os.environ.get(name, "").strip()
    try:
        v = int(raw) if raw else default
        if v < lo or (hi is not None and v > hi):
            raise ValueError(v)
        return v
    except ValueError:
        what = (f"an integer in [{lo}, {hi}]" if hi is not None
                else "a positive integer" if lo == 1 else f"an integer >= {lo}")
        _warn_once(f"env:{name}:{raw}", "%s=%r is not %s; using %s", name, raw, what, default)
        return default


def _warn_once(key: str, msg: str, *args) -> None:
    with _NATIVE_LOCK:
        if key in _NATIVE["warned"]:
            return
        _NATIVE["warned"].add(key)
    logger.warning(msg, *args)


def _auth_kwargs(s3) -> dict:
    """rust_fetch.Client credential kwargs for an `S3AccessConfig` (or None)."""
    if s3 is None:
        return {}
    if s3.anonymous:
        return {"anonymous": True}
    return {
        "access_key_id": s3.access_key_id.get_secret_value(),
        "secret_access_key": s3.secret_access_key.get_secret_value(),
        "session_token": (None if s3.session_token is None
                          else s3.session_token.get_secret_value()),
    }


def _redact(text: object, s3=None) -> str:
    """`text` with this location's credentials (and the env session token)
    replaced: object_store transport errors can carry the raw S3 response
    body, which may echo the session token."""
    out = str(text)
    secrets = [os.environ.get("AWS_SESSION_TOKEN"), os.environ.get("AWS_SECRET_ACCESS_KEY")]
    if s3 is not None and not s3.anonymous:
        secrets += [v.get_secret_value() for v in
                    (s3.access_key_id, s3.secret_access_key, s3.session_token) if v is not None]
    for v in secrets:
        if v and len(v) >= 4:
            out = out.replace(v, "***")
    return out


def _native_client(region: str | None, s3=None):
    """Return a process-local Rust fetch client for the given region and
    S3 auth (`S3AccessConfig` or None for the default credential chain).

    Creates clients lazily and reinitializes them after fork.
    Returns None if rust_fetch is unavailable.
    """
    try:
        import rust_fetch
    except ImportError as e:
        _warn_once("import", "native I/O is on but rust_fetch is not importable "
                   "(%s); reading with pyarrow. Install python/nova-bf/rust_io "
                   "(`make bf`) or set params.rust_fetch_dense/rust_fetch_sparse/rust_fetch_columns: "
                   "false", e)
        return None
    # Everything that can log (_env_int, the fallback below) runs OUTSIDE
    # _NATIVE_LOCK: _warn_once takes that same non-reentrant lock.
    conc = _env_int("NOVA_BF_RUST_FETCH_CONC", _NATIVE_CFG["concurrency"])
    part = _env_int("NOVA_BF_RUST_FETCH_PART_MIB", _NATIVE_CFG["part_mib"]) << 20
    threads = _native_threads()
    decode = {"decode_threads": _native_decode_threads(),
              "decode_backlog_bytes": _backlog_mib() << 20}
    # Auto starts with an empty pool and grows based on chunk sizes.
    # Outside configured runs, use rust_fetch's default cap.
    # Keep client modes separate in the cache to preserve explicit caps.
    mib = _staging_mib()
    if mib is not None:
        staging, mode = {"staging_pool_bytes": mib << 20}, ("explicit", mib)
    elif _NATIVE_READERS["io_workers"]:
        staging, mode = {"staging_pool_bytes": 0}, ("auto",)
    else:
        staging, mode = {}, ("default",)
    # Keyed by the tuning too: a later run in this process with other
    # settings must not reuse a client built with the old ones.
    # And by auth: an anonymous corpus client must never serve a signed
    # output read, nor one set of keys another's.
    auth = _auth_kwargs(s3)
    slow = rust_fetch_slow_override()
    key = (region, conc, part, threads, tuple(decode.values()), mode, tuple(sorted(auth.items())),
           tuple(sorted(slow.items())))
    unsupported = None
    with _NATIVE_LOCK:
        if _NATIVE["pid"] != os.getpid():
            # A client inherited across fork() cannot be used in the child
            # (its runtime threads don't exist there; rust_fetch refuses and
            # leaks it on drop). Build fresh ones for this process.
            _NATIVE["orphans"].append(_NATIVE["clients"])
            _NATIVE["pid"], _NATIVE["clients"] = os.getpid(), {}
        client = _NATIVE["clients"].get(key)
        if client is None:
            try:
                client = rust_fetch.Client(region=region, concurrency=conc,
                                           part_size=part, threads=threads, **decode, **staging,
                                           **slow, **auth)
            except TypeError as e:
                # The decode kwargs come before the auth ones, so a build
                # without them names one of them here whatever else it lacks.
                if any(k in str(e) for k in decode):
                    raise RuntimeError(
                        "the installed rust_fetch predates the decode_threads / "
                        "decode_backlog_bytes settings; rebuild python/nova-bf/rust_io "
                        "(`make bf`), or set params.rust_fetch_dense, rust_fetch_sparse "
                        f"and rust_fetch_columns to false ({e})") from e
                if not auth:
                    raise
                # An older rust_fetch build without per-location auth: it would
                # sign with the env credentials, so it must not be used here.
                unsupported = e
            else:
                _NATIVE["clients"][key] = client
    if unsupported is not None:
        _warn_once("auth-unsupported", "the installed rust_fetch does not support "
                   "s3: auth settings (%s); reading those paths with pyarrow. "
                   "Rebuild python/nova-bf/rust_io (`make bf`)", unsupported)
        return None
    return client


def _is_s3(uri: str) -> bool:
    return uri.startswith("s3://")


def _fs_and_path(uri: str, s3=None) -> tuple[pafs.FileSystem, str]:
    if s3 is not None:
        if not _is_s3(uri):
            raise ValueError(f"an s3: auth block is set for {uri!r}, which is not an s3:// path")
        return _s3_fs_with_auth(uri, s3)
    if "://" in uri:
        return pafs.FileSystem.from_uri(uri)
    # bare local path (relative or absolute)
    return pafs.LocalFileSystem(), os.path.abspath(uri)


# S3FileSystem options that choose credentials. Everything else that
# from_uri resolved (region, endpoint from AWS_ENDPOINT_URL*, scheme, query
# options) is kept, so the filesystem differs from the default path ONLY in
# how requests are authenticated.
_S3_CREDENTIAL_OPTIONS = ("access_key", "secret_key", "session_token", "anonymous",
                          "role_arn", "session_name", "external_id", "load_frequency")


def _s3_fs_with_auth(uri: str, s3) -> tuple[pafs.FileSystem, str]:
    """An S3FileSystem for `uri` authenticated per `s3` (an S3AccessConfig).

    pyarrow's URI form has no anonymous/credential parameters, so parse the
    URI with pyarrow itself (identical root path, region, endpoint and query
    handling to the default path -- point ids must not change) and rebuild
    the filesystem from those resolved options with only the credentials
    replaced. from_uri's own region lookup is an unsigned request.
    """
    from urllib.parse import urlsplit

    parts = urlsplit(uri)
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"s3://{parts.hostname}/...: credentials in the URI conflict "
                         "with the s3: auth block; remove them from the path")
    base, root = pafs.FileSystem.from_uri(uri)
    # S3FileSystem pickles as (_reconstruct, (kwargs,)) where kwargs are its
    # full constructor options -- the supported way to copy one.
    opts = dict(base.__reduce__()[1][0])
    missing = [k for k in ("access_key", "secret_key", "anonymous", "region") if k not in opts]
    if missing:
        raise RuntimeError(f"unexpected pyarrow S3FileSystem options (missing {missing}); "
                           f"pyarrow {pa.__version__} is not supported for s3: auth blocks")
    for k in _S3_CREDENTIAL_OPTIONS:
        opts.pop(k, None)
    if s3.anonymous:
        opts["anonymous"] = True
    else:
        opts["access_key"] = s3.access_key_id.get_secret_value()
        opts["secret_key"] = s3.secret_access_key.get_secret_value()
        if s3.session_token is not None:
            opts["session_token"] = s3.session_token.get_secret_value()
    return pafs.S3FileSystem(**opts), root


class Store:
    """A Parquet root backed by local storage or S3.

    `s3` is the location's `S3AccessConfig` (None = default credential
    chain); it applies to pyarrow and the native reader alike.
    """

    def __init__(self, uri: str, ranged_get: bool = False,
                 ranged_get_concurrency: int | None = None, s3=None):
        self.uri = uri
        self.is_s3 = _is_s3(uri)
        self.ranged_get = ranged_get
        self.s3 = s3

        # Per-file GET concurrency; account for parallel file reads.
        self.ranged_get_concurrency = ranged_get_concurrency or _RANGED_GET_CONCURRENCY
        self.fs, self.root = _fs_and_path(uri, s3)

        # Enable native reads only for supported local/S3 configurations.
        # Match PyArrow's resolved S3 region.
        self._native_ok, self._native_region = False, None
        self._native_failed = False
        if self.is_s3:
            from urllib.parse import parse_qs, urlsplit

            q = parse_qs(urlsplit(uri).query)
            self._native_ok = set(q) <= {"region"} and not any(
                os.environ.get(k) for k in _ENDPOINT_ENV)
            self._native_region = getattr(self.fs, "region", None) or (
                q["region"][-1] if "region" in q else None)
        elif "://" not in uri or uri.startswith("file://"):
            self._native_ok = True

    def _loader_key(self, read_path: str) -> str:
        # The loader's id `filename` is the object key (s3, no bucket) or the
        # absolute path (local). pyarrow's s3 path includes the bucket as the
        # first segment, so strip it to match.
        return read_path.split("/", 1)[1] if self.is_s3 else read_path

    def list_parquets(self, subpath: str | None = None) -> list[ParquetFile]:
        """
        Every `*.parquet` under the root (or root/subpath), sorted.
        """
        base = f"{self.root.rstrip('/')}/{subpath}" if subpath else self.root
        try:
            info = self.fs.get_file_info(base)
        except OSError as head_err:
            # S3 answers a HEAD on `prefix` (no slash) with 403, not 404, when
            # access is granted only on `prefix/*` -- e.g. a public bucket
            # whose policy covers one folder. The listing may still be
            # allowed, so try it; if it finds nothing, the HEAD error was the
            # real answer.
            if not self.is_s3:
                raise
            try:
                entries = self.fs.get_file_info(pafs.FileSelector(base, recursive=True))
            except OSError:
                raise head_err from None
            if not entries:
                raise head_err
            info = None
        if info is None:
            pass
        elif info.type == pafs.FileType.File:
            entries = [info]
        elif info.type == pafs.FileType.NotFound:
            return []
        else:
            entries = self.fs.get_file_info(pafs.FileSelector(base, recursive=True))
        out = [
            ParquetFile(read_path=e.path, key=self._loader_key(e.path), size=e.size)
            for e in entries
            if e.type == pafs.FileType.File and e.path.endswith(".parquet")
        ]
        out.sort(key=lambda f: f.read_path)
        return out

    def read_schema(self, read_path: str) -> pa.Schema:
        """The file's schema, footer only — no column data.

        Used to record what dtype the vectors were STORED as (see
        `results.provenance`), which the loaders can't report because they
        upcast to float32 on the way in.
        """
        return pq.read_schema(read_path, filesystem=self.fs)

    def read_metadata(self, read_path: str) -> pq.FileMetaData:
        """The file's parquet footer (row counts, per-column value counts),
        footer only — no column data. Used to size multivector tiles from the
        corpus's token counts without reading any vectors."""
        return pq.read_metadata(read_path, filesystem=self.fs)

    def read_columns(self, read_path: str, columns: list[str] | None,
                     ranged: bool | None = None) -> pa.Table:
        """`columns` of one parquet file.

        `ranged` overrides the store's `ranged_get` for this one call; `None`
        (the default) uses the store setting.

        WHY THE OVERRIDE EXISTS. Both paths below project `columns`, so they
        return the same table -- they differ only in how the bytes arrive.
        Ranged-GET buffers the WHOLE file (`_ranged_download` allocates the
        file's full size) and then parses the wanted columns out of it, which
        is the right trade when the caller wants most of the file's bytes, as
        the vector scan does. It is the wrong trade for a narrow column: the
        `tiebreak='id'` startup pass wants one id column, ~180 KB of a ~4.3 GB
        pubmed shard, and buying all 4.3 GB to keep 0.004% of it cost 1055 s
        per rank and (at the default 32-way fan-out) ~137 GB of resident
        buffers, which OOM-killed all 16 ranks of a pubmed GT run on
        2026-09-22 before a single corpus vector was scored.

        Note what the ranged branch gates on: FILE size. That answers "is this
        file big?" when the question that decides the trade is "are we reading
        most of it?" -- so a caller reading one narrow column has to opt out
        here rather than rely on the size gate to do the right thing.
        """
        use_ranged = self.ranged_get if ranged is None else ranged
        if use_ranged:
            size = self.fs.get_file_info(read_path).size
            if size is not None and size >= _RANGED_GET_MIN_BYTES:
                return pq.read_table(
                    pa.BufferReader(self._ranged_download(read_path, size)),
                    columns=columns,
                )
        # Arrow-native read with column projection, parallel I/O, and decoding.
        # Faster for files with many row groups; use io_ranged_get for few row groups.
        return pq.read_table(read_path, filesystem=self.fs, columns=columns,
                             pre_buffer=True, use_threads=True)

    def read_dense(self, read_path: str, column: str,
                   size: int | None = None) -> np.ndarray | None:
        r = self.read_dense_versioned(read_path, column)
        return None if r is None else r[0]

    def same_version(self, read_path: str, etag: str | None) -> bool:
        """Check whether the object still matches the given EntityTag to prevent stale reads.

        Returns True if no ETag is provided, or False if verification fails.
        """
        if etag is None:
            return True
        if not _native_enter():
            return False  # shutting down: let pyarrow re-read, never call in
        try:
            client = _native_client(self._native_region, self.s3)
            if client is None:
                return False
            url = f"s3://{read_path}" if self.is_s3 else read_path
            try:
                return client.head(url)[1] == etag
            except Exception:
                return False
        finally:
            _native_exit()

    def read_dense_versioned(self, read_path: str, column: str, on_pinned=None,
                             landed=None, dest=None, finite_source: str | None = None):
        """Read a dense column as a contiguous array using the native reader.

            Returns (array, ETag), or None to fall back to PyArrow.
            Preserves bitwise equivalence; transport errors propagate.

            `on_pinned(etag)` runs after layout validation, before downloading,
            allowing concurrent reads pinned to the same object version.
            The native read may still fail or return None afterward.

            `landed` is raised once all column chunks have downloaded,
            allowing read-ahead before decoding completes.

            `dest(n_rows, dim, dtype)`, if given, returns the C-contiguous
            array to decode into (e.g. a view of a reused buffer); else a new
            one is allocated. It is called at most once, once the layout is
            known to be native-readable.

            `finite_source` (e.g. "corpus file X"), if given, has the reader
            check that every decoded value is finite as it decodes; a NaN/inf
            raises the same ValueError as `check_finite(arr, finite_source,
            column)`. Without it nothing is checked.
        """
        if self._native_failed:
            return None
        if not (self._native_ok and rust_fetch_dense_enabled()):
            if rust_fetch_dense_enabled() and not self._native_ok:
                _warn_once(f"store:{self.uri}", "native dense read: %s is not a "
                        "plain s3:// or local root, or an AWS_ENDPOINT_URL* override "
                        "is set; reading with pyarrow", self.uri)
            return None
        client = _native_client(self._native_region, self.s3)
        if client is None:
            return None
        import rust_fetch
        if finite_source is not None and not hasattr(rust_fetch, "NonFiniteValues"):
            # An older rust_fetch build that cannot check values as it decodes.
            # The pyarrow read is followed by the Python finite check, so the
            # check is never skipped.
            _warn_once("dense-finite-unsupported", "the installed rust_fetch cannot "
                       "check dense values for NaN/inf as it decodes; reading dense "
                       "columns with pyarrow. Rebuild python/nova-bf/rust_io (`make bf`)")
            return None

        url = f"s3://{read_path}" if self.is_s3 else read_path

        # Defer special fields and Hive-partitioned paths to PyArrow
        # to preserve dataset API semantics.
        if column.startswith("__") or any(
                "=" in seg for seg in read_path.split("/")[:-1]):
            return None
        if not _native_enter():
            return None  # Interpreter shutting down.
        try:
            got = self._read_dense_native(client, rust_fetch, read_path, url, column,
                                          on_pinned, landed, dest, finite_source)
        finally:
            _native_exit()
        if got is not None and len(got) == 3:
            # The reader found a NaN/inf; the array holds the whole file, so
            # the usual check names every bad row.
            arr, _etag, err = got
            check_finite(arr, finite_source, column)
            raise ValueError(f"{finite_source}: {err}")
        return got

    def _read_dense_native(self, client, rust_fetch, read_path, url, column, on_pinned=None,
                           landed=None, dest=None, finite_source=None):
        try:
            # Recheck object size and validate PyArrow schema compatibility.
            plan = client.dense_plan(url, column, None)
            try:
                schema = pq.read_schema(read_path, filesystem=self.fs)
                typ = schema.field(column).type
            except Exception as e:
                raise rust_fetch.UnsupportedLayout(f"pyarrow cannot read the schema: {e}") from e
            # pyarrow's dataset read (the fallback) refuses ANY duplicated
            # top-level name, even one that is not read -- refuse too.
            if len(set(schema.names)) != len(schema.names):
                raise rust_fetch.UnsupportedLayout("duplicate top-level field names")

            plain = (
                (pa.types.is_list(typ) or pa.types.is_large_list(typ)
                or (pa.types.is_fixed_size_list(typ)
                    # A 0-row file has no dim to compare, but pyarrow still
                    # refuses a negative ARROW:schema list size on read.
                    and typ.list_size >= 0
                    and (plan.n_rows == 0 or typ.list_size == plan.dim)))
                and not isinstance(typ, pa.ExtensionType)
                and typ.value_type == pa.from_numpy_dtype(np.dtype(plan.dtype))
            )
            if not plain:
                raise rust_fetch.UnsupportedLayout(f"pyarrow reads {column!r} as {typ}")
            if plan.n_rows == 0:
                return np.zeros((0, 0), dtype=np.float32), plan.etag

            in_flight = _env_int("NOVA_BF_RUST_FETCH_CHUNKS", _NATIVE_CFG["chunks"])
            cap = _staging_cap_bytes(plan.max_chunk_bytes, plan.num_row_groups, in_flight)
            if cap is not None:
                client.raise_staging_pool_bytes(cap)
            shape, dtype = (plan.n_rows, plan.dim), np.dtype(plan.dtype)
            out = np.empty(shape, dtype=dtype) if dest is None else dest(*shape, dtype)
            if out.shape != shape or out.dtype != dtype or not out.flags.c_contiguous:
                raise RuntimeError(f"dense read destination must be C-contiguous {dtype} "
                                   f"{shape}, got {out.dtype} {out.shape}")
            if on_pinned is not None:
                on_pinned(plan.etag)
            kw = {"landed": native_landed(landed)} if native_landed(landed) is not None else {}
            if finite_source is not None:
                kw["check_finite"] = True
            try:
                client.read_dense_into(plan, out.reshape(-1).view(np.uint8), in_flight, **kw)
            except rust_fetch.NonFiniteValues as e:
                return out, plan.etag, str(e).replace(url, "").lstrip(": ")
            return out, plan.etag

        except (ValueError, MemoryError, rust_fetch.CorruptParquet) as e:
            # Fall back for unsupported layouts, invalid sizes, or corrupt data.
            kind = type(e).__name__
            # Keyed by the reason without its numbers, as for sparse.
            reason = re.sub(r"(?<![A-Za-z_\d])\d+", "N", str(e).replace(url, ""))
            _warn_once(f"fallback:{kind}:{reason}", "native dense read "
                    "of %s fell back to pyarrow: %s: %s (further files with this "
                    "reason are not logged)", read_path, kind, _redact(e, self.s3))
            return None

        except FileNotFoundError:
            return None  # Let PyArrow report missing files.

        except OSError as e:
            if _INFLIGHT["closing"]:
                return None

            # Disable native reads after transport failure; use PyArrow thereafter.
            self._native_failed = True
            logger.warning("native dense transport failed on %s (%s); using pyarrow "
                        "for the rest of this run on %s", read_path, _redact(e, self.s3), self.uri)
            return None

    def read_sparse_versioned(self, read_path: str, column: str, etag: str | None = None,
                              landed=None):
        """Read a sparse column as CSR parts using the native reader.

        Returns ((row_offsets, indices, values), ETag), or None to fall back to
        PyArrow. The parts are identical to `sparse_to_coo_parts` on the
        PyArrow-read column. `etag` (another native read of this file): None
        unless the file is still that version, so columns of two versions are
        never paired. A transport error also returns None, and turns native
        reads off for the rest of the run on this store. `landed`: as
        `read_dense_versioned`'s.
        """
        if self._native_failed:
            return None
        if not (self._native_ok and rust_fetch_sparse_enabled()):
            if rust_fetch_sparse_enabled() and not self._native_ok:
                _warn_once(f"store-sparse:{self.uri}", "native sparse read: %s is not a "
                           "plain s3:// or local root, or an AWS_ENDPOINT_URL* override "
                           "is set; reading with pyarrow", self.uri)
            return None
        client = _native_client(self._native_region, self.s3)
        if client is None:
            return None
        if not (hasattr(client, "sparse_plan") and hasattr(client, "read_sparse_into")):
            # An older rust_fetch build without the sparse decoder.
            _warn_once("sparse-unsupported", "the installed rust_fetch has no native "
                       "sparse decoder; reading sparse columns with pyarrow. Rebuild "
                       "python/nova-bf/rust_io (`make bf`)")
            return None
        import rust_fetch

        url = f"s3://{read_path}" if self.is_s3 else read_path
        # Special fields and Hive-partitioned paths keep PyArrow's dataset
        # semantics, as for dense.
        if column.startswith("__") or any(
                "=" in seg for seg in read_path.split("/")[:-1]):
            return None
        if not _native_enter():
            return None  # Interpreter shutting down.
        try:
            return self._read_sparse_native(client, rust_fetch, read_path, url, column, etag,
                                            landed)
        finally:
            _native_exit()

    def _read_sparse_native(self, client, rust_fetch, read_path, url, column, etag,
                            landed=None):
        try:
            plan = client.sparse_plan(url, column, None)
            if etag is not None and plan.etag != etag:
                return None  # another version than the caller's other columns
            # The decoder reads the parquet schema; refuse a file whose Arrow
            # schema (what PyArrow decodes by) gives the column other types.
            try:
                schema = pq.read_schema(read_path, filesystem=self.fs)
                typ = schema.field(column).type
            except Exception as e:
                raise rust_fetch.UnsupportedLayout(f"pyarrow cannot read the schema: {e}") from e
            if len(set(schema.names)) != len(schema.names):
                raise rust_fetch.UnsupportedLayout("duplicate top-level field names")
            lists = (pa.types.is_list, pa.types.is_large_list)
            plain = (
                pa.types.is_struct(typ) and not isinstance(typ, pa.ExtensionType)
                and typ.get_field_index("indices") >= 0 and typ.get_field_index("values") >= 0
                and all(any(f(typ.field(n).type) for f in lists)
                        and not isinstance(typ.field(n).type, pa.ExtensionType)
                        for n in ("indices", "values"))
                and typ.field("indices").type.value_type == pa.from_numpy_dtype(
                    np.dtype(plan.index_dtype))
                and typ.field("values").type.value_type == pa.from_numpy_dtype(
                    np.dtype(plan.value_dtype))
            )
            if not plain:
                raise rust_fetch.UnsupportedLayout(f"pyarrow reads {column!r} as {typ}")
            if plan.n_rows == 0:
                # as sparse_to_coo_parts on an empty column
                return (np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.uint32),
                        np.zeros(0, dtype=np.float32)), plan.etag

            in_flight = _env_int("NOVA_BF_RUST_FETCH_CHUNKS", _NATIVE_CFG["chunks"])
            cap = _staging_cap_bytes(plan.max_chunk_bytes, plan.num_chunks, in_flight)
            if cap is not None:
                client.raise_staging_pool_bytes(cap)
            row_offsets = np.empty(plan.n_rows + 1, dtype=np.int64)
            # The decoder writes indices as their stored 32-bit pattern; a
            # narrower stored type is cast back to it below (sparse_to_coo_parts
            # keeps the stored width).
            wide = plan.index_dtype in ("int32", "uint32")
            indices = np.empty(plan.capacity, dtype=plan.index_dtype if wide else np.int32)
            values = np.empty(plan.capacity, dtype=plan.value_dtype)
            kw = {"landed": native_landed(landed)} if native_landed(landed) is not None else {}
            nnz, _, _, _ = client.read_sparse_into(
                plan, row_offsets, indices.view(np.uint8), values.view(np.uint8), in_flight,
                **kw)
            # Null rows and null lists decode as empty rows, as PyArrow's
            # struct field / list offsets give them.
            indices, values = indices[:nnz], values[:nnz]
            if not wide:
                indices = indices.astype(plan.index_dtype)
            return (row_offsets, indices, values.astype(np.float32, copy=False)), plan.etag

        except (ValueError, MemoryError, rust_fetch.CorruptParquet) as e:
            # Unsupported layouts, refused data (e.g. a row whose two lists
            # differ in length: PyArrow's read reports it) or corrupt pages.
            kind = type(e).__name__
            # Keyed by the reason without its numbers (row, sizes), so one
            # reason is logged once however many rows or files hit it.
            reason = re.sub(r"(?<![A-Za-z_\d])\d+", "N", str(e).replace(url, ""))
            _warn_once(f"fallback-sparse:{kind}:{reason}", "native sparse "
                       "read of %s fell back to pyarrow: %s: %s (further files with this "
                       "reason are not logged)", read_path, kind, _redact(e, self.s3))
            return None

        except FileNotFoundError:
            return None  # Let PyArrow report missing files.

        except OSError as e:
            if _INFLIGHT["closing"]:
                return None
            # Disable native reads after transport failure; use PyArrow thereafter.
            self._native_failed = True
            logger.warning("native sparse transport failed on %s (%s); using pyarrow "
                           "for the rest of this run on %s", read_path, _redact(e, self.s3), self.uri)
            return None

    def read_multivector_versioned(self, read_path: str, column: str, etag: str | None = None,
                                   on_pinned=None, landed=None):
        """Read a multivector column as `(doc_offsets, flat_tokens)` using the
        native reader.

        Returns ((doc_offsets, flat_tokens), ETag), or None to fall back to
        PyArrow. The parts are identical to `multivector_to_ragged` on the
        PyArrow-read column (float32 tokens, float16 widened). `etag`, if
        given (another native read of this file): None unless the file is
        still that version. A transport error also returns None, and turns
        native reads off for the rest of the run on this store. `on_pinned`
        and `landed`: as `read_dense_versioned`'s.
        """
        if self._native_failed:
            return None
        if not (self._native_ok and rust_fetch_multivector_enabled()):
            if rust_fetch_multivector_enabled() and not self._native_ok:
                _warn_once(f"store-multivector:{self.uri}", "native multivector read: %s is "
                           "not a plain s3:// or local root, or an AWS_ENDPOINT_URL* override "
                           "is set; reading with pyarrow", self.uri)
            return None
        client = _native_client(self._native_region, self.s3)
        if client is None:
            return None
        if not (hasattr(client, "multivector_plan") and hasattr(client, "read_multivector_into")):
            # An older rust_fetch build without the multivector decoder.
            _warn_once("multivector-unsupported", "the installed rust_fetch has no native "
                       "multivector decoder; reading multivector columns with pyarrow. "
                       "Rebuild python/nova-bf/rust_io (`make bf`)")
            return None
        import rust_fetch

        url = f"s3://{read_path}" if self.is_s3 else read_path
        # Special fields and Hive-partitioned paths keep PyArrow's dataset
        # semantics, as for dense.
        if column.startswith("__") or any(
                "=" in seg for seg in read_path.split("/")[:-1]):
            return None
        if not _native_enter():
            return None  # Interpreter shutting down.
        try:
            return self._read_multivector_native(client, rust_fetch, read_path, url, column,
                                                 etag, on_pinned, landed)
        finally:
            _native_exit()

    def _read_multivector_native(self, client, rust_fetch, read_path, url, column, etag,
                                 on_pinned=None, landed=None):
        try:
            plan = client.multivector_plan(url, column, None)
            if etag is not None and plan.etag != etag:
                return None  # another version than the caller's other columns
            # The decoder reads the parquet schema; refuse a file whose Arrow
            # schema (what PyArrow decodes by) gives the column other types.
            try:
                schema = pq.read_schema(read_path, filesystem=self.fs)
                typ = schema.field(column).type
            except Exception as e:
                raise rust_fetch.UnsupportedLayout(f"pyarrow cannot read the schema: {e}") from e
            if len(set(schema.names)) != len(schema.names):
                raise rust_fetch.UnsupportedLayout("duplicate top-level field names")
            lists = (pa.types.is_list, pa.types.is_large_list)
            # An inner fixed_size_list is refused: multivector_to_ragged
            # raises TypeError for it, and the fallback keeps that.
            plain = (
                any(f(typ) for f in lists) and not isinstance(typ, pa.ExtensionType)
                and any(f(typ.value_type) for f in lists)
                and not isinstance(typ.value_type, pa.ExtensionType)
                and typ.value_type.value_type == pa.from_numpy_dtype(np.dtype(plan.value_dtype))
            )
            if not plain:
                raise rust_fetch.UnsupportedLayout(f"pyarrow reads {column!r} as {typ}")
            if plan.n_rows == 0:
                # as multivector_to_ragged on an empty column
                return (np.zeros(1, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)), plan.etag

            in_flight = _env_int("NOVA_BF_RUST_FETCH_CHUNKS", _NATIVE_CFG["chunks"])
            cap = _staging_cap_bytes(plan.max_chunk_bytes, plan.num_chunks, in_flight)
            if cap is not None:
                client.raise_staging_pool_bytes(cap)
            doc_offsets = np.empty(plan.n_rows + 1, dtype=np.int64)
            # float16 tokens are widened in the decode (multivector_to_ragged
            # casts them to float32).
            values = np.empty(plan.value_bound, dtype=np.float32)
            if on_pinned is not None:
                on_pinned(plan.etag)
            kw = {"landed": native_landed(landed)} if native_landed(landed) is not None else {}
            n_tok, dim, _, _ = client.read_multivector_into(
                plan, doc_offsets, values.view(np.uint8), in_flight, True, **kw)
            # Null and empty documents decode as zero-token documents, as
            # multivector_to_ragged gives them.
            if n_tok == 0:
                flat = np.zeros((0, 0), dtype=np.float32)
            else:
                flat = values[:n_tok * dim].reshape(n_tok, dim)
            return (doc_offsets, flat), plan.etag

        except (ValueError, MemoryError, rust_fetch.CorruptParquet) as e:
            # Unsupported layouts, refused data (a null token, mixed token
            # widths: PyArrow's read reports or handles them) or corrupt pages.
            kind = type(e).__name__
            # Keyed by the reason without its numbers, as for sparse.
            reason = re.sub(r"(?<![A-Za-z_\d])\d+", "N", str(e).replace(url, ""))
            _warn_once(f"fallback-multivector:{kind}:{reason}", "native multivector "
                       "read of %s fell back to pyarrow: %s: %s (further files with this "
                       "reason are not logged)", read_path, kind, _redact(e, self.s3))
            return None

        except FileNotFoundError:
            return None  # Let PyArrow report missing files.

        except OSError as e:
            if _INFLIGHT["closing"]:
                return None
            # Disable native reads after transport failure; use PyArrow thereafter.
            self._native_failed = True
            logger.warning("native multivector transport failed on %s (%s); using pyarrow "
                           "for the rest of this run on %s", read_path, _redact(e, self.s3),
                           self.uri)
            return None

    def read_columns_fetched(self, read_path: str, columns: list[str],
                         etag: str | None = None, on_landed=None):
        """Fetch selected Parquet columns natively and decode with PyArrow.

        Returns (table, ETag), or None to fall back to standard reads.
        Uses version-pinned ranged GETs and lazily allocated buffers.
        `on_landed()`, if given, is called once the download is in, before
        the decode (not when the fetch declines or fails before that).
        """
        if self._native_failed or not (self._native_ok and rust_fetch_columns_enabled()):
            return None

        # Preserve PyArrow dataset semantics for special fields and partitions.
        if any(c.startswith("__") for c in columns) or any(
                "=" in seg for seg in read_path.split("/")[:-1]):
            return None
        client = _native_client(self._native_region, self.s3)
        if client is None:
            return None
        import rust_fetch

        url = f"s3://{read_path}" if self.is_s3 else read_path
        if not _native_enter():
            return None
        try:
            try:
                size, now = client.head(url)
                if etag is not None and now != etag:
                    return None
                pin = now
                got = _fetch_image(client, url, size, pin)
                if got is None:
                    return None
                image, have_from = got

                # Fetch requested column chunks after reading the footer.
                ranges = _column_ranges(image, size, columns, have_from)
                if ranges is None:
                    return None
                if ranges:
                    client.read_ranges_into(url, image, ranges, if_match=pin)
                if on_landed is not None:
                    on_landed()

            except (ValueError, MemoryError, rust_fetch.CorruptParquet) as e:
                kind = type(e).__name__
                _warn_once(f"fetch:{kind}:{str(e).replace(url, '')}", "native fetch of %s "
                        "fell back to pyarrow: %s: %s", read_path, kind, _redact(e, self.s3))
                return None
            except FileNotFoundError:
                return None
            except OSError as e:
                if _INFLIGHT["closing"]:
                    return None
                if "object changed" in str(e):
                    return None
                self._native_failed = True
                logger.warning("native fetch transport failed on %s (%s); using pyarrow "
                            "for the rest of this run on %s", read_path, _redact(e, self.s3), self.uri)
                return None

            buf = pa.py_buffer(image)
            try:
                table = pq.read_table(pa.BufferReader(buf), columns=columns, use_threads=True)
            except Exception:
                return None
            finally:
                # Retain buffers to avoid destruction on Arrow threads during shutdown.
                _FETCH_KEEPALIVE.append(buf)

            # Reclaim image pages when decoded data no longer references them.
            _release_image(image, table)
            return table, pin
        finally:
            _native_exit()

    def _ranged_download(self, read_path: str, size: int):
        """Download a file using concurrent byte-range reads on S3 or POSIX.

        Limits per-file concurrency using the shared fetch pool. Copies release
        the GIL; failed reads propagate after in-flight requests finish.
        Temporarily requires one file's size in host RAM.
        """
        data = np.empty(size, dtype=np.uint8)
        width = max(1, self.ranged_get_concurrency)
        pool = _fetch_pool()
        with self.fs.open_input_file(read_path) as f:
            def fetch(lo: int) -> None:
                hi = min(lo + _RANGED_GET_BYTES, size)
                _copy_range(data[lo:hi], f.read_at(hi - lo, lo))

            pending: set = set()
            try:
                for lo in range(0, size, _RANGED_GET_BYTES):
                    if len(pending) >= width:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fut in done:
                            fut.result()
                    pending.add(pool.submit(fetch, lo))
                done, pending = wait(pending)
                for fut in done:
                    fut.result()
            finally:
                wait(pending)
        return pa.py_buffer(data)

    def write(self, filename: str, table: pa.Table) -> str:
        """
        Write a table to root/filename (creating local parent dirs).
        """
        path = self._prepare_write(filename)
        with self.fs.open_output_stream(path) as sink:
            pq.write_table(table, sink, compression="snappy")
        return path

    def write_bytes(self, filename: str, data: bytes) -> str:
        """Write raw bytes to root/filename — the run manifest (see manifest.py).

        Same path/parent-dir handling as `write`, so a manifest lands beside the
        parquets it describes whether the root is local or s3://.
        """
        path = self._prepare_write(filename)
        with self.fs.open_output_stream(path) as sink:
            sink.write(data)
        return path

    def _prepare_write(self, filename: str) -> str:
        path = f"{self.root.rstrip('/')}/{filename}"
        if not self.is_s3:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        return path


def dense_to_2d(col) -> np.ndarray:
    """Convert an Arrow list column to a contiguous, NumPy-owned (n, dim) array.

    Validates uniform dimensions and non-null rows. Preserves float16/float32
    to avoid unnecessary CPU conversion and PCIe traffic; other types use
    float32. Copies release the GIL, avoiding GPU stalls from Arrow buffer
    cleanup. Float16 conversion to float32 occurs on the GPU.
    """
    chunks = list(col.chunks) if isinstance(col, pa.ChunkedArray) else [col]
    n = sum(len(c) for c in chunks)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    typ = chunks[0].type
    fixed = pa.types.is_fixed_size_list(typ)
    if not (fixed or pa.types.is_list(typ) or pa.types.is_large_list(typ)):
        raise TypeError(f"dense column must be a list of floats, got {typ}")
    parts: list[tuple[int, np.ndarray]] = []
    dim = typ.list_size if fixed else None
    for ch in chunks:
        if len(ch) == 0:
            continue
        if ch.null_count:
            raise ValueError(
                f"dense column has {ch.null_count} null row(s); every corpus "
                "and query row needs a vector"
            )
        if not fixed:
            # Uniform width, checked: O(rows), not O(values).
            lens = np.diff(ch.offsets.to_numpy(zero_copy_only=False))
            if dim is None:
                dim = int(lens[0])
            if not (lens == dim).all():
                raise ValueError(
                    f"dense column is ragged: list lengths {int(lens.min())}.."
                    f"{int(lens.max())}, a dense vector needs one width"
                )
        # `flatten` honours a sliced chunk's logical offset for both list kinds.
        parts.append((len(ch), ch.flatten().to_numpy(zero_copy_only=False)))
    src = parts[0][1].dtype
    dtype = src if src in (np.dtype(np.float16), np.dtype(np.float32)) else np.dtype(np.float32)
    out = np.empty((n, dim), dtype=dtype)
    r = 0
    for rows, flat in parts:
        if flat.size != rows * dim:
            raise ValueError(
                f"dense column chunk holds {flat.size} values for {rows} rows "
                f"of width {dim}"
            )
        np.copyto(out[r:r + rows], flat.reshape(rows, dim), casting="unsafe")
        r += rows
    return out


def _stitch_ragged_chunks(chunks: list) -> tuple[np.ndarray, np.ndarray]:
    """Decode each chunk on its own and concatenate — see `multivector_to_ragged`.

    Every chunk goes through the single-array path, so all of that path's
    validity/slice/shape handling applies per chunk. Only two things are joined
    here: the per-document token counts, re-prefix-summed into int64 offsets,
    and the float32 token matrix.

    A width disagreement between chunks is left to `np.concatenate` to reject.
    The decoder upstream guarantees a consistent token dimension, and this
    function does not know which FILE it is decoding — so it could only say
    "chunk 3 disagrees with chunk 0", which is no more useful than numpy
    naming the two shapes.
    """
    counts_parts: list[np.ndarray] = []
    mats: list[np.ndarray] = []
    dim = 0
    for chunk in chunks:
        off, flat = multivector_to_ragged(chunk)
        counts_parts.append(np.diff(off))
        if flat.shape[1] > 0:
            dim = flat.shape[1]
        mats.append(flat)
    counts = (np.concatenate(counts_parts) if counts_parts
              else np.zeros(0, dtype=np.int64))
    doc_offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    # A chunk of only null/empty docs decodes to a (0, 0) matrix whose zero
    # width would poison the concat, so drop the empties. `dim` is then used
    # only if EVERY chunk was empty, to keep the returned width meaningful.
    nonempty = [m for m in mats if m.shape[0] > 0]
    flat_tokens = (np.concatenate(nonempty, axis=0) if nonempty
                   else np.zeros((0, dim), dtype=np.float32))
    return doc_offsets, flat_tokens


def multivector_to_ragged(col: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    """A `list<list<float32>>` column (one doc = outer entry, one D-dim token
    vector = inner entry) → `(doc_offsets, flat_tokens)`.

    Same flatten-the-Arrow-buffer-once approach as `dense_to_2d`/
    `sparse_to_coo_parts` — no per-row/per-token Python. `doc_offsets` is
    length n+1 (token-index prefix sums; doc `i`'s tokens are rows
    `doc_offsets[i]:doc_offsets[i+1]` of `flat_tokens`), `flat_tokens` is the
    `(total_tokens, D)` float32 matrix of every token across every doc,
    concatenated in doc order. This is the exact ragged analog of CSR's
    `(row_offsets, values)`.

    A null outer entry (nova-embed's `on_empty_input="null"`) or a non-null
    but empty inner list both decode to a zero-width span (`doc_offsets[i] ==
    doc_offsets[i+1]`) — i.e. a zero-token doc, which the compute path treats
    as a non-candidate (`-inf`), the same way the sparse path treats a
    zero-overlap doc.

    Robustness (all O(1) / O(n_docs), so the hot corpus path is unaffected):
    - The validity bitmap, not the offsets, decides a null doc's token count.
      Arrow does NOT guarantee a null list slot has equal adjacent offsets, so
      trusting the offsets alone could count a null doc's stray physical span
      as real tokens (nova-embed writes zero-span nulls, so this only guards
      against arrays from other producers / some slice+concat paths).
    - Buffer offsets (outer/inner) are honored so a sliced Arrow array (logical
      offset != 0) decodes correctly rather than misaligning tokens to docs.
    - Wrong-shape input fails loudly: a dense `list<float32>` column, or token
      floats containing nulls (which would silently become NaN and poison
      scoring), raise a clear error instead of an obscure one downstream.

    The token width D is taken from the first token; per-token width variance
    is left to `reshape` to catch (an O(total_tokens) uniformity scan would tax
    the corpus path, and nova-embed emits a uniform width by construction).

    Chunks are decoded INDIVIDUALLY and stitched in numpy."""
    chunks = list(col.chunks) if isinstance(col, pa.ChunkedArray) else [col]
    if len(chunks) > 1:
        return _stitch_ragged_chunks(chunks)
    col = chunks[0] if chunks else col.combine_chunks()
    n = len(col)
    if n == 0:
        return np.zeros(1, dtype=np.int64), np.zeros((0, 0), dtype=np.float32)
    if not (pa.types.is_list(col.type) or pa.types.is_large_list(col.type)):
        raise TypeError(f"multivector column must be a list of token vectors, got {col.type}")
    inner = col.values  # child ListArray: one entry per token across all docs
    if not (pa.types.is_list(inner.type) or pa.types.is_large_list(inner.type)):
        raise TypeError(
            f"multivector column must nest list<float32> token vectors; inner type is "
            f"{inner.type} (a flat list<float32> is a DENSE vector — use vector_type=dense)"
        )
    outer_off = col.offsets.to_numpy(zero_copy_only=False).astype(np.int64)  # (n+1,), token indices
    lengths = np.diff(outer_off)  # physical span (token count) per doc
    interspersed = False
    if col.null_count:
        valid = np.asarray(col.is_valid())  # (n,) bool
        interspersed = not bool((lengths[~valid] == 0).all())  # a null slot carrying real tokens?
        lengths = np.where(valid, lengths, 0)  # a null doc is always zero-token
    doc_offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    if int(doc_offsets[-1]) == 0:
        # every doc null/empty — no tokens, so D is unknowable from the data
        return doc_offsets, np.zeros((0, 0), dtype=np.float32)
    if inner.values.null_count:  # O(1) when there's no validity bitmap (the norm)
        raise ValueError(
            "multivector token values contain nulls — a token vector must be fully "
            "populated float32 (a null would decode to NaN and poison scoring)"
        )
    inner_off = inner.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    tok_lo, tok_hi = int(outer_off[0]), int(outer_off[-1])
    dim = int(inner_off[tok_lo + 1] - inner_off[tok_lo])  # token width, from the first token
    val_lo, val_hi = int(inner_off[tok_lo]), int(inner_off[tok_hi])
    phys = inner.values.to_numpy(zero_copy_only=False)[val_lo:val_hi].reshape(tok_hi - tok_lo, dim)
    if interspersed:  # rare: drop the stray tokens a null slot physically carried
        phys = phys[np.repeat(valid, np.diff(outer_off))]
    return doc_offsets, np.ascontiguousarray(phys, dtype=np.float32)


def sparse_to_coo_parts(col: pa.ChunkedArray, source: str = "",
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A `struct<indices: list<uint32>, values: list<float32>>` column → CSR parts.

    Same flatten-the-Arrow-buffer-once approach as `dense_to_2d`: no per-row
    Python conversion. Returns `(row_offsets, indices, values)` — `row_offsets`
    is length n+1 (CSR `crow_indices`), `indices`/`values` are the flat,
    concatenated-across-rows nonzero entries (CSR `col_indices`/`values`).

    `indices` keeps the STORED integer width — never widened, never copied.
    `values` is float32: `copy=False` passes a float32-stored column straight
    through, and a float64-stored one is NARROWED here (scoring is float32
    throughout, so carrying float64 further would only cost bandwidth).

    It used to widen `indices` to int64 and re-`astype` `values`
    unconditionally, which on a fineweb corpus file (~220 M nonzeros)
    allocated 1.76 GB for the widening and copied 0.88 GB of float32 onto
    itself, in the reader thread, once per file. The int64 width was never
    needed: `_vocab_lookup` indexes its table with whatever integer dtype it
    is handed, and torch's CSR builder is fed the REMAPPED column ids
    (`compute._remap_sparse_file`), not these.

    Consequently callers must not assume a dtype. Everything downstream is
    dtype-agnostic on purpose: `_build_query_vocab` (`np.unique`),
    `_vocab_lookup` (LUT gather or `searchsorted`), `_zero_gate_file_ok`
    (comparisons), `_sparse_file_norms` (accumulates in float64 explicitly).

    `source` (a file name) only labels the error raised when a row's
    `indices` and `values` lists differ in length.
    """
    col = col.combine_chunks()
    n = len(col)
    if n == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float32)
    idx_list = col.field("indices")
    val_list = col.field("values")
    row_offsets = idx_list.offsets.to_numpy(zero_copy_only=False).astype(np.int64)
    indices = idx_list.values.to_numpy(zero_copy_only=False)
    values = val_list.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    # Row i's values are taken at `row_offsets`, i.e. the INDICES list's
    # offsets, so the two lists must have the same per-row lengths. One
    # vectorised comparison of the offset buffers (n + 1 ints, no copy of
    # the nonzeros); a mismatch used to surface as an IndexError deep in
    # scoring, or as silently misaligned weights.
    val_offsets = val_list.offsets.to_numpy(zero_copy_only=False)
    if not np.array_equal(row_offsets, val_offsets):
        _check_sparse_lengths(row_offsets, val_offsets.astype(np.int64), source)
        # Same per-row lengths, different physical base: re-base both onto 0.
        b_i, b_v = int(row_offsets[0]), int(val_offsets[0])
        indices = indices[b_i:int(row_offsets[-1])]
        values = values[b_v:int(val_offsets[-1])]
        row_offsets = row_offsets - b_i
    return row_offsets, indices, values


def _check_sparse_lengths(idx_offsets: np.ndarray, val_offsets: np.ndarray,
                          source: str) -> None:
    """Raise if any row's `indices` and `values` lists differ in length.

    Checked on EVERY row, null struct rows included: the values are located
    through the indices' offsets, so one mismatched row (even a null one
    whose children carry entries) shifts every later row's weights."""
    bad = np.diff(idx_offsets) != np.diff(val_offsets)
    rows = np.flatnonzero(bad)
    if not rows.size:
        return
    li, lv = np.diff(idx_offsets)[rows], np.diff(val_offsets)[rows]
    shown = ", ".join(f"row {int(r)}: {int(a)} indices vs {int(b)} values"
                      for r, a, b in zip(rows[:5], li[:5], lv[:5]))
    more = f" (and {rows.size - 5} more rows)" if rows.size > 5 else ""
    where = f"{source}: " if source else ""
    raise ValueError(
        f"{where}sparse vector column has {rows.size} row(s) whose `indices` and "
        f"`values` lists differ in length — {shown}{more}. Each index needs "
        "exactly one weight (row numbers count from 0 within this file); fix "
        "the writer that produced this file.")


# Elements per `check_finite` chunk: bounds its bool temporary at 4 MB, so the
# check never allocates a full-file mask (peak RSS on memory-tight nodes).
_FINITE_CHUNK_ELEMS = 4 << 20
_FINITE_SHOW_ROWS = 5


def _finite_step(arr: np.ndarray) -> int:
    width = int(np.prod(arr.shape[1:])) if arr.ndim > 1 else 1
    return max(1, _FINITE_CHUNK_ELEMS // max(1, width))


def _nonfinite_units(arr: np.ndarray, start: int = 0) -> np.ndarray:
    """Sorted indices (along axis 0) of `arr`'s units holding a NaN/inf, from
    unit `start` on, scanned chunk by chunk."""
    step = _finite_step(arr)
    out = []
    for u0 in range(start, arr.shape[0], step):
        ok = np.isfinite(arr[u0:u0 + step])
        if arr.ndim > 1:
            ok = ok.reshape(ok.shape[0], -1).all(axis=1)
        bad = np.flatnonzero(~ok)
        if bad.size:
            out.append(bad + u0)
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def check_finite(arr: np.ndarray, source: str, column: str,
                 row_offsets: np.ndarray | None = None) -> None:
    """Raise if a decoded vector array holds a NaN or an inf.

    `arr` is one file's decoded data: a `(rows, dim)` dense matrix, a flat
    `(tokens, dim)` multivector token matrix or a flat `(nnz,)` sparse value
    array. For the flat layouts `row_offsets` (length rows + 1, CSR style)
    maps each unit back to its file row, so the error names rows, not tokens
    or nonzeros. Integer arrays cannot hold either and are skipped.

    One pass over memory already decoded, in chunks of `_FINITE_CHUNK_ELEMS`
    elements (never a full-size temporary). Rows are located -- a second
    pass, from the first bad chunk on -- only once something is found."""
    if arr.size == 0 or not np.issubdtype(arr.dtype, np.floating):
        return
    if arr.dtype == np.float16 and arr.flags.c_contiguous:
        # numpy's float16 isfinite is ~17x slower than this (measured on a
        # FineWeb file: 23 ms vs 1.4 ms): a half is NaN/inf iff its five
        # exponent bits are all set, so AND them out into a reused uint16
        # buffer and take the max.
        flat = arr.reshape(-1).view(np.uint16)
        buf = np.empty(min(_FINITE_CHUNK_ELEMS, flat.size), np.uint16)
        for i in range(0, flat.size, _FINITE_CHUNK_ELEMS):
            c = flat[i:i + _FINITE_CHUNK_ELEMS]
            if np.bitwise_and(c, np.uint16(0x7C00), out=buf[:c.size]).max() == 0x7C00:
                break
        else:
            return
        first_bad = 0
    else:
        step = _finite_step(arr)
        first_bad = None
        for u0 in range(0, arr.shape[0], step):
            if not np.isfinite(arr[u0:u0 + step]).all():
                first_bad = u0
                break
        if first_bad is None:
            return
    units = _nonfinite_units(arr, first_bad)
    rows = units if row_offsets is None else np.unique(
        np.searchsorted(np.asarray(row_offsets), units, side="right") - 1)
    shown = ", ".join(str(int(r)) for r in rows[:_FINITE_SHOW_ROWS])
    more = f", ... ({rows.size} in total)" if rows.size > _FINITE_SHOW_ROWS else ""
    raise ValueError(
        f"{source}: column `{column}` has {rows.size} row(s) with NaN/inf vector "
        f"values (rows {shown}{more}; row numbers count from 0 within this file). "
        "NaN/inf vectors corrupt results; clean or drop these rows.")
