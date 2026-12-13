"""Reusable host buffers for remapped sparse corpus files.

The reader packs each file's CSR arrays into a shared buffer, page-locked
on CUDA. Slices transfer directly to the GPU without extra host copies.

The pool is enabled for unfiltered sparse searches.
NOVA_BF_NO_SPARSE_HOST_POOL disables pooling;
NOVA_BF_NO_SPARSE_PINNED disables page-locking.

CUDA events prevent buffer reuse until all recorded transfers complete.
The scan releases each buffer after enqueueing its last slice.

Unsupported files, compacted filtered batches, and files exceeding the
pool's memory capacity use the staging path instead. usage() reports
pool usage and fallback reasons.
"""

from __future__ import annotations

import atexit
import logging
import os
import threading

import numpy as np

logger = logging.getLogger(__name__)

# Each array starts on a cache-line boundary of the buffer.
_ARRAY_ALIGN = 64

_LOCK = threading.Lock()
_STATS: dict = {}
_OFF: list = []           # [reason] once the pool is switched off for the run
# The pool a finished scan left for the process's next one: [] or [(key, pool)].
_IDLE: list = []
_IDLE_LOCK = threading.Lock()


def close_idle() -> None:
    """Close the pool kept for the next scan, if any. Runs at exit; tests
    call it between tests."""
    with _IDLE_LOCK:
        held = _IDLE[:]
        _IDLE.clear()
    for _, pool in held:
        # Quiescent: no copy reads any of its buffers, so no device sync.
        pool.close()


atexit.register(close_idle)


def _forget_idle_in_child() -> None:
    # A forked child must neither reuse nor close the parent's buffers.
    global _IDLE_LOCK
    _IDLE_LOCK = threading.Lock()
    _IDLE.clear()


os.register_at_fork(after_in_child=_forget_idle_in_child)


def reset() -> None:
    with _LOCK:
        _STATS.clear()
        _STATS.update({"enabled": False, "files_pooled": 0, "files_direct": 0,
                       "files_fallback": 0,
                       "fallback_reasons": {}, "slices_pooled": 0,
                       "slices_staged": 0, "bytes_pooled": 0, "disabled": None,
                       "pool": None})
        _OFF.clear()


reset()


def usage() -> dict:
    """The run record: whether the pool was on, how many files and slices
    took each path, why files fell back, and the pool's own counters."""
    with _LOCK:
        out = dict(_STATS)
        out["fallback_reasons"] = dict(_STATS["fallback_reasons"])
        return out


def note_slice(pooled: bool) -> None:
    """Called by `SparseCorpusBatch.transfer` on the scan thread."""
    _STATS["slices_pooled" if pooled else "slices_staged"] += 1


def _fallback(reason: str) -> None:
    with _LOCK:
        _STATS["files_fallback"] += 1
        r = _STATS["fallback_reasons"]
        r[reason] = r.get(reason, 0) + 1


def _disable(reason: str) -> None:
    with _LOCK:
        first = not _OFF
        if first:
            _OFF.append(reason)
            _STATS["disabled"] = reason
    if first:
        logger.warning("sparse host pool is off for the rest of this scan: %s. "
                       "Sparse slices use the pinned staging copy from here on.", reason)


def pool_count(io_workers: int) -> int:
    """Buffers in the pool: one per file that can hold decoded sparse arrays
    at once, i.e. the window of files in flight plus the file being scored
    (the same count, for the same reason, as the dense pool). A reader then
    never waits for a buffer that only a later file could free."""
    return 2 * io_workers + 1


def make_pool(io_workers: int, device, wanted: bool, why_not: str | None = None):
    """The scan's sparse pool, or None when it is switched off
    (NOVA_BF_NO_SPARSE_HOST_POOL) or the scan cannot use it (`why_not`).
    Page-locked on a CUDA device unless NOVA_BF_NO_SPARSE_PINNED is set. The
    pool an earlier scan of this process left behind is reused when it was
    made for the same device and settings, so its buffers are not set up
    again."""
    from nova_bf.host_pool import DenseHostPool, poison_enabled

    reset()
    if os.environ.get("NOVA_BF_NO_SPARSE_HOST_POOL"):
        close_idle()
        _STATS["disabled"] = "NOVA_BF_NO_SPARSE_HOST_POOL"
        logger.info("sparse host pool: not used (NOVA_BF_NO_SPARSE_HOST_POOL)")
        return None
    if not wanted:
        # A pool kept from an earlier scan would only hold memory here.
        close_idle()
        _STATS["disabled"] = why_not or "not usable for this scan"
        logger.info("sparse host pool: not used (%s)", _STATS["disabled"])
        return None
    pinned = (str(device).startswith("cuda")
              and not os.environ.get("NOVA_BF_NO_SPARSE_PINNED"))
    key = (pinned, str(device), poison_enabled())
    count = pool_count(io_workers)
    with _IDLE_LOCK:
        held = _IDLE[:]
        _IDLE.clear()
    pool = None
    for old_key, old in held:
        if pool is None and old_key == key and not old.closed:
            try:
                old.begin_scan(count)
            except BaseException:
                old.close()
                raise
            pool = old
            logger.info("sparse host pool: reusing %d buffers (%.2f GiB) from an "
                        "earlier scan", pool.usage()["buffers"], pool.nbytes() / 2**30)
        else:
            old.close()
    if pool is None:
        cudart = None
        if pinned:
            import torch

            torch.cuda.init()
            cudart = torch.cuda.cudart()
        pool = DenseHostPool(count, cudart=cudart)
        logger.info("sparse host pool: on, up to %d %sbuffers (one per file in flight)",
                    pool.count, "page-locked " if pool.pinned else "")
    pool.sparse_key = key
    _STATS["enabled"] = True
    return pool


def finish_pool(pool, ok: bool = False, sync=None) -> None:
    """End a scan's use of the pool and record its counters. After a scan
    that ended normally the pool is kept for the process's next scan, once
    every copy that reads one of its buffers has run; otherwise it is closed
    after `sync` (a wait for the device), so no copy still reads a buffer
    when it is unregistered."""
    if pool is None:
        return
    kept = False
    try:
        _STATS["pool"] = pool.usage()
        if ok and pool.quiesce():
            _STATS["pool"] = pool.usage()
            with _IDLE_LOCK:
                displaced = _IDLE[:]
                _IDLE[:] = [(pool.sparse_key, pool)]
            kept = True
            for _, other in displaced:
                other.close()
    finally:
        if _STATS["pool"] is not None:
            _STATS["pool"]["kept_for_next_scan"] = kept
        if not kept:
            pool.close(sync=sync)
    st = usage()
    logger.info(
        "sparse host pool: %d files pooled (%.2f GiB of CSR arrays), %d fell back %s; "
        "%d slices from the pool, %d staged; %d buffers, %.2f GiB%s",
        st["files_pooled"], st["bytes_pooled"] / 2**30, st["files_fallback"],
        st["fallback_reasons"] or "", st["slices_pooled"], st["slices_staged"],
        st["pool"]["buffers"], st["pool"]["bytes"] / 2**30,
        "" if st["disabled"] is None else f" (switched off: {st['disabled']})")


def prepare_idle() -> None:
    """Bring the kept pool's buffers up to the largest file seen, so the
    next scan does not grow them. Called at the very end of a run, outside
    its timed sections. Any failure closes the pool."""
    with _IDLE_LOCK:
        held = _IDLE[:]
        _IDLE.clear()
    for key, pool in held:
        try:
            if pool.regrow_pending():
                pool.prepare_next_scan()
        except Exception as exc:  # noqa: BLE001 - the run's outputs are already written
            logger.warning("sparse host pool: could not ready it for the next scan "
                           "(%r); closing it", exc)
            pool.close()
            continue
        except BaseException:
            pool.close()
            raise
        with _IDLE_LOCK:
            displaced = pool if _IDLE else None
            if displaced is None:
                _IDLE.append((key, pool))
        if displaced is not None:
            displaced.close()


def _round(n: int) -> int:
    return -(-n // _ARRAY_ALIGN) * _ARRAY_ALIGN


def layout(n_rows: int, nnz: int, idx_dtype, val_dtype) -> tuple[int, int, int, int]:
    """Byte offsets of the offsets, column and value arrays in a buffer, and
    the total: `(o0, c0, v0, total)`. Offsets are stored in the column id
    type, the type a slice's row offsets have on the device."""
    idx_dtype, val_dtype = np.dtype(idx_dtype), np.dtype(val_dtype)
    o0 = 0
    c0 = _round(o0 + (n_rows + 1) * idx_dtype.itemsize)
    v0 = _round(c0 + nnz * idx_dtype.itemsize)
    return o0, c0, v0, max(_ARRAY_ALIGN, _round(v0 + nnz * val_dtype.itemsize))


def unsupported_reason(row_offsets: np.ndarray, indices: np.ndarray,
                       values: np.ndarray) -> str | None:
    """Why this file's arrays cannot live in a pool buffer, or None."""
    if indices.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
        return f"column id type {indices.dtype}"
    if values.dtype != np.dtype(np.float32):
        return f"value type {values.dtype}"
    nnz = int(len(indices))
    if len(values) != nnz or len(row_offsets) < 1:
        return "inconsistent arrays"
    if int(row_offsets[0]) != 0 or int(row_offsets[-1]) != nnz:
        return "row offsets do not span the arrays"
    if nnz > np.iinfo(indices.dtype).max:
        return "row offsets beyond the column id type"
    return None


def reserve(pool, n_rows: int, nnz_cap: int, idx_dtype=np.int32, val_dtype=np.float32):
    """Check a buffer out for a file whose CSR arrays the caller will write
    itself (reader thread): room for `n_rows + 1` offsets and up to `nnz_cap`
    column ids and values. Returns `(buffer, offsets, indices, values)`
    views, or None when the file must keep arrays of its own (the reason is
    counted). The caller reports the entries it wrote with `note_direct`,
    or releases the buffer."""
    from nova_bf.host_pool import HostPoolError

    if pool is None:
        return None
    if _OFF:
        _fallback("pool switched off")
        return None
    idx_dtype, val_dtype = np.dtype(idx_dtype), np.dtype(val_dtype)
    if nnz_cap > np.iinfo(idx_dtype).max:
        _fallback("row offsets beyond the column id type")
        return None
    o0, c0, v0, total = layout(n_rows, nnz_cap, idx_dtype, val_dtype)
    try:
        buf = pool.acquire(total)
    except HostPoolError as exc:
        _disable(str(exc))
        _fallback("pool switched off")
        return None
    except RuntimeError as exc:
        _fallback(f"pool unavailable: {exc}")
        return None
    try:
        raw = buf.array((total,), np.uint8)
        isz = idx_dtype.itemsize
        offs = raw[o0 : o0 + (n_rows + 1) * isz].view(idx_dtype)
        cols = raw[c0 : c0 + nnz_cap * isz].view(idx_dtype)
        vals = raw[v0 : v0 + nnz_cap * val_dtype.itemsize].view(val_dtype)
    except BaseException:
        buf.release()
        raise
    return buf, offs, cols, vals


def note_direct(n_rows: int, nnz: int, idx_dtype=np.int32, val_dtype=np.float32) -> None:
    """Count a file whose arrays were written straight into a `reserve`d
    buffer, once they are known good. Its bytes are the buffer layout's
    total for the file, the same measure `pack` counts."""
    total = layout(n_rows, nnz, idx_dtype, val_dtype)[3]
    with _LOCK:
        _STATS["files_pooled"] += 1
        _STATS["files_direct"] += 1
        _STATS["bytes_pooled"] += total


def pack(pool, row_offsets: np.ndarray, indices: np.ndarray, values: np.ndarray):
    """Place one remapped file's CSR arrays in a pool buffer (reader thread).

    Returns `(buffer, offsets, indices, values)`: the checked-out buffer and
    views of it holding the row offsets (in the column id type), the column
    ids and the values. Returns None when the file keeps its own arrays (the
    reason is counted); the caller then takes the staging path for it.

    May block while every buffer is out or still being read by the GPU. A
    buffer the host's memory cannot provide switches the pool off for the
    rest of the scan instead of failing it.
    """
    from nova_bf.host_pool import HostPoolError

    if pool is None:
        return None
    if _OFF:
        _fallback("pool switched off")
        return None
    why = unsupported_reason(row_offsets, indices, values)
    if why is not None:
        _fallback(why)
        return None
    n_rows, nnz = len(row_offsets) - 1, int(len(indices))
    o0, c0, v0, total = layout(n_rows, nnz, indices.dtype, values.dtype)
    try:
        buf = pool.acquire(total)
    except HostPoolError as exc:
        _disable(str(exc))
        _fallback("pool switched off")
        return None
    except RuntimeError as exc:
        # the pool was closed under this reader (the scan is ending)
        _fallback(f"pool unavailable: {exc}")
        return None
    try:
        raw = buf.array((total,), np.uint8)
        isz = indices.dtype.itemsize
        offs = raw[o0 : o0 + (n_rows + 1) * isz].view(indices.dtype)
        cols = raw[c0 : c0 + nnz * isz].view(indices.dtype)
        vals = raw[v0 : v0 + nnz * values.dtype.itemsize].view(values.dtype)
        # Offsets narrow to the column id type; `unsupported_reason` checked
        # that the largest one fits.
        np.copyto(offs, row_offsets, casting="unsafe")
        np.copyto(cols, indices, casting="no")
        np.copyto(vals, values, casting="no")
    except BaseException:
        buf.release()
        raise
    with _LOCK:
        _STATS["files_pooled"] += 1
        _STATS["bytes_pooled"] += total
    return buf, offs, cols, vals
