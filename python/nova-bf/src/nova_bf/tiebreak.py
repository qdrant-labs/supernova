"""Deterministic tie-breaking for top-K selection.

`torch.topk` does not define the order of exactly equal scores, so tied results
may vary with batching, tiling, worker count, or device. Each candidate is
therefore assigned a packed `int64` key:

    packed = score_order_key(score) * 2**32 + (0xFFFFFFFF - ordinal)

The high 32 bits preserve float32 score order; the low 32 bits contain the
inverted ordinal, so larger keys prefer higher scores and then lower ordinals.
`unpack_score` recovers the original non-NaN score exactly, except that `-0.0`
is normalized to `+0.0`.

ORDINALS
--------
Each row owned by a worker receives an ordinal in `[0, n_rows)`:

  ordinal   position in corpus order
  id        position in sorted-ID order

Ordinals are worker-local. Cross-worker ties are resolved during merge using
the full ID, or `hit_tie` for numeric IDs.

WHY RANK IDS
------------
IDs may not fit in the packed key, so `id` tie-breaking uses their rank in
sorted order. This preserves ID ordering while keeping the tie value within
32 bits.

REPRODUCIBILITY
---------------
Tie-breaking only resolves bit-for-bit equal scores. Changes to scoring
batching, tiling, or arithmetic may change a score by an ULP and therefore
change whether a tie exists. Pin the execution configuration when
bit-reproducible output is required.
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

logger = logging.getLogger(__name__)

# The ordinal field is the low 32 bits of the packed key.
U32 = 0xFFFFFFFF
_TWO32 = 1 << 32
# Mask of everything below the sign bit — flipping it is what reverses the
# negative floats' bit order into value order (see `score_order_key`).
_LOW31 = 0x7FFFFFFF
_INT64_MAX = (1 << 63) - 1

# Largest ordinal value, i.e. the LOWEST priority. Used for the initial `-inf`
# sentinel state, which every real candidate must outrank. Held back from real
# rows, so a worker may hold at most `U32` of them — see `MAX_ROWS_PER_WORKER`.
TIE_WORST = U32
MAX_ROWS_PER_WORKER = U32


def score_order_key(scores):
    """Convert float32 scores to int64 keys with the same numeric ordering.

    The float32 bit pattern is transformed so integer comparison matches float
    comparison: positive values keep their bit order, while negative values
    have their low 31 bits flipped.

    `-0.0` is normalized to `+0.0` so equal zeros are ordered by the tiebreak,
    not by their sign bit. The transform is performed in int32 and widened to
    int64 only at the end.

    The mapping is lossless for non-NaN scores, so the original float32 value
    can be recovered exactly.
    """
    import torch

    b = (scores + 0.0).view(torch.int32)
    return (b ^ ((b >> 31) & _LOW31)).to(torch.int64)


def _order_key_to_bits(key):
    """Inverse of `score_order_key`'s bit transform, on int32 keys."""
    import torch

    return torch.where(key >= 0, key, key ^ _LOW31)


def unpack_score(packed):
    """Inverse of `pack`'s high half: int64 key -> the exact float32 score.

    Exact because `score_order_key` is a bijection on bit patterns, with the
    single deliberate exception of `-0.0`, which comes back as `+0.0`.
    """
    import torch

    key = torch.div(packed, _TWO32, rounding_mode="floor").to(torch.int32)
    return _order_key_to_bits(key).view(torch.float32)


def pack(scores, ordinal, scale=None, cscale=None):
    """Pack float32 scores and ordinals into sortable int64 keys.

    Higher scores sort first; exact ties use lower ordinals. Scores occupy the
    high 32 bits and inverted ordinals the low 32 bits.
    """
    import torch

    # The ordering transform reinterprets each float32 score as an int32.
    if scores.dtype != torch.float32:
        raise TypeError(
            f"tie-break key needs float32 scores, got {scores.dtype}; the order "
            "transform reinterprets each score as an int32, so any other width "
            "silently reshapes the packed key. nova-bf upcasts every vector to "
            "float32 before scoring, so this means something upstream did not."
        )

    if cscale is not None:
        # Per-CORPUS-ROW (column) divide. Must run BEFORE the per-query divide:
        # the unfused path divides by the corpus norm inside `_scores` and by the
        # query norm here, and float division is not associative, so the order is
        # part of the result. Mirrors `_cutfill`'s HAS_CNRM branch.
        scores = scores / cscale[None, :]

    if scale is not None:
        # Apply the final per-query scaling before encoding score order.
        scores = scores / scale[:, None]

    key = score_order_key(scores)
    # Build the packed key in place; `score_order_key` already returned a copy.
    key *= _TWO32
    key += (U32 - ordinal)
    return key


def sentinel_key(shape, device):
    """The packed key for `(-inf, worst ordinal)` — the initial running top-K
    state, which every real candidate must outrank."""
    import torch

    neg_inf = torch.full(shape, float("-inf"), dtype=torch.float32, device=device)
    return pack(neg_inf, torch.tensor(TIE_WORST, dtype=torch.int64, device=device))


# Packed key for `(-inf, worst ordinal)`, kept as a Python int for module-level
# fills/comparisons without importing torch. Pinned to `sentinel_key` by test.
SENTINEL_KEY = -2139095041 << 32

# Fill value for a candidate that must lose every selection.
# It must be strictly below `SENTINEL_KEY`: using the sentinel itself can tie
# with under-filled state slots and let an arbitrary dead-cell id survive top-k.
# int64 min decodes to NaN, which the final `sc > -inf` validity check rejects.
NEUTRAL_KEY = -(1 << 63)


def live_rows(keys, thr):
    """Return rows containing any candidate that could enter the current top-K.

    A row is live when its best SCORE key is >= the threshold score key.
    Comparing score halves only is deliberately conservative: exact score ties
    remain live for ordinal tie-breaking, and an under-filled row whose state
    still holds a -inf sentinel stays live against any real candidate. The one
    exception is a negative NaN (0xFFC00000), whose order key sorts BELOW
    `SENTINEL_KEY` and so is dead even against a sentinel-only state — still
    correct, since a sub-sentinel key loses to the sentinel unpruned too.

    Dead rows are safe to prune because every candidate is strictly below the
    state's weakest key. Returns a uint8 0/1 vector.

    `thr` is validated HERE because the kernel gate rejects a malformed `thr`
    by declining, which lands on this path — where a wrong length would
    broadcast into a silently wrong mask instead of failing.
    """
    import torch

    if keys.ndim != 2:
        raise ValueError(f"live_rows expects 2-D keys, got {tuple(keys.shape)}")
    if not (
        thr.ndim == 1 and thr.numel() == keys.shape[0]
        and thr.dtype is torch.int64 and thr.device == keys.device
    ):
        raise ValueError(
            f"live_rows: thr must be int64, 1-D, length {keys.shape[0]}, on "
            f"{keys.device}; got dtype={thr.dtype} shape={tuple(thr.shape)} "
            f"device={thr.device}"
        )
    if keys.shape[1] == 0:
        # No candidates: nothing can displace anything, so no row is live.
        # `amax` raises on an empty reduction dim, where `cat` was a no-op.
        return torch.zeros(keys.shape[0], dtype=torch.uint8, device=keys.device)
    return ((keys.amax(dim=1) >> 32) >= (thr >> 32)).to(torch.uint8)


# Packed keys are int64, so the key alone is 2x the float32 score matrix. 
# Wide pre-top-K paths chunk rows to bound this transient.
# `PACK_TARGET_SLOTS` allows up to 2 GiB of packed-key output; eager packing 
# peaks at ~2x that (~4 GiB measured) due to its intermediate allocation.
PACK_TARGET_SLOTS = 1 << 28


def pack_topk(scores, ordinal, k, scale=None, thr=None, encoded=None,
              rank=None, cscale=None, lmask=None, bmask=None):
    """Top-k over packed (score, ordinal) keys.

    `encoded` maps column indices to payload values; `rank` optionally
    provides precomputed ordinal ranks for Triton.
    `lmask` and `bmask` exclude cells by treating their scores as -inf.

    The portable path chunks rows to limit memory usage. With `thr`,
    `live` identifies rows that may improve the running top-k. Dead rows
    have undefined Triton outputs, and live rows may contain NEUTRAL_KEY
    padding. These outputs are intended for merging.
    """
    import torch

    from nova_bf import topk_triton

    if bmask is not None and lmask is not None:
        raise ValueError("pack_topk takes a block-skip mask or a filter mask, not both")
    if topk_triton.available(scores, ordinal, k, scale, thr, encoded, cscale):
        # Use the optimized Triton path when available; fall back permanently if
        # compilation or launch fails.
        try:
            if bmask is not None and topk_triton.bmask_enabled():
                try:
                    return topk_triton.topk(scores, ordinal, k, scale, thr, encoded,
                                            rank=rank, cscale=cscale, bmask=bmask)
                except Exception as exc:
                    if _is_oom(exc):
                        raise
                    # The mask-reading variant failed: turn it off (not the
                    # plain kernel). Outputs are fresh tensors, nothing reused.
                    topk_triton.disable_bmask(
                        f"filter-mask top-k failed: {type(exc).__name__}: {exc}")
            if bmask is not None:
                if cscale is not None:
                    # Filling before the corpus divide is only the same for
                    # finite corpus norms, which the packed path does not
                    # check; the portable path below masks the keys instead.
                    raise _BmaskFallback()
                # No corpus divide: the -inf fill then the plain kernel is the
                # computation the filled (`nosync`) path makes.
                scores = scores.masked_fill(~bmask.unpack(), float("-inf"))
                bmask = None
            if lmask is not None:
                try:
                    return topk_triton.topk(scores, ordinal, k, scale, thr, encoded,
                                            rank=rank, cscale=cscale, lmask=lmask)
                except Exception as exc:
                    if _is_oom(exc):
                        raise
                    # The mask-aware variant failed (e.g. did not compile):
                    # turn off SKIPPING (not the Triton top-k), materialize the
                    # dead cells, and take the plain kernel below.
                    lmask.fail(f"masked top-k failed: {type(exc).__name__}: {exc}")
            return topk_triton.topk(scores, ordinal, k, scale, thr, encoded,
                                    rank=rank, cscale=cscale)
        except _BmaskFallback:
            pass
        except Exception as exc:
            if _is_oom(exc):
                # OOM does not indicate an unsupported kernel configuration.
                # Preserve the original error rather than permanently
                # disabling Triton.
                raise
            from nova_bf import merge_triton

            if not merge_triton.is_pre_enqueue(exc):
                # NOT a compile/launch failure, so `disable` is the wrong
                # response
                raise
            # Pre-enqueue failures leave outputs untouched; disable Triton and 
            # recompute through the portable path.
            topk_triton.disable(exc)

    if lmask is not None:
        lmask.materialize()      # the portable path reads every cell
    if bmask is not None:
        from nova_bf.pq_mask import mask_keys
    n_rows, n_cols = scores.shape
    chunk = max(1, min(n_rows, PACK_TARGET_SLOTS // max(1, n_cols)))
    if chunk >= n_rows:
        block = pack(scores, ordinal, scale, cscale)
        if bmask is not None:
            block = mask_keys(block, bmask.unpack(), ordinal, scale)
        keys, idx = torch.topk(block, k=k, dim=1, sorted=False)
        del block
    else:
        key_parts, idx_parts = [], []
        for r0 in range(0, n_rows, chunk):
            # `scale` is indexed by QUERY ROW, so it is sliced with the rows.
            # `cscale` is indexed by COLUMN and is passed WHOLE -- chunking here
            # is over rows, so slicing it too would misalign every chunk after
            # the first.
            block = pack(scores[r0 : r0 + chunk], ordinal,
                         None if scale is None else scale[r0 : r0 + chunk],
                         cscale)
            if bmask is not None:
                block = mask_keys(block, bmask.unpack(r0, r0 + chunk), ordinal,
                                  None if scale is None else scale[r0 : r0 + chunk])
            kp, ip = torch.topk(block, k=k, dim=1, sorted=False)
            del block
            key_parts.append(kp)
            idx_parts.append(ip)
        keys, idx = torch.cat(key_parts, dim=0), torch.cat(idx_parts, dim=0)
    # The slice max lives in its top-k, so deciding from `keys` is the same
    # decision the kernel makes from the full row.
    if encoded is not None:
        idx = encoded[idx]
    live = None if thr is None else live_rows(keys, thr)
    if live is not None and topk_triton._poisoning():
        # Poison dead rows on the portable path too, so tests catch consumers
        # that read outputs without first checking `live`.
        dead = live == 0
        if bool(dead.any()):
            keys = keys.clone()
            idx = idx.clone()
            keys[dead] = topk_triton.POISON_KEY
            idx[dead] = (topk_triton.POISON_ID if encoded is not None
                         else 0x7FFFFFFF)
    return keys, idx, live


class _BmaskFallback(Exception):
    """Internal: the filter-mask kernel failed; take the portable path."""


# --- id-order ordinals --------------------------------------------------------


# --- tiebreak='id' ranking: GPU fast path + CPU fallback ----------------------
# Fixed-width byte IDs are packed into big-endian uint64 lanes, preserving
# lexicographic order for GPU sorting. Variable-width IDs use the CPU path.
_MAX_FIXED_WIDTH = 64

# Testing shows that four parse threads performs best; additional 
# threads add contention.
_PARSE_WORKERS = 4
# Order-preserving unsigned->signed flip, as an int64 (== numpy's uint64 1<<63).
_INT64_SIGN = -(1 << 63)
# GPU permutations use signed int32 indices; larger ranks fall back to CPU.
_MAX_INT32_ROWS = 2**31 - 1

# Disable the GPU ordinal fast path.
_NO_GPU_ORDINALS = "NOVA_BF_NO_GPU_ORDINALS"


def _fixed_width(chunks: list) -> int | None:
    """The common byte width of every id, or None if they differ / are too wide.

    Reads OFFSETS only -- no character data is touched, so this is cheap even
    on a 15 GiB column.
    """
    W = None
    for c in chunks:
        if not (pa.types.is_string(c.type) or pa.types.is_large_string(c.type)):
            return None
        if len(c) == 0:
            continue
        dt = np.int32 if pa.types.is_string(c.type) else np.int64
        offs = np.frombuffer(c.buffers()[1], dtype=dt)[c.offset : c.offset + len(c) + 1]
        w = np.diff(offs)
        if w.min() != w.max():
            return None
        w0 = int(w[0])
        if W is None:
            W = w0
        elif W != w0:
            return None
    if W is None or W == 0 or W > _MAX_FIXED_WIDTH:
        return None
    return W


def _byte_rows(c, W: int) -> np.ndarray:
    """`(len(c), W)` uint8 VIEW of a fixed-width chunk's character data."""
    dt = np.int32 if pa.types.is_string(c.type) else np.int64
    offs = np.frombuffer(c.buffers()[1], dtype=dt)[c.offset : c.offset + len(c) + 1]
    data = np.frombuffer(c.buffers()[2], dtype=np.uint8)
    return data[int(offs[0]) : int(offs[-1])].reshape(len(c), W)


def _pack_lanes(chunks: list, W: int, total: int, workers: int) -> np.ndarray:
    """Pack fixed-width IDs into big-endian uint64 lanes.
    """
    from concurrent.futures import ThreadPoolExecutor

    nlanes = (W + 7) // 8
    lanes = np.zeros((total, nlanes), dtype=np.uint64)
    starts, off = [], 0
    for c in chunks:
        starts.append(off)
        off += len(c)

    # Each uint64 lane represents 8 ID bytes in big-endian order. Copy the bytes
    # directly into the lane buffer; the zero-initialized tail provides the 
    # required right padding.
    raw = lanes.view(np.uint8).reshape(total, nlanes * 8)

    def fill(i_c):
        i, c = i_c
        if len(c) == 0:
            return
        o = starts[i]
        raw[o : o + len(c), :W] = _byte_rows(c, W)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        list(pool.map(fill, enumerate(chunks)))
    if sys.byteorder == "little":
        # Convert the copied bytes to big-endian numeric lane order in place.
        # An allocating conversion would duplicate this potentially large array.
        lanes.byteswap(inplace=True)
    return lanes

def _lanes_on_device(chunks: list, W: int, total: int, dev):
    """Build `(total, nlanes)` int64 sort keys directly on `dev`.

    Produces the same big-endian, zero-padded, sign-flipped lane representation
    as `_pack_lanes`, without materializing the packed lanes on the host.
    """
    import torch

    nlanes = (W + 7) // 8

    # Zero initialization supplies the required right padding.
    raw = torch.zeros((total, nlanes * 8), dtype=torch.uint8, device=dev)

    off = 0
    for c in chunks:
        n = len(c)
        if n:
            # Arrow character buffers need an owned writable copy for Torch.
            host = torch.from_numpy(_byte_rows(c, W).copy())
            raw[off : off + n, :W] = host.to(dev, non_blocking=True)
        off += n

    # Reverse each 8-byte group into big-endian numeric lane order.
    lanes = (
        raw.view(total, nlanes, 8)
        .flip(-1)
        .contiguous()
        .view(torch.int64)
        .squeeze(-1)
    )
    del raw

    # Preserve unsigned ordering in signed int64.
    return lanes ^ _INT64_SIGN


def _gpu_perm_from_lanes(lanes) -> "np.ndarray":
    """Return the lexicographic permutation of device-resident ID lanes.

    Stable sorts are applied from least- to most-significant lane, and constant
    lanes are skipped because they cannot affect the ordering.
    """
    import torch

    total, nlanes = lanes.shape

    # int32 indices reduce permutation memory and are supported by index_select.
    perm = torch.arange(total, dtype=torch.int32, device=lanes.device)

    for j in range(nlanes - 1, -1, -1):
        col = lanes[:, j].contiguous()

        # A stable sort by a constant lane is a no-op.
        if bool((col == col[0]).all()):
            continue

        key = torch.index_select(col, 0, perm)
        del col

        idx = torch.argsort(key, stable=True)
        del key

        perm = torch.index_select(perm, 0, idx.to(torch.int32))
        del idx

    out = perm.cpu().numpy()
    del perm
    return out

def ids_from_lanes(lanes, W: int) -> pa.Array:
    """Convert fixed-width ID lanes back to an Arrow `large_string` array.

    This reverses the sign flip and byte order used by `_lanes_on_device`,
    then removes right-padding to recover the original W-byte IDs.
    """
    import torch

    n, nlanes = lanes.shape

    if n == 0:
        # Avoid invalid uint8 views for empty single-lane tensors.
        return pa.Array.from_buffers(
            pa.large_string(),
            0,
            [
                None,
                pa.py_buffer(np.zeros(1, dtype=np.int64)),
                pa.py_buffer(b""),
            ],
        )

    raw = (
        (lanes ^ _INT64_SIGN)
        .view(torch.uint8)
        .view(n, nlanes, 8)
        .flip(-1)
        .reshape(n, nlanes * 8)[:, :W]
        .contiguous()
    )

    # Wrap the contiguous NumPy buffer directly to avoid another full copy.
    data = raw.cpu().numpy().reshape(-1)
    offsets = np.arange(n + 1, dtype=np.int64) * W

    return pa.Array.from_buffers(
        pa.large_string(),
        n,
        [
            None,
            pa.py_buffer(offsets),
            pa.py_buffer(data),
        ],
    )


def _is_oom(exc: BaseException) -> bool:
    """Return whether `exc` represents an out-of-memory condition.

    The shared matcher handles both typed allocator errors and message-only
    CUDA/library OOM failures.
    """
    from .twopass import is_oom

    return is_oom(exc)


def _gpu_ready() -> bool:
    """Whether GPU ranking is available before allocating packed lanes.
    """
    import os

    if os.environ.get(_NO_GPU_ORDINALS):
        logger.debug("tiebreak='id': GPU ranking disabled by %s", _NO_GPU_ORDINALS)
        return False
    want = os.environ.get("NOVA_BF_DEVICE", "").strip().lower()
    if want and want != "cuda":
        logger.debug("tiebreak='id': NOVA_BF_DEVICE=%r, ranking on CPU", want)
        return False
    try:
        import torch
    except Exception as exc:
        # NOT just ImportError: a broken CUDA runtime raises OSError
        # ("libcudart.so.12: cannot open shared object file") out of a function
        # whose whole job is to answer "can we use the GPU".
        logger.debug("tiebreak='id': torch unusable (%s), ranking on CPU", exc)
        return False
    if not torch.cuda.is_available():
        logger.debug("tiebreak='id': no CUDA device, ranking on CPU")
        return False
    return True


def _host_can_pack(total: int, nlanes: int) -> bool:
    """Whether the packed-lane array plausibly fits in host RAM.

    Best-effort and deliberately permissive: unreadable `/proc` means proceed.
    Requires 1.5x headroom because packing also reads the id buffers.
    """
    need = total * nlanes * 8
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
            else:
                return True
    except OSError:
        return True
    if avail >= need * 3 // 2:
        return True
    logger.info("tiebreak='id': packing %d lanes for %s rows needs ~%.1f GiB "
                "of host RAM but only %.1f GiB is available; ranking on CPU",
                nlanes, f"{total:,}", need / 2**30, avail / 2**30)
    return False


def _gpu_mode(total: int) -> int | None:
    """64, 32, or None — which key width fits, decided before any packing.
    """
    import torch

    # GPU permutations use int32 indices; fall back before they would overflow.
    if total > _MAX_INT32_ROWS:
        logger.info("tiebreak='id': %s rows exceeds the int32 permutation "
                    "limit, ranking on CPU", f"{total:,}")
        return None
    try:
        free, _ = torch.cuda.mem_get_info()
    except Exception:
        return None
    # Include PyTorch's reclaimable CUDA cache in the available-memory estimate.
    free += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    need64, need32 = total * 8 * 7, total * 8 * 6
    if free >= need64:
        return 64
    if free >= need32:
        logger.info("tiebreak='id': %.1f GiB free is under the %.1f GiB the "
                    "int64 keys need; ranking with int32 key halves",
                    free / 2**30, need64 / 2**30)
        return 32
    logger.info("tiebreak='id': %.1f GiB free is under the %.1f GiB the "
                "narrow GPU mode needs; ranking on CPU",
                free / 2**30, need32 / 2**30)
    return None


def _gpu_perm(lanes: np.ndarray, mode: int) -> np.ndarray | None:
    """Argsort the packed lanes on the GPU, or None if the sort failed.
    """
    import torch

    total, nlanes = lanes.shape
    try:
        dev = torch.device("cuda")
        SIGN = np.uint64(1 << 63)
        # int32 permutation: MAX_ROWS_PER_WORKER caps `total` below 2^32, and
        # `index_select` accepts int32 indices where `[]` would force int64.
        # Worth 1.17 GiB and ~7% off the sort, measured.
        perm = torch.arange(total, dtype=torch.int32, device=dev)
        SIGN32 = np.uint32(1 << 31)

        def _key_columns(j: int):
            """Key column(s) for lane `j`, least significant first.

            One int64 column in 64-bit mode; in 32-bit mode the lane's LOW half
            then its HIGH half, which a stable LSD pass-pair orders identically
            (verified: both modes return the same permutation).
            """
            u = lanes[:, j]
            if mode == 64:
                yield (u ^ SIGN).view(np.int64)
            else:
                for shift in (np.uint64(0), np.uint64(32)):
                    half = ((u >> shift) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
                    yield (half ^ SIGN32).view(np.int32)

        for j in range(nlanes - 1, -1, -1):
            for col in _key_columns(j):
                staged = torch.from_numpy(col).to(dev, non_blocking=True)
                key = torch.index_select(staged, 0, perm)
                del staged             # the ungathered lane is dead here
                idx = torch.argsort(key, stable=True)
                del key
                new_perm = torch.index_select(perm, 0, idx.to(torch.int32))
                del idx, perm
                perm = new_perm
                torch.cuda.empty_cache()   # per PASS: the allocator otherwise
                                           # retains every pass's freed blocks
        out = perm.cpu().numpy()
        del perm
        torch.cuda.empty_cache()
        return out
    except Exception as exc:
        if _is_oom(exc):
            # Host or device OOM can both recover here; earlier temporary buffers
            # have already been released before the CPU fallback runs.
            logger.warning("tiebreak='id': GPU ranking out of memory "
                           "(%s); ranking on CPU instead", exc)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            return None
        # Anything else is a BUG or a sticky device-side assert.
        logger.exception("tiebreak='id': GPU ranking failed")
        raise


def build_ordinals(id_arrays: list) -> list[np.ndarray]:
    """Build per-file uint32 ordinals for `tiebreak='id'`.

    IDs from all files owned by the worker are ranked together in ascending ID
    order. Equal IDs are ordered by their original corpus position, giving each
    row a deterministic total order.

    The returned list matches `id_arrays`, with one ordinal array per file.
    Null IDs are rejected because they cannot be ordered consistently across
    local selection and final merge.
    """
    # Save per-file lengths before flattening so ordinals can be split back later.
    lengths = [len(a) for a in id_arrays]
    # Keep the original chunks: `combine_chunks()` copies ID data, while the sort
    # below already accepts a `ChunkedArray`.
    chunks: list = []
    for a in id_arrays:
        if isinstance(a, pa.ChunkedArray):
            chunks.extend(c for c in a.chunks if len(c))
        else:
            chunks.append(a)
    arrays = chunks
    total = sum(lengths)
    if total == 0:
        # One array per input FILE, not per chunk — `arrays` is the flattened
        # chunk list and is empty here, while the caller zips this result
        # against its file list.
        return [np.zeros(0, dtype=np.uint32) for _ in lengths]
    if total > MAX_ROWS_PER_WORKER:
        raise RuntimeError(
            f"this worker's corpus slice is {total:,} rows, above the "
            f"{MAX_ROWS_PER_WORKER:,} that fit the 32-bit tie-break field. Ties "
            "would stop being deterministic. Split the work further with a "
            "larger `--num-jobs`."
        )

    # Keep IDs chunked: `concat_arrays` copies all ID data and can overflow the
    # 2 GiB offset limit of `string`/`binary`. `sort_indices` preserves ordering
    # across chunks, so wrapping avoids both the copy and the offset limit.
    combined = arrays[0] if len(arrays) == 1 else pa.chunked_array(arrays)
    if combined.null_count:
        raise ValueError(
            f"params.tiebreak='id': the id column has {combined.null_count:,} null "
            "value(s) in this worker's files, which have no ordering position and "
            "no distinct identity in the output (every one reports the hit id "
            "'None'). Fill or drop those rows, or use params.tiebreak='ordinal', "
            "which orders by corpus position and needs no id column."
        )
    # FAST PATH: fixed-width ids sort as integers on the GPU (see above).
    perm = None
    # `_gpu_ready()` FIRST: `_fixed_width` walks every chunk's offsets and
    # allocates a `diff` per chunk, so asking it on a machine pinned to `cpu`
    # is work thrown away.
    if _gpu_ready():
        W = _fixed_width(arrays)
        if W is not None:
            nlanes = (W + 7) // 8
            mode = _gpu_mode(total)
            # Prefer device-built lanes in 64-bit mode to avoid host packing.
            # Mode 32 is already memory-constrained, so use the host path instead.
            # Device OOM falls back to host packing.
            if mode == 64:
                try:
                    import torch
                    lanes_d = _lanes_on_device(arrays, W, total,
                                               torch.device("cuda"))
                    try:
                        perm = _gpu_perm_from_lanes(lanes_d)
                    finally:
                        del lanes_d
                except Exception as exc:
                    if not _is_oom(exc):
                        raise
                    logger.warning(
                        "tiebreak='id': building lanes on the device ran out "
                        "of memory (%s); packing on the host instead", exc)
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
            if mode is not None and not _host_can_pack(total, nlanes):
                mode = None
            if perm is None and mode is not None:
                lanes = _pack_lanes(arrays, W, total, _PARSE_WORKERS)
                # Re-check AFTER packing.
                again = _gpu_mode(total)
                try:
                    if again is None:
                        logger.info("tiebreak='id': device memory was taken "
                                    "while packing; ranking on CPU")
                    elif again != mode:
                        logger.info("tiebreak='id': device memory changed "
                                    "while packing (mode %d -> %d); ranking "
                                    "with the %s key", mode, again,
                                    "narrower" if again < mode else "wider")
                        perm = _gpu_perm(lanes, again)
                    else:
                        perm = _gpu_perm(lanes, mode)
                finally:
                    del lanes
    if perm is not None:
        ordinals = np.empty(total, dtype=np.uint32)
        ordinals[perm] = np.arange(total, dtype=np.uint32)
        out, off = [], 0
        for n in lengths:            # per FILE, not per chunk
            out.append(ordinals[off : off + n])
            off += n
        return out

    # FALLBACK: Arrow's string sort. Correct for any id column, just slower.
    table = pa.table({
        "id": combined,
        "pos": pa.array(np.arange(total, dtype=np.int64)),
    })
    # Nulls land at the end by default, which is the placement we want and the
    # one `id_order_scalar` matches; passing `null_placement` explicitly is
    # deprecated as of pyarrow 25 in favour of per-sort-key placement, so the
    # default is relied on and pinned by a test instead.
    perm = np.asarray(
        pc.sort_indices(
            table, sort_keys=[("id", "ascending"), ("pos", "ascending")]
        )
    )
    ordinals = np.empty(total, dtype=np.uint32)
    # Invert the permutation: `perm[i]` is where the i-th smallest id lives, so
    # scattering `arange` through it answers the question we actually want —
    # what position in sorted order does the id at row j hold? One O(n) scatter,
    # no comparisons and no hash map.
    ordinals[perm] = np.arange(total, dtype=np.uint32)

    out, off = [], 0
    for n in lengths:
        out.append(ordinals[off : off + n])
        off += n
    return out


def id_order_array(values, unsigned: bool):
    """Vectorized `id_order_scalar`.

    Used on the n_q*k decode hot path to avoid per-hit Python calls. The scalar
    rule remains authoritative; tests pin this implementation to it.

    Nulls sort last. Unsigned IDs flip the high bit, mapping uint64 to int64
    while preserving unsigned order.
    """
    import numpy as np
    import pyarrow as pa

    # Fill nulls in Arrow: converting nullable uint64 through NumPy can route
    # through float64 and lose precision. The filled values are masked below.
    nulls = np.asarray(values.is_null()) if values.null_count else None
    filled = values.fill_null(0) if values.null_count else values
    if unsigned:
        u = np.asarray(filled.cast(pa.uint64()).to_numpy(zero_copy_only=False),
                       dtype=np.uint64)
        out = (u ^ np.uint64(1 << 63)).astype(np.int64)
    else:
        out = np.asarray(filled.cast(pa.int64()).to_numpy(zero_copy_only=False),
                         dtype=np.int64).copy()
    if nulls is not None:
        out[nulls] = np.int64(_INT64_MAX)
    return pa.array(out, type=pa.int64())


def id_order_scalar(v, unsigned: bool) -> int:
    """The int64 whose ascending order DEFINES `tiebreak='id'` for one id.

    `merge` reduces across workers and must apply the identical rule a worker
    applied within one, but a worker's ordinal is worker-local and meaningless
    outside it. For a STRING id column `merge` compares `hit_ids` directly; for
    a NUMERIC one it cannot, because `hit_ids` arrive already stringified —
    where `"10"` precedes `"9"` — so the numeric order has to travel alongside
    them as this ordinate rather than be re-derived from the text.

    A null sorts last, the same end `build_ordinals` puts it at. Unsigned
    values are shifted, not wrapped, so the whole `uint64` range maps onto
    `int64` in order.
    """
    if v is None:
        return _INT64_MAX
    v = int(v)
    return v - (1 << 63) if unsigned else v
