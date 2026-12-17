"""Triton top-K with an integrated deterministic tie-break.

The portable implementation encodes each `(score, tiebreak)` pair into an
int64 key before calling `torch.topk`. This kernel instead applies the
tie-break directly during selection, avoiding the expanded int64 matrix.

Each Triton program processes one query row:

1. Find the k-th largest score key (`cut`) using a 32-bit MSB-first descent.
2. Keep all scores above `cut`.
3. For scores tied at `cut`, select the remaining `need` entries with the
   smallest tiebreak ordinals.

The same selection supports both tie-break modes:

* `ordinal`: the ordinal is the column position.
* `id`: the ordinal is the rank induced by sorted IDs.

This produces the same deterministic top-K ordering as the portable packed-key
path while reducing its compute and memory overhead.

Scope: this kernel is used only for the pre-top-K stage, where one ordinal
vector is shared across each query row. It is not valid for `_merge_topk`,
which maintains per-cell ordinals and sentinel values. `available()` and the
wrapper assertions enforce this restriction.
"""


from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_UNAVAILABLE: str | None = None


def _load():
    """Import triton lazily; returns (triton, tl) or raises."""
    import triton
    import triton.language as tl

    return triton, tl


try:
    _triton, _tl = _load()

    @_triton.jit
    def _cutfill(S, NRM, CNRM, RANK, ORD, ENC, OUTK, OUTI, THR, LIVE, stride_s, n_cols, k,
                 BLOCK: _tl.constexpr, RBITS: _tl.constexpr,
                 HAS_NRM: _tl.constexpr, HAS_CNRM: _tl.constexpr,
                 HAS_THR: _tl.constexpr, HAS_ENC: _tl.constexpr,
                 HAS_SEL: _tl.constexpr, HAS_LM: _tl.constexpr = False,
                 LSUB: _tl.constexpr = 1, LMASK=None, ROWANY=None, n_sub_l=1,
                 HAS_BM: _tl.constexpr = False, BM=None, bm_stride=0):
        # LMASK / ROWANY / n_sub_l / HAS_LM / LSUB: sparse block skipping.
        # BM / bm_stride / HAS_BM: packed per-query filter masks, with one
        # bit per cell (MSB-first). A clear bit excludes the cell.
        row = _tl.program_id(0)
        offs = _tl.arange(0, BLOCK)
        m = offs < n_cols

        if HAS_LM:
            # Sparse block skip (`sparse_block_skip`, requires HAS_THR): lanes of
            # sub-blocks the bound proved dead were never written; they load as
            # -inf, exactly the value an unelided skip kernel stores there, so
            # every later step sees the same row. A row with no live sub-block
            # issues no score load at all (and is then dead below: thr > -inf
            # whenever anything was proven dead).
            # Explicit booleans throughout (an int8 flag never feeds a mask
            # directly; triton 3.9's interpreter rejects that). The row flag is
            # compared on a full-width tensor rather than compared as a scalar
            # and broadcast: under 3.9's interpreter `m & broadcast(scalar
            # bool)` comes out int32-typed, which a load's mask also rejects.
            ra_live = (_tl.zeros([BLOCK], dtype=_tl.int8)
                       + _tl.load(ROWANY + row)) != 0
            lm = m & (_tl.load(LMASK + row * n_sub_l + offs // LSUB,
                               mask=m & ra_live, other=0) != 0)
            s = _tl.load(S + row * stride_s + offs, mask=lm, other=float("-inf"))
        elif HAS_BM:
            # Excluded cells are never read: they load as -inf, the value a
            # -inf fill of the score matrix would give them here.
            bm_byte = _tl.load(BM + row * bm_stride + (offs >> 3), mask=m,
                               other=0).to(_tl.int32)
            bm_keep = m & (((bm_byte >> (7 - (offs & 7))) & 1) != 0)
            s = _tl.load(S + row * stride_s + offs, mask=bm_keep, other=float("-inf"))
        else:
            s = _tl.load(S + row * stride_s + offs, mask=m, other=float("-inf"))
        if HAS_CNRM:
            # Fuse cosine's per-CORPUS-ROW norm divide into the score load.
            #
            # ORDER IS LOAD BEARING: the unfused path divides by the corpus norm
            # BEFORE the query norm (`_scores` then the packer). Float division
            # is not associative, so swapping these changes results. Keep the
            # corpus divide above the query divide.
            #
            # This must be a DIVIDE, never a multiply by a precomputed
            # reciprocal: x * (1/n) != x / n, which would change the exact fp32
            # path the two-pass bound is defined against.
            if HAS_BM:
                # Divide excluded cells by 1.0 to preserve -inf even with non-finite norms.
                cn = _tl.load(CNRM + offs, mask=bm_keep, other=1.0)
            else:
                cn = _tl.load(CNRM + offs, mask=m, other=1.0)
            s = _tl.math.div_rn(s, cn)
        if HAS_NRM:
            # Fuse cosine's per-query norm divide into the score load, avoiding a
            # separate read/write pass over the score matrix.
            #
            # Divide before building the order key so ties reflect the final reported
            # score. Use div_rn to match torch division bit-for-bit across fallback paths.
            s = _tl.math.div_rn(s, _tl.load(NRM + row))
        # Fold -0.0 onto +0.0 before the bit transform, exactly as
        # `score_order_key` does. They are numerically EQUAL, so the ordinal
        # must decide between them -- but their bit patterns differ, and
        # untransformed they order +0.0 strictly above -0.0. Euclidean negates
        # its distance (`.sqrt_().neg_()`), so a self-hit really does produce
        # -0.0; omitting this made the kernel disagree with the portable path
        # on real scores, which the GPU-gated tests caught.
        s = s + 0.0
        b = s.to(_tl.int32, bitcast=True)
        key = b ^ ((b >> 31) & 0x7FFFFFFF)              # IEEE-754 total order
        u = key.to(_tl.uint32, bitcast=True) ^ 0x80000000   # -> unsigned order
        # Padding sinks to the minimum AND is masked out of every compare below:
        # u == 0 is also a REAL value (key INT32_MIN, i.e. a negative NaN), so an
        # unmasked compare could let a pad lane consume a winner slot.
        u = _tl.where(m, u, 0)

        if HAS_THR:
            # Prune rows whose best score cannot reach the running top-K threshold.
            # `>=` preserves exact ties and under-filled sentinel states; see
            # `tiebreak.live_rows`.
            thr_hi = (_tl.load(THR + row) >> 32).to(_tl.int32)
            thr_u = thr_hi.to(_tl.uint32, bitcast=True) ^ 0x80000000
            # "any lane >= thr_u" == "row max >= thr_u", using the same
            # masked-compare-and-sum idiom as the descents below. Pad lanes
            # sit at u == 0 and are excluded by `m` regardless.
            ge = m & (u >= thr_u)
            n_ge = _tl.sum(ge.to(_tl.int32))
            alive = n_ge > 0
            _tl.store(LIVE + row, alive.to(_tl.uint8))
            if alive == 0:
                # Dead rows write nothing; their outputs are undefined. Downstream folds
                # gate on `live` and never read them; dead-row poisoning tests enforce this.
                return
            if HAS_BM:
                # Pad fully excluded rows instead of selecting -inf candidates,
                # which cannot improve the running top-K. Preserve LIVE to reflect
                # threshold pruning independently of filtering.
                blocks = bm_keep | (m & (s != float("-inf")))
                if _tl.sum(blocks.to(_tl.int32)) == 0:
                    pad = offs < k
                    _tl.store(OUTK + row * k + offs,
                              _tl.full([BLOCK], -9223372036854775807, _tl.int64) - 1,
                              mask=pad)
                    if HAS_ENC:
                        _tl.store(OUTI + row * k + offs,
                                  _tl.zeros([BLOCK], dtype=_tl.int64), mask=pad)
                    else:
                        _tl.store(OUTI + row * k + offs,
                                  _tl.zeros([BLOCK], dtype=_tl.int32), mask=pad)
                    return
            if HAS_SEL:
                if n_ge <= k:
                    # Keep only candidates at or above the running top-k threshold
                    # (or a stronger peer threshold). Lower scores cannot reach the
                    # final top-k, so skip full selection and pad with NEUTRAL_KEY.
                    # Peer thresholds may leave fewer than k local results, but the
                    # final merged top-k is unchanged.
                    pos = _tl.cumsum(ge.to(_tl.int32)) - 1
                    ordv = _tl.load(ORD + offs, mask=m, other=0)
                    key32 = (u ^ 0x80000000).to(_tl.int32, bitcast=True)
                    packed = key32.to(_tl.int64) * 4294967296 + (0xFFFFFFFF - ordv)
                    _tl.store(OUTK + row * k + pos, packed, mask=ge)
                    pad = (offs >= n_ge) & (offs < k)
                    _tl.store(OUTK + row * k + offs,
                              _tl.full([BLOCK], -9223372036854775807, _tl.int64) - 1,
                              mask=pad)
                    if HAS_ENC:
                        _tl.store(OUTI + row * k + pos,
                                  _tl.load(ENC + offs, mask=m, other=0), mask=ge)
                        _tl.store(OUTI + row * k + offs,
                                  _tl.zeros([BLOCK], dtype=_tl.int64), mask=pad)
                    else:
                        _tl.store(OUTI + row * k + pos, offs.to(_tl.int32), mask=ge)
                        _tl.store(OUTI + row * k + offs,
                                  _tl.zeros([BLOCK], dtype=_tl.int32), mask=pad)
                    return

        prefix = _tl.zeros([], dtype=_tl.uint32)
        for i in _tl.static_range(32):
            cand = prefix | _tl.full([], 1 << (31 - i), _tl.uint32)
            prefix = _tl.where(_tl.sum((u >= cand).to(_tl.int32)) >= k, cand, prefix)

        definite = m & (u > prefix)
        tied = m & (u == prefix)
        # need >= 1 and n_tied >= need, both from the maximality of `prefix`:
        # count(u >= prefix) >= k > count(u > prefix).
        need = k - _tl.sum(definite.to(_tl.int32))

        rk = _tl.load(RANK + offs, mask=m, other=0).to(_tl.uint32)
        # rank ascending -> w descending, shifted into [1, n_cols] so no TIED
        # lane can be 0. If one could, the descent might land on p2 == 0 and
        # `w >= 0` would keep EVERY tied lane, silently degrading to
        # first-k-by-position. Non-tied lanes sit at 0 and are excluded by the
        # `tied &` on every compare.
        w = _tl.where(tied, n_cols - rk, 0)
        p2 = _tl.zeros([], dtype=_tl.uint32)
        for i in _tl.static_range(RBITS):
            cand2 = p2 | _tl.full([], 1 << (RBITS - 1 - i), _tl.uint32)
            p2 = _tl.where(_tl.sum((tied & (w >= cand2)).to(_tl.int32)) >= need, cand2, p2)

        keep = definite | (tied & (w >= p2))
        # Compiled away unless TRITON_DEBUG is set, so this costs nothing in a
        # real run. It guards the one assumption the output buffers lean on:
        # exactly k slots are written, which is why they are `torch.empty`.
        _tl.device_assert(_tl.sum(keep.to(_tl.int32)) == k, "tie-break top-K kept != k")
        pos = _tl.cumsum(keep.to(_tl.int32)) - 1
        # Emit the PACKED KEY as well as the index. The caller stores keys, and
        # rebuilding them host-side meant gathering the scores back, re-running
        # the order transform, and widening to int64 over (n_q, k) -- 1.29 ms
        # against the kernel's own 1.73. Everything needed is already in
        # registers here, so it costs one extra store.
        #
        # `u` carries the sign flip that made compares cheap; undo it to recover
        # the int32 order key, then combine EXACTLY as `pack` does so the two
        # paths produce bit-identical keys.
        ordv = _tl.load(ORD + offs, mask=m, other=0)
        key32 = (u ^ 0x80000000).to(_tl.int32, bitcast=True)
        packed = key32.to(_tl.int64) * 4294967296 + (0xFFFFFFFF - ordv)
        _tl.store(OUTK + row * k + pos, packed, mask=keep & (pos < k))
        if HAS_ENC:
            # Emit encoded row IDs directly, avoiding the caller's index widening
            # and post-top-K gather.
            _tl.store(OUTI + row * k + pos, _tl.load(ENC + offs, mask=m, other=0),
                      mask=keep & (pos < k))
        else:
            _tl.store(OUTI + row * k + pos, offs.to(_tl.int32), mask=keep & (pos < k))


except Exception as exc:  # no triton, or a version whose API moved
    _triton = _tl = None
    _cutfill = None
    _UNAVAILABLE = f"{type(exc).__name__}: {exc}"


# Maximum measured kernel width. Each program holds a full row in registers, so
# wider blocks risk spilling and fall back to the portable path.
#
# A10G / Triton 3.8.0, num_warps=8: BLOCK=8192 has no spills but is near the
# register limit (254 regs without encoded IDs). Re-measure before increasing
# this limit or materially increasing kernel state.
# Overridable for measurement only. The default is the measured-safe value; the
# env vars exist so a larger block can be A/B'd against it on one build rather
# than by editing and re-deploying. Raising MAX_BLOCK without also raising the
# warp cap DOUBLES elements-per-thread and will spill (see `_warps_for`).
import os  # noqa: E402  (module-level env read below)

MAX_BLOCK = int(os.environ.get("NOVA_BF_TOPK_MAX_BLOCK", "8192"))
MAX_WARPS = int(os.environ.get("NOVA_BF_TOPK_MAX_WARPS", "8"))


def _warps_for(block: int) -> int:
    """Chosen number of warps to launch for a given BLOCK.
    """
    return max(1, min(MAX_WARPS, block // 128))


# Kernel offsets are computed as `base + row * row_stride + col`. Both `row`
# (`tl.program_id`) and sufficiently small strides are int32, so the product
# can overflow once the largest row offset exceeds 2**31 - 1, silently
# addressing the wrong row.
#
# Promoting `row` to int64 avoids the overflow but significantly increases
# register pressure and reduces performance on production shapes. Instead,
# reject shapes whose offsets cannot be represented safely in int32 and let
# them use the portable path, which has no such limitation.
# How many times the kernel ACTUALLY launched, for the manifest.
_LAUNCHES = 0


def usage() -> dict:
    """`permitted` / `launches` / `unavailable` for the run manifest.

    `permitted and launches == 0` means it never ran; a nonzero `launches`
    together with an `unavailable` reason means it ran and then STOPPED, which
    is the case the old env-var-only report hid completely.
    """
    import os

    return {
        "permitted": not os.environ.get("NOVA_BF_NO_TOPK_KERNEL"),
        "launches": _LAUNCHES,
        "unavailable": _UNAVAILABLE,
        # launches compiled with the threshold-select fast path
        "select_launches": _SEL_LAUNCHES,
        # launches that read a per-query filter as packed bits (`bmask`), and
        # why that variant was turned off, if it was
        "bitmask_launches": _BM_LAUNCHES,
        "bitmask_unavailable": _BM_UNAVAILABLE,
    }


def reset_usage() -> None:
    global _LAUNCHES, _SEL_LAUNCHES, _BM_LAUNCHES
    _LAUNCHES = 0
    _SEL_LAUNCHES = 0
    _BM_LAUNCHES = 0


# The packed-bit filter variant (`topk(bmask=)`): launch count, and the reason
# it was switched off after a failure (None while it is usable).
_BM_LAUNCHES = 0
_BM_UNAVAILABLE: str | None = None


def bmask_enabled() -> bool:
    """Whether the packed-bit filter variant may still be launched."""
    return _BM_UNAVAILABLE is None


def disable_bmask(why: str) -> None:
    """Stop using the packed-bit filter variant for the rest of the process.

    Only that variant: the plain kernel stays on. Callers then apply the
    filter themselves, which gives the same answer."""
    global _BM_UNAVAILABLE
    if _BM_UNAVAILABLE is None:
        logger.warning("tie-break top-K: the packed filter-mask variant is off for "
                       "the rest of this process (%s); per-query filter masks "
                       "are now filled into the scores before the plain top-K "
                       "kernel (NOVA_BF_PQ_MASK=nosync from the next slice)", why)
    _BM_UNAVAILABLE = why


_INT32_MAX = (1 << 31) - 1


def _offsets_fit_int32(n_q: int, *strides: int) -> bool:
    """Can `(n_q - 1) * stride + col` be computed in int32 for every pointer?"""
    return n_q <= 0 or (n_q - 1) * max(strides) + MAX_BLOCK <= _INT32_MAX


def disable(exc: BaseException) -> None:
    """Turn the kernel off for the rest of the process after a launch failure.

    `available()` can only see what is inspectable up front; a JIT that fails
    when it actually runs is not. One warning, then every later call takes the
    portable path — which computes the identical answer, so this costs speed
    and nothing else.
    """
    global _cutfill, _UNAVAILABLE
    _cutfill = None
    _UNAVAILABLE = f"{type(exc).__name__}: {exc}"
    logger.warning(
        "tie-break top-K: the Triton kernel failed to launch (%s); using the "
        "portable path for the rest of this PROCESS",
        exc,
    )


def _shape_of(t) -> str:
    """Return `t`'s shape for logging without raising.
    """
    try:
        return str(tuple(t.shape))
    except Exception:
        return "?"


# Whether the first decline has been reported. `available()` is consulted once
# per slice per search — millions of times in a run — so this is logged exactly
# once; the interesting fact is THAT the run fell back, not how often.
_DECLINE_LOGGED = False


def available(scores, ordinal, k, scale=None, thr=None, enc=None, cscale=None) -> bool:
    """Is the kernel usable for THIS call? Anything false falls back.
    """
    ok = _available(scores, ordinal, k, scale, thr, enc, cscale)
    global _DECLINE_LOGGED
    if not ok and not _DECLINE_LOGGED:
        _DECLINE_LOGGED = True
        logger.info(
            "tie-break top-K: the Triton kernel does not apply to this run "
            "(scores %s, k=%s%s) — using the portable path, which computes the "
            "identical answer roughly 4x slower. Logged once.",
            _shape_of(scores), k, _why_declined(scores, ordinal, k, scale, thr, enc, cscale),
        )
    return ok


def kernel_may_apply() -> bool:
    """Could the kernel run in this process at all — loaded, not disabled by
    `NOVA_BF_NO_TOPK_KERNEL`, not ROCm, CUDA present? Per-call shape checks
    (`available`) aside. Lets config-time advice stay quiet where the kernel
    never applies anyway."""
    import torch

    return bool(
        _cutfill is not None
        and not os.environ.get("NOVA_BF_NO_TOPK_KERNEL")
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.is_available()
    )


def _enc_ok(enc, n_cols: int, device) -> bool:
    """Whether `enc` satisfies the kernel's direct-indexing assumptions.

    The kernel treats `enc` as a contiguous int64 vector with one value per
    column on the same device. Kept separate so these guards are CPU-testable.
    """
    import torch

    return bool(
        enc.ndim == 1
        and enc.numel() == n_cols
        and enc.dtype is torch.int64
        and enc.is_contiguous()
        and enc.device == device
    )


def _why_declined(scores, ordinal, k, scale, thr, enc, cscale=None) -> str:
    """Return the first reason the Triton top-K path is unavailable. 
    
    Checks should stay in the same order as `_available` so the 
    logged reason matches the condition that actually declined the kernel. 
    """
    import os

    import torch

    if _cutfill is None:
        return f"; the kernel did not load ({_UNAVAILABLE})"
    if os.environ.get("NOVA_BF_NO_TOPK_KERNEL"):
        return "; NOVA_BF_NO_TOPK_KERNEL is set"
    if getattr(torch.version, "hip", None) is not None:
        return "; ROCm/HIP build"
    if scores.ndim != 2 or ordinal.ndim != 1:
        return f"; scores.ndim={scores.ndim}, ordinal.ndim={ordinal.ndim}, want 2 and 1"
    if not scores.is_cuda:
        return f"; scores are on {scores.device}, not CUDA"
    if scores.dtype is not torch.float32:
        return f"; scores are {scores.dtype}, not float32"
    if not scores.is_contiguous():
        return "; scores are not contiguous"
    n_cols = scores.shape[1]
    if enc is not None and not _enc_ok(enc, n_cols, scores.device):
        for cond, why in (
            (enc.ndim == 1, f"enc.ndim={enc.ndim}, want 1"),
            (enc.numel() == n_cols, f"enc has {enc.numel()} ids for {n_cols} columns"),
            (enc.dtype is torch.int64, f"enc is {enc.dtype}, not int64"),
            (enc.is_contiguous(), "enc is not contiguous"),
            (enc.device == scores.device,
             f"enc is on {enc.device}, scores on {scores.device}"),
        ):
            if not cond:
                return f"; {why}"
    if ordinal.numel() != n_cols:
        return f"; {ordinal.numel()} ordinals for {n_cols} columns"
    if not 0 < k <= n_cols:
        return f"; k={k} outside (0, n_cols={n_cols}]"
    if n_cols > MAX_BLOCK:
        return f"; n_cols={n_cols} exceeds MAX_BLOCK={MAX_BLOCK}"
    return ""


def _available(scores, ordinal, k, scale=None, thr=None, enc=None, cscale=None) -> bool:
    """`available`'s body — see there.

    This is the contract boundary: everything the kernel ASSUMES is checked
    here, because a wrong `True` is a silent correctness bug while a wrong
    `False` only costs speed. See `topk` for the invariants callers must hold
    that are too expensive to verify per call (uniqueness, ordinal range).
    """
    import os

    import torch

    # `NOVA_BF_NO_TOPK_KERNEL` mirrors the fold's `NOVA_BF_NO_FOLD_KERNEL`, so an
    # operator suspecting either kernel on their hardware can switch it off in
    # the field. Without this one, disabling BOTH needed a code change.
    if _cutfill is None or os.environ.get("NOVA_BF_NO_TOPK_KERNEL"):
        return False
    # `torch.cuda` also fronts ROCm, so `is_cuda` alone would let an AMD tensor
    # through. Triton may well compile for HIP, but `num_warps` and MAX_BLOCK
    # were tuned against NVIDIA warps and register files; a wavefront is 64
    # lanes, so those numbers mean something different there. Untested = off.
    if getattr(torch.version, "hip", None) is not None:
        return False
    if scores.ndim != 2 or ordinal.ndim != 1:
        return False
    if not scores.is_cuda or scores.dtype is not torch.float32:
        return False
    if not scores.is_contiguous():
        return False
    # The wrapper ranks the ordinal on `scores.device`; a tensor from another
    # device (or the host) would make that scatter cross devices.
    if ordinal.device != scores.device or ordinal.dtype is not torch.int64:
        return False
    n_q, n_cols = scores.shape
    if n_q <= 0:
        return False
    if scale is not None and not (
        scale.ndim == 1 and scale.numel() == n_q
        and scale.dtype is torch.float32 and scale.is_contiguous()
        and scale.device == scores.device
    ):
        return False
    # cscale is indexed by COLUMN, so it must be n_cols long -- a length check
    # against n_q would pass silently for square blocks and read out of bounds
    # everywhere else.
    if cscale is not None and not (
        cscale.ndim == 1 and cscale.numel() == n_cols
        and cscale.dtype is torch.float32 and cscale.is_contiguous()
        and cscale.device == scores.device
    ):
        return False
    if thr is not None and not (
        thr.ndim == 1 and thr.numel() == n_q
        and thr.dtype is torch.int64 and thr.is_contiguous()
        and thr.device == scores.device
    ):
        return False
    if not _offsets_fit_int32(n_q, scores.stride(0), k):
        return False
    # `enc` is indexed directly by score-column offset, so require one contiguous
    # int64 value per column on the same device.
    if enc is not None and not _enc_ok(enc, n_cols, scores.device):
        return False
    return ordinal.numel() == n_cols and 0 < k <= n_cols <= MAX_BLOCK




# Test-only values for dead rows. `POISON_KEY` is the largest int64 key, so any
# accidental read wins selection and fails loudly; `POISON_ID` is recognizable.
POISON_KEY = 0x7FFFFFFFFFFFFFFF
POISON_ID = -0x5EEDDEAD


def _poisoning() -> bool:
    """Whether to fill undefined dead-row outputs with deterministic poison.

    Used to verify that downstream paths gate on `live` and never consume them.
    """
    import os

    return bool(os.environ.get("NOVA_BF_POISON_DEAD_ROWS"))


def rank_of(ordinal):
    """Return each column's 0-based rank in ascending ordinal order.

    The rank depends only on `ordinal`, so callers may compute it once and reuse
    it across members sharing the same columns.
    """
    import torch

    n_cols = ordinal.numel()
    perm = torch.argsort(ordinal)
    rank = torch.empty(n_cols, dtype=torch.int32, device=ordinal.device)
    rank.scatter_(0, perm,
                  torch.arange(n_cols, dtype=torch.int32, device=ordinal.device))
    return rank


_SEL_LAUNCHES = 0


def _select_on() -> bool:
    """Threshold select (live rows with at most k lanes at or above their
    threshold skip the radix descents). `NOVA_BF_NO_TOPK_SELECT` turns it off."""
    return not os.environ.get("NOVA_BF_NO_TOPK_SELECT")


def _check_lmask(lmask, scores, thr, scale, cscale) -> None:
    """The skip mask's contract with `_cutfill` (see `sparse_block_skip`)."""
    import torch

    n_q, n_cols = scores.shape
    lv = lmask.klive
    if not (thr is not None and scale is None and cscale is None
            and lv.dtype is torch.int8 and lv.ndim == 2 and lv.shape[0] == n_q
            and lv.is_contiguous() and lv.device == scores.device
            and lv.shape[1] * lmask.sub >= n_cols and lmask.n_rows == n_cols
            and lmask.rowany.numel() == n_q and lmask.rowany.dtype is torch.int8
            and n_q * lv.shape[1] <= _INT32_MAX):
        raise ValueError("block-skip mask does not fit this top-k call")


def _check_bmask(bmask, scores) -> None:
    """The packed filter mask's contract with `_cutfill` (see `topk`)."""
    import torch

    n_q, n_cols = scores.shape
    b = bmask.bits
    if not (b.dtype is torch.uint8 and b.ndim == 2 and b.shape[0] == n_q
            and b.shape[1] * 8 >= n_cols and int(bmask.n_cols) == n_cols
            and b.stride(1) == 1 and b.device == scores.device
            and (n_q - 1) * b.stride(0) + b.shape[1] <= _INT32_MAX):
        raise ValueError("packed filter mask does not fit this top-k call")


def cutfill_call(scores, ordinal, k, outk, outi, *, scale=None, cscale=None,
                 rank=None, enc=None, thr=None, live=None, use_sel=False, lmask=None,
                 bmask=None):
    """`(grid, args, kwargs)` of one `_cutfill` launch.

    The single place the launch is assembled: `topk` launches with it and
    `nova_bf.precompile` compiles with it (passing stand-in tensors that carry
    only shape, dtype and alignment), so the version compiled ahead of the
    scan is exactly the one the scan asks for. It reads tensor metadata only.
    """
    n_q, n_cols = int(scores.shape[0]), int(scores.shape[1])
    block = _triton.next_power_of_2(n_cols)
    args = (
        # `scores` doubles as the NRM placeholder when unscaled, as the
        # THR/LIVE placeholders when unpruned, and as ENC when the caller
        # wants column indices back.
        scores, scale if scale is not None else scores,
        cscale if cscale is not None else scores,
        rank, ordinal.contiguous(),
        enc if enc is not None else scores,
        outk, outi,
        thr if thr is not None else scores,
        live if live is not None else scores,
        scores.stride(0), n_cols, k,
    )
    kwargs = dict(
        BLOCK=block,
        RBITS=max(1, int(n_cols).bit_length()),   # w lands in [1, n_cols]
        HAS_NRM=scale is not None,
        HAS_CNRM=cscale is not None,
        HAS_THR=thr is not None,
        HAS_ENC=enc is not None,
        HAS_SEL=use_sel,
        **({"HAS_LM": True, "LSUB": lmask.sub, "LMASK": lmask.klive,
            "ROWANY": lmask.rowany, "n_sub_l": lmask.klive.shape[1]}
           if lmask is not None else {}),
        **({"HAS_BM": True, "BM": bmask.bits, "bm_stride": bmask.bits.stride(0)}
           if bmask is not None else {}),
        num_warps=_warps_for(block),  # 4 spills at BLOCK=8192; 8 does not.
    )
    return (n_q,), args, kwargs


def topk(scores, ordinal, k, scale=None, thr=None, enc=None, rank=None, cscale=None,
         lmask=None, bmask=None):
    """Select top-K packed (score, ordinal) keys per query row.

    Returns (keys, values, live), where values are `enc[column]` if
    provided, otherwise column indices. `cscale` applies a per-column
    divisor before the per-query divisor `scale`.

    `thr` enables pruning. Dead rows have undefined outputs, and live
    rows may contain NEUTRAL_KEY padding. These outputs are intended
    for merging, not standalone top-K results.

    `rank` optionally provides precomputed ordinal ranks for reuse.
    `bmask` provides packed per-query filter bits. Excluded cells enter
    as -inf and skip the corpus divide but not the query divide.
    With pruning, fully excluded rows that remain -inf are padded
    without changing liveness or merged results.
    Cannot combine `bmask` with `lmask`.

    Requires unique ordinals in [0, 0xFFFFFFFF].
    """
    import torch

    n_q, n_cols = scores.shape
    if rank is None:
        rank = rank_of(ordinal)
    elif not (rank.dtype is torch.int32 and rank.numel() == n_cols
              and rank.is_contiguous() and rank.device == scores.device):
        # Reject structurally invalid ranks rather than silently recomputing.
        raise ValueError(
            f"rank must be int32, contiguous, {n_cols} long, on "
            f"{scores.device}; got dtype={rank.dtype} "
            f"shape={tuple(rank.shape)} device={rank.device}"
        )

    outk = torch.empty((n_q, k), dtype=torch.int64, device=scores.device)
    outi = torch.empty((n_q, k),
                       dtype=torch.int64 if enc is not None else torch.int32,
                       device=scores.device)
    live = None if thr is None else torch.empty(n_q, dtype=torch.uint8, device=scores.device)
    if thr is not None and _poisoning():
        # Poison undefined dead-row outputs so accidental reads fail loudly.
        outk.fill_(POISON_KEY)
        outi.fill_(POISON_ID if enc is not None else 0x7FFFFFFF)

    use_sel = thr is not None and _select_on()
    if lmask is not None:
        _check_lmask(lmask, scores, thr, scale, cscale)
    if bmask is not None:
        if lmask is not None:
            raise ValueError("topk takes a block-skip mask or a filter mask, not both")
        _check_bmask(bmask, scores)

    # Launch on the tensors' CUDA device, not the process's current device.
    global _LAUNCHES, _SEL_LAUNCHES, _BM_LAUNCHES
    _LAUNCHES += 1
    import contextlib

    grid, args, kwargs = cutfill_call(scores, ordinal, k, outk, outi, scale=scale,
                                      cscale=cscale, rank=rank, enc=enc, thr=thr,
                                      live=live, use_sel=use_sel, lmask=lmask,
                                      bmask=bmask)
    # (CPU tensors only reach here under the Triton interpreter, in tests.)
    with (torch.cuda.device(scores.device) if scores.is_cuda
          else contextlib.nullcontext()):
        _cutfill[grid](*args, **kwargs)
    _SEL_LAUNCHES += int(use_sel)
    if bmask is not None:
        _BM_LAUNCHES += 1
    if lmask is not None:
        lmask.note_masked()          # counted only once the masked launch succeeded
    return outk, outi if enc is not None else outi.to(torch.int64), live
