"""Device-side per-query filter masks.

`CellBits` stores one bit per query-corpus pair (MSB-first).
The Triton condition kernel builds and combines packed masks directly.
`mask_keys` applies these masks when masked top-K is unavailable.

`NOVA_BF_PQ_MASK` selects the mask path:
- nosync: boolean masks applied to scores as -inf, without host synchronization.
- packed: packed masks read directly by top-K, avoiding masked score copies.

Defaults to packed when Triton top-K is available on CUDA, otherwise
nosync. Kernel failures trigger a permanent fallback to nosync.
Both paths produce byte-identical results. The effective path is
recorded in the run manifest (`params.kernels.per_query_mask`).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

MODE_ENV = "NOVA_BF_PQ_MASK"
MODES = ("nosync", "packed")


def configured() -> str | None:
    """`NOVA_BF_PQ_MASK` as set (None when unset); raises on a bad value, so
    `run_compute` checks it before any setup."""
    raw = os.environ.get(MODE_ENV, "").strip().lower()
    if not raw:
        return None
    if raw not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {', '.join(MODES)}, got {raw!r}")
    return raw


def mode(device=None) -> str:
    """The per-query mask path for a run scoring on `device` (see the module
    docstring)."""
    raw = configured()
    if raw is not None:
        return raw
    from nova_bf import topk_triton

    on_cuda = device is not None and str(device).startswith("cuda")
    return "packed" if on_cuda and topk_triton.kernel_may_apply() else "nosync"


def effective(m: str) -> str:
    """The path one slice takes: `packed` becomes `nosync` once the
    mask-reading top-K variant has been switched off after a failure."""
    if m == "packed":
        from nova_bf import topk_triton

        if not topk_triton.bmask_enabled():
            _USAGE["packed_to_nosync"] = True
            m = "nosync"
    note_mode(m)
    return m


_USAGE: dict = {"modes": set(), "packed_to_nosync": False}


def note_mode(m: str) -> None:
    """Record the path a batch took (logged once per path per run)."""
    if m not in _USAGE["modes"]:
        _USAGE["modes"].add(m)
        logger.info("per-query filter masks: %s path (%s)", m, MODE_ENV)


def reset_usage() -> None:
    global _LAUNCHES
    _USAGE["modes"] = set()
    _USAGE["packed_to_nosync"] = False
    _LAUNCHES = 0


def usage() -> dict:
    """For the run manifest: the configured and effective paths, whether
    `packed` fell back to `nosync` mid-run, and the condition kernel's
    launches / reason it is unavailable."""
    return {
        # the condition kernel and packed masks are switched off only by
        # forcing `nosync`
        "permitted": os.environ.get(MODE_ENV, "").strip().lower() != "nosync",
        "launches": _LAUNCHES,
        "unavailable": _UNAVAILABLE,
        "configured": os.environ.get(MODE_ENV) or None,
        "modes": sorted(_USAGE["modes"]),
        "packed_to_nosync": _USAGE["packed_to_nosync"],
    }


# -- packed bits --------------------------------------------------------------

_SHIFTS: dict = {}


def _bit_masks(device):
    """`[0x80, 0x40, ..., 0x01]` as uint8 on `device` (cached)."""
    got = _SHIFTS.get(device)
    if got is None:
        import torch

        got = _SHIFTS[device] = torch.tensor(
            [0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01],
            dtype=torch.uint8, device=device)
    return got


def n_bytes(n_cols: int) -> int:
    return (int(n_cols) + 7) >> 3


def pack_cols(mask, n_cols: int):
    """`(rows, n_cols)` bool -> `(rows, ceil(n_cols / 8))` uint8 bits."""
    import torch

    rows = int(mask.shape[0])
    w = n_bytes(n_cols)
    b = mask.to(torch.uint8) if mask.dtype is torch.bool else (mask != 0).to(torch.uint8)
    if n_cols % 8:
        b = torch.nn.functional.pad(b, (0, 8 * w - n_cols))
    b = b.reshape(rows, w, 8)
    out = torch.zeros((rows, w), dtype=torch.uint8, device=b.device)
    for j in range(8):
        out |= b[:, :, j] << (7 - j)
    return out


def unpack(bits, n_cols: int):
    """`(rows, >= ceil(n_cols / 8))` uint8 bits -> `(rows, n_cols)` bool."""
    rows = int(bits.shape[0])
    w = n_bytes(n_cols)
    b = (bits[:, :w].unsqueeze(2) & _bit_masks(bits.device).view(1, 1, 8)) != 0
    return b.reshape(rows, 8 * w)[:, :n_cols]


def shift_to_zero(P, bit_offset: int, n_cols: int):
    """Bits `bit_offset .. bit_offset + n_cols` of each row of `P` (packed,
    most significant bit first), moved to start at bit 0. Returns a new
    contiguous `(rows, ceil(n_cols / 8))` uint8 tensor."""
    import torch

    w = n_bytes(n_cols)
    if bit_offset == 0:
        return P[:, :w].contiguous()
    if not 0 < bit_offset < 8:
        raise ValueError(f"bit_offset must be in [0, 8), got {bit_offset}")
    hi = P[:, :w] << bit_offset
    nxt = P[:, 1:w + 1]
    if nxt.shape[1] < w:
        nxt = torch.nn.functional.pad(nxt, (0, w - nxt.shape[1]))
    return hi | (nxt >> (8 - bit_offset))


class CellBits:
    """A per-query filter mask for one slice as packed bits (`bits`, a
    `(n_queries, ceil(n_cols / 8))` uint8 tensor, row stride free, column
    stride 1). A set bit is an allowed cell.

    `dead`, when known: a sorted int64 numpy array of query rows whose mask
    allows none of the `n_cols` cells, found from host data (it may miss
    some). Informational; the selections below do not carry it."""

    __slots__ = ("bits", "n_cols", "dead")

    def __init__(self, bits, n_cols: int, dead=None):
        self.bits = bits
        self.n_cols = int(n_cols)
        self.dead = dead

    @property
    def n_rows(self) -> int:
        return int(self.bits.shape[0])

    def rows(self, sel) -> "CellBits":
        """These query rows (`None`, a slice or an index tensor)."""
        if sel is None:
            return self
        return CellBits(self.bits[sel], self.n_cols)

    def index_select(self, idx) -> "CellBits":
        return CellBits(self.bits.index_select(0, idx), self.n_cols)

    def unpack(self, r0: int = 0, r1: int | None = None):
        """Rows `r0:r1` as a bool `(rows, n_cols)` mask."""
        return unpack(self.bits[r0:r1], self.n_cols)


def combine(acc, leaf, op: str):
    """`acc op leaf` on packed bits (either may be one row, broadcast). With
    no `acc` yet (every bit allowed so far), `andnot` gives `~leaf` and the
    other ops give `leaf`."""
    if acc is None:
        return ~leaf if op == "andnot" else leaf
    if op == "set":
        return leaf
    if op == "and":
        return acc & leaf
    if op == "or":
        return acc | leaf
    if op == "andnot":
        return acc & ~leaf
    raise ValueError(f"unknown op {op!r}")


def mask_keys(keys, keep, ordinal, scale=None):
    """Packed top-K keys with excluded cells (`keep` False) replaced by the key
    of a -inf score at that column's ordinal, divided by the row's query norm
    `scale` when given: the key `pack(..., scale, cscale)` gives a cell filled
    with -inf beforehand, for any finite corpus norm, and what the top-K
    kernel gives an excluded cell. The corpus norm is not applied, so a
    non-finite one cannot turn an excluded cell into NaN."""
    import torch

    from nova_bf.tiebreak import _TWO32, U32, score_order_key

    if tuple(keep.shape) != tuple(keys.shape):
        raise ValueError(f"filter mask {tuple(keep.shape)} does not match the "
                         f"keys {tuple(keys.shape)}")

    v = torch.full((int(keys.shape[0]), 1), float("-inf"), dtype=torch.float32,
                   device=keys.device)
    if scale is not None:
        v = v / scale[:, None]
    neg = score_order_key(v) * _TWO32 + (U32 - ordinal)[None, :]
    return torch.where(keep, keys, neg)


# -- one condition straight into packed bits ----------------------------------

_KIND = {"range": 0, "scalar": 1, "any": 2}
_OP = {"set": 0, "and": 1, "or": 2, "andnot": 3}
_UNAVAILABLE: str | None = None
_LAUNCHES = 0

try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _leaf_bits(ARR, B0, B1, B2, B3, MEMB, ACC, OUT, n_q, n, w, memb_stride,
                   KIND: _tl.constexpr, HAS0: _tl.constexpr, HAS1: _tl.constexpr,
                   HAS2: _tl.constexpr, HAS3: _tl.constexpr, OP: _tl.constexpr,
                   BQ: _tl.constexpr, BW: _tl.constexpr):
        # One program: BQ queries x BW output bytes (8 * BW columns). Each of
        # the 8 bit positions is evaluated for every byte at once and OR-ed
        # into an int32 accumulator, then the byte is combined with `ACC`.
        #
        # KIND 0, range: bit = all of (a > B0[q]), (a >= B1[q]), (a < B2[q]),
        #   (a <= B3[q]) that are present (HAS0..HAS3), on float64 values; a NaN
        #   value or bound compares False, as in torch.
        # KIND 1, scalar match: bit = (B0[q] == a), int64 codes.
        # KIND 2, MatchAny: bit = a >= 0 and MEMB[q, a] (uint8 0/1).
        qs = _tl.program_id(0) * BQ + _tl.arange(0, BQ)
        bs = _tl.program_id(1) * BW + _tl.arange(0, BW)
        qm = qs < n_q
        bm = bs < w
        if KIND == 0:
            if HAS0:
                g0 = _tl.load(B0 + qs, mask=qm, other=0.0)
            if HAS1:
                g1 = _tl.load(B1 + qs, mask=qm, other=0.0)
            if HAS2:
                g2 = _tl.load(B2 + qs, mask=qm, other=0.0)
            if HAS3:
                g3 = _tl.load(B3 + qs, mask=qm, other=0.0)
        if KIND == 1:
            qc = _tl.load(B0 + qs, mask=qm, other=0)
        acc = _tl.zeros([BQ, BW], dtype=_tl.int32)
        for j in _tl.static_range(8):
            c = bs * 8 + j
            cm = bm & (c < n)
            ok = qm[:, None] & cm[None, :]
            if KIND == 0:
                a = _tl.load(ARR + c, mask=cm, other=0.0)
                t = ok
                if HAS0:
                    t = t & (a[None, :] > g0[:, None])
                if HAS1:
                    t = t & (a[None, :] >= g1[:, None])
                if HAS2:
                    t = t & (a[None, :] < g2[:, None])
                if HAS3:
                    t = t & (a[None, :] <= g3[:, None])
            elif KIND == 1:
                a = _tl.load(ARR + c, mask=cm, other=0)
                t = ok & (qc[:, None] == a[None, :])
            else:
                a = _tl.load(ARR + c, mask=cm, other=-1)
                valid = cm & (a >= 0)
                ac = _tl.where(valid, a, 0)
                lm = qm[:, None] & valid[None, :]
                mv = _tl.load(MEMB + qs.to(_tl.int64)[:, None] * memb_stride
                              + ac[None, :], mask=lm, other=0)
                t = lm & (mv != 0)
            acc = acc | (t.to(_tl.int32) << (7 - j))
        om = qm[:, None] & bm[None, :]
        off = qs.to(_tl.int64)[:, None] * w + bs[None, :]
        if OP == 1:
            acc = _tl.load(ACC + off, mask=om, other=0).to(_tl.int32) & acc
        elif OP == 2:
            acc = _tl.load(ACC + off, mask=om, other=0).to(_tl.int32) | acc
        elif OP == 3:
            acc = _tl.load(ACC + off, mask=om, other=0).to(_tl.int32) & (acc ^ 0xFF)
        _tl.store(OUT + off, acc.to(_tl.uint8), mask=om)

except Exception as exc:  # no triton, or a version whose API moved
    _leaf_bits = None
    _UNAVAILABLE = f"{type(exc).__name__}: {exc}"


def _kernel_ok(t) -> bool:
    """Whether the condition kernel can run on `t`'s device. CPU tensors only
    reach it under the Triton interpreter (tests)."""
    import torch

    if _leaf_bits is None or getattr(torch.version, "hip", None) is not None:
        return False
    return bool(t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _disable(exc: BaseException) -> None:
    global _leaf_bits, _UNAVAILABLE
    _leaf_bits = None
    _UNAVAILABLE = f"{type(exc).__name__}: {exc}"
    logger.warning("per-query filter bits: the condition kernel failed (%s); "
                   "building conditions with torch for the rest of this process", exc)


_BQ, _BW = 16, 32


def condition_bits(kind: str, arr, qstate, n_q: int, acc=None, op: str = "set"):
    """One per-query condition over a slice, as packed bits combined into
    `acc` with `op` (`set`, `and`, `or`, `andnot`), or None when the kernel
    cannot run here (the caller then builds the bool mask and packs it).

    `arr` is the slice's corpus-side values (`(n,)`: float64 for a range,
    int64 vocab codes for a match, -1 for null); `qstate` is the per-query
    side as built by `compute._build_gpu_leaf_state`: for a range a dict of
    `gt`/`gte`/`lt`/`lte` float64 `(n_q,)` bounds, for a scalar match `(n_q,)`
    int64 codes, for MatchAny the `(n_q, n_distinct)` bool membership.
    Returns a new `(n_q, ceil(n / 8))` uint8 tensor; `acc` is not modified."""
    import torch

    n = int(arr.shape[0])
    w = n_bytes(n)
    if kind == "any" and qstate.shape[1] == 0:
        # No query has a value: the condition is False everywhere.
        leaf = torch.zeros((n_q, w), dtype=torch.uint8, device=arr.device)
        return combine(acc, leaf, op)
    if not (_kernel_ok(arr) and n_q > 0 and w > 0
            and _kernel_inputs_ok(kind, arr, qstate)):
        return None
    fused = (acc is not None and op != "set" and tuple(acc.shape) == (n_q, w)
             and acc.is_contiguous() and acc.dtype is torch.uint8)
    try:
        out = _launch(kind, arr, qstate, n_q, n, w,
                      acc if fused else None, op if fused else "set")
    except Exception as exc:
        from nova_bf.tiebreak import _is_oom

        if _is_oom(exc):
            raise
        # The output is a fresh tensor and `acc` is only read, so the caller's
        # torch path recomputes from intact inputs.
        _disable(exc)
        return None
    return out if fused else combine(acc, out, op)


def _kernel_inputs_ok(kind: str, arr, qstate) -> bool:
    import torch

    if not arr.is_contiguous():
        return False
    if kind == "range":
        return arr.dtype is torch.float64 and all(
            b.dtype is torch.float64 and b.is_contiguous() and b.ndim == 1
            for b in qstate.values())
    if kind == "scalar":
        return (arr.dtype is torch.int64 and qstate.dtype is torch.int64
                and qstate.is_contiguous())
    return (arr.dtype is torch.int64 and qstate.dtype is torch.bool
            and qstate.ndim == 2 and qstate.stride(1) == 1)


def leaf_bits_call(kind, arr, qstate, out, n_q, n, w, acc=None, op="set"):
    """`(grid, args, kwargs)` of one `_leaf_bits` launch.

    The single place the launch is assembled: `_launch` launches with it and
    `nova_bf.precompile` compiles with it (passing stand-in tensors that
    carry only shape, dtype and alignment), so the version compiled ahead of
    the scan is exactly the one the scan asks for. It reads tensor metadata
    only. `qstate` is as in `condition_bits`, except that a MatchAny
    membership is passed as its uint8 view. Without `acc` the kernel reads
    `out` in its place, which only a combining `op` would read."""
    b = [arr] * 4
    has = [False] * 4
    memb, memb_stride = arr, 0
    if kind == "range":
        for i, name in enumerate(("gt", "gte", "lt", "lte")):
            if name in qstate:
                b[i], has[i] = qstate[name], True
    elif kind == "scalar":
        b[0] = qstate
    else:
        memb, memb_stride = qstate, qstate.stride(0)
    grid = (-(-int(n_q) // _BQ), -(-int(w) // _BW))
    args = (arr, b[0], b[1], b[2], b[3], memb,
            acc if acc is not None else out, out, n_q, n, w, memb_stride)
    kwargs = dict(KIND=_KIND[kind], HAS0=has[0], HAS1=has[1], HAS2=has[2], HAS3=has[3],
                  OP=_OP[op], BQ=_BQ, BW=_BW, num_warps=4)
    return grid, args, kwargs


def _launch(kind, arr, qstate, n_q, n, w, acc, op):
    import contextlib

    import torch

    global _LAUNCHES
    out = torch.empty((n_q, w), dtype=torch.uint8, device=arr.device)
    if kind == "any":
        qstate = qstate.view(torch.uint8)
    grid, args, kwargs = leaf_bits_call(kind, arr, qstate, out, n_q, n, w, acc, op)
    with (torch.cuda.device(arr.device) if arr.is_cuda else contextlib.nullcontext()):
        _leaf_bits[grid](*args, **kwargs)
    _LAUNCHES += 1
    return out
