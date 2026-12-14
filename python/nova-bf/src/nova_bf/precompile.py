"""Precompile Triton kernels before the corpus scan to avoid compilation
overhead during search.

`prepare()` identifies the kernel variants a run may use and compiles them
without launching them. It reuses the scan's argument builders with
`SpecTensor` stand-ins to ensure matching kernel signatures.

Setup time is recorded separately from scan time. `nova-bf precompile CONFIG`
can also populate Triton's disk cache independently.

`CompileWatch` tracks unexpected compilations and cache loads during the
scan and records them in the manifest. Strict mode fails the run if a new
compilation occurs.

Environment:
  NOVA_BF_PRECOMPILE         full (default) | off.
  NOVA_BF_PRECOMPILE_WORKERS Compile threads (default 8).
  NOVA_BF_STRICT_NO_COMPILE  1: fail on compilation during the scan.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, NamedTuple

logger = logging.getLogger(__name__)

MODE_ENV = "NOVA_BF_PRECOMPILE"
STRICT_ENV = "NOVA_BF_STRICT_NO_COMPILE"
WORKERS_ENV = "NOVA_BF_PRECOMPILE_WORKERS"
WORKERS_DEFAULT = 8
EVENTS_KEPT = 32          # scan builds listed in the manifest

_WARNED: set = set()


def _warn_once(key: str, msg: str, *args) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(msg, *args)


def mode() -> str:
    raw = (os.environ.get(MODE_ENV) or "full").strip().lower()
    if raw in ("full", "off"):
        return raw
    _warn_once(MODE_ENV, "%s=%r is not full or off; using full", MODE_ENV, raw)
    return "full"


def workers() -> int:
    raw = (os.environ.get(WORKERS_ENV) or "").strip()
    if not raw:
        return WORKERS_DEFAULT
    try:
        n = int(raw)
        if n >= 1:
            return n
    except ValueError:
        pass
    _warn_once(WORKERS_ENV, "%s=%r is not a positive integer; using %d",
               WORKERS_ENV, raw, WORKERS_DEFAULT)
    return WORKERS_DEFAULT


def strict() -> bool:
    return (os.environ.get(STRICT_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
# Argument stand-ins and Triton's specialization rules
# ---------------------------------------------------------------------------

class SpecTensor:
    """A tensor's metadata without its memory: shape, dtype, strides and
    whether its start address is 16-byte aligned. The launch builders read
    nothing else, and Triton's warmup reads only the dtype and `data_ptr()`."""

    def __init__(self, dtype, shape, strides=None, aligned: bool = True):
        self.dtype = dtype
        self.shape = tuple(int(s) for s in shape)
        if strides is None:
            st, acc = [], 1
            for s in reversed(self.shape):
                st.append(acc)
                acc *= max(1, s)
            strides = tuple(reversed(st))
        self._strides = tuple(int(s) for s in strides)
        self.aligned = bool(aligned)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]

    def numel(self) -> int:
        return math.prod(self.shape)

    def data_ptr(self) -> int:
        # Any address that is not a multiple of 16 selects the unaligned version.
        return 0 if self.aligned else 4

    def ptr_range(self) -> int:
        return 0

    def is_contiguous(self) -> bool:
        return self._strides == SpecTensor(self.dtype, self.shape)._strides

    def contiguous(self):
        return self if self.is_contiguous() else SpecTensor(self.dtype, self.shape)

    def unsqueeze(self, dim: int):
        if dim != 0:
            raise NotImplementedError("SpecTensor.unsqueeze supports dim 0 only")
        lead = self.shape[0] * self._strides[0] if self.shape else 1
        return SpecTensor(self.dtype, (1,) + self.shape, (lead,) + self._strides,
                          self.aligned)

    def __repr__(self) -> str:
        return (f"SpecTensor({self.dtype}, {self.shape}, {self._strides}"
                f"{'' if self.aligned else ', unaligned'})")


def int_class(v: int) -> tuple:
    """Triton's view of an integer argument: its type and the property it
    specializes on (the value 1 becomes a constant; a multiple of 16 is
    marked divisible)."""
    v = int(v)
    if v == 1:
        return ("constexpr", 1)
    if -2 ** 31 <= v < 2 ** 31:
        typ = "i32"
    elif 2 ** 63 <= v < 2 ** 64:
        typ = "u64"
    else:
        typ = "i64"
    return (typ, "D" if v % 16 == 0 else "")


def _native_spec():
    """Triton's own argument specializer, or None without Triton."""
    try:
        from triton.backends.compiler import BaseBackend
        from triton.runtime.jit import native_specialize_impl
    except Exception:  # noqa: BLE001 - no Triton, or a moved API
        return None

    def spec(a, specialize=True, align=True):
        return tuple(native_specialize_impl(BaseBackend, a, False, specialize, align))
    return spec


_NATIVE = _native_spec()


def arg_spec(a, specialize: bool = True, align: bool = True) -> tuple:
    """The part of one argument that selects a compiled version, as Triton
    itself computes it (falling back to the same rules without Triton).
    `specialize=False` / `align=False` mirror a kernel's `do_not_specialize`
    and `do_not_specialize_on_alignment` lists."""
    if _NATIVE is not None and not isinstance(a, (str, tuple, list, dict)):
        try:
            return _NATIVE(a, specialize, align)
        except Exception:  # noqa: BLE001 - not a launch argument type: a constant
            return ("constexpr", repr(a))
    if a is None:
        return ("constexpr", None)
    if isinstance(a, bool):
        return ("u1", None)
    if isinstance(a, int):
        typ, attr = int_class(a)
        if not specialize:
            return ("i32" if typ == "constexpr" else typ, None)
        return (typ, attr)
    if isinstance(a, float):
        return ("fp32", None)
    if hasattr(a, "data_ptr") and hasattr(a, "dtype"):
        return (str(a.dtype), "D" if align and a.data_ptr() % 16 == 0 else "")
    return ("constexpr", repr(a))


class WarmItem(NamedTuple):
    label: str
    kernel: object
    grid: tuple
    args: tuple
    kwargs: dict


def item_key(it: WarmItem) -> tuple:
    """The compiled-version identity of one launch: the kernel, each runtime
    argument as Triton specializes it (honouring the kernel's
    `do_not_specialize` lists), the constant values and the launch options.
    Two launches with equal keys share one compiled version."""
    fn = getattr(it.kernel, "fn", None)
    name = getattr(fn, "__qualname__", repr(it.kernel))
    params = {p.name: p for p in getattr(it.kernel, "params", ())}
    names = [p.name for p in getattr(it.kernel, "params", ())]

    def one(pname, v):
        p = params.get(pname)
        if p is not None and p.is_constexpr:
            return v
        if p is not None:
            return arg_spec(v, not p.do_not_specialize, not p.do_not_specialize_on_alignment)
        return arg_spec(v) if hasattr(v, "data_ptr") or isinstance(v, int) else v

    pos = tuple(one(names[i] if i < len(names) else None, a) for i, a in enumerate(it.args))
    kw = tuple(sorted((k, one(k, v)) for k, v in it.kwargs.items()))
    return (name, pos, kw)


def dedupe(items: list[WarmItem]) -> list[WarmItem]:
    seen, out = set(), []
    for it in items:
        key = item_key(it)
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


# ---------------------------------------------------------------------------
# The run plan: what is known before the scan
# ---------------------------------------------------------------------------

@dataclass
class SearchFacts:
    vector_type: str          # dense | sparse | multivector
    metric: str
    k: int
    cos_scale: bool = False   # dense cosine with a per-query divisor in the packer
    n_q: int = 0              # this search's query rows
    # The packed top-k variants this search can launch, as (divides by the
    # query norm, divides by the corpus norm, score row offset, query norms
    # start aligned). The score row offset is the first row of the block the
    # scan reads (`scores[lo:hi]`, which starts at byte lo * n * 4 for n
    # columns): 0 for a block that starts aligned, a row number, or None for
    # a block that can start at any row.
    pack: list = field(default_factory=lambda: [(False, False, 0, True)])
    # Packed-mask top-K entries, extending `pack` with the starting mask row:
    # 0 for a copy, a row index for a view, or None for any row.
    bm_pack: list = field(default_factory=list)


@dataclass
class RunPlan:
    """Everything the setup phase derives kernel versions from. `widths[vt]`
    is the set of slice widths (corpus rows, or documents for multivector, per
    slice), or None for every width up to `batch[vt]`: slice widths depend on
    each file's row count and, with a filter, on how many rows survive it, so
    the run plans all of them. Query dtypes and shapes come from the run's
    loaded queries; the gates (`prune`, `tp_groups`, `block_skip`) come from
    the same functions the scan calls (see `compute._precompile_plan`)."""
    searches: list[SearchFacts]
    device: object = None                            # the scan's torch device
    batch: dict = field(default_factory=dict)        # vt -> rows per slice (or None)
    widths: dict = field(default_factory=dict)       # vt -> set[int] | None
    dim: dict = field(default_factory=dict)          # vt -> vector dimension
    sparse_q: dict = field(default_factory=dict)     # dtypes: crow, col, values; vocab
    mv: dict = field(default_factory=dict)           # multivector facts (see _mv_items)
    prune: bool = True                               # not NOVA_BF_NO_PRUNE
    # Dense score groups that can score in two passes: metric, whether the
    # query divide is in the packer (`sip`) and the query rows.
    tp_groups: list = field(default_factory=list)
    tiles: bool = False                              # two-pass rescores tiles
    gram_fp32: bool = False                          # NOVA_BF_TWOPASS_FP32_OUT
    block_skip: bool = False                         # the sparse group skips blocks
    block_skip_sub: int = 64
    block_skip_elide: bool = True
    # Per-query conditions built by the packed mask kernel, each specifying
    # vector type (`vt`), query count (`n_q`), condition type (`kind`),
    # range bounds (`has`), combining operations (`ops`), and MatchAny
    # membership strides (`memb_strides`).
    leaf_bits: list = field(default_factory=list)
    # Whether a per-query text filter may build its packed bits with the text
    # bits kernel (`nova_bf.text_bits_triton`).
    text_bits: bool = False


def _width_candidates(widths, batch: int | None, lo: int = 1, hi: int | None = None) -> list[int]:
    """Widths to compile for: the given set, or every width in [lo, batch]
    (`hi` when there is no batch) when the set is None. The builders' keys
    are then deduplicated, so this costs one compile per distinct version,
    not per width."""
    if widths is not None:
        return sorted(w for w in widths if w >= lo and (hi is None or w <= hi))
    top = int(batch) if batch else hi
    if not top:
        return []
    if hi is not None:
        top = min(top, hi)
    return list(range(lo, top + 1))


# Without a configured slice size (`*_batch_size: null`) each file is one
# slice, whose width the plan cannot bound; it then covers widths up to the
# top-k kernel's limit, and the watcher reports any wider slice's versions.
OPEN_WIDTH_CAP = 8192


def _open_cap(batch) -> int | None:
    return None if batch else OPEN_WIDTH_CAP


# ---------------------------------------------------------------------------
# Per-kernel version lists
# ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _topk_items(plan: RunPlan) -> list[WarmItem]:
    from nova_bf import topk_triton as tk
    if tk._cutfill is None:
        return []
    torch = _torch()
    items = []
    use_sel_on = tk._select_on()
    for s in plan.searches:
        n_q = max(1, s.n_q)
        vt = s.vector_type
        if vt == "multivector":
            # A multivector slice wider than k goes through the same packed
            # top-k as dense and sparse slices.
            per = plan.mv.get("docs_per_slice")
            if per is not None and int(per) <= s.k:
                continue
            cands = _width_candidates(None, per, lo=s.k + 1, hi=tk.MAX_BLOCK)
        else:
            cands = _width_candidates(plan.widths.get(vt), plan.batch.get(vt),
                                      lo=s.k + 1, hi=tk.MAX_BLOCK)
        # The scan prunes every slice unless NOVA_BF_NO_PRUNE turns pruning off.
        pruned = plan.prune
        lm_on = vt == "sparse" and plan.block_skip and plan.block_skip_elide and pruned
        # (pack entry, whether it reads packed filter bits, the first bit row)
        variants = ([(tuple(p), False, 0) for p in s.pack]
                    + [(tuple(p[:4]), True, p[4]) for p in s.bm_pack])
        for n in cands:
            for (has_nrm, has_cn, lo, scale_al), has_bm, bm_row in variants:
                # A score block starting at row lo begins at byte lo * n * 4:
                # 16-byte aligned when lo * n is a multiple of 4. A block that
                # can start at any row (None) adds the unaligned version only
                # where one exists (n not a multiple of 4); its aligned one is
                # a separate entry.
                if lo is None:
                    if n % 4 == 0:
                        continue
                    aligned = False
                else:
                    aligned = (lo * n) % 4 == 0
                # The masks this variant launches with, as (lmask, bmask): the
                # packed filter bits, or none and, where the scan can pass it,
                # the sparse block-skip mask (never with a divide or a row
                # block). The two are never combined.
                masks = []
                if has_bm:
                    w = -(-n // 8)
                    masks += [(None, SimpleNamespace(
                        bits=SpecTensor(torch.uint8, (n_q, w), aligned=al), n_cols=n))
                        for al in _bm_alignments(bm_row, w)]
                else:
                    masks.append((None, None))
                    if lm_on and not (has_nrm or has_cn or lo != 0):
                        sub = plan.block_skip_sub
                        masks.append((SimpleNamespace(
                            sub=sub, klive=SpecTensor(torch.int8, (n_q, -(-n // sub))),
                            rowany=SpecTensor(torch.int8, (n_q,))), None))
                for lmask, bmask in masks:
                    grid, args, kw = tk.cutfill_call(
                        SpecTensor(torch.float32, (n_q, n), aligned=aligned),
                        SpecTensor(torch.int64, (n,)), s.k,
                        SpecTensor(torch.int64, (n_q, s.k)),
                        SpecTensor(torch.int64, (n_q, s.k)),
                        scale=(SpecTensor(torch.float32, (n_q,), aligned=scale_al)
                               if has_nrm else None),
                        cscale=SpecTensor(torch.float32, (n,)) if has_cn else None,
                        rank=SpecTensor(torch.int32, (n,)),
                        enc=SpecTensor(torch.int64, (n,)),
                        thr=SpecTensor(torch.int64, (n_q,)) if pruned else None,
                        live=SpecTensor(torch.uint8, (n_q,)) if pruned else None,
                        use_sel=pruned and use_sel_on, lmask=lmask, bmask=bmask)
                    items.append(WarmItem("topk", tk._cutfill, grid, args, kw))
    return items


def _bm_alignments(row, width: int) -> list[bool]:
    """Whether packed filter bits read from `row` on (each `width` bytes
    long) start 16-byte aligned; both for an unknown row (None) where rows
    can start unaligned."""
    if row is None:
        return [True] if width % 16 == 0 else [True, False]
    return [(int(row) * width) % 16 == 0]


def _leaf_items(plan: RunPlan) -> list[WarmItem]:
    """Packed per-query condition kernel for each slice width.

    All input tensors start aligned. Kernel variants depend on query count,
    slice width in columns and bytes, and MatchAny membership stride.
    """
    from nova_bf import pq_mask as pm
    if pm._leaf_bits is None or not plan.leaf_bits:
        return []
    torch = _torch()
    items = []
    for leaf in plan.leaf_bits:
        vt, n_q, kind = leaf["vt"], max(1, int(leaf["n_q"])), leaf["kind"]
        if vt == "multivector":
            per = plan.mv.get("docs_per_slice")
            cands = _width_candidates(None, per, hi=_open_cap(per))
        else:
            batch = plan.batch.get(vt)
            cands = _width_candidates(plan.widths.get(vt), batch, hi=_open_cap(batch))
        # Only the integer classes of the width in columns and in bytes reach
        # the compiled version, so one width per pair of classes is enough.
        reps = {}
        for n in cands:
            reps.setdefault((int_class(n), int_class(-(-n // 8))), n)
        f64, i64, u8 = torch.float64, torch.int64, torch.uint8
        for n in reps.values():
            w = -(-n // 8)
            arr = SpecTensor(f64 if kind == "range" else i64, (n,))
            out = SpecTensor(u8, (n_q, w))
            for ms in (leaf.get("memb_strides") or (1,)) if kind == "any" else (0,):
                if kind == "range":
                    q = {name: SpecTensor(f64, (n_q,))
                         for name, h in zip(("gt", "gte", "lt", "lte"), leaf["has"]) if h}
                elif kind == "scalar":
                    q = SpecTensor(i64, (n_q,))
                else:
                    q = SpecTensor(u8, (n_q, max(1, int(ms))))
                for op in sorted(leaf["ops"]):
                    acc = SpecTensor(u8, (n_q, w)) if op != "set" else None
                    grid, args, kw = pm.leaf_bits_call(kind, arr, q, out, n_q, n, w,
                                                       acc, op)
                    items.append(WarmItem("pq-leaf-bits", pm._leaf_bits, grid, args, kw))
    return items


def _text_bits_items(plan: RunPlan) -> list[WarmItem]:
    """The text bits kernels (combine and gather): one version each per
    single or windowed launch, since they specialize on no runtime value."""
    from nova_bf import text_bits_triton as tb
    if tb._text_bits is None or tb._gather_bits is None or not plan.text_bits:
        return []
    torch = _torch()
    i64, i32, u8 = torch.int64, torch.int32, torch.uint8
    items = []
    for accum in (False, True):
        grid, args, kw = tb.text_bits_call(
            SpecTensor(u8, (3, 16)), 0, 16, SpecTensor(i64, (2, 1)),
            SpecTensor(i64, (2, 1)), SpecTensor(i64, (2,)), SpecTensor(i64, (4,)),
            SpecTensor(i32, (3,)), SpecTensor(i32, (4,)), 4, SpecTensor(u8, (4, 2)),
            2, 0, 16, 0, 0, 2, accum=accum)
        items.append(WarmItem("text-bits", tb._text_bits, grid, args, kw))
        grid, args, kw = tb.gather_bits_call(
            SpecTensor(u8, (3, 16)), 0, 16, SpecTensor(i32, (3,)), 3,
            SpecTensor(i32, (16,)), 16, SpecTensor(u8, (3, 2)), 0, 0, 2, accum=accum)
        items.append(WarmItem("text-bits-gather", tb._gather_bits, grid, args, kw))
    return items


def _fold_items(plan: RunPlan) -> list[WarmItem]:
    from nova_bf import merge_triton as mt
    if mt._fold is None:
        return []
    torch = _torch()
    items = []
    for s in plan.searches:
        n_q = max(1, s.n_q)
        k = s.k
        # A part is a top-k part (width k) or one or more narrow slices'
        # columns pending together; either way any width up to the fold's
        # limit can occur.
        ws = range(1, mt.MAX_BLOCK - k + 1)
        for w in ws:
            state = SpecTensor(torch.int64, (n_q, k))
            # 2-D part ids come from a top-k part or several concatenated
            # parts; a single narrow part passes its 1-D row ids.
            for pe in (SpecTensor(torch.int64, (n_q, w)), SpecTensor(torch.int64, (w,))):
                # Pruned folds carry the live rows and thresholds; unpruned ones
                # happen only under NOVA_BF_NO_PRUNE.
                grid, args, kw = mt.fold_call(
                    state, SpecTensor(torch.int64, (n_q, k)),
                    SpecTensor(torch.int64, (n_q, w)), pe, k,
                    state, SpecTensor(torch.int64, (n_q, k)),
                    live=SpecTensor(torch.uint8, (n_q,)) if plan.prune else None,
                    thr=SpecTensor(torch.int64, (n_q,)) if plan.prune else None)
                items.append(WarmItem("fold", mt._fold, grid, args, kw))
    return items


def _twopass_items(plan: RunPlan) -> list[WarmItem]:
    """Pass one and the tile rescore for each dense score group that can
    score in two passes. Pass one launches the fused kernel wherever
    `twopass.fused_launches` says it does; otherwise (slice mode only: tiles
    mode always takes the fused path or the portable reduction) the row max
    of the materialized Gram. The fallbacks taken after the fused kernel
    fails at run time are left to the watcher. Under NOVA_BF_FUSE_AUTOTUNE
    the configuration (and so the tile width) is chosen at run time by timing
    every candidate, so nothing is planned here."""
    from nova_bf import twopass as tp
    if not plan.tp_groups or tp._gemm_rowmax is None:
        return []
    if os.environ.get("NOVA_BF_FUSE_AUTOTUNE"):
        return []
    torch = _torch()
    d = plan.dim.get("dense")
    if not d:
        return []
    items = []
    widths = _width_candidates(plan.widths.get("dense"), plan.batch.get("dense"),
                               hi=_open_cap(plan.batch.get("dense")))
    gram_dts = (torch.float16, torch.float32) if plan.gram_fp32 else (torch.float16,)

    def fused_item(M, N):
        Qh, Ch = SpecTensor(torch.float16, (M, d)), SpecTensor(torch.float16, (N, d))
        cfg = tp.fuse_config(Qh, Ch)
        if not tp.fused_launches(M, N, d, cfg):
            return None, cfg
        grid, args, kw = tp.gemm_rowmax_call(
            Qh, Ch, SpecTensor(torch.float32, (N,)),
            SpecTensor(torch.float32, (-(-N // cfg[1]), M)), cfg)
        return WarmItem("pass-one", tp._gemm_rowmax, grid, args, kw), cfg

    # The accumulation probe runs pass one on 128 x 128 constructions.
    probe, _ = fused_item(128, 128)
    if probe is not None:
        items.append(probe)
    from nova_bf import tile_rescore as tr
    nprog = tr._nprog(torch.device(plan.device)) if plan.tiles else 0
    for g in plan.tp_groups:
        M = int(g["rows"])
        for N in widths:
            item, cfg = fused_item(M, N)
            if item is not None:
                items.append(item)
            elif not plan.tiles and tp._rowmax_scaled is not None:
                for g_dt in gram_dts:
                    grid, args, kw = tp.rowmax_scaled_call(
                        SpecTensor(g_dt, (M, N)), SpecTensor(torch.float32, (N,)),
                        SpecTensor(torch.float32, (M,)))
                    items.append(WarmItem("pass-one-unfused", tp._rowmax_scaled,
                                          grid, args, kw))
            if plan.tiles and tr._tile_rescore is not None:
                width = cfg[1] if item is not None else int(tp.CPU_TILE)
                n_tiles = -(-N // width)
                has_cn, has_qn = tr.norm_flags(g["metric"], g["sip"])
                i32 = torch.int32
                grid, args, kw = tr.rescore_call(
                    SpecTensor(torch.float32, (M, d)), SpecTensor(torch.float32, (N, d)),
                    SpecTensor(torch.float32, (N,)) if has_cn else None,
                    SpecTensor(torch.float32, (M,)) if has_qn else None,
                    SpecTensor(torch.float32, (1,)),
                    SpecTensor(i32, (M * n_tiles + 1,)),
                    SpecTensor(i32, (n_tiles,)), SpecTensor(i32, (n_tiles,)),
                    SpecTensor(i32, (n_tiles + 1,)), SpecTensor(i32, (1,)),
                    SpecTensor(torch.float32, (max(1, M), N)),
                    SpecTensor(i32, (M,)), n_tiles, width, nprog)
                items.append(WarmItem("tile-rescore", tr._tile_rescore, grid, args, kw))
    return items


def _sparse_items(plan: RunPlan) -> list[WarmItem]:
    """Posting-list kernels. Their corpus side is always float32 weights and
    int32 row ids (`corpus_postings`; decoded sparse values are narrowed to
    float32 on read) and an int64 token offset table; the query side is the
    CSR built from the float32 query matrix."""
    from nova_bf import sparse_posting_triton as sp
    if sp._posting_scores is None and sp._posting_scores_blocked is None:
        return []
    torch = _torch()
    q = plan.sparse_q
    if not q:
        return []
    vocab = int(q.get("vocab", 1))
    crow_dt, col_dt, val_dt = q["crow"], q["col"], q["values"]
    items = []
    n_qs = sorted({max(1, s.n_q) for s in plan.searches if s.vector_type == "sparse"})
    widths = _width_candidates(plan.widths.get("sparse"), plan.batch.get("sparse"),
                               hi=_open_cap(plan.batch.get("sparse")))
    for n_q in n_qs:
        qcrow = SpecTensor(crow_dt, (n_q + 1,))
        qcol = SpecTensor(col_dt, (1,))
        qval = SpecTensor(val_dt, (1,))
        for n_rows in widths:
            out = SpecTensor(torch.float32, (n_q, n_rows))
            ptr = SpecTensor(torch.int64, (vocab + 1,))
            prow = SpecTensor(torch.int32, (1,))
            pval = SpecTensor(torch.float32, (1,))
            bptr = None
            hots = [None]
            if sp.DOC_BLOCK:
                nblk = max(1, -(-n_rows // sp.DOC_BLOCK))
                bptr = (SpecTensor(torch.int64, (vocab * nblk + 1,)), nblk)
                if sp.DOC_BLOCK & (sp.DOC_BLOCK - 1) == 0:
                    hots.append((SpecTensor(torch.int32, (vocab,)),
                                 SpecTensor(torch.float32, (1,))))
            for hot in hots:
                kernel, grid, args, kw = sp.posting_call(
                    qcrow, qcol, qval, ptr, prow, pval, n_rows, out, n_q, bptr, hot)
                if kernel is not None:
                    items.append(WarmItem("sparse-posting", kernel, grid, args, kw))
            if plan.block_skip and bptr is not None:
                items += _block_skip_items(plan, n_q, n_rows, qcrow, qcol, qval, ptr,
                                           prow, pval, out, bptr, vocab)
            if bptr is not None:
                items += _fused_layout_items(plan, n_rows, bptr, hots, vocab)
    return items


def _fused_layout_items(plan, n_rows, bptr, hots, vocab) -> list[WarmItem]:
    """The two layout kernels (`sparse_posting_triton.build_layout_fused`),
    for int32 and int64 corpus CSR indices, with and without the hot table
    and block skip's maxima."""
    from nova_bf import sparse_posting_triton as sp
    if sp._layout_count is None or sp.DOC_BLOCK & (sp.DOC_BLOCK - 1):
        return []
    torch = _torch()
    cnt, nblk = bptr
    sub = plan.block_skip_sub if plan.block_skip else None
    with_bm = bool(sub) and sub & (sub - 1) == 0
    n_sub = -(-n_rows // sub) if with_bm else 0
    prow = SpecTensor(torch.int32, (1,))
    pval = SpecTensor(torch.float32, (1,))
    items = []
    for idx_dt in (torch.int32, torch.int64):
        crow = SpecTensor(idx_dt, (n_rows + 1,))
        col = SpecTensor(idx_dt, (1,))
        for hot in hots:
            for bm in ([None, SpecTensor(torch.int32, (1,))] if with_bm and hot else [None]):
                calls = sp.layout_calls(
                    crow, col, pval, cnt, cnt, prow, pval,
                    hot[0] if hot else None, hot[1] if hot else None,
                    SpecTensor(torch.int32, (vocab,)) if bm is not None else None, bm,
                    n_rows, nblk, n_sub, sp.DOC_BLOCK, sub)
                for kernel, grid, args, kw in calls:
                    items.append(WarmItem("sparse-layout", kernel, grid, args, kw))
    return items


def _block_skip_items(plan, n_q, n_rows, qcrow, qcol, qval, ptr, prow, pval, out,
                      bptr, vocab) -> list[WarmItem]:
    from nova_bf import sparse_block_skip as sb
    if sb._posting_scores_hot_skip is None:
        return []
    torch = _torch()
    sub = plan.block_skip_sub
    n_sub = -(-n_rows // sub)
    if n_sub > sb.MAX_NSUB:
        return []
    hot = (SpecTensor(torch.int32, (vocab,)), SpecTensor(torch.float32, (1,)))
    qtok = SpecTensor(torch.int64, (1,))
    items = []
    grid, args, kw = sb.block_max_call(qtok, hot[0], hot[1], ptr, prow, pval,
                                       SpecTensor(torch.int32, (n_sub,)), n_rows, n_sub, sub)
    items.append(WarmItem("block-max", sb._block_max, grid, args, kw))
    grid, args, kw = sb.bound_call(
        qcrow, qcol, qval, SpecTensor(torch.int32, (vocab,)),
        SpecTensor(torch.float32, (n_sub,)), SpecTensor(torch.float32, (n_q,)),
        SpecTensor(torch.float32, (n_q,)), SpecTensor(torch.int64, (n_q,)),
        SpecTensor(torch.int8, (n_q, n_sub)), SpecTensor(torch.int8, (n_q,)),
        SpecTensor(torch.int32, (n_q,)), n_q, n_sub, SpecTensor(torch.int64, (2,)))
    items.append(WarmItem("block-bound", sb._bound, grid, args, kw))
    # One write-elision setting per run (`sparse_block_skip.elides`).
    grid, args, kw = sb.hot_skip_call(
        qcrow, qcol, qval, hot, bptr, prow, pval, out,
        SpecTensor(torch.int8, (n_q, n_sub)), n_rows, n_q, n_sub, sub,
        bool(plan.block_skip_elide))
    items.append(WarmItem("block-skip-posting", sb._posting_scores_hot_skip,
                          grid, args, kw))
    return items


def _mv_items(plan: RunPlan) -> list[WarmItem]:
    from nova_bf import multivector_kernels as mk
    mv = plan.mv
    if not mv:
        return []
    torch = _torch()
    items = []
    if mv.get("reduce") and mk._fused_ragged_reduce_kernel is not None:
        # Its sizes are excluded from specialization; only dtypes and the
        # alignment of two views vary: the output block `out[qs:qe]` and the
        # slice's document offsets.
        for sim_dt in mv.get("similarity_dtypes", (torch.float32,)):
            for out_al in (True, False):
                for doff_al in (True, False):
                    grid, args, kw = mk.ragged_reduce_call(
                        SpecTensor(sim_dt, (17, 17)), SpecTensor(torch.int64, (17,)),
                        SpecTensor(torch.int64, (17,), aligned=doff_al),
                        SpecTensor(torch.float32, (17, 16), aligned=out_al),
                        query_start=0, query_token_base=0, n_queries=17)
                    items.append(WarmItem("mv-reduce", mk._fused_ragged_reduce_kernel,
                                          grid, args, kw))
    if mv.get("fp16") and mk._gemm_ragged_maxsim is not None and mv.get("dim"):
        d = int(mv["dim"])
        # Query-token rows and documents per slice vary (adaptive slices, one
        # oversized document alone), so cover each class of both: 1, a
        # multiple of 16, anything else. The probe runs 128 tokens x 1 document.
        reps = (1, 16, 17)
        shapes = {(m, n) for m in reps for n in reps} | {(128, 1)}
        for M, n_docs in sorted(shapes):
            grid, args, kw = mk.gemm_ragged_call(
                SpecTensor(torch.float16, (M, d)), SpecTensor(torch.float16, (16, d)),
                SpecTensor(torch.int64, (n_docs + 1,)),
                SpecTensor(torch.float32, (M, n_docs)))
            items.append(WarmItem("mv-fp16", mk._gemm_ragged_maxsim, grid, args, kw))
    return items


ITEM_SOURCES: list[Callable[[RunPlan], list[WarmItem]]] = [
    _topk_items, _fold_items, _twopass_items, _sparse_items, _mv_items, _leaf_items,
    _text_bits_items,
]


def plan_items(plan: RunPlan) -> list[WarmItem]:
    items = []
    for src in ITEM_SOURCES:
        items += src(plan)
    return dedupe(items)


# ---------------------------------------------------------------------------
# Watching kernel builds
# ---------------------------------------------------------------------------

class CompileInScanError(RuntimeError):
    """A kernel compiled during the scan while NOVA_BF_STRICT_NO_COMPILE is set."""


def _kernel_name(src) -> str:
    fn = getattr(src, "fn", None)
    name = getattr(fn, "__qualname__", None) or getattr(src, "name", None) or "a kernel"
    sig = getattr(src, "signature", None)
    return f"{name}({sig})" if sig else str(name)


class CompileWatch:
    """Counts kernel builds through Triton's compilation listener
    (`knobs.compilation.listener`), which `triton.compiler.compile` calls once
    per build: with `cache_hit=True` when it loaded the kernel from Triton's
    on-disk cache, and with `cache_hit=False` after a real compile. A build
    happens only when a launch or warmup misses the process's in-memory kernel
    cache, so after the setup phase every build during the scan is a version
    the plan did not cover. Builds are counted by phase (setup, scan);
    outside both they are not counted. The listener only observes."""

    def __init__(self):
        self._lock = threading.Lock()
        self._prev = None
        self._installed = False
        self.setup = False
        self.scanning = False
        self.setup_compiles = 0
        self.setup_loads = 0
        self.scan_compiles = 0
        self.scan_loads = 0
        self.events: list[str] = []
        self._raised = 0
        self.status = "not installed"

    def listener(self, *, src=None, metadata=None, metadata_group=None, times=None,
                 cache_hit=False, **kw):
        with self._lock:
            if self.scanning:
                if cache_hit:
                    self.scan_loads += 1
                else:
                    self.scan_compiles += 1
                if len(self.events) < EVENTS_KEPT:
                    what = "loaded" if cache_hit else "compiled"
                    self.events.append(f"{what}: {_kernel_name(src)}")
                    logger.warning("precompile: %s was %s during the scan (not built "
                                   "by the setup phase)", _kernel_name(src),
                                   "loaded from Triton's disk cache" if cache_hit
                                   else "compiled")
            elif self.setup:
                if cache_hit:
                    self.setup_loads += 1
                else:
                    self.setup_compiles += 1
        if self._prev is not None:
            return self._prev(src=src, metadata=metadata, metadata_group=metadata_group,
                              times=times, cache_hit=cache_hit, **kw)
        return None

    def install(self) -> str:
        """Install the listener. Returns "ok", "no-triton" (nothing can
        compile) or "no-listener" (a Triton without the compilation listener:
        kernels still compile, but builds cannot be counted)."""
        if self._installed:
            return "ok"
        try:
            from triton import knobs
        except Exception:  # noqa: BLE001 - no Triton: nothing can compile
            self.status = "no-triton"
            return self.status
        comp = getattr(knobs, "compilation", None)
        if comp is None or not hasattr(comp, "listener"):
            self.status = "no-listener"
            return self.status
        self._prev = comp.listener
        comp.listener = self.listener
        self._installed = True
        self.status = "ok"
        return self.status

    def uninstall(self) -> None:
        self.scanning = False
        self.setup = False
        if not self._installed:
            return
        try:
            from triton import knobs
            if knobs.compilation.listener == self.listener:
                knobs.compilation.listener = self._prev
        except Exception:  # noqa: BLE001
            pass
        self._installed = False

    def check(self) -> None:
        """Raise in strict mode if the scan compiled anything since the last
        check. Called at file boundaries, outside any kernel wrapper, so the
        error ends the run instead of being taken as a kernel failure. Loads
        from Triton's disk cache are counted and logged but not refused."""
        if not strict():
            return
        if self.status == "no-listener":
            _warn_once("strict-unenforced",
                       "%s is set, but this Triton has no compilation listener, so "
                       "compiles during the scan cannot be counted or refused", STRICT_ENV)
            return
        with self._lock:
            n, self._raised = self.scan_compiles - self._raised, self.scan_compiles
            events = [e for e in self.events if e.startswith("compiled")]
        if n > 0:
            raise CompileInScanError(
                f"{n} Triton kernel version(s) compiled during the scan with "
                f"{STRICT_ENV} set; first: {events[:3]}")


_WATCH = CompileWatch()
_STATS: dict = {}


def watch() -> CompileWatch:
    return _WATCH


def reset() -> None:
    """Per-run state (the compiled versions themselves stay: they belong to
    the process)."""
    global _WATCH
    _WATCH.uninstall()
    _WATCH = CompileWatch()
    _STATS.clear()


def check() -> None:
    """`CompileWatch.check` for the run's watcher."""
    _WATCH.check()


def start_scan() -> None:
    """The scan begins: from here on every kernel build is counted."""
    _WATCH.setup = False
    _WATCH.scanning = _WATCH._installed


def finish() -> None:
    """The scan has ended (normally or not), or the run stopped before it:
    stop counting and restore the listener that was in place before the setup
    phase. The counts stay for `stats()` and `check()`."""
    if _WATCH.scan_compiles or _WATCH.scan_loads:
        logger.warning("precompile: %d kernel version(s) compiled and %d loaded from "
                       "Triton's disk cache during the scan", _WATCH.scan_compiles,
                       _WATCH.scan_loads)
    _WATCH.uninstall()


def stats() -> dict:
    out = dict(_STATS)
    out.update(watch=_WATCH.status,
               setup_compiles=_WATCH.setup_compiles, setup_loads=_WATCH.setup_loads,
               scan_compiles=_WATCH.scan_compiles, scan_loads=_WATCH.scan_loads,
               scan_builds=list(_WATCH.events))
    return out


# ---------------------------------------------------------------------------
# Compiling
# ---------------------------------------------------------------------------

def _async_mode(triton):
    """Triton's parallel-compile context, only where a failed compile removes
    its own placeholder from the kernel cache (`AsyncCompileMode.submit`
    taking a cleanup callback). A leftover placeholder would make the scan's
    launch fail, and the kernel wrappers would then switch the kernel off."""
    import inspect

    mode_cls = getattr(triton, "AsyncCompileMode", None)
    if mode_cls is None:
        return None
    try:
        params = inspect.signature(mode_cls.submit).parameters
    except (TypeError, ValueError):
        return None
    return mode_cls if "cleanup_fn" in params else None


def _drop_unfinished(items: list[WarmItem]) -> None:
    """Remove any parallel-compile placeholder that holds no compiled kernel
    from the items' kernel caches, so a launch in the scan compiles that
    version itself instead of raising the failed compile's error."""
    seen = set()
    for it in items:
        k = it.kernel
        if id(k) in seen:
            continue
        seen.add(id(k))
        for entry in list(getattr(k, "device_caches", {}).values()):
            cache = entry[0] if isinstance(entry, tuple) else None
            if not isinstance(cache, dict):
                continue
            for key, v in list(cache.items()):
                if type(v).__name__ == "FutureKernel" and getattr(v, "kernel", None) is None:
                    del cache[key]


def _device_ctx(device):
    import contextlib

    import torch

    if str(getattr(device, "type", device)).startswith("cuda"):
        return torch.cuda.device(device)
    return contextlib.nullcontext()


def _compile(items: list[WarmItem], device, async_mode=None) -> tuple[int, list[str]]:
    """Warm every item on `device`; returns (failures, failure messages).

    With Triton's parallel compile the items are first compiled on a thread
    pool with errors deferred, so every compile finishes and a failed one
    removes its placeholder. A second, serial pass then warms each item again:
    versions already built are cache hits, and each one that fails is
    compiled once more here so its error is named."""
    failures: list[str] = []

    def warm(it: WarmItem):
        return it.kernel.warmup(*it.args, grid=it.grid, **it.kwargs)

    n_workers = workers()
    with _device_ctx(device):
        if async_mode is not None and n_workers > 1 and len(items) > 1:
            from concurrent.futures import ThreadPoolExecutor
            try:
                with ThreadPoolExecutor(max_workers=n_workers) as ex:
                    with async_mode(ex, ignore_errors=True):
                        for it in items:
                            try:
                                warm(it)
                            except Exception:  # noqa: BLE001 - named by the serial pass
                                pass
            except Exception as exc:  # noqa: BLE001 - the serial pass covers it
                logger.info("precompile: parallel compile stopped (%s: %s); "
                            "continuing one version at a time", type(exc).__name__, exc)
            finally:
                _drop_unfinished(items)
        for it in items:
            try:
                warm(it)
            except Exception as exc:  # noqa: BLE001 - the scan will compile it
                failures.append(f"{it.label}: {type(exc).__name__}: {exc}")
        _drop_unfinished(items)
    return len(failures), failures


def plan_from_config(cfg, device) -> RunPlan:
    """The plan for `nova-bf precompile CONFIG`, which has no scan state. It
    loads the queries the way `run_compute` does (each vector type's rows
    restricted to its searches' row subsets) and applies the same
    configuration, then asks the same gates. It assumes each search's rows
    are a contiguous block of its vector type's query matrix, which
    `run_compute` arranges whenever it can. Multivector documents per slice
    come from a corpus sample `run_compute` takes, so here every width is
    planned."""
    import numpy as np
    import torch

    from nova_bf import compute as C
    from nova_bf import sparse_block_skip as sbs
    from nova_bf import twopass
    from nova_bf.io import Store

    twopass.set_rescore_mode(cfg.params.two_pass_rescore)
    sbs.configure(cfg.params.sparse_block_skip, cfg.params.sparse_block_skip_sub,
                  cfg.params.sparse_block_skip_elide)
    torch.backends.cuda.matmul.allow_tf32 = (bool(cfg.params.allow_tf32)
                                             and str(device).startswith("cuda"))
    specs = list(cfg.searches)
    qstore = Store(cfg.queries.path, ranged_get=cfg.params.io_ranged_get, s3=cfg.queries.s3)
    subset_cols = sorted({s.rows.column for s in specs if s.rows is not None})
    spec_rows: list = [None] * len(specs)
    vt_rows: dict = {}
    # `n_q` is the queries file's row count, as in the scan: a search without
    # a `rows` subset, and a filter one shares, span every row, whatever
    # subset another vector type's matrix is restricted to.
    n_q = None
    if subset_cols:
        pre = C._load_query_columns(qstore, cfg.queries, subset_cols)
        n_q = len(next(iter(pre.values())))
        spec_rows, vt_rows = C._resolve_spec_rows(specs, pre, n_q)
    vts = list(dict.fromkeys(s.vector_type for s in specs))
    q_by_vt, loaded = {}, 0
    for vt in vts:
        if vt == "sparse":
            Q_np = C.load_queries_sparse(qstore, cfg.queries, rows=vt_rows.get(vt))[0]
            q_by_vt[vt] = torch.zeros(Q_np.shape, dtype=torch.from_numpy(
                np.zeros(0, dtype=Q_np.dtype)).dtype, device="meta")
            loaded = Q_np.shape[0]
        elif vt == "multivector":
            flat, offs = C.load_queries_multivector(qstore, cfg.queries)[:2]
            q_by_vt[vt] = type("MVQ", (), {"flat": torch.zeros((0, flat.shape[1]))})()
            loaded = len(offs) - 1
        else:
            Q_np = C.load_queries(qstore, cfg.queries, rows=vt_rows.get(vt))[0]
            q_by_vt[vt] = torch.zeros(Q_np.shape, dtype=torch.float32, device="meta")
            loaded = Q_np.shape[0]
    if n_q is None:
        n_q = int(loaded)                # no subsets: every matrix is full height
    # One query matrix per batch group, as the scan builds them: a vector
    # type's own, or the rows of it its group asks for.
    spec_group = C._batch_group_keys(specs)
    group_rows = C._union_rows_by_key(spec_group, spec_rows, n_q) if subset_cols else {}
    q_by_group = {}
    for g in dict.fromkeys(spec_group):
        vt = C._group_vt(g)
        q = q_by_vt[vt]
        if g != vt or any(C._group_vt(h) == vt and h != vt for h in spec_group):
            rows = group_rows.get(g)
            height = n_q if rows is None else len(rows)
            q = torch.zeros((height, q.shape[1]), dtype=q.dtype, device="meta")
        q_by_group[g] = q
    spec_Q = [q_by_group[g] for g in spec_group]
    norms = {g: torch.ones(max(1, int(getattr(q_by_group[g], "shape", (1,))[0])))
             for g in q_by_group if C._group_vt(g) != "multivector"}
    spec_q_norms = [norms[spec_group[i]]
                    if s.metric == "cosine" and s.vector_type != "multivector"
                    else None for i, s in enumerate(specs)]
    spec_cos_scale = [spec_q_norms[i] if s.vector_type == "dense" and s.metric == "cosine"
                      else None for i, s in enumerate(specs)]
    configured = {"dense": cfg.params.dense_batch_size, "sparse": cfg.params.sparse_batch_size,
                  "multivector": None}
    batch = {}
    for vt in vts:
        k_floor = max(s.k for s in specs if s.vector_type == vt)
        batch[vt] = C._resolve_vt_batch_size(configured[vt], k_floor, vt, device)
    return C._precompile_plan(
        specs, spec_Q, spec_rows, n_q, batch, cfg=cfg, device=device,
        mv_docs_per_slice=None, spec_q_norms=spec_q_norms, spec_qsel=[None] * len(specs),
        spec_cos_scale=spec_cos_scale, spec_thr=None)


def prepare(cfg, device, plan: RunPlan | None = None, plan_error: str | None = None) -> dict:
    """The setup phase: compile every planned kernel version on `device` and
    install the watcher (it starts counting the scan at `start_scan()`).
    `plan` defaults to `plan_from_config(cfg, device)`; `plan_error` is a
    caller's own planning failure, recorded with the statistics. Never raises
    an Exception: a version that fails to compile here is compiled by the scan
    as it would be without this phase. Returns the phase's statistics,
    including `seconds`, and `plan_error` when no plan could be made."""
    global _STATS
    t0 = time.perf_counter()
    m = mode()
    _STATS = {"mode": m}
    if plan_error:
        _STATS["plan_error"] = plan_error
    try:
        status = _WATCH.install()
    except Exception as exc:  # noqa: BLE001
        logger.warning("precompile: could not watch Triton builds (%s: %s)",
                       type(exc).__name__, exc)
        status = _WATCH.status = "no-listener"
    if status == "no-listener":
        _warn_once("no-listener", "precompile: this Triton has no compilation listener; "
                   "kernels are still precompiled, but builds during the scan cannot "
                   "be counted (params.precompile.watch)")
    if m == "off" or status == "no-triton":
        _STATS["seconds"] = round(time.perf_counter() - t0, 3)
        return dict(_STATS)
    items, n_fail, fails = [], 0, []
    try:
        if plan is None:
            plan = plan_from_config(cfg, device)
        items = plan_items(plan)
    except Exception as exc:  # noqa: BLE001 - the setup phase must not stop the run
        logger.warning("precompile: could not plan the kernel versions (%s: %s); "
                       "kernels compile during the scan", type(exc).__name__, exc)
        _STATS["plan_error"] = f"{type(exc).__name__}: {exc}"
        items = []
    _WATCH.setup = True
    try:
        import triton
        n_fail, fails = _compile(items, device, _async_mode(triton))
    except Exception as exc:  # noqa: BLE001
        logger.warning("precompile: the setup phase failed (%s: %s); kernels compile "
                       "during the scan", type(exc).__name__, exc)
    except BaseException:
        # interrupted: no scan follows, so restore the listener here
        _WATCH.uninstall()
        raise
    finally:
        _WATCH.setup = False
    for f in fails[:5]:
        logger.warning("precompile: %s", f)
    secs = time.perf_counter() - t0
    _STATS.update(planned=len(items), built=_WATCH.setup_compiles + _WATCH.setup_loads,
                  failed=n_fail, seconds=round(secs, 3))
    logger.info("precompile: %d kernel versions in %.1f s (%d compiled, %d loaded from "
                "Triton's disk cache, %d failed)", len(items), secs, _WATCH.setup_compiles,
                _WATCH.setup_loads, n_fail)
    return dict(_STATS)
