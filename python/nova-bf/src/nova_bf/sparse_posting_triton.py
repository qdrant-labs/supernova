"""Posting-list scoring for sparse dot products.

Score directly from token posting lists without densifying the corpus
or running a separate overlap check. Each GPU program owns a query and
a block of documents. Scores start at -inf, excluding documents with
no shared tokens. Stored zero weights still count as shared tokens.

Accumulate scores in FP32, processing tokens in ascending order (hot
tokens first on the dense hot-token path). Each cell has one owner,
avoiding atomics and ensuring deterministic results. Barriers prevent
conflicting updates between tokens. Different summation orders may
produce small rounding differences.

Require finite weights and bounded partial sums to prevent overflow
into the -inf sentinel.

Check each compiled configuration against cuSPARSE on its first launch
using sampled queries. Masks must match exactly and scores must agree
within FP32 rounding bounds. Failures disable the kernel in "auto" mode
or raise an error in "posting" mode.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

BLOCK_P = 256            # postings per vectorised step
BLOCK_I = 512            # elements per step of the row initialisation
NUM_WARPS = 2
DOC_BLOCK = 512          # documents per program (0 = one program per whole row)
# Score the most frequent query tokens using a dense table and register
# accumulation instead of scattered posting-list updates.
# Requires positive weights. Set to 0 to disable.
HOT_TOKENS = int(os.environ.get("NOVA_BF_SPARSE_HOT_TOKENS", "64"))
SELF_CHECK_ROWS = 256

_OFF: str | None = None
_UNAVAILABLE: str | None = None
_LAUNCHES = 0
_SELFCHECKS = 0
_SELFCHECK_FAILURES = 0
_CHECKED: set = set()
_POLICY = "auto"          # params.sparse_kernel, for the manifest
_HOT_LAUNCHES = 0         # slices scored with the dense hot-token path
# Query-side magnitude bound for the run-wide query CSR, held through a weak
# reference.
_Q_BOUND: dict = {}
_DECLINES: dict = {}      # decline reason -> slices (manifest)
_OOM_STREAK = 0           # consecutive out-of-memory fallbacks
_OOM_WARNED = False       # the out-of-memory warning is logged once per run
OOM_STREAK_LIMIT = 3      # then the kernel is switched off for the run
MAX_GRID_Y = 65535        # CUDA grid dimension y (document blocks per slice)
MAX_SUM = 1e36            # |partial sum| bound that keeps the -inf sentinel exact

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _posting_scores(QCROW, QCOL, QVAL, CPTR, CROW, CVAL, OUT,
                        n_rows, stride_out,
                        BLOCK_P: tl.constexpr, BLOCK_I: tl.constexpr):
        q = tl.program_id(0)
        base = OUT + q.to(tl.int64) * stride_out

        # Every cell starts untouched.
        for d0 in range(0, n_rows, BLOCK_I):
            o = d0 + tl.arange(0, BLOCK_I)
            tl.store(base + o, tl.full([BLOCK_I], float("-inf"), tl.float32),
                     mask=o < n_rows)

        j0 = tl.load(QCROW + q)
        j1 = tl.load(QCROW + q + 1)
        for j in range(j0, j1):
            # Make the previous token's (or the initialisation's) stores
            # visible to every thread before this token reads the row.
            tl.debug_barrier()
            t = tl.load(QCOL + j)
            qv = tl.load(QVAL + j)
            p0 = tl.load(CPTR + t)
            p1 = tl.load(CPTR + t + 1)
            for p in range(p0, p1, BLOCK_P):
                offs = p + tl.arange(0, BLOCK_P)
                m = offs < p1
                d = tl.load(CROW + offs, mask=m, other=0)
                cv = tl.load(CVAL + offs, mask=m, other=0.0)
                # `.cg`: read through L2, never a stale L1 line, after the
                # barrier that orders the previous token's stores.
                cur = tl.load(base + d, mask=m, other=0.0, cache_modifier=".cg")
                # Untouched cells start the sum from +0.0, as the reference's
                # zero-initialised output does.
                acc = tl.where(cur == float("-inf"), 0.0, cur)
                tl.store(base + d, tl.fma(tl.broadcast_to(qv, [BLOCK_P]), cv, acc),
                         mask=m)

    @triton.jit
    def _posting_scores_blocked(QCROW, QCOL, QVAL, BPTR, CROW, CVAL, OUT,
                                n_rows, stride_out, nblk,
                                DB: tl.constexpr, BLOCK_P: tl.constexpr,
                                BLOCK_I: tl.constexpr):
        """As `_posting_scores`, but program (q, b) owns documents
        [b*DB, (b+1)*DB) of row q; `BPTR[t*nblk + b]` bounds token t's
        postings inside that block (postings are row-sorted per token)."""
        q = tl.program_id(0)
        b = tl.program_id(1)
        base = OUT + q.to(tl.int64) * stride_out
        lo = b * DB
        for d0 in range(0, DB, BLOCK_I):
            o = lo + d0 + tl.arange(0, BLOCK_I)
            # Never past this program's block: a neighbour owns those cells.
            tl.store(base + o, tl.full([BLOCK_I], float("-inf"), tl.float32),
                     mask=(o < n_rows) & (o < lo + DB))
        j0 = tl.load(QCROW + q)
        j1 = tl.load(QCROW + q + 1)
        for j in range(j0, j1):
            tl.debug_barrier()
            t = tl.load(QCOL + j)
            qv = tl.load(QVAL + j)
            k = t.to(tl.int64) * nblk + b
            p0 = tl.load(BPTR + k)
            p1 = tl.load(BPTR + k + 1)
            for p in range(p0, p1, BLOCK_P):
                offs = p + tl.arange(0, BLOCK_P)
                m = offs < p1
                d = tl.load(CROW + offs, mask=m, other=0)
                cv = tl.load(CVAL + offs, mask=m, other=0.0)
                cur = tl.load(base + d, mask=m, other=0.0, cache_modifier=".cg")
                acc = tl.where(cur == float("-inf"), 0.0, cur)
                tl.store(base + d, tl.fma(tl.broadcast_to(qv, [BLOCK_P]), cv, acc),
                         mask=m)

    @triton.jit
    def _posting_scores_hot(QCROW, QCOL, QVAL, HOTIDX, HOT, BPTR, CROW, CVAL, OUT,
                            n_rows, stride_out, nblk,
                            DB: tl.constexpr, BLOCK_P: tl.constexpr):
        """Score hot tokens from a dense table in registers, then write the
        document block once. Add cold-token scores from posting lists.
        Documents with no shared tokens remain at -inf.

        Requires strictly positive corpus weights so zero means the token
        is absent. Both hot and cold tokens are processed in ascending order.
        """
        q = tl.program_id(0)
        b = tl.program_id(1)
        base = OUT + q.to(tl.int64) * stride_out
        lo = b * DB
        o = lo + tl.arange(0, DB)
        om = o < n_rows
        acc = tl.zeros([DB], tl.float32)
        hit = tl.zeros([DB], tl.int32)
        j0 = tl.load(QCROW + q)
        j1 = tl.load(QCROW + q + 1)
        for j in range(j0, j1):
            h = tl.load(HOTIDX + tl.load(QCOL + j))
            if h >= 0:
                qv = tl.load(QVAL + j)
                tv = tl.load(HOT + h.to(tl.int64) * n_rows + o, mask=om, other=0.0)
                hit = hit | (tv != 0.0).to(tl.int32)
                acc = tl.fma(tl.broadcast_to(qv, [DB]), tv, acc)
        tl.store(base + o, tl.where(hit != 0, acc, float("-inf")), mask=om)
        for j in range(j0, j1):
            t = tl.load(QCOL + j)
            h = tl.load(HOTIDX + t)
            if h < 0:
                # Orders this token's reads after the block store above and
                # after the previous cold token's stores (see the blocked kernel).
                tl.debug_barrier()
                qv = tl.load(QVAL + j)
                k = t.to(tl.int64) * nblk + b
                p0 = tl.load(BPTR + k)
                p1 = tl.load(BPTR + k + 1)
                for p in range(p0, p1, BLOCK_P):
                    offs = p + tl.arange(0, BLOCK_P)
                    m = offs < p1
                    d = tl.load(CROW + offs, mask=m, other=0)
                    cv = tl.load(CVAL + offs, mask=m, other=0.0)
                    cur = tl.load(base + d, mask=m, other=0.0, cache_modifier=".cg")
                    a = tl.where(cur == float("-inf"), 0.0, cur)
                    tl.store(base + d, tl.fma(tl.broadcast_to(qv, [BLOCK_P]), cv, a),
                             mask=m)

except Exception as exc:  # no triton, or an API that moved
    triton = tl = None
    _posting_scores = None
    _posting_scores_blocked = None
    _posting_scores_hot = None
    _UNAVAILABLE = f"{type(exc).__name__}: {exc}"

# Running under Triton's CPU interpreter (tests): the kernels accept CPU
# tensors.
_INTERPRETED = type(_posting_scores).__name__ == "InterpretedFunction"


class KernelMismatch(RuntimeError):
    """A launch disagreed with the cuSPARSE reference in its self-check.
    The kernel is already disabled for the run when this is raised."""


def reset() -> None:
    """Per-run state: a kernel disabled by one run is retried by the next."""
    global _OFF, _LAUNCHES, _SELFCHECKS, _SELFCHECK_FAILURES
    _OFF = None
    _LAUNCHES = 0
    _SELFCHECKS = 0
    _SELFCHECK_FAILURES = 0
    _CHECKED.clear()
    _Q_BOUND.clear()
    _DECLINES.clear()
    global _OOM_STREAK, _OOM_WARNED, _POLICY, _HOT_LAUNCHES
    _OOM_STREAK = 0
    _OOM_WARNED = False
    _POLICY = "auto"          # run_compute sets the run's policy after reset()
    _HOT_LAUNCHES = 0
    _HOT_PLAN.clear()
    _FUSED_OFF.clear()
    _FUSED_STATS.update({"slices": 0, "bm_slices": 0})
    from nova_bf import sparse_block_skip

    sparse_block_skip.reset()


def note_oom() -> None:
    """A slice ran out of memory on the kernel path and fell back. Warn once;
    after OOM_STREAK_LIMIT in a row, stop trying for the run (each failed
    attempt costs a postings build plus a launch before the cuSPARSE retry).
    Declined slices are not kernel attempts and neither extend nor break the
    streak; a slice scored by the kernel ends it."""
    global _OOM_STREAK, _OOM_WARNED
    _OOM_STREAK += 1
    note_decline("out of memory")
    if not _OOM_WARNED:
        _OOM_WARNED = True
        logger.warning(
            "sparse posting-list kernel ran out of GPU memory on a slice; that "
            "slice is scored on the cuSPARSE path (consider a smaller "
            "params.sparse_batch_size)")
    if _OOM_STREAK >= OOM_STREAK_LIMIT:
        kernel_disable(f"{_OOM_STREAK} consecutive out-of-memory fallbacks")


def note_kernel_slice() -> None:
    """A slice was scored by the kernel (resets the out-of-memory streak)."""
    global _OOM_STREAK
    _OOM_STREAK = 0

def set_policy(policy: str) -> None:
    """Record `params.sparse_kernel` so the manifest says what was asked for."""
    global _POLICY
    _POLICY = policy


def kernel_off() -> str | None:
    """Why the kernel is not in use for this run, or `None`."""
    if os.environ.get("NOVA_BF_NO_SPARSE_POSTING"):
        return "NOVA_BF_NO_SPARSE_POSTING"
    if _posting_scores is None:
        return f"triton unavailable ({_UNAVAILABLE})"
    return _OFF


def kernel_disable(reason: str) -> None:
    global _OFF
    if _OFF is None:
        _OFF = reason
        logger.warning(
            "sparse posting-list kernel is off for the rest of this run: %s. "
            "Sparse slices use the cuSPARSE path from here on.", reason)


def usage() -> dict:
    return {"permitted": (_POLICY != "cusparse"
                          and not os.environ.get("NOVA_BF_NO_SPARSE_POSTING")),
            "policy": _POLICY,
            "launches": _LAUNCHES, "unavailable": kernel_off(),
            "selfchecks": _SELFCHECKS,
            "selfcheck_failures": _SELFCHECK_FAILURES,
            "hot_launches": _HOT_LAUNCHES,
            "hot_tokens": HOT_TOKENS,
            "declines": dict(_DECLINES),
            # slices whose layout the layout kernels built (and how many of
            # those also built block skip's maxima); why it stopped, if so
            "fused_layout": {"slices": _FUSED_STATS["slices"],
                             "bm_slices": _FUSED_STATS["bm_slices"],
                             "disabled": _FUSED_OFF[0] if _FUSED_OFF else None},
            "block_skip": _block_skip_usage()}


def _block_skip_usage() -> dict:
    from nova_bf import sparse_block_skip

    return sparse_block_skip.usage()


def note_decline(reason: str) -> None:
    """Count a slice that took the cuSPARSE path, by reason (manifest)."""
    key = reason.split(" (")[0]
    _DECLINES[key] = _DECLINES.get(key, 0) + 1


def decline_reason(q_csr, Cb, cmax: float | None = None) -> str | None:
    """Why this slice cannot use the kernel, or `None`. Per-slice reasons are
    counted for the manifest (`usage()["declines"]`)."""
    why = _decline_reason(q_csr, Cb, cmax)
    if why is not None:
        note_decline(why)
    return why


def _decline_reason(q_csr, Cb, cmax: float | None = None) -> str | None:
    off = kernel_off()
    if off is not None:
        return off
    if q_csr.device != Cb.device:
        return "query and corpus on different devices"
    if Cb.device.type != "cuda" and not _INTERPRETED:
        return "not a CUDA slice"
    import torch

    # Explicit dtype, not itemsize: int32 / other 4-byte types must decline.
    if q_csr.values().dtype != torch.float32 or Cb.values().dtype != torch.float32:
        return "values are not float32"
    if int(q_csr.shape[1]) != int(Cb.shape[1]):
        return "query and corpus vocabularies differ"
    if DOC_BLOCK and -(-int(Cb.shape[0]) // DOC_BLOCK) > MAX_GRID_Y:
        return f"slice too wide for the launch grid ({int(Cb.shape[0])} rows)"
    return _magnitude_reason(q_csr, Cb, cmax)


def _query_bound(q_csr):
    """(max over queries of sum |q|, all query weights finite), cached per run."""
    import torch

    import weakref

    hit = _Q_BOUND.get("q")
    if hit is not None and hit[0]() is q_csr:
        return hit[1], hit[2]
    v = q_csr.values()
    finite = bool(torch.isfinite(v).all()) if v.numel() else True
    if v.numel() and finite:
        rows = torch.repeat_interleave(
            torch.arange(int(q_csr.shape[0]), device=v.device),
            q_csr.crow_indices().diff())
        l1 = torch.zeros(int(q_csr.shape[0]), dtype=torch.float64, device=v.device)
        l1.index_add_(0, rows, v.abs().double())
        qmax = float(l1.max())
    else:
        qmax = 0.0
    _Q_BOUND["q"] = (weakref.ref(q_csr), qmax, finite)   # one run-wide query matrix
    return qmax, finite


def _magnitude_reason(q_csr, Cb, cmax: float | None = None) -> str | None:
    """Refuse slices whose partial sums could overflow fp32 (where the `-inf`
    untouched sentinel would stop being exact) or that hold non-finite weights.
    One scalar device read per slice."""
    import torch

    qmax, qfinite = _query_bound(q_csr)
    if not qfinite:
        return "non-finite query weight"
    cv = Cb.values()
    if cv.numel() == 0:
        return None
    if cmax is None:
        cmax = float(cv.abs().max())      # device reduction + one sync
    if cmax != cmax or cmax == float("inf"):
        return "non-finite corpus weight"
    if qmax * cmax >= MAX_SUM:
        return f"weights large enough to overflow fp32 sums ({qmax:.3g} x {cmax:.3g})"
    return None


def corpus_postings(Cb):
    """Regroup a CSR slice `(rows, vocab)` by token.

    Returns `(ptr, rows, vals)`: for token `t`, its documents are
    `rows[ptr[t]:ptr[t+1]]` in ascending order with weights `vals[...]`.
    """
    import torch

    n_rows, vocab = int(Cb.shape[0]), int(Cb.shape[1])
    crow = Cb.crow_indices()
    col = Cb.col_indices().to(torch.int64)
    vals = Cb.values()
    nnz = int(vals.numel())               # tensor metadata: no device sync
    # Avoid device-to-host syncs using output_size and scatter_add_.
    # Assumes crow starts at 0 and ends at nnz.
    row = torch.repeat_interleave(
        torch.arange(n_rows, device=col.device, dtype=torch.int64), crow.diff(),
        output_size=nnz)
    # (token, row) keys are unique after `_remap_sparse_file`'s coalesce, so a
    # stable sort is not needed for determinism; it is used anyway so equal
    # keys (if any slipped through) keep CSR order.
    order = torch.argsort(col * max(1, n_rows) + row, stable=True)
    counts = torch.zeros(vocab, dtype=torch.int64, device=col.device)
    counts.scatter_add_(0, col, torch.ones_like(col))
    ptr = torch.zeros(vocab + 1, dtype=torch.int64, device=col.device)
    torch.cumsum(counts, 0, out=ptr[1:])
    return ptr, row.index_select(0, order).to(torch.int32), vals.index_select(0, order)


def block_ptr(ptr, prow, vocab: int, n_rows: int, db: int):
    """Per-(token, document block) posting offsets: entry `t*nblk + b` starts
    token t's postings with row in block b. Postings are (token, row) sorted,
    so (token, block) keys are already in order."""
    import torch

    nblk = max(1, -(-n_rows // db))
    tok = torch.repeat_interleave(
        torch.arange(vocab, device=ptr.device, dtype=torch.int64), ptr.diff(),
        output_size=int(prow.numel()))
    key = tok * nblk + prow.to(torch.int64) // db
    counts = torch.zeros(vocab * nblk, dtype=torch.int64, device=ptr.device)
    counts.scatter_add_(0, key, torch.ones_like(key))
    bptr = torch.zeros(vocab * nblk + 1, dtype=torch.int64, device=ptr.device)
    torch.cumsum(counts, 0, out=bptr[1:])
    return bptr, nblk


_HOT_PLAN: dict = {}


def hot_plan(q_csr):
    """Select the HOT_TOKENS tokens appearing in the most queries, breaking
    ties by lower token ID. Map each token to its dense table row or -1.

    Cache the selection for the run so all ranks use the same hot tokens.
    Return (None, 0) if disabled, the layout is unblocked, or query weights
    are not strictly positive."""
    import weakref

    import torch

    hit = _HOT_PLAN.get("q")
    if hit is not None and hit[0]() is q_csr and hit[3] == (HOT_TOKENS, DOC_BLOCK):
        return hit[1], hit[2]
    hotidx, n_hot = None, 0
    v = q_csr.values()
    vocab = int(q_csr.shape[1])
    if HOT_TOKENS > 0 and DOC_BLOCK and v.numel() and vocab:
        if bool((v > 0).all()):
            col = q_csr.col_indices().to(torch.int64)
            freq = torch.zeros(vocab, dtype=torch.int64, device=col.device)
            freq.scatter_add_(0, col, torch.ones_like(col))
            n_hot = min(HOT_TOKENS, vocab)
            # stable order on ties: sort by (-freq, token id)
            order = torch.argsort(-freq * (vocab + 1) + torch.arange(vocab, device=col.device))
            top = order[:n_hot]
            hotidx = torch.full((vocab,), -1, dtype=torch.int32, device=col.device)
            hotidx[top] = torch.arange(n_hot, dtype=torch.int32, device=col.device)
    _HOT_PLAN["q"] = (weakref.ref(q_csr), hotidx, n_hot, (HOT_TOKENS, DOC_BLOCK))
    return hotidx, n_hot


def hot_table(ptr, prow, pval, hotidx, n_hot: int, n_rows: int, vocab: int):
    """Flat float32 table whose first `n_hot * n_rows` entries are the dense
    `(n_hot, n_rows)` hot-token weights of this slice (0 = absent). Readers
    only ever index rows `< n_hot`.

    Every cold posting is written to its OWN slot in a trailing scratch region
    (`n_hot * n_rows + posting index`), so all `index_put_` destinations are
    distinct -- duplicate destinations would be an unspecified-winner write
    -- while the build still needs no masking, compaction or host sync. Hot
    destinations are distinct because (token, row) postings are unique
    (`_remap_sparse_file` coalesces every corpus file)."""
    import torch

    nnz = int(prow.numel())
    tok = torch.repeat_interleave(
        torch.arange(vocab, device=ptr.device, dtype=torch.int64), ptr.diff(),
        output_size=nnz)
    h = hotidx.index_select(0, tok).to(torch.int64)
    base = n_hot * n_rows
    dest = torch.where(h >= 0, h * n_rows + prow.to(torch.int64),
                       base + torch.arange(nnz, device=ptr.device, dtype=torch.int64))
    table = torch.zeros(base + nnz, dtype=torch.float32, device=ptr.device)
    table.index_put_((dest,), pval)
    return table


# --- fused layout build --------------------------

LAYOUT_BLOCK = 256       # CSR entries per vectorised step of a row's program

try:
    if triton is None:
        raise RuntimeError(_UNAVAILABLE)

    @triton.jit(do_not_specialize=["nblk"])
    def _layout_count(CROW, COL, CNT, nblk,
                      DB_SHIFT: tl.constexpr, BLOCK: tl.constexpr):
        """Program r: add one to `CNT[1 + token * nblk + block(r)]` for every
        entry of CSR row r. A running sum over `CNT` then gives the
        per-(token, block) posting offsets."""
        r = tl.program_id(0)
        p0 = tl.load(CROW + r)
        p1 = tl.load(CROW + r + 1)
        b = (r >> DB_SHIFT).to(tl.int64)
        for p in range(p0, p1, BLOCK):
            offs = p + tl.arange(0, BLOCK)
            m = offs < p1
            t = tl.load(COL + offs, mask=m, other=0).to(tl.int64)
            tl.atomic_add(CNT + 1 + t * nblk + b, tl.full([BLOCK], 1, tl.int64),
                          mask=m, sem="relaxed")

    @triton.jit(do_not_specialize=["nblk", "n_rows", "n_sub"])
    def _layout_place(CROW, COL, VAL, CUR, PROW, PVAL, HOTIDX, HOT, QMAP, BM,
                      nblk, n_rows, n_sub,
                      DB_SHIFT: tl.constexpr, BLOCK: tl.constexpr,
                      HAS_HOT: tl.constexpr, SUB_SHIFT: tl.constexpr):
        """Move each entry of CSR row r into its posting list.

        Atomic updates to CUR group entries by token and block. Order within
        each group does not affect scoring because each posting represents
        a distinct document.

        With HAS_HOT, also store hot-token weights in the dense table.
        With SUB_SHIFT >= 0, update block-max weights in BM using integer
        comparisons of positive FP32 bit patterns.
        """
        r = tl.program_id(0)
        p0 = tl.load(CROW + r)
        p1 = tl.load(CROW + r + 1)
        b = (r >> DB_SHIFT).to(tl.int64)
        for p in range(p0, p1, BLOCK):
            offs = p + tl.arange(0, BLOCK)
            m = offs < p1
            t = tl.load(COL + offs, mask=m, other=0).to(tl.int64)
            v = tl.load(VAL + offs, mask=m, other=0.0)
            pos = tl.atomic_add(CUR + t * nblk + b, tl.full([BLOCK], 1, tl.int64),
                                mask=m, sem="relaxed")
            tl.store(PROW + pos, tl.full([BLOCK], 0, tl.int32) + r, mask=m)
            tl.store(PVAL + pos, v, mask=m)
            if HAS_HOT:
                h = tl.load(HOTIDX + t, mask=m, other=-1)
                tl.store(HOT + h.to(tl.int64) * n_rows + r, v, mask=m & (h >= 0))
            if SUB_SHIFT >= 0:
                c = tl.load(QMAP + t, mask=m, other=-1)
                tl.atomic_max(BM + c.to(tl.int64) * n_sub + (r >> SUB_SHIFT),
                              v.to(tl.int32, bitcast=True), mask=m & (c >= 0),
                              sem="relaxed")

except Exception:  # no triton, or an API that moved
    _layout_count = None
    _layout_place = None


_FUSED_OFF: list = []     # [reason] once the fused build failed in this run
_FUSED_STATS = {"slices": 0, "bm_slices": 0}


def _build_fused(q_csr, Cb, hotidx, n_hot: int, want_bm: bool):
    """`build_layout_fused` for `scores`, or None when the slice must take
    the tensor-operation build (not supported, or the fused build failed:
    then it stays off for the run). Out of memory propagates, as it does
    from the other builders."""
    if fused_layout_reason(Cb) is not None:
        return None
    qmap, n_qv, sub = None, 0, None
    if want_bm and hotidx is not None:
        from nova_bf import sparse_block_skip as sbs

        s = sbs.sub_block()
        if s and s & (s - 1) == 0:
            qmap, qtok, _, _ = sbs.query_plan(q_csr)
            n_qv, sub = int(qtok.numel()), s
    try:
        got = build_layout_fused(Cb, hotidx, n_hot, qmap=qmap, n_qv=n_qv, sub=sub)
    except Exception as exc:
        from nova_bf.twopass import is_oom

        if is_oom(exc):
            raise
        _FUSED_OFF.append(f"{type(exc).__name__}: {exc}")
        logger.warning("sparse fused layout build failed (%s); using the "
                       "tensor-operation build for the rest of the run", _FUSED_OFF[0])
        return None
    _FUSED_STATS["slices"] += 1
    _FUSED_STATS["bm_slices"] += int(got[5] is not None)
    return got


def fused_layout_reason(Cb, db: int | None = None) -> str | None:
    """Why this slice's layout cannot be built by the layout kernels, or None."""
    import torch

    db = DOC_BLOCK if db is None else db
    if _layout_count is None:
        return "triton unavailable"
    if _FUSED_OFF:
        return _FUSED_OFF[0]
    if not db or db & (db - 1):
        return "document block is not a power of two"
    if not (Cb.is_cuda or _INTERPRETED):
        return "not on a GPU"
    if Cb.col_indices().dtype not in (torch.int32, torch.int64):
        return "column id type"
    return None


def _layout_meta(db: int, has_hot: bool, sub: int | None) -> dict:
    return {"DB_SHIFT": db.bit_length() - 1, "BLOCK": LAYOUT_BLOCK,
            "HAS_HOT": bool(has_hot),
            "SUB_SHIFT": -1 if sub is None else sub.bit_length() - 1,
            "num_warps": NUM_WARPS}


def layout_calls(crow, col, vals, cnt, cur, prow, pval, hotidx, table, qmap, bm,
                 n_rows: int, nblk: int, n_sub: int, db: int, sub: int | None):
    """Return the two layout kernel launches as (kernel, grid, args, kwargs).

    Shared by build_layout_fused and precompile to ensure matching kernel
    specializations. When the hot table or block maxima are disabled,
    unused arguments receive col/vals as placeholders.
    """
    meta = _layout_meta(db, hotidx is not None, sub if bm is not None else None)
    count_meta = {"DB_SHIFT": meta["DB_SHIFT"], "BLOCK": meta["BLOCK"],
                  "num_warps": meta["num_warps"]}
    hi = hotidx if hotidx is not None else col
    tb = table if table is not None else vals
    qm = qmap if bm is not None else col
    b = bm if bm is not None else col
    return [
        (_layout_count, (n_rows,), (crow, col, cnt, nblk), count_meta),
        (_layout_place, (n_rows,),
         (crow, col, vals, cur, prow, pval, hi, tb, qm, b, nblk, n_rows, n_sub), meta),
    ]


def build_layout_fused(Cb, hotidx=None, n_hot: int = 0, db: int | None = None,
                       qmap=None, n_qv: int = 0, sub: int | None = None):
    """Build the blocked posting layout from a CSR slice in two kernel launches.

    Returns (ptr, prow, pval, (bptr, nblk), table, bm).
    Matches the standard layout, except posting order within each
    (token, block) group is unspecified and the hot table has no scratch
    region. bm contains per-token sub-block maxima when qmap is provided,
    otherwise None.

    The caller must check fused_layout_reason first.
    Runs entirely on the device without host synchronization.
    """
    import torch

    db = DOC_BLOCK if db is None else db
    n_rows, vocab = int(Cb.shape[0]), int(Cb.shape[1])
    crow = Cb.crow_indices()
    col = Cb.col_indices()
    vals = Cb.values()
    dev = col.device
    nnz = int(vals.numel())
    nblk = max(1, -(-n_rows // db))
    cnt = torch.zeros(vocab * nblk + 1, dtype=torch.int64, device=dev)
    prow = torch.empty(nnz, dtype=torch.int32, device=dev)
    pval = torch.empty(nnz, dtype=torch.float32, device=dev)
    table = None
    if hotidx is not None:
        table = torch.zeros(max(1, n_hot * n_rows), dtype=torch.float32, device=dev)
    bm, n_sub = None, 0
    if qmap is not None and sub:
        n_sub = -(-n_rows // sub)
        bm = torch.zeros(max(1, n_qv * n_sub), dtype=torch.int32, device=dev)
    # `cur` is not known yet: the count launch only needs `cnt`.
    calls = layout_calls(crow, col, vals, cnt, cnt, prow, pval, hotidx, table,
                         qmap, bm, n_rows, nblk, n_sub, db, sub)
    kernel, grid, args, kwargs = calls[0]
    kernel[grid](*args, **kwargs)
    bptr = cnt.cumsum_(0)
    cur = bptr.clone()
    kernel, grid, args, kwargs = layout_calls(
        crow, col, vals, cnt, cur, prow, pval, hotidx, table, qmap, bm,
        n_rows, nblk, n_sub, db, sub)[1]
    kernel[grid](*args, **kwargs)
    ptr = bptr[::nblk].contiguous()
    return ptr, prow, pval, (bptr, nblk), table, bm


def posting_call(qcrow, qcol, qval, ptr, prow, pval, n_rows: int, out, n_q: int,
                 bptr=None, hot=None):
    """`(kernel, grid, args, kwargs)` of one posting-kernel launch: the hot,
    blocked or per-row kernel, as `_launch` picks it. `bptr` is
    `(block offsets, nblk)` and required when DOC_BLOCK is set. Shared by
    `_launch` and `nova_bf.precompile`, so the version compiled ahead of the
    scan is exactly the one the scan asks for; tensor metadata only."""
    if DOC_BLOCK:
        bp, nblk = bptr
        if hot is not None:
            hotidx, table = hot
            return (_posting_scores_hot, (n_q, nblk),
                    (qcrow, qcol, qval, hotidx, table, bp, prow, pval, out,
                     n_rows, out.stride(0), nblk),
                    dict(DB=DOC_BLOCK, BLOCK_P=min(BLOCK_P, DOC_BLOCK),
                         num_warps=NUM_WARPS))
        return (_posting_scores_blocked, (n_q, nblk),
                (qcrow, qcol, qval, bp, prow, pval, out,
                 n_rows, out.stride(0), nblk),
                dict(DB=DOC_BLOCK, BLOCK_P=min(BLOCK_P, DOC_BLOCK),
                     BLOCK_I=min(BLOCK_I, DOC_BLOCK), num_warps=NUM_WARPS))
    return (_posting_scores, (n_q,),
            (qcrow, qcol, qval, ptr, prow, pval, out, n_rows, out.stride(0)),
            dict(BLOCK_P=BLOCK_P, BLOCK_I=BLOCK_I, num_warps=NUM_WARPS))


def _launch(q_csr, ptr, prow, pval, n_rows, out, bptr=None, hot=None):
    """`hot = (hotidx, table)` selects the dense hot-token kernel."""
    qcrow = q_csr.crow_indices()
    qcol = q_csr.col_indices()
    qval = q_csr.values()
    n_q = int(q_csr.shape[0])
    if n_q == 0 or n_rows == 0:
        return
    if DOC_BLOCK and bptr is None:
        bptr = block_ptr(ptr, prow, int(q_csr.shape[1]), n_rows, DOC_BLOCK)
    kernel, grid, args, kwargs = posting_call(qcrow, qcol, qval, ptr, prow, pval,
                                              n_rows, out, n_q, bptr, hot)
    kernel[grid](*args, **kwargs)


def scores(q_csr, Cb, cmin: float | None = None, skip_thr=None,
           return_skip: bool = False):
    """Return FP32 dot-product scores of shape (n_q, n_rows), with -inf
    for pairs sharing no tokens. Callers must check decline_reason first.
    Raise KernelMismatch if the first-launch check fails.

    The dense hot-token path requires a positive minimum corpus weight.
    skip_thr enables block-max skipping: one packed key per query row, the
    minimum over the slice's readers of their effective top-k thresholds
    (own state raised to any exchanged cross-worker threshold).

    With return_skip=True, return (scores, mask). Skipped cells may be
    unwritten, so callers must use the mask or materialize it before reading.
    """
    import torch

    global _LAUNCHES, _HOT_LAUNCHES

    if skip_thr is not None and not return_skip:
        # Skipped cells may be left unwritten; without the mask the caller
        # could read uninitialised memory as scores.
        raise ValueError("scores(skip_thr=...) requires return_skip=True")
    n_q, n_rows = int(q_csr.shape[0]), int(Cb.shape[0])
    from nova_bf.profiling import slice_mark

    out = torch.empty((n_q, n_rows), dtype=torch.float32, device=Cb.device)
    if n_q == 0 or n_rows == 0:
        # nothing to score: no launch, nothing to check
        return (out, None) if return_skip else out
    with slice_mark("bf_sparse_postings"):
        # The hot kernel's register block is `tl.arange(0, DOC_BLOCK)`, which
        # needs a power of two; other blocked sizes keep the plain kernel.
        hotidx, n_hot = None, 0
        if (DOC_BLOCK and cmin is not None and cmin > 0
                and DOC_BLOCK & (DOC_BLOCK - 1) == 0):
            hotidx, n_hot = hot_plan(q_csr)
        hot = None
        bm = None
        fused = None
        if DOC_BLOCK:
            from nova_bf import sparse_block_skip as _sbs

            # The maxima are only worth building for a slice the adaptive
            # gate is expected to let through; if the guess is wrong the
            # skip builds them itself.
            fused = _build_fused(q_csr, Cb, hotidx, n_hot,
                                 skip_thr is not None and _sbs.active()
                                 and _sbs.likely_to_skip())
        if fused is not None:
            ptr, prow, pval, bptr, table, bm = fused
            if hotidx is not None:
                hot = (hotidx, table)
        else:
            # Without the layout kernels (no Triton, not on a GPU, a block
            # size that is not a power of two, or a failed build): the
            # tensor-operation builders.
            ptr, prow, pval = corpus_postings(Cb)
            bptr = (block_ptr(ptr, prow, int(Cb.shape[1]), n_rows, DOC_BLOCK)
                    if DOC_BLOCK and n_rows else None)
            if bptr is not None and hotidx is not None:
                hot = (hotidx, hot_table(ptr, prow, pval, hotidx, n_hot, n_rows,
                                         int(Cb.shape[1])))
    mask = None
    if skip_thr is not None:
        from nova_bf import sparse_block_skip

        if sparse_block_skip.active():
            # Never raises for skip-side failures: it switches skipping off
            # (or declines this slice) and returns None, and the slice is
            # scored below exactly as without skipping.
            mask = sparse_block_skip.try_skip(q_csr, Cb, ptr, prow, pval, bptr, hot,
                                              n_rows, out, skip_thr, cmin, bm=bm)
            if mask is not None:
                def _rescore(q_csr=q_csr, Cb=Cb, ptr=ptr, prow=prow, pval=pval,
                             n_rows=n_rows, out=out, bptr=bptr, hot=hot):
                    # Same first-launch check per compile key as the
                    # ordinary path: a never-seen variant is self-checked.
                    _launch_checked(q_csr, Cb, ptr, prow, pval, n_rows, out, bptr, hot)
                mask.rescore = _rescore
                _LAUNCHES += 1
                _HOT_LAUNCHES += 1
                return (out, mask) if return_skip else out
        elif sparse_block_skip.mode() != "off":
            sparse_block_skip.decline("disabled")
    _launch_checked(q_csr, Cb, ptr, prow, pval, n_rows, out, bptr, hot)
    _LAUNCHES += 1                # slices actually scored by the kernel
    _HOT_LAUNCHES += int(hot is not None)
    return (out, None) if return_skip else out


def _launch_checked(q_csr, Cb, ptr, prow, pval, n_rows, out, bptr, hot) -> None:
    """Launch the unskipped kernel into `out` and, on the first launch of
    its compile key, check it against cuSPARSE (`_self_check`). Used by the
    ordinary path and by the block-skip `rescore` fallback alike."""
    from nova_bf.profiling import slice_mark

    try:
        with slice_mark("bf_sparse_posting_kernel"):
            _launch(q_csr, ptr, prow, pval, n_rows, out, bptr, hot)
    except Exception as exc:
        from nova_bf.twopass import is_oom

        if not is_oom(exc):
            kernel_disable(f"{type(exc).__name__}: {exc}")
        raise
    nblk = bptr[1] if bptr is not None else 0
    key = _compile_key(Cb.device,
                       (n_rows, out.stride(0), nblk),
                       (q_csr.crow_indices(), q_csr.col_indices(), q_csr.values(),
                        bptr[0] if bptr is not None else ptr, prow, pval, out)
                       + ((hot[0], hot[1]) if hot is not None else ()),
                       # the hot table's size varies per slice (scratch region)
                       # and is not a compile parameter: key only hot vs cold
                       _launch_config() + (("hot",) if hot is not None else ("cold",)))
    if key not in _CHECKED:
        try:
            _self_check(q_csr, Cb, out)
        except KernelMismatch:
            raise
        except Exception as exc:
            from nova_bf.twopass import is_oom

            # OOM: leave the key unchecked; the caller falls back for this
            # slice (auto) and a later slice re-checks. Any other failure
            # means this configuration is unverified: off.
            if not is_oom(exc):
                kernel_disable(f"self-check could not run: {type(exc).__name__}: {exc}")
            raise
        _CHECKED.add(key)


def _launch_config() -> tuple:
    """The kernel and its constexpr / launch parameters, as `_launch` uses them."""
    if DOC_BLOCK:
        return ("blocked", DOC_BLOCK, min(BLOCK_P, DOC_BLOCK),
                min(BLOCK_I, DOC_BLOCK), NUM_WARPS)
    return ("row", 0, BLOCK_P, BLOCK_I, NUM_WARPS)


def _compile_key(dev, ints, tensors, config=()):
    """What selects a separately compiled kernel: the device, the kernel and
    its constexpr/launch values (raw), Triton's specialisations of the runtime
    integer arguments (== 1, divisible by 16), and every pointer argument's
    alignment and dtype."""
    return (str(dev), tuple(config),
            tuple((int(v) == 1, int(v) % 16 == 0) for v in ints),
            tuple((t.data_ptr() % 16 == 0, str(t.dtype)) for t in tensors))


def _sample_rows(n_q: int, cap: int | None = None) -> list[int]:
    """Deterministic spread of query rows: the first, the last, and evenly
    spaced rows between. `cap` defaults to `SELF_CHECK_ROWS` at call time."""
    cap = SELF_CHECK_ROWS if cap is None else cap
    if n_q <= cap:
        return list(range(n_q))
    step = (n_q - 1) / (cap - 1)
    return sorted({int(round(i * step)) for i in range(cap)})


def reference(q_csr, Cb, rows=None, absolute=False, counts=False):
    """Compute cuSPARSE reference scores with no-overlap masking.
    `absolute=True` uses absolute weights for error bounds.
    `counts=True` also returns shared-token counts."""
    import torch

    from nova_bf.compute import (_dense_slice_t, _iter_csr_row_chunks,
                                 _dense_corpus_rows_per_chunk)

    if rows is not None:
        q_csr = _select_rows(q_csr, rows)
    if absolute:
        q_csr = torch.sparse_csr_tensor(
            q_csr.crow_indices(), q_csr.col_indices(), q_csr.values().abs(),
            size=tuple(q_csr.shape), check_invariants=False)
        Cb = torch.sparse_csr_tensor(
            Cb.crow_indices(), Cb.col_indices(), Cb.values().abs(),
            size=tuple(Cb.shape), check_invariants=False)
    ind = torch.sparse_csr_tensor(
        q_csr.crow_indices(), q_csr.col_indices(),
        torch.ones_like(q_csr.values()), size=tuple(q_csr.shape),
        check_invariants=False)
    per = _dense_corpus_rows_per_chunk(Cb, q_csr.values().element_size())
    ones = torch.ones(Cb.values().numel(), dtype=Cb.values().dtype, device=Cb.device)
    raw, hit = [], []
    for sub in _iter_csr_row_chunks(Cb, per, Cb.values()):
        raw.append(torch.matmul(q_csr, _dense_slice_t(sub, sub.values())))
    for sub in _iter_csr_row_chunks(Cb, per, ones):
        hit.append(torch.matmul(ind, _dense_slice_t(sub, sub.values())))
    raw = torch.cat(raw, 1) if len(raw) > 1 else raw[0]
    shared = torch.cat(hit, 1) if len(hit) > 1 else hit[0]
    raw = raw.masked_fill_(shared == 0, float("-inf"))
    return (raw, shared) if counts else raw


def _select_rows(q_csr, rows):
    import torch

    crow = q_csr.crow_indices()
    idx = torch.as_tensor(rows, dtype=torch.int64, device=crow.device)
    lo, hi = crow.index_select(0, idx), crow.index_select(0, idx + 1)
    counts = hi - lo
    new_crow = torch.zeros(len(rows) + 1, dtype=crow.dtype, device=crow.device)
    torch.cumsum(counts, 0, out=new_crow[1:])
    take = torch.cat([torch.arange(int(a), int(b), device=crow.device)
                      for a, b in zip(lo.tolist(), hi.tolist())]) if len(rows) else \
        torch.zeros(0, dtype=torch.int64, device=crow.device)
    return torch.sparse_csr_tensor(
        new_crow, q_csr.col_indices().index_select(0, take),
        q_csr.values().index_select(0, take),
        size=(len(rows), int(q_csr.shape[1])), check_invariants=False)


def _self_check(q_csr, Cb, out) -> None:
    """Check sampled query rows against cuSPARSE. No-overlap masks must
    match exactly, and scores must agree within FP32 rounding bounds
    based on the number and magnitude of shared-token contributions.
    NaNs fail the check."""
    import torch

    global _SELFCHECKS, _SELFCHECK_FAILURES

    rows = _sample_rows(int(q_csr.shape[0]))
    if not rows:
        return
    ref, shared = reference(q_csr, Cb, rows, counts=True)
    mag = reference(q_csr, Cb, rows, absolute=True)
    got = out.index_select(0, torch.as_tensor(rows, device=out.device))
    _SELFCHECKS += 1
    ref_dead, got_dead = torch.isneginf(ref), torch.isneginf(got)
    bad = ref_dead != got_dead
    live = ~ref_dead & ~got_dead
    eps = torch.finfo(torch.float32).eps
    tol = (2 * shared + 2) * eps * mag.clamp_min(0) + 1e-30
    bad |= live & ~((got - ref).abs() <= tol)
    n_bad = int(bad.sum())
    if n_bad:
        _SELFCHECK_FAILURES += 1
        i = int(bad.nonzero()[0, 0]), int(bad.nonzero()[0, 1])
        msg = (f"self-check: {n_bad} of {bad.numel()} sampled cells disagree "
               f"(first at sampled row {i[0]}, column {i[1]}: kernel "
               f"{float(got[i])!r} vs reference {float(ref[i])!r})")
        if _LAUNCHES > 0:
            msg += ("; earlier slices of this run used the kernel (from "
                    "configurations spot-checked on their first slice), later "
                    "ones use cuSPARSE")
        kernel_disable(msg)
        raise KernelMismatch(msg)
