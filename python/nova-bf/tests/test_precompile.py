"""`nova_bf.precompile`: planned kernel versions match the ones the real
launches ask for, the plan asks the scan's own gates, the setup phase's
parallel compile never leaves a failed placeholder behind, and the compile
watcher counts, reports and (in strict mode) refuses compiles in the scan.

CPU only: the real launch wrappers run on CPU tensors with each kernel replaced
by a recorder, so nothing compiles or launches.
"""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from nova_bf import merge_triton as mt  # noqa: E402
from nova_bf import multivector_kernels as mk  # noqa: E402
from nova_bf import precompile as pc  # noqa: E402
from nova_bf import sparse_block_skip as sb  # noqa: E402
from nova_bf import sparse_posting_triton as sp  # noqa: E402
from nova_bf import tile_rescore as tr  # noqa: E402
from nova_bf import topk_triton as tk  # noqa: E402
from nova_bf import twopass as tp  # noqa: E402

CPU = torch.device("cpu")


class Recorder:
    """Stands in for a JITFunction: records each launch's (grid, args,
    kwargs) instead of compiling or running anything."""

    def __init__(self, kernel):
        self.fn = kernel.fn
        self.params = kernel.params
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(pc.WarmItem("recorded", self, grid, args, kwargs))
        return launch


def keys(items):
    return {pc.item_key(it) for it in items}


def recorded_keys(rec):
    return keys(rec.calls)


def planned_keys(plan, label=None):
    return keys([it for it in pc.plan_items(plan) if label is None or it.label == label])


@pytest.fixture
def record(monkeypatch):
    def _record(module, name):
        rec = Recorder(getattr(module, name))
        monkeypatch.setattr(module, name, rec)
        return rec
    return _record


# ---------------------------------------------------------------------------
# Triton's specialization rules, as precompile models them
# ---------------------------------------------------------------------------

def test_int_rules_match_tritons_own_specialization():
    """The fallback rules (used without Triton) agree with Triton's."""
    from triton.backends.compiler import BaseBackend
    from triton.runtime.jit import native_specialize_impl

    for v in (1, 0, 2, 15, 16, 17, 1000, 1008, 8192, 2 ** 31 - 1, 2 ** 31, 2 ** 33, -1, -16):
        assert pc.int_class(v) == tuple(native_specialize_impl(BaseBackend, v, False, True, True)), v


def test_spectensor_specializes_like_the_tensor_it_stands_for():
    t = torch.empty(64, dtype=torch.float32)
    assert pc.arg_spec(pc.SpecTensor(torch.float32, (64,))) == pc.arg_spec(t)
    assert pc.arg_spec(pc.SpecTensor(torch.float32, (63,), aligned=False)) == pc.arg_spec(t[1:])
    assert pc.arg_spec(pc.SpecTensor(torch.float32, (60,))) == pc.arg_spec(t[4:])
    for dt in (torch.int64, torch.int32, torch.int8, torch.uint8, torch.float16):
        assert pc.arg_spec(pc.SpecTensor(dt, (3,))) == pc.arg_spec(torch.empty(3, dtype=dt))
    assert pc.arg_spec(None) == ("constexpr", None)


def test_spectensor_strides_follow_torch():
    for shape in ((7,), (3, 5), (2, 3, 4), (1, 9)):
        assert pc.SpecTensor(torch.float32, shape).stride() == torch.empty(shape).stride()
    s = pc.SpecTensor(torch.int64, (9,))
    assert s.unsqueeze(0).shape == (1, 9) and s.unsqueeze(0).stride(1) == 1
    assert pc.SpecTensor(torch.float32, (4, 4), strides=(8, 1)).contiguous().stride() == (4, 1)


# ---------------------------------------------------------------------------
# (a) the planned versions are the ones the real launches ask for
# ---------------------------------------------------------------------------

def _dense_plan(widths, n_q, k=8, metric="cosine", twopass=False, tiles=False, d=32,
                batch=64, prune=True, members=1):
    """A dense plan as `compute._precompile_plan` builds it for one score
    group (`members` searches reading one matrix)."""
    sip = metric == "cosine"
    pack = {(sip, sip, 0, True)}
    if twopass:
        pack.add((sip, False, 0, True))
        if members > 1:
            pack.add((sip, False, None, True))
    facts = [pc.SearchFacts("dense", metric, k, cos_scale=sip, n_q=n_q,
                            pack=sorted(pack, key=repr))]
    return pc.RunPlan(
        facts, device=CPU, batch={"dense": batch},
        widths={"dense": None if widths is None else set(widths)}, dim={"dense": d},
        prune=prune, tiles=tiles,
        tp_groups=[{"metric": metric, "sip": sip, "rows": n_q}] if twopass else [])


@pytest.mark.parametrize("n_cols", [64, 40, 33, 17])
def test_topk_launches_are_planned(record, n_cols):
    """Full and tail slices; one-pass (corpus norm fused) and two-pass (not);
    pruned (the default) and unpruned (NOVA_BF_NO_PRUNE)."""
    rec = record(tk, "_cutfill")
    n_q, k = 6, 8
    scores = torch.randn(n_q, n_cols)
    ordinal = torch.arange(n_cols, dtype=torch.int64)
    enc = torch.arange(n_cols, dtype=torch.int64) + 100
    scale = torch.rand(n_q) + 0.5
    cscale = torch.rand(n_cols) + 0.5
    thr = torch.full((n_q,), -(2 ** 62), dtype=torch.int64)
    for cs in (cscale, None):
        tk.topk(scores, ordinal, k, scale, thr, enc, cscale=cs)
    pruned = recorded_keys(rec)
    rec.calls.clear()
    tk.topk(scores, ordinal, k, scale, None, enc, cscale=cscale)
    unpruned = recorded_keys(rec)
    assert len(pruned) == 2 and len(unpruned) == 1
    assert pruned <= planned_keys(_dense_plan({64, n_cols}, n_q, k=k, twopass=True), "topk")
    assert unpruned <= planned_keys(_dense_plan({64, n_cols}, n_q, k=k, prune=False), "topk")
    # pruning on: unpruned versions are never planned (and the reverse)
    assert not unpruned & planned_keys(_dense_plan({64, n_cols}, n_q, k=k), "topk")
    assert not pruned & planned_keys(_dense_plan({64, n_cols}, n_q, k=k, prune=False), "topk")


def test_topk_with_a_block_skip_mask_is_planned(record):
    rec = record(tk, "_cutfill")
    n_q, k, n_cols, sub = 5, 8, 40, 16
    n_sub = -(-n_cols // sub)
    lmask = SimpleNamespace(sub=sub, klive=torch.ones(n_q, n_sub, dtype=torch.int8),
                            rowany=torch.ones(n_q, dtype=torch.int8), n_rows=n_cols,
                            note_masked=lambda: None)
    tk.topk(torch.randn(n_q, n_cols), torch.arange(n_cols, dtype=torch.int64), k,
            None, torch.full((n_q,), -(2 ** 62), dtype=torch.int64),
            torch.arange(n_cols, dtype=torch.int64), lmask=lmask)
    plan = _sparse_plan(n_q, {n_cols}, 50, block_skip=True, sub=sub, k=k)
    assert recorded_keys(rec) <= planned_keys(plan, "topk")


def test_fold_launches_are_planned(record, monkeypatch):
    """A top-k part (width k, 2-D ids), one narrow part (1-D row ids) and
    several narrow parts concatenated (2-D), pruned and not."""
    rec = record(mt, "_fold")
    # `fold` enters the tensors' CUDA device; nothing runs here, so skip that.
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    n_q, k = 6, 20
    state_k = torch.zeros(n_q, k, dtype=torch.int64)
    state_e = torch.zeros(n_q, k, dtype=torch.int64)
    live = torch.ones(n_q, dtype=torch.uint8)
    thr = torch.zeros(n_q, dtype=torch.int64)
    # widths chosen so each lands in a different compiled version
    parts = ((k, torch.zeros(n_q, k, dtype=torch.int64)),
             (3, torch.zeros(3, dtype=torch.int64)),
             (16, torch.zeros(n_q, 16, dtype=torch.int64)))
    for w, pe in parts:
        mt.fold(state_k, state_e, torch.zeros(n_q, w, dtype=torch.int64), pe, k, live, thr)
    pruned = recorded_keys(rec)
    rec.calls.clear()
    for w, pe in parts:
        mt.fold(state_k, state_e, torch.zeros(n_q, w, dtype=torch.int64), pe, k)
    unpruned = recorded_keys(rec)
    assert len(pruned) == 3 and len(unpruned) == 3
    assert pruned <= planned_keys(_dense_plan({64}, n_q, k=k), "fold")
    assert unpruned <= planned_keys(_dense_plan({64}, n_q, k=k, prune=False), "fold")
    assert not unpruned & planned_keys(_dense_plan({64}, n_q, k=k), "fold")


def _sparse_inputs(n_q=4, n_rows=40, vocab=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.rand(n_q, vocab, generator=g) < 0.3) * (torch.rand(n_q, vocab, generator=g) + 0.1)
    c = (torch.rand(n_rows, vocab, generator=g) < 0.2) * (torch.rand(n_rows, vocab, generator=g) + 0.1)
    q_csr = q.to_sparse_csr()
    q_csr = torch.sparse_csr_tensor(q_csr.crow_indices().to(torch.int64),
                                    q_csr.col_indices().to(torch.int64),
                                    q_csr.values().float(), q_csr.shape)
    return q_csr, c.float().to_sparse_csr()


def _sparse_plan(n_q, widths, vocab, block_skip=False, sub=64, k=8, elide=True):
    return pc.RunPlan([pc.SearchFacts("sparse", "dot", k, n_q=n_q)], device=CPU,
                      batch={"sparse": 64}, widths={"sparse": set(widths)},
                      sparse_q={"crow": torch.int64, "col": torch.int64,
                                "values": torch.float32, "vocab": vocab},
                      block_skip=block_skip, block_skip_sub=sub, block_skip_elide=elide)


@pytest.mark.parametrize("n_rows", [40, 64, 17])
def test_sparse_posting_launches_are_planned(record, n_rows):
    recs = [record(sp, n) for n in ("_posting_scores", "_posting_scores_blocked",
                                    "_posting_scores_hot")]
    q_csr, Cb = _sparse_inputs(n_rows=n_rows)
    ptr, prow, pval = sp.corpus_postings(Cb)
    # the corpus side is float32 weights and int32 rows on every decode path
    assert pval.dtype is torch.float32 and prow.dtype is torch.int32
    out = torch.empty(q_csr.shape[0], n_rows)
    bptr = sp.block_ptr(ptr, prow, int(Cb.shape[1]), n_rows, sp.DOC_BLOCK)
    hotidx, n_hot = sp.hot_plan(q_csr)
    table = sp.hot_table(ptr, prow, pval, hotidx, n_hot, n_rows, int(Cb.shape[1]))
    assert table.dtype is torch.float32
    sp._launch(q_csr, ptr, prow, pval, n_rows, out, bptr, None)
    sp._launch(q_csr, ptr, prow, pval, n_rows, out, bptr, (hotidx, table))
    got = set().union(*(recorded_keys(r) for r in recs))
    assert len(got) == 2
    plan = _sparse_plan(int(q_csr.shape[0]), {n_rows}, int(Cb.shape[1]))
    assert got <= planned_keys(plan, "sparse-posting")


@pytest.mark.parametrize("elide", [True, False])
def test_block_skip_launches_are_planned(record, elide):
    rbm, rbd, rps = (record(sb, n) for n in ("_block_max", "_bound",
                                              "_posting_scores_hot_skip"))
    sub, n_rows = 16, 40
    q_csr, Cb = _sparse_inputs(n_rows=n_rows)
    n_q = int(q_csr.shape[0])
    ptr, prow, pval = sp.corpus_postings(Cb)
    hotidx, n_hot = sp.hot_plan(q_csr)
    table = sp.hot_table(ptr, prow, pval, hotidx, n_hot, n_rows, int(Cb.shape[1]))
    bm = sb.build_bm(q_csr, ptr, prow, pval, (hotidx, table), n_rows, sub)
    n_sub = -(-n_rows // sub)
    sb.run_bound(q_csr, bm, n_sub, torch.zeros(n_q, dtype=torch.int64))
    out = torch.empty(n_q, n_rows)
    bptr = sp.block_ptr(ptr, prow, int(Cb.shape[1]), n_rows, sp.DOC_BLOCK)
    ctx = SimpleNamespace(klive=torch.ones(n_q, n_sub, dtype=torch.int8), n_sub=n_sub,
                          sub=sub, elided=elide)
    sb.launch(q_csr, prow, pval, n_rows, out, (hotidx, table), bptr, ctx)
    plan = _sparse_plan(n_q, {n_rows}, int(Cb.shape[1]), block_skip=True, sub=sub,
                        elide=elide)
    for rec, label in ((rbm, "block-max"), (rbd, "block-bound"), (rps, "block-skip-posting")):
        assert rec.calls, label
        assert recorded_keys(rec) <= planned_keys(plan, label), label
    # one elision setting per run: the other one's kernel is not planned
    other = _sparse_plan(n_q, {n_rows}, int(Cb.shape[1]), block_skip=True, sub=sub,
                         elide=not elide)
    assert not recorded_keys(rps) & planned_keys(other, "block-skip-posting")


@pytest.mark.skipif(sp._layout_count is None, reason="triton is not installed")
@pytest.mark.parametrize("block_skip", [False, True])
@pytest.mark.parametrize("hot", [False, True])
def test_fused_layout_launches_are_planned(record, block_skip, hot):
    """The two layout kernels, with and without the hot table and block
    skip's maxima, are compiled ahead of the scan."""
    rc, rp = record(sp, "_layout_count"), record(sp, "_layout_place")
    sub, n_rows = 16, 40
    q_csr, Cb = _sparse_inputs(n_rows=n_rows)
    # The scan copies each CSR part to the device as its own allocation;
    # `to_sparse_csr` on the CPU packs them into one, leaving the column ids
    # off a 16-byte boundary.
    Cb = torch.sparse_csr_tensor(Cb.crow_indices().clone(), Cb.col_indices().clone(),
                                 Cb.values().clone(), Cb.shape)
    hotidx, n_hot = sp.hot_plan(q_csr) if hot else (None, 0)
    kw = {}
    if block_skip and hot:
        qmap, qtok, _, _ = sb.query_plan(q_csr)
        kw = {"qmap": qmap, "n_qv": int(qtok.numel()), "sub": sub}
    sp.build_layout_fused(Cb, hotidx, n_hot, **kw)
    plan = _sparse_plan(int(q_csr.shape[0]), {n_rows}, int(Cb.shape[1]),
                        block_skip=block_skip, sub=sub)
    got = recorded_keys(rc) | recorded_keys(rp)
    assert rc.calls and rp.calls
    assert got <= planned_keys(plan, "sparse-layout")


def test_block_skip_elision_is_one_setting_per_run(monkeypatch):
    monkeypatch.setattr(sb, "_ELIDE", True)
    monkeypatch.setattr(sb, "_MODE", "on")
    assert sb.elides()
    monkeypatch.setattr(sb, "_MODE", "overhead")
    assert not sb.elides()
    monkeypatch.setattr(sb, "_MODE", "on")
    monkeypatch.setattr(sb, "_ELIDE", False)
    assert not sb.elides()


@pytest.mark.parametrize("metric,sip", [("cosine", True), ("cosine", False), ("dot", False)])
def test_tile_rescore_launches_are_planned(record, monkeypatch, metric, sip):
    """Only the norm divides the scan uses (`tile_rescore.norm_flags`) are planned."""
    rec = record(tr, "_tile_rescore")
    monkeypatch.setattr(tr, "_kernel_ok", lambda *a: True)
    monkeypatch.setattr(tr, "_self_check", lambda *a: None)
    n_q, d, n_rows = 9, 32, 40
    cfg = tp.fuse_config(pc.SpecTensor(torch.float16, (1, d)),
                         pc.SpecTensor(torch.float16, (1, d)))
    width = cfg[1]
    n_tiles = -(-n_rows // width)
    Q, C = torch.randn(n_q, d), torch.randn(n_rows, d)
    tile_live = torch.ones(n_tiles, n_q, dtype=torch.bool)
    has_cn, has_qn = tr.norm_flags(metric, sip)
    tr.rescore(Q, C, torch.arange(n_q), tile_live, width,
               torch.rand(n_rows) + 1 if has_cn else None,
               torch.rand(n_q) + 1 if has_qn else None)
    plan = _dense_plan({n_rows}, n_q, d=d, twopass=True, tiles=True, metric=metric)
    plan.tp_groups[0]["sip"] = sip
    planned = planned_keys(plan, "tile-rescore")
    assert recorded_keys(rec) <= planned and len(planned) == 1


def test_tile_rescore_norm_flags():
    assert tr.norm_flags("cosine", True) == (True, False)
    assert tr.norm_flags("cosine", False) == (True, True)
    assert tr.norm_flags("dot", True) == (False, False)


def _same_key(kernel, call_real, call_spec):
    g1, a1, k1 = call_real
    g2, a2, k2 = call_spec
    return (pc.item_key(pc.WarmItem("", kernel, g1, a1, k1))
            == pc.item_key(pc.WarmItem("", kernel, g2, a2, k2)))


def test_pass_one_builder_reads_only_metadata_and_is_planned():
    M, N, d = 9000, 40, 32
    Qh, Ch = torch.zeros(M, d, dtype=torch.float16), torch.zeros(N, d, dtype=torch.float16)
    cfg = tp.fuse_config(Qh, Ch)
    n_tiles = -(-N // cfg[1])
    real = tp.gemm_rowmax_call(Qh, Ch, torch.ones(N), torch.empty(n_tiles, M), cfg)
    spec = tp.gemm_rowmax_call(pc.SpecTensor(torch.float16, (M, d)),
                               pc.SpecTensor(torch.float16, (N, d)),
                               pc.SpecTensor(torch.float32, (N,)),
                               pc.SpecTensor(torch.float32, (n_tiles, M)), cfg)
    assert _same_key(tp._gemm_rowmax, real, spec)
    plan = _dense_plan({N}, M, d=d, twopass=True)
    assert pc.item_key(pc.WarmItem("", tp._gemm_rowmax, *real)) in planned_keys(plan, "pass-one")
    # the accumulation probe's 128 x 128 shape is planned too
    probe = tp.gemm_rowmax_call(torch.zeros(128, d, dtype=torch.float16),
                                torch.zeros(128, d, dtype=torch.float16), torch.ones(128),
                                torch.empty(-(-128 // cfg[1]), 128), cfg)
    assert pc.item_key(pc.WarmItem("", tp._gemm_rowmax, *probe)) in planned_keys(plan, "pass-one")


def test_mv_builders_read_only_metadata_and_are_planned():
    plan = pc.RunPlan([pc.SearchFacts("multivector", "dot", 8, n_q=4)], device=CPU,
                      batch={"multivector": 5}, widths={"multivector": None},
                      mv={"reduce": True, "fp16": True, "dim": 32, "docs_per_slice": 5,
                          "similarity_dtypes": (torch.float32,)})
    planned = planned_keys(plan)
    out = torch.empty(10, 7)
    for qs in (0, 3):     # an output row block that starts unaligned
        real = mk.ragged_reduce_call(torch.zeros(20, 30), torch.zeros(11, dtype=torch.int64),
                                     torch.zeros(8, dtype=torch.int64), out[qs:qs + 4],
                                     query_start=qs, query_token_base=0, n_queries=4)
        assert pc.item_key(pc.WarmItem("", mk._fused_ragged_reduce_kernel, *real)) in planned
    for M, n_docs in ((1, 1), (20, 7), (32, 16), (128, 1)):
        real = mk.gemm_ragged_call(torch.zeros(M, 32, dtype=torch.float16),
                                   torch.zeros(50, 32, dtype=torch.float16),
                                   torch.zeros(n_docs + 1, dtype=torch.int64),
                                   torch.empty(M, n_docs))
        assert pc.item_key(pc.WarmItem("", mk._gemm_ragged_maxsim, *real)) in planned, (M, n_docs)


def test_multivector_top_k_is_planned_when_slices_are_wider_than_k(record):
    """A multivector slice of more than k documents goes through the packed
    top-k; planned up to the run's documents per slice, not planned when a
    slice can never exceed k."""
    rec = record(tk, "_cutfill")
    n_q, k = 6, 8
    for n in (9, 20, 32):
        tk.topk(torch.randn(n_q, n), torch.arange(n, dtype=torch.int64), k, None,
                torch.zeros(n_q, dtype=torch.int64), torch.arange(n, dtype=torch.int64))
    mv = {"reduce": False, "fp16": False, "dim": 16, "docs_per_slice": 32}
    plan = pc.RunPlan([pc.SearchFacts("multivector", "dot", k, n_q=n_q)], device=CPU,
                      batch={"multivector": 32}, widths={"multivector": None}, mv=mv)
    assert recorded_keys(rec) <= planned_keys(plan, "topk")
    plan.mv = {**mv, "docs_per_slice": k}
    assert not planned_keys(plan, "topk")


def test_two_pass_score_row_blocks_that_start_unaligned_are_planned(record):
    """Searches sharing one score group read row blocks `plan.scores[lo:hi]`
    of one matrix; a block can start unaligned only when a row is not a
    multiple of 16 bytes."""
    rec = record(tk, "_cutfill")
    n_q, k, n = 9, 8, 33
    shared = torch.randn(3 * n_q, n)
    for lo in (0, n_q):
        block = shared[lo:lo + n_q]
        tk.topk(block, torch.arange(n, dtype=torch.int64), k, torch.rand(n_q) + 1,
                torch.zeros(n_q, dtype=torch.int64), torch.arange(n, dtype=torch.int64))
    assert len(recorded_keys(rec)) == 2        # aligned and unaligned starts differ
    plan = _dense_plan({n}, n_q, k=k, twopass=True, members=2)
    assert recorded_keys(rec) <= planned_keys(plan, "topk")
    one = _dense_plan({n}, n_q, k=k, twopass=True, members=1)
    assert not recorded_keys(rec) <= planned_keys(one, "topk")
    # with rows of 16-byte multiples (n % 4 == 0) every block is aligned
    four = _dense_plan({32}, n_q, k=k, twopass=True, members=2)
    assert all(arg_al == "D" for key in planned_keys(four, "topk")
               for arg_al in [key[1][0][1]])


@pytest.mark.parametrize("n_full", [1, 7, 100, 2047, 9000])
def test_unpadded_two_pass_heights_are_planned(record, monkeypatch, n_full):
    """Unpadded pass two hands the packer a compact score matrix of exactly
    the live rows; each member reads its row block of it. Every live count
    and split the scan can produce (a block of one row, a row count of 1 or
    not a multiple of 16, a block starting at any row) asks for a version in
    the run's real plan (`compute._precompile_plan`, two cosine searches on
    one query matrix), and pass one is planned at the full query height,
    small ones included."""
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", "slice")
    monkeypatch.delenv("NOVA_BF_NO_PRUNE", raising=False)
    monkeypatch.delenv("NOVA_BF_FUSE_AUTOTUNE", raising=False)
    if not tp.enabled():
        pytest.skip("two-pass is disabled in this environment")
    k, d = 8, 64
    Q, qn = torch.randn(n_full, d), torch.rand(n_full) + 1
    plan = _plan_for([_spec(k=k), _spec(k=k)], [Q, Q], [qn, qn], monkeypatch)
    assert plan.tp_groups == [{"metric": "cosine", "sip": True, "rows": n_full}]
    assert not plan.tiles

    rec = record(tk, "_cutfill")
    for n in (33, 40):                       # rows of 16-byte multiples or not
        for n_live in sorted({1, 2, 7, 15, 16, 17, n_full - 1, n_full} - {0}):
            if n_live > n_full:
                continue
            compact = torch.randn(n_live, n)
            cuts = sorted({0, n_live // 3, n_live})
            for lo, hi in zip(cuts, cuts[1:]):
                if hi <= lo:
                    continue
                dst = torch.arange(lo, hi)
                tk.topk(compact[lo:hi], torch.arange(n, dtype=torch.int64), k,
                        qn.index_select(0, dst),
                        torch.zeros(n_full, dtype=torch.int64).index_select(0, dst),
                        torch.arange(n, dtype=torch.int64))
    assert rec.calls
    assert recorded_keys(rec) <= planned_keys(plan, "topk")

    # Pass one at the full height: the fused kernel where it launches,
    # otherwise the unfused row max of the materialized Gram.
    N = 40
    Qh = torch.zeros(n_full, d, dtype=torch.float16)
    Ch = torch.zeros(N, d, dtype=torch.float16)
    cfg = tp.fuse_config(Qh, Ch)
    if tp.fused_launches(n_full, N, d, cfg):
        real = tp.gemm_rowmax_call(Qh, Ch, torch.ones(N),
                                   torch.empty(-(-N // cfg[1]), n_full), cfg)
        want, label = pc.WarmItem("", tp._gemm_rowmax, *real), "pass-one"
    else:
        real = tp.rowmax_scaled_call(torch.zeros(n_full, N, dtype=torch.float16),
                                     torch.ones(N), torch.empty(n_full))
        want, label = pc.WarmItem("", tp._rowmax_scaled, *real), "pass-one-unfused"
    assert pc.item_key(want) in planned_keys(plan, label), (n_full, label)


def test_pass_one_plans_the_unfused_row_max_only_where_the_fused_kernel_declines(monkeypatch):
    M, N, d = 9000, 40, 32
    planned = planned_keys(_dense_plan({N}, M, d=d, twopass=True), "pass-one-unfused")
    assert not planned                               # the fused kernel launches
    monkeypatch.setattr(tp, "fused_launches", lambda *a: False)
    plan = _dense_plan({N}, M, d=d, twopass=True)
    planned = planned_keys(plan, "pass-one-unfused")
    real = tp.rowmax_scaled_call(torch.zeros(M, N, dtype=torch.float16), torch.ones(N),
                                 torch.empty(M))
    assert keys([pc.WarmItem("", tp._rowmax_scaled, *real)]) == planned
    plan.gram_fp32 = True                            # NOVA_BF_TWOPASS_FP32_OUT
    real32 = tp.rowmax_scaled_call(torch.zeros(M, N), torch.ones(N), torch.empty(M))
    assert pc.item_key(pc.WarmItem("", tp._rowmax_scaled, *real32)) in planned_keys(
        plan, "pass-one-unfused")
    plan.tiles = True                                # tiles mode never takes it
    assert not planned_keys(plan, "pass-one-unfused")


def test_autotune_plans_no_pass_one_and_does_not_break_the_plan(monkeypatch):
    monkeypatch.setenv("NOVA_BF_FUSE_AUTOTUNE", "1")
    plan = _dense_plan(None, 9000, d=32, twopass=True, tiles=True)
    labels = {it.label for it in pc.plan_items(plan)}
    assert labels == {"topk", "fold"}


# ---------------------------------------------------------------------------
# (b) the plan: every width up to the slice size, and the scan's own gates
# ---------------------------------------------------------------------------

def test_open_widths_cover_every_width_class(monkeypatch):
    """With the widths left open every width up to the batch is considered, so
    a tail slice or a filtered slice of any surviving-row count is covered."""
    plan = _dense_plan(None, 6, k=8, batch=64)
    planned = planned_keys(plan, "topk")
    rec = Recorder(tk._cutfill)
    monkeypatch.setattr(tk, "_cutfill", rec)
    for n in range(9, 65):
        tk.topk(torch.randn(6, n), torch.arange(n, dtype=torch.int64), 8,
                torch.rand(6) + 1, torch.zeros(6, dtype=torch.int64),
                torch.arange(n, dtype=torch.int64), cscale=torch.rand(n) + 1)
    assert recorded_keys(rec) <= planned


def test_width_candidates():
    assert pc._width_candidates({3, 9, 70}, 64, lo=5) == [9, 70]
    assert pc._width_candidates({3, 9, 70}, 64, lo=5, hi=64) == [9]
    assert pc._width_candidates(None, 6, lo=2) == [2, 3, 4, 5, 6]
    assert pc._width_candidates(None, None, lo=7, hi=9) == [7, 8, 9]
    assert pc._width_candidates(None, 100, lo=7, hi=9) == [7, 8, 9]


def _cfg(two_pass="auto"):
    return SimpleNamespace(params=SimpleNamespace(
        multivector_kernel="auto", multivector_prune="fp16", two_pass=two_pass))


def _plan_for(specs, Qs, q_norms, monkeypatch, two_pass="auto", spec_thr=None):
    from nova_bf.compute import _precompile_plan
    cos = [q_norms[i] if s.vector_type == "dense" and s.metric == "cosine" else None
           for i, s in enumerate(specs)]
    return _precompile_plan(specs, Qs, [None] * len(specs), int(Qs[0].shape[0]),
                            {s.vector_type: 64 for s in specs}, cfg=_cfg(two_pass),
                            device=CPU, mv_docs_per_slice=None, spec_q_norms=q_norms,
                            spec_qsel=[None] * len(specs), spec_cos_scale=cos,
                            spec_thr=spec_thr)


def _spec(metric="cosine", vt="dense", k=8, filt=None):
    return SimpleNamespace(vector_type=vt, metric=metric, k=k, filter=filt, name=metric)


def test_plan_asks_the_scans_two_pass_gate(monkeypatch):
    """Two-pass is planned exactly when `_twopass_group_plan` (the scan's own
    gate) admits a group: `two_pass: auto`, pruning on, no TF32, every score
    group eligible under a shared Gram, and in `slice-padded` mode at least
    `PADDED_MIN_QUERY_ROWS` query rows."""
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.delenv("NOVA_BF_NO_PRUNE", raising=False)
    monkeypatch.delenv("NOVA_BF_TWOPASS_RESCORE", raising=False)
    n = 64
    Q = torch.zeros(n, 4)
    qn = torch.ones(n)
    plan = _plan_for([_spec()], [Q], [qn], monkeypatch)
    assert plan.tp_groups == ([{"metric": "cosine", "sip": True, "rows": n}]
                              if tp.enabled() else [])
    if not tp.enabled():
        pytest.skip("two-pass is disabled in this environment")
    assert sorted(plan.searches[0].pack, key=repr) == [(True, False, 0, True),
                                                       (True, True, 0, True)]
    assert not _plan_for([_spec()], [Q], [qn], monkeypatch, two_pass="off").tp_groups
    # Any query height in the unpadded modes, down to one row.
    for mode in ("slice", "tiles"):
        monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", mode)
        one = _plan_for([_spec()], [torch.zeros(1, 4)], [torch.ones(1)], monkeypatch)
        assert one.tp_groups == [{"metric": "cosine", "sip": True, "rows": 1}], mode
        assert one.tiles == (mode == "tiles")
    # `slice-padded` scores a group below its query floor in one pass.
    monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", "slice-padded")
    assert not _plan_for([_spec()], [Q], [qn], monkeypatch).tp_groups
    monkeypatch.setattr(tp, "PADDED_MIN_QUERY_ROWS", n)
    assert _plan_for([_spec()], [Q], [qn], monkeypatch).tp_groups
    monkeypatch.delenv("NOVA_BF_TWOPASS_RESCORE")
    monkeypatch.setenv("NOVA_BF_NO_PRUNE", "1")
    p = _plan_for([_spec()], [Q], [qn], monkeypatch)
    assert not p.tp_groups and not p.prune
    monkeypatch.delenv("NOVA_BF_NO_PRUNE")
    # two searches on one matrix: row blocks may start unaligned
    p = _plan_for([_spec(), _spec()], [Q, Q], [qn, qn], monkeypatch)
    assert (True, False, None, True) in p.searches[0].pack
    # a shared Gram with a group that cannot prune (euclidean) refuses two-pass
    p = _plan_for([_spec(), _spec("euclidean")], [Q, Q], [qn, None], monkeypatch)
    assert not p.tp_groups


def test_plan_honours_tf32(monkeypatch):
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    n = 64
    Q, qn = torch.zeros(n, 4), torch.ones(n)
    old = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        from nova_bf.compute import _precompile_plan
        dev = "cuda"   # the TF32 refusal applies on CUDA only
        p = _precompile_plan([_spec()], [Q], [None], n, {"dense": 64}, cfg=_cfg(),
                             device=dev, mv_docs_per_slice=None, spec_q_norms=[qn],
                             spec_qsel=[None], spec_cos_scale=[qn], spec_thr=None)
        assert not p.tp_groups
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def test_plan_asks_the_scans_block_skip_gate(monkeypatch):
    monkeypatch.setattr(sb, "_MODE", "on")
    monkeypatch.setattr(sb, "_OFF", None)
    Q = torch.zeros(10, 50)
    assert _plan_for([_spec("dot", "sparse")], [Q], [None], monkeypatch).block_skip
    assert not _plan_for([_spec("cosine", "sparse")], [Q], [torch.ones(10)],
                         monkeypatch).block_skip
    monkeypatch.setenv("NOVA_BF_NO_PRUNE", "1")
    assert not _plan_for([_spec("dot", "sparse")], [Q], [None], monkeypatch).block_skip


# ---------------------------------------------------------------------------
# (c) the parallel compile never leaves a failed placeholder in a cache
# ---------------------------------------------------------------------------

class _FakeFuture:
    """Triton 3.9's FutureKernel: resolves its compile once, removing its
    placeholder from the kernel cache if the compile failed."""

    def __init__(self, fin, clean, fut):
        self.fin, self.clean, self.future, self.kernel = fin, clean, fut, None

    def result(self, ignore_errors=False):
        if self.kernel is not None:
            return self.kernel
        try:
            k = self.future.result()
        except Exception:
            self.clean(self)
            self.future = None
            if ignore_errors:
                return None
            raise
        self.fin(k)
        self.future = None
        self.kernel = k
        return k


_FakeFuture.__name__ = "FutureKernel"
_ACTIVE: list = []


class _FakeAsyncMode:
    """Triton 3.9's AsyncCompileMode, including that `__exit__` stops at the
    first failed compile unless errors are deferred."""

    def __init__(self, executor, *, ignore_errors=False):
        self.ex, self.ignore, self.futs = executor, ignore_errors, {}

    def submit(self, key, compile_fn, finalize_fn, cleanup_fn):
        f = self.ex.submit(compile_fn)
        fk = _FakeFuture(finalize_fn, cleanup_fn, f)
        self.futs[key] = fk
        return fk

    def __enter__(self):
        _ACTIVE.append(self)
        return self

    def __exit__(self, *exc):
        _ACTIVE.pop()
        for fk in self.futs.values():
            fk.result(self.ignore)


class _FakeKernel:
    """A JITFunction whose warmup compiles (or fails) one key, through the
    active parallel-compile mode when there is one."""

    def __init__(self, failing):
        self.failing = set(failing)
        self.cache = {}
        self.device_caches = {0: (self.cache, None, None, None, None)}
        self.compiles = []

    def warmup(self, key, grid=None, **kw):
        if key in self.cache:
            return self.cache[key]
        import time

        def comp():
            time.sleep(0.01 * (len(self.compiles) % 3))
            self.compiles.append(key)
            if key in self.failing:
                raise RuntimeError(f"fail {key}")
            return f"K{key}"

        if _ACTIVE:
            def fin(k):
                self.cache[key] = k

            def clean(fk):
                if self.cache.get(key) is fk:
                    del self.cache[key]
            self.cache[key] = _ACTIVE[-1].submit(key, comp, fin, clean)
            return self.cache[key]
        k = comp()
        self.cache[key] = k
        return k


def test_parallel_compile_failures_leave_no_placeholder(monkeypatch):
    """Two failing compiles among good ones: every good version is cached,
    every failure is named once, and no placeholder of a failed compile is
    left for the scan to trip on."""
    monkeypatch.setenv(pc.WORKERS_ENV, "4")
    k = _FakeKernel(failing={"a", "b"})
    items = [pc.WarmItem(n, k, (1,), (n,), {}) for n in ("a", "b", "c", "d")]
    n_fail, fails = pc._compile(items, CPU, _FakeAsyncMode)
    assert n_fail == 2 and sorted(f.split(":")[0] for f in fails) == ["a", "b"]
    assert set(k.cache) == {"c", "d"}
    assert all(not hasattr(v, "result") for v in k.cache.values())


def test_a_leftover_unfinished_placeholder_is_dropped():
    k = _FakeKernel(failing=())
    k.cache["x"] = _FakeFuture(lambda _: None, lambda _: None, None)   # never resolved
    k.cache["y"] = "Ky"
    pc._drop_unfinished([pc.WarmItem("x", k, (1,), ("x",), {})])
    assert set(k.cache) == {"y"}


def test_serial_compile_names_failures(monkeypatch):
    k = _FakeKernel(failing={"b"})
    items = [pc.WarmItem(n, k, (1,), (n,), {}) for n in ("a", "b")]
    n_fail, fails = pc._compile(items, CPU, None)
    assert n_fail == 1 and fails[0].startswith("b:") and set(k.cache) == {"a"}


# ---------------------------------------------------------------------------
# (d) the compile watcher
# ---------------------------------------------------------------------------

def _build(watch, cache_hit=False, name="_cutfill"):
    """One kernel build as Triton's compilation listener reports it."""
    src = SimpleNamespace(fn=SimpleNamespace(__qualname__=name), signature={"S": "*fp32"})
    assert watch.listener(src=src, metadata={}, metadata_group={}, times=None,
                          cache_hit=cache_hit) is None


def test_watch_counts_builds_by_phase_and_tells_compiles_from_loads(monkeypatch):
    monkeypatch.delenv(pc.STRICT_ENV, raising=False)
    w = pc.CompileWatch()
    _build(w)                                   # outside both phases: not counted
    w.setup = True
    _build(w)
    _build(w, cache_hit=True)
    w.setup, w.scanning = False, True
    _build(w)                                   # compiled during the scan
    _build(w, cache_hit=True)                   # loaded from the disk cache
    assert (w.setup_compiles, w.setup_loads, w.scan_compiles, w.scan_loads) == (1, 1, 1, 1)
    assert [e.split(":")[0] for e in w.events] == ["compiled", "loaded"]
    w.check()                                   # not strict: no error


def test_strict_mode_refuses_compiles_not_loads(monkeypatch):
    monkeypatch.setenv(pc.STRICT_ENV, "1")
    pc.reset()
    w = pc.watch()
    w._installed = True
    pc.start_scan()
    _build(w, cache_hit=True)
    pc.check()                                  # a load is logged, not refused
    _build(w)
    with pytest.raises(pc.CompileInScanError):
        pc.check()
    pc.check()                                  # each compile is reported once
    w._installed = False
    pc.reset()


def test_finish_restores_the_previous_listener_and_stops_counting():
    from triton import knobs

    seen = []

    def prev(**kw):
        seen.append(kw["cache_hit"])

    old = knobs.compilation.listener
    knobs.compilation.listener = prev
    try:
        pc.reset()
        w = pc.watch()
        assert w.install()
        assert knobs.compilation.listener == w.listener
        pc.start_scan()
        assert w.scanning
        _build(w, cache_hit=True)
        assert seen == [True]                    # chained
        pc.finish()
        assert not w.scanning
        assert knobs.compilation.listener is prev
        assert pc.stats()["scan_loads"] == 1
    finally:
        knobs.compilation.listener = old
        pc.reset()


def test_the_watcher_is_disarmed_on_every_path_out_of_the_scan():
    """`run_compute` calls `finish()` if the scan fails to start and from the
    scan's own `finally`, and checks strict mode after it."""
    import inspect

    from nova_bf import compute

    src = inspect.getsource(compute.run_compute)
    i = src.index("_precompile.start_scan()")
    head, tail = src[:i], src[i:]
    assert head.rindex("    try:") > head.rindex("_precompile.prepare(")
    assert tail.index("except BaseException:") < tail.index("_precompile.finish()")
    rest = tail[tail.index("_precompile.finish()") + 1:]
    assert rest.index("finally:") < rest.index("_precompile.finish()") < rest.index(
        "_precompile.check()\n\n    # Wait for GPU work")


def test_bad_knobs_warn_and_use_defaults(monkeypatch):
    monkeypatch.setenv(pc.WORKERS_ENV, "lots")
    assert pc.workers() == pc.WORKERS_DEFAULT
    monkeypatch.setenv(pc.WORKERS_ENV, "0")
    assert pc.workers() == pc.WORKERS_DEFAULT
    monkeypatch.setenv(pc.WORKERS_ENV, "3")
    assert pc.workers() == 3
    monkeypatch.setenv(pc.MODE_ENV, "auto")
    assert pc.mode() == "full"
    monkeypatch.delenv(pc.MODE_ENV)
    assert pc.mode() == "full"


def test_prepare_never_raises_from_planning_and_says_why(monkeypatch):
    monkeypatch.delenv(pc.MODE_ENV, raising=False)
    pc.reset()

    def boom(cfg, device):
        raise RuntimeError("no queries")

    monkeypatch.setattr(pc, "plan_from_config", boom)
    got = pc.prepare(SimpleNamespace(), CPU)
    assert got["planned"] == 0 and "seconds" in got and "no queries" in got["plan_error"]
    pc.reset()


def test_off_mode_plans_nothing_but_still_watches(monkeypatch):
    monkeypatch.setenv(pc.MODE_ENV, "off")
    pc.reset()
    got = pc.prepare(SimpleNamespace(), CPU, _dense_plan({64}, 6))
    assert got["mode"] == "off" and "seconds" in got
    pc.start_scan()
    assert pc.watch().scanning
    pc.reset()


def test_cli_precompile_refuses_without_cuda(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from nova_bf import cli

    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    r = CliRunner().invoke(cli.main, ["precompile", str(tmp_path / "missing.yaml")])
    assert r.exit_code != 0 and "CUDA" in r.output


def test_cli_precompile_fails_when_planning_fails(monkeypatch):
    from click.testing import CliRunner

    from nova_bf import cli, compute

    monkeypatch.setattr(compute, "_select_device", lambda torch: "cuda")
    monkeypatch.setattr(cli, "load_config", lambda path: SimpleNamespace())
    monkeypatch.setattr(pc, "prepare", lambda cfg, dev: {"planned": 0, "plan_error": "boom"})
    r = CliRunner().invoke(cli.main, ["precompile", "x.yaml"])
    assert r.exit_code != 0 and "boom" in r.output
    monkeypatch.setattr(pc, "prepare", lambda cfg, dev: {"planned": 3, "failed": 0,
                                                         "seconds": 1.0})
    monkeypatch.setattr(pc, "stats", lambda: {"setup_compiles": 2, "setup_loads": 1})
    r = CliRunner().invoke(cli.main, ["precompile", "x.yaml"])
    assert r.exit_code == 0 and "2 compiled" in r.output and "1 already" in r.output


# ---------------------------------------------------------------------------
# (e) searches with a `rows` subset, wider slices, no listener
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vt,metric", [("dense", "cosine"), ("dense", "dot"),
                                       ("sparse", "dot")])
def test_one_pass_top_k_of_a_rows_subset_is_planned(record, vt, metric):
    """A search with a `rows` block reads `scores[qsel]` (a row block of the
    shared score matrix) and, for dense cosine, its query norms as a view at
    the block's first row; both can start unaligned. The scan passes them as
    they are, so the plan covers those versions."""
    from nova_bf.compute import _precompile_plan

    rec = record(tk, "_cutfill")
    NQ, LO, k = 42, 21, 8
    specs = [_spec(metric, vt), _spec(metric, vt)]
    Q = torch.zeros(NQ, 16)
    qn = torch.ones(NQ) if metric == "cosine" else None
    qsel = [None, slice(LO, NQ)]
    cos = [None, None]
    if vt == "dense" and metric == "cosine":
        cos = [qn, qn[qsel[1]].contiguous()]
        assert cos[1].data_ptr() % 16 != 0          # the scan keeps the view
    plan = _precompile_plan(specs, [Q, Q], [None, list(range(LO, NQ))], NQ, {vt: 64},
                            cfg=_cfg(), device=CPU, mv_docs_per_slice=None,
                            spec_q_norms=[qn, qn], spec_qsel=qsel, spec_cos_scale=cos,
                            spec_thr=None)
    planned = planned_keys(plan, "topk")
    for n in (33, 40, 64):
        block = torch.randn(NQ, n)[qsel[1]]
        for cs in ((torch.rand(n) + 1,) if cos[1] is not None else (None,)):
            tk.topk(block, torch.arange(n, dtype=torch.int64), k, cos[1],
                    torch.zeros(NQ - LO, dtype=torch.int64),
                    torch.arange(n, dtype=torch.int64), cscale=cs)
    assert any(c.args[0].data_ptr() % 16 for c in rec.calls)   # some start unaligned
    assert recorded_keys(rec) <= planned


def test_multivector_rows_subset_is_planned(record):
    from nova_bf.compute import _precompile_plan

    rec = record(tk, "_cutfill")
    NQ, LO, k, per = 30, 5, 8, 24
    mvq = SimpleNamespace(flat=torch.zeros(0, 16))
    spec = _spec("dot", "multivector")
    plan = _precompile_plan([spec], [mvq], [list(range(LO, NQ))], NQ, {"multivector": per},
                            cfg=_cfg(), device=CPU, mv_docs_per_slice=per,
                            spec_q_norms=[None], spec_qsel=[slice(LO, NQ)],
                            spec_cos_scale=[None], spec_thr=None)
    for n in (9, 21, 24):
        block = torch.randn(NQ, n)[LO:]
        tk.topk(block, torch.arange(n, dtype=torch.int64), k, None,
                torch.zeros(NQ - LO, dtype=torch.int64), torch.arange(n, dtype=torch.int64))
    assert recorded_keys(rec) <= planned_keys(plan, "topk")


def test_qsel_start():
    from nova_bf.compute import _qsel_start
    assert _qsel_start(None) == 0 and _qsel_start(slice(0, 5)) == 0
    assert _qsel_start(slice(7, 9)) == 7
    assert _qsel_start(torch.tensor([3, 4])) == 0      # an index selection is copied


def test_widths_follow_a_batch_larger_than_the_top_k_limit():
    """Tile-rescore NT_P2 and the block-skip bound's NSP keep growing past
    8192 rows; a larger configured slice size is planned to its end."""
    plan = _sparse_plan(4, set(), 50, block_skip=True, sub=64)
    plan.widths["sparse"], plan.batch["sparse"] = None, 16384
    nsps = {it.kwargs["NSP"] for it in pc.plan_items(plan) if it.label == "block-bound"}
    assert max(nsps) == 256
    d = _dense_plan(None, 9000, d=32, twopass=True, tiles=True, batch=16384)
    nt = {it.kwargs["NT_P2"] for it in pc.plan_items(d) if it.label == "tile-rescore"}
    assert max(nt) == 128


def test_without_a_listener_kernels_still_compile_and_strict_mode_warns(monkeypatch, caplog):
    import triton

    monkeypatch.setattr(triton.knobs, "compilation", SimpleNamespace())  # no listener
    monkeypatch.setenv(pc.STRICT_ENV, "1")
    monkeypatch.delenv(pc.MODE_ENV, raising=False)
    pc.reset()
    called = []
    monkeypatch.setattr(pc, "_compile", lambda items, dev, am: called.append(len(items)) or (0, []))
    got = pc.prepare(SimpleNamespace(), CPU, _dense_plan({64}, 6))
    assert called and called[0] > 0 and got["planned"] > 0
    assert pc.stats()["watch"] == "no-listener"
    pc.start_scan()
    assert not pc.watch().scanning
    with caplog.at_level("WARNING", logger="nova_bf.precompile"):
        pc.check()                                   # cannot enforce: warns, no raise
    assert any("cannot be counted or refused" in r.getMessage() for r in caplog.records)
    pc.reset()


def test_an_interrupt_during_the_setup_phase_restores_the_listener(monkeypatch):
    from triton import knobs

    old = knobs.compilation.listener
    pc.reset()
    monkeypatch.delenv(pc.MODE_ENV, raising=False)

    def interrupted(items, dev, am):
        raise KeyboardInterrupt

    monkeypatch.setattr(pc, "_compile", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pc.prepare(SimpleNamespace(), CPU, _dense_plan({64}, 6))
    assert knobs.compilation.listener is old
    pc.reset()


def test_a_callers_planning_failure_is_recorded(monkeypatch):
    monkeypatch.delenv(pc.MODE_ENV, raising=False)
    pc.reset()
    monkeypatch.setattr(pc, "_compile", lambda items, dev, am: (0, []))
    got = pc.prepare(SimpleNamespace(), CPU, pc.RunPlan([], device=CPU),
                     plan_error="ValueError: bad")
    assert got["plan_error"] == "ValueError: bad" and got["planned"] == 0
    pc.reset()


# ---------------------------------------------------------------------------
# (f) per-query filter masks (NOVA_BF_PQ_MASK): a real filtered run's launches
# ---------------------------------------------------------------------------

class Running(Recorder):
    """A recorder that also computes the launch's outputs with `reference`,
    so a whole run can proceed on CPU while every launch is recorded."""

    def __init__(self, kernel, reference):
        super().__init__(kernel)
        self.reference = reference

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append(pc.WarmItem("recorded", self, grid, args, kwargs))
            self.reference(*args, **kwargs)
        return launch


def _cutfill_reference(inside):
    """`_cutfill`'s outputs from the portable top-k (`pack_topk` with the
    kernel declined), which gives the same answer."""
    from nova_bf import pq_mask
    from nova_bf.tiebreak import pack_topk

    def run(S, NRM, CNRM, RANK, ORD, ENC, OUTK, OUTI, THR, LIVE, stride_s, n_cols, k, **kw):
        assert not kw.get("HAS_LM")
        inside[0] = True
        try:
            keys, vals, live = pack_topk(
                S, ORD, k, scale=NRM if kw["HAS_NRM"] else None,
                thr=THR if kw["HAS_THR"] else None,
                encoded=ENC if kw["HAS_ENC"] else None,
                cscale=CNRM if kw["HAS_CNRM"] else None,
                bmask=pq_mask.CellBits(kw["BM"], n_cols) if kw.get("HAS_BM") else None)
        finally:
            inside[0] = False
        OUTK.copy_(keys)
        OUTI.copy_(vals.to(OUTI.dtype))
        if kw["HAS_THR"]:
            LIVE.copy_(live)
    return run


def _leaf_bits_reference(ARR, B0, B1, B2, B3, MEMB, ACC, OUT, n_q, n, w, memb_stride, **kw):
    """`pq_mask._leaf_bits` in torch (see the kernel's comment)."""
    from nova_bf import pq_mask

    a = ARR[None, :]
    if kw["KIND"] == 0:
        t = torch.ones((n_q, n), dtype=torch.bool)
        for has, b, cmp in ((kw["HAS0"], B0, torch.gt), (kw["HAS1"], B1, torch.ge),
                            (kw["HAS2"], B2, torch.lt), (kw["HAS3"], B3, torch.le)):
            if has:
                t &= cmp(a, b[:, None])
    elif kw["KIND"] == 1:
        t = B0[:, None] == a
    else:
        valid = ARR >= 0
        t = valid[None, :] & (MEMB[:, ARR.clamp(min=0)] != 0)
    bits = pq_mask.pack_cols(t, n)
    op = kw["OP"]
    if op == 1:
        bits = ACC & bits
    elif op == 2:
        bits = ACC | bits
    elif op == 3:
        bits = ACC & ~bits
    OUT.copy_(bits)


_PQ_ENV = ("NOVA_BF_PQ_MASK", "NOVA_BF_NO_TOPK_KERNEL", "NOVA_BF_NO_PRUNE",
           "NOVA_BF_FUSE_CNORM", "NOVA_BF_NO_GPU_COMBO")


def _pq_dataset(tmp_path, n_q, n=150, d=8, seed=3):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed + n_q)
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    score = rng.random(n).round(2)
    score[:40] = -1.0                       # whole slices excluded for the ranges
    tenants = ["A", "B", "C", "D"]
    pq.write_table(pa.table({
        "id": [f"d{i:04d}" for i in range(n)],
        "dense": pa.array(rng.standard_normal((n, d)).astype(np.float32).tolist(),
                          pa.list_(pa.float32())),
        "score": pa.array(score),
        "tenant": [tenants[i % 4] for i in range(n)],
        "day": pa.array(rng.integers(0, 30, n), pa.int64()),
    }), cdir / "f.parquet")
    lo = rng.random(n_q).round(2)
    third = max(1, n_q // 3)
    pq.write_table(pa.table({
        "qid": [f"q{i}" for i in range(n_q)],
        "dense": pa.array(rng.standard_normal((n_q, d)).astype(np.float32).tolist(),
                          pa.list_(pa.float32())),
        "lo": pa.array(lo), "hi": pa.array((lo + 0.5).round(2)),
        "qt": [tenants[i % 4] for i in range(n_q)],
        "qts": pa.array([[tenants[i % 4], tenants[(i + 1) % 4]] for i in range(n_q)],
                        pa.list_(pa.string())),
        "qday": pa.array(rng.integers(0, 30, n_q), pa.int64()),
        # a contiguous block starting mid-file, and a scattered subset
        "grp": ["a" if i < third else "b" if i < 2 * third else "c" for i in range(n_q)],
        "par": ["odd" if i % 2 else "even" for i in range(n_q)],
        # a block starting two rows after grp "b" does
        "g2": ["z" if i >= third + 2 else "y" for i in range(n_q)],
    }), tmp_path / "q.parquet")
    return str(cdir), str(tmp_path / "q.parquet")


def _pq_searches(n_q, metric=None):
    from nova_bf.config import Filter, FilterCondition, RangeFromQuery, RowSelector, SearchSpec

    rng_ = Filter(must=[FilterCondition(field="score",
                                        range_from_query=RangeFromQuery(gte="lo", lt="hi"))])
    any_ = Filter(must=[FilterCondition(field="tenant", match_from_query="qts")],
                  must_not=[FilterCondition(field="day",
                                            range_from_query=RangeFromQuery(gt="qday"))])
    mix = Filter(must=[FilterCondition(field="score", range_from_query=RangeFromQuery(gte="lo")),
                       FilterCondition(field="score", range_from_query=RangeFromQuery(lte="hi"))],
                 should=[FilterCondition(field="tenant", match_from_query="qt"),
                         FilterCondition(field="tenant", match_from_query="qts")],
                 must_not=[FilterCondition(field="tenant", match="D")])
    one = Filter(must=[FilterCondition(field="tenant", match_from_query="qt")])
    sub = n_q >= 7
    out = [
        SearchSpec(name="r_dot", vector_type="dense", metric="dot", k=5, filter=rng_),
        SearchSpec(name="r_cos_b", vector_type="dense", metric="cosine", k=4, filter=rng_,
                   **({"rows": RowSelector(column="grp", isin=["b"])} if sub else {})),
        SearchSpec(name="any_dot", vector_type="dense", metric="dot", k=3, filter=any_,
                   **({"rows": RowSelector(column="par", isin=["odd"])} if sub else {})),
        SearchSpec(name="mix_cos", vector_type="dense", metric="cosine", k=3, filter=mix),
        SearchSpec(name="one_dot", vector_type="dense", metric="dot", k=6, filter=one,
                   **({"rows": RowSelector(column="grp", isin=["b", "c"])} if sub else {})),
        SearchSpec(name="all", vector_type="dense", metric="dot", k=4),
    ]
    if metric is not None:
        out = [s.model_copy(update={"metric": metric}) for s in out]
    return out


def _pq_run(tmp_path, monkeypatch, mode, cdir, qpath, searches, batch, *, recording,
            fallback=False):
    """One `run_compute`; with `recording`, the top-k and condition kernels
    are recorders that also compute their outputs, both are allowed on CPU,
    and the setup phase's plan is captured instead of compiled. Returns
    (outputs, cutfill recorder, leaf recorder, plan). With `fallback`, every
    slice of a `packed` run takes `nosync`, as after the mask-reading top-k
    failed (`pq_mask.effective`)."""
    import pyarrow.parquet as pq

    from nova_bf import compute as C
    from nova_bf import pq_mask
    from nova_bf.config import (BruteForceConfig, CorpusConfig, OutputConfig,
                                ParamsConfig, QueriesConfig)

    monkeypatch.setenv("NOVA_BF_PQ_MASK", mode)
    rec_tk = rec_leaf = None
    got_plan = []
    with monkeypatch.context() as mp:
        if recording:
            inside = [False]
            real_avail = tk._available

            def avail(scores, ordinal, k, scale=None, thr=None, enc=None, cscale=None):
                if inside[0]:
                    return False
                # `_available` without its CUDA requirement
                n_q, n_cols = scores.shape
                return bool(scores.dtype is torch.float32 and scores.is_contiguous()
                            and ordinal.dtype is torch.int64 and ordinal.numel() == n_cols
                            and n_q > 0 and 0 < k <= n_cols <= tk.MAX_BLOCK
                            and (thr is None or thr.is_contiguous())
                            and (scale is None or scale.is_contiguous())
                            and (cscale is None or cscale.is_contiguous())
                            and (enc is None or tk._enc_ok(enc, n_cols, scores.device)))

            assert real_avail is not None
            rec_tk = Running(tk._cutfill, _cutfill_reference(inside))
            rec_leaf = Running(pq_mask._leaf_bits, _leaf_bits_reference)
            mp.setattr(tk, "_available", avail)
            mp.setattr(tk, "_cutfill", rec_tk)
            mp.setattr(tk, "_BM_UNAVAILABLE", None)
            mp.setattr(pq_mask, "_leaf_bits", rec_leaf)
            mp.setattr(pq_mask, "_kernel_ok", lambda t: pq_mask._leaf_bits is not None)
            mp.setattr(C, "_setup_phase_runs", lambda device: True)

            def prepare(cfg, device, plan=None, plan_error=None):
                assert plan_error is None, plan_error
                got_plan.append(plan)
                return {}
            mp.setattr(pc, "prepare", prepare)
        if fallback:
            real_eff = pq_mask.effective
            mp.setattr(pq_mask, "effective",
                       lambda m: real_eff("nosync" if m == "packed" else m))
        cfg = BruteForceConfig(
            corpus=CorpusConfig(path=cdir, id_column="id", dense_column="dense"),
            queries=QueriesConfig(path=qpath, id_column="qid", dense_column="dense"),
            output=OutputConfig(path=str(tmp_path / f"out_{mode}_{recording}")),
            searches=searches,
            params=ParamsConfig(dense_batch_size=batch, io_workers=1,
                                threshold_exchange=False))
        out = {k: pq.read_table(p) for k, p in C.run_compute(cfg).items()}
    return out, rec_tk, rec_leaf, (got_plan[0] if got_plan else None)


def _assert_pq_run_planned(rec_tk, rec_leaf, plan, mode):
    # only the two kernel lists in question (the fold's list is large)
    planned_tk = keys(pc._topk_items(plan))
    planned_leaf = keys(pc._leaf_items(plan))
    missing = recorded_keys(rec_tk) - planned_tk
    assert not missing, (mode, sorted(missing, key=repr)[:3])
    bm = [c for c in rec_tk.calls if c.kwargs.get("HAS_BM")]
    if mode == "packed":
        assert bm and rec_leaf.calls, (len(bm), len(rec_leaf.calls))
        missing = recorded_keys(rec_leaf) - planned_leaf
        assert not missing, sorted(missing, key=repr)[:3]
    else:
        # only the packed path launches the mask-reading top-k and the
        # condition kernel, and only it plans them
        assert not bm and not rec_leaf.calls
        assert not planned_leaf
        assert not any(dict(k[2]).get("HAS_BM") for k in planned_tk)


def _assert_same_outputs(got, want, what):
    assert set(got) == set(want), what
    for name in want:
        for col in want[name].schema.names:
            assert got[name][col].equals(want[name][col]), (what, name, col)


# 125: a tail-free full slice whose bit rows are 16 bytes (ceil(125 / 8)) where
# a floor would give 15, so the planned bits stride must use the ceiling.
@pytest.mark.parametrize("batch", [16, 40, 125])
@pytest.mark.parametrize("n_q", [1, 7, 16, 17, 100])
def test_per_query_mask_launches_are_planned(tmp_path, monkeypatch, n_q, batch):
    """A filtered per-query run on CPU with the Triton launches recorded:
    under every mask path, each top-k and condition-kernel version the scan
    asks for is in the setup phase's plan (`_precompile_plan` with the scan's
    own state). Query counts around the int classes (1, 16) and the block
    sizes, `rows` subsets that are a block starting mid-file (a view of the
    filter bits) or scattered (a copy), shared filters, every condition kind
    and combining op, full and tail slices, dot and cosine."""
    for k in _PQ_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir, qpath = _pq_dataset(tmp_path, n_q)
    searches = _pq_searches(n_q)
    want = _pq_run(tmp_path, monkeypatch, "nosync", cdir, qpath, searches, batch,
                   recording=False)[0]
    for mode in ("nosync", "packed"):
        got, rec_tk, rec_leaf, plan = _pq_run(tmp_path, monkeypatch, mode, cdir, qpath,
                                              searches, batch, recording=True)
        assert plan is not None and rec_tk.calls
        _assert_pq_run_planned(rec_tk, rec_leaf, plan, mode)
        # the recorders' stand-in outputs are the real answer
        _assert_same_outputs(got, want, (mode, n_q, batch))
    if n_q >= 7:
        # a row block of the filter bits starting at a row that is not a
        # multiple of 16 bytes really was read unaligned
        assert any(c.kwargs["BM"].data_ptr() % 16 for c in rec_tk.calls
                   if c.kwargs.get("HAS_BM"))


@pytest.mark.parametrize("n_q", [17, 100])
@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_per_query_mask_launches_are_planned_with_twopass(tmp_path, monkeypatch, n_q,
                                                          metric):
    """The same on two-pass slices, where the bits follow the two-pass row
    compaction (`index_select`) and several members read row blocks of one
    compact score matrix."""
    for k in _PQ_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(tp, "PAD_QUANTUM", 8)
    monkeypatch.setattr(tp, "PAD_FLOOR", 8)
    monkeypatch.setattr(tp, "PAD_SMALL", ())
    monkeypatch.setattr(tp, "PADDED_MIN_QUERY_ROWS", 1)
    monkeypatch.setattr(tp, "CPU_TILE", 16)
    monkeypatch.setattr(tp, "TILE_CROSSOVER", 1.0)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir, qpath = _pq_dataset(tmp_path, n_q, d=64)
    # no `rows` subsets: a scattered subset keeps its group off the two-pass on CPU
    searches = [s.model_copy(update={"rows": None}) for s in _pq_searches(n_q, metric)]
    tp.reset()
    want = _pq_run(tmp_path, monkeypatch, "nosync", cdir, qpath, searches, 40,
                   recording=False)[0]
    for mode in ("nosync", "packed"):
        tp.reset()
        got, rec_tk, rec_leaf, plan = _pq_run(tmp_path, monkeypatch, mode, cdir, qpath,
                                              searches, 40, recording=True)
        assert tp._STATS["slices_twopass"] > 0 and plan.tp_groups
        _assert_pq_run_planned(rec_tk, rec_leaf, plan, mode)
        _assert_same_outputs(got, want, (mode, metric, n_q))


def test_per_query_mask_plan_without_scan_state_covers_every_case(monkeypatch):
    """`nova-bf precompile CONFIG` has no loaded filter state: it plans both
    match kinds and every membership-stride class, and any starting row of
    the filter bits for a search with a `rows` subset."""
    from nova_bf.compute import _precompile_plan
    from nova_bf.config import Filter, FilterCondition, RangeFromQuery

    monkeypatch.setenv("NOVA_BF_PQ_MASK", "packed")
    # The base plan only: the file-level skip's compacted heights are pinned
    # in test_file_skip_heights_are_planned.
    monkeypatch.setenv("NOVA_BF_FILE_SKIP", "0")
    f = Filter(must=[FilterCondition(field="t", match_from_query="q")],
               must_not=[FilterCondition(field="s", range_from_query=RangeFromQuery(gt="lo"))])
    specs = [_spec("dot", filt=f), _spec("dot", filt=f)]
    Q = torch.zeros(40, 8)
    plan = _precompile_plan(specs, [Q, Q], [None, list(range(5, 40))], 40, {"dense": 64},
                            cfg=_cfg(), device=CPU, mv_docs_per_slice=None,
                            spec_q_norms=[None, None], spec_qsel=[None, None],
                            spec_cos_scale=[None, None], spec_thr=None)
    leaves = {(e["kind"], tuple(sorted(e["ops"]))): e for e in plan.leaf_bits}
    assert set(leaves) == {("scalar", ("and", "set")), ("any", ("and", "set")),
                           ("range", ("andnot", "set"))}
    assert leaves[("any", ("and", "set"))]["memb_strides"] == (1, 16, 17)
    assert all(e["n_q"] == 40 for e in plan.leaf_bits)
    assert {p[4] for p in plan.searches[0].bm_pack} == {0}
    assert {p[4] for p in plan.searches[1].bm_pack} == {None}
    # an unknown start plans both alignments of the bits
    bits_al = {dict(k[2])["BM"][1] for k in keys(pc._topk_items(plan))
               if dict(k[2]).get("HAS_BM")}
    assert bits_al == {"D", ""}
    monkeypatch.setenv("NOVA_BF_PQ_MASK", "nosync")
    p = _precompile_plan(specs, [Q, Q], [None, list(range(5, 40))], 40, {"dense": 64},
                         cfg=_cfg(), device=CPU, mv_docs_per_slice=None,
                         spec_q_norms=[None, None], spec_qsel=[None, None],
                         spec_cos_scale=[None, None], spec_thr=None)
    assert not p.leaf_bits and not any(s.bm_pack for s in p.searches)


@pytest.mark.parametrize("batch", [15, 17, 40])
@pytest.mark.parametrize("n_q", [9, 17])
def test_packed_falling_back_to_nosync_is_planned(tmp_path, monkeypatch, n_q, batch):
    """A `packed` run whose mask-reading top-k has been switched off takes
    `nosync` (masked copies, row offset 0) for the rest of the run; those
    versions are planned too, so the fallback compiles nothing in the scan."""
    for k in _PQ_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir, qpath = _pq_dataset(tmp_path, n_q)
    searches = _pq_searches(n_q)
    want = _pq_run(tmp_path, monkeypatch, "nosync", cdir, qpath, searches, batch,
                   recording=False)[0]
    got, rec_tk, rec_leaf, plan = _pq_run(tmp_path, monkeypatch, "packed", cdir, qpath,
                                          searches, batch, recording=True, fallback=True)
    assert not any(c.kwargs.get("HAS_BM") for c in rec_tk.calls) and not rec_leaf.calls
    missing = recorded_keys(rec_tk) - keys(pc._topk_items(plan))
    assert not missing, sorted(missing, key=repr)[:3]
    _assert_same_outputs(got, want, ("fallback", n_q, batch))


@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_two_pass_members_with_mid_file_rows_read_gathered_bits(tmp_path, monkeypatch,
                                                                metric):
    """Two members of a two-pass group start their `rows` block mid-file, so
    on one-pass slices their filter bits are a view at an unaligned row; on
    two-pass slices the bits are an `index_select` copy, which starts
    aligned, and that version is planned for them as well. A whole-file
    member keeps the filter full height; its k is a multiple of 16, a
    different int class, so its own row-0 versions cannot stand in for the
    subset members'."""
    from nova_bf.config import RowSelector

    for k in _PQ_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(tp, "PAD_QUANTUM", 8)
    monkeypatch.setattr(tp, "PAD_FLOOR", 8)
    monkeypatch.setattr(tp, "PAD_SMALL", ())
    monkeypatch.setattr(tp, "PADDED_MIN_QUERY_ROWS", 1)
    monkeypatch.setattr(tp, "CPU_TILE", 16)
    monkeypatch.setattr(tp, "TILE_CROSSOVER", 1.0)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    # every member has the same filter: allow the two-pass for it
    monkeypatch.setenv("NOVA_BF_TWOPASS_FILTERED", "1")
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    n_q = 100
    cdir, qpath = _pq_dataset(tmp_path, n_q, d=64)
    r = {s.name: s for s in _pq_searches(n_q)}["r_dot"].model_copy(update={"metric": metric})
    f = r.filter
    searches = [
        r.model_copy(update={"name": "whole", "k": 16}),
        r.model_copy(update={"name": "blk_b", "k": 5,
                             "rows": RowSelector(column="grp", isin=["b", "c"])}),
        r.model_copy(update={"name": "blk_z", "k": 3,
                             "rows": RowSelector(column="g2", isin=["z"])}),
    ]
    assert all(s.filter == f for s in searches)
    tp.reset()
    want = _pq_run(tmp_path, monkeypatch, "nosync", cdir, qpath, searches, 40,
                   recording=False)[0]
    tp.reset()
    got, rec_tk, rec_leaf, plan = _pq_run(tmp_path, monkeypatch, "packed", cdir, qpath,
                                          searches, 40, recording=True)
    assert tp._STATS["slices_twopass"] > 0 and plan.tp_groups
    assert any(c.kwargs.get("HAS_BM") and c.args[12] == 5
               and c.kwargs["BM"].data_ptr() % 16 == 0 for c in rec_tk.calls)
    # the subset members' one-pass bit rows start mid-file (33 and 35)
    for m, r0 in ((1, 33), (2, 35)):
        assert r0 in {p[4] for p in plan.searches[m].bm_pack}
    _assert_pq_run_planned(rec_tk, rec_leaf, plan, "packed")
    _assert_same_outputs(got, want, ("twopass rows", metric))


def test_plan_from_config_uses_the_files_query_count(tmp_path, monkeypatch):
    """`nova-bf precompile CONFIG`: a search without `rows`, and its filter,
    span every query of the file even when the last vector type loaded is
    restricted to another search's subset. The packed path's condition
    kernel is in the full plan (`plan_items`)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nova_bf.config import (BruteForceConfig, CorpusConfig, Filter, FilterCondition,
                                OutputConfig, ParamsConfig, QueriesConfig, RangeFromQuery,
                                RowSelector, SearchSpec)

    for k in _PQ_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NOVA_BF_PQ_MASK", "packed")
    # The base plan only (see test_file_skip_heights_are_planned).
    monkeypatch.setenv("NOVA_BF_FILE_SKIP", "0")
    rng = np.random.default_rng(0)
    n = 40
    qpath = tmp_path / "q.parquet"
    pq.write_table(pa.table({
        "qid": [f"q{i}" for i in range(n)],
        "dense": pa.array(rng.standard_normal((n, 8)).astype(np.float32).tolist(),
                          pa.list_(pa.float32())),
        "sparse_embedding": pa.array(
            [{"indices": [i % 7, 9], "values": [1.0, 0.5]} for i in range(n)],
            type=pa.struct([pa.field("indices", pa.list_(pa.uint32())),
                            pa.field("values", pa.list_(pa.float32()))])),
        "lo": pa.array(rng.random(n)),
        "grp": ["x" if i < 16 else "y" for i in range(n)],
    }), qpath)
    (tmp_path / "c").mkdir()
    f = Filter(must=[FilterCondition(field="score",
                                     range_from_query=RangeFromQuery(gte="lo"))])
    cfg = BruteForceConfig(
        corpus=CorpusConfig(path=str(tmp_path / "c"), dense_column="dense"),
        queries=QueriesConfig(path=str(qpath), id_column="qid", dense_column="dense"),
        output=OutputConfig(path=str(tmp_path / "o")),
        searches=[
            SearchSpec(name="d", vector_type="dense", metric="dot", k=4, filter=f),
            SearchSpec(name="s", vector_type="sparse", metric="dot", k=4,
                       rows=RowSelector(column="grp", isin=["x"])),
        ],
        params=ParamsConfig(dense_batch_size=64, sparse_batch_size=64))
    plan = pc.plan_from_config(cfg, CPU)
    assert [s.n_q for s in plan.searches] == [40, 16]
    assert [e["n_q"] for e in plan.leaf_bits] == [40]
    assert any(it.label == "pq-leaf-bits" for it in pc.plan_items(plan))


def test_file_skip_heights_are_planned(monkeypatch):
    """The file-level dead-query skip scores dense groups at bucketed query
    heights and member / mask heights of any integer class: the plan adds a
    two-pass group per bucket, search variants for each height class with
    row-0 views (and any-row views when several searches share the group),
    and condition-kernel entries per height class. Off, the plan is
    unchanged."""
    from nova_bf import file_skip
    from nova_bf.compute import _precompile_plan
    from nova_bf.config import Filter, FilterCondition, RangeFromQuery

    monkeypatch.setenv("NOVA_BF_PQ_MASK", "packed")
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    f = Filter(must=[FilterCondition(field="s", range_from_query=RangeFromQuery(gt="lo"))])
    specs = [_spec("dot", filt=f)]
    Q = torch.zeros(40, 8)

    def plan(on):
        monkeypatch.setenv("NOVA_BF_FILE_SKIP", "1" if on else "0")
        return _precompile_plan(specs, [Q], [None], 40, {"dense": 64},
                                cfg=_cfg(), device=CPU, mv_docs_per_slice=None,
                                spec_q_norms=[None], spec_qsel=[None],
                                spec_cos_scale=[None], spec_thr=None)

    # The lone search has a filter: by default its group scores
    # one-pass, at the full height and at every compacted one.
    monkeypatch.delenv("NOVA_BF_TWOPASS_FILTERED", raising=False)
    assert not plan(False).tp_groups and not plan(True).tp_groups
    monkeypatch.setenv("NOVA_BF_TWOPASS_FILTERED", "1")

    off, on = plan(False), plan(True)
    assert [s.n_q for s in off.searches] == [40]
    assert [s.n_q for s in on.searches] == [40, 1, 16, 17]
    assert all((p[2], p[3]) == (0, True) for s in on.searches[1:] for p in s.pack)
    assert all(p[4] == 0 for s in on.searches[1:] for p in s.bm_pack)
    assert on.searches[1].bm_pack
    assert off.tp_groups, "fixture: the group must be two-pass eligible"
    rows = sorted(g["rows"] for g in on.tp_groups)
    assert rows == sorted([40] + file_skip.bucket_heights(40)) == [16, 32, 40]
    assert sorted(e["n_q"] for e in on.leaf_bits) == [1, 16, 17, 40]
    assert len(pc.plan_items(on)) > len(pc.plan_items(off))
    # only the heights the cutoff can reach (here 16: at most 12 live rows)
    monkeypatch.setenv("NOVA_BF_FILE_SKIP_CUTOFF", "0.3")
    assert sorted(g["rows"] for g in plan(True).tp_groups) == [16, 40]
    monkeypatch.delenv("NOVA_BF_FILE_SKIP_CUTOFF")
    # `slice-padded`: no two-pass height below its floor (never compacted to)
    monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", "slice-padded")
    monkeypatch.setattr(tp, "PADDED_MIN_QUERY_ROWS", 20)
    assert sorted(g["rows"] for g in plan(True).tp_groups) == [32, 40]
    monkeypatch.delenv("NOVA_BF_TWOPASS_RESCORE")
    # a group with a euclidean member is never compacted: nothing added
    specs[:] = [_spec("dot", filt=f), _spec("euclidean", filt=f)]
    off2 = _precompile_plan(specs, [Q, Q], [None, None], 40, {"dense": 64}, cfg=_cfg(),
                            device=CPU, mv_docs_per_slice=None, spec_q_norms=[None, None],
                            spec_qsel=[None, None], spec_cos_scale=[None, None],
                            spec_thr=None)
    assert [s.n_q for s in off2.searches] == [40, 40]
