"""The fused sparse layout build (two Triton kernels, which can also build
block skip's maxima) and the ascending-rank shortcut must give the kernels
the same data and the scan the same outputs as the tensor-operation
builders (`corpus_postings`, `block_ptr`, `hot_table`) they replace when
supported. The kernel checks need a GPU (`NOVA_BF_DEVICE=cuda`) or Triton's
interpreter (`TRITON_INTERPRET=1`)."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nova_bf import compute  # noqa: E402
from nova_bf import sparse_block_skip as bs  # noqa: E402
from nova_bf import sparse_posting_triton as sp  # noqa: E402
from nova_bf import topk_triton  # noqa: E402

DEVICE = os.environ.get("NOVA_BF_DEVICE", "cpu")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    pytest.skip("NOVA_BF_DEVICE asks for a GPU this machine does not have",
                allow_module_level=True)

_KERNELS = pytest.mark.skipif(
    sp._layout_count is None or not (DEVICE.startswith("cuda") or sp._INTERPRETED),
    reason="needs triton on a GPU, or TRITON_INTERPRET=1")


def _csr(n_rows, vocab, density, seed, col_dtype=torch.int32, empty_rows=()):
    rng = np.random.default_rng(seed)
    crow, cols, vals = [0], [], []
    for r in range(n_rows):
        n = 0 if r in empty_rows else int(rng.binomial(min(vocab, 400), density))
        c = np.sort(rng.choice(vocab, size=min(n, vocab), replace=False))
        cols.append(c)
        vals.append(rng.random(len(c), dtype=np.float32) + np.float32(0.01))
        crow.append(crow[-1] + len(c))
    return torch.sparse_csr_tensor(
        torch.tensor(crow, dtype=col_dtype, device=DEVICE),
        torch.tensor(np.concatenate(cols) if cols else [], dtype=col_dtype, device=DEVICE),
        torch.tensor(np.concatenate(vals) if vals else [], dtype=torch.float32,
                     device=DEVICE),
        size=(n_rows, vocab), check_invariants=False)


def _hotidx(vocab, n_hot, seed):
    g = torch.Generator().manual_seed(seed)
    top = torch.randperm(vocab, generator=g)[:n_hot].to(DEVICE)
    hotidx = torch.full((vocab,), -1, dtype=torch.int32, device=DEVICE)
    hotidx[top] = torch.arange(n_hot, dtype=torch.int32, device=DEVICE)
    return hotidx


def _tensor_build(Cb, hotidx, n_hot, db):
    """The tensor-operation layout: what `scores` builds without the layout
    kernels."""
    n_rows, vocab = int(Cb.shape[0]), int(Cb.shape[1])
    ptr, prow, pval = sp.corpus_postings(Cb)
    bptr, nblk = sp.block_ptr(ptr, prow, vocab, n_rows, db)
    table = (None if hotidx is None
             else sp.hot_table(ptr, prow, pval, hotidx, n_hot, n_rows, vocab))
    return ptr, prow, pval, (bptr, nblk), table


def _force_tensor_build(monkeypatch):
    """Make `scores` take the tensor-operation build, as it does where the
    layout kernels are not supported."""
    monkeypatch.setattr(sp, "fused_layout_reason", lambda *a, **k: "forced (test)")


def _canonical(bptr, prow, pval):
    """Postings with each (token, block) group's rows in ascending order."""
    n = int(prow.numel())
    group = torch.searchsorted(bptr[1:].contiguous(),
                               torch.arange(n, device=prow.device), right=True)
    order = torch.argsort(group * (int(prow.max()) + 1 if n else 1) + prow.to(torch.int64))
    return prow[order], pval[order]


@_KERNELS
@pytest.mark.parametrize("n_rows,vocab,db,n_hot,col_dtype", [
    (1300, 97, 512, 8, torch.int32),       # several blocks, a partial last one
    (512, 300, 512, 64, torch.int32),      # exactly one block
    (700, 40000, 512, 16, torch.int32),    # large vocabulary
    (1000, 211, 256, 0, torch.int64),      # int64 indices, no hot table
    (5, 3, 512, 2, torch.int32),           # tiny
    (600, 700, 64, 4, torch.int32),        # rows longer than one kernel step
])
def test_fused_layout_matches_the_tensor_build(n_rows, vocab, db, n_hot, col_dtype):
    dens = 0.9 if vocab == 700 else 0.08
    Cb = _csr(n_rows, vocab, dens, seed=n_rows + vocab, col_dtype=col_dtype,
              empty_rows={0, n_rows // 2, n_rows - 1})
    hotidx = _hotidx(vocab, n_hot, seed=vocab) if n_hot else None
    assert sp.fused_layout_reason(Cb, db) is None
    ptr0, prow0, pval0, (bptr0, nblk0), table0 = _tensor_build(Cb, hotidx, n_hot, db)
    ptr, prow, pval, (bptr, nblk), table, bm = sp.build_layout_fused(Cb, hotidx, n_hot, db)
    assert bm is None and nblk == nblk0
    for a, b in ((ptr, ptr0), (bptr, bptr0)):
        assert a.dtype == b.dtype and a.is_contiguous() and torch.equal(a, b)
    assert prow.dtype == prow0.dtype and pval.dtype == pval0.dtype
    cr, cv = _canonical(bptr, prow, pval)
    assert torch.equal(cr, prow0)
    assert torch.equal(cv.view(torch.int32), pval0.view(torch.int32))
    if hotidx is None:
        assert table is None
    else:
        n = n_hot * n_rows
        assert torch.equal(table[:n].view(torch.int32), table0[:n].view(torch.int32))


@_KERNELS
def test_fused_layout_of_an_empty_slice():
    Cb = _csr(64, 50, 0.0, seed=1)
    hotidx = _hotidx(50, 4, seed=2)
    ptr0, _, _, (bptr0, _), _ = _tensor_build(Cb, hotidx, 4, 512)
    ptr, prow, pval, (bptr, _), table, _ = sp.build_layout_fused(Cb, hotidx, 4, 512)
    assert torch.equal(ptr, ptr0) and torch.equal(bptr, bptr0)
    assert prow.numel() == 0 and pval.numel() == 0 and not bool(table.any())


@_KERNELS
@pytest.mark.parametrize("sub", [64, 16])
def test_fused_block_maxima_equal_the_block_max_kernel(sub):
    n_rows, vocab, n_hot = 1100, 90, 8
    Cb = _csr(n_rows, vocab, 0.1, seed=3)
    Q = _csr(7, vocab, 0.2, seed=4)
    hotidx = _hotidx(vocab, n_hot, seed=5)
    plan = bs.make_plan(Q)
    qmap, qtok = plan[0], plan[1]
    assert 0 < qtok.numel() < vocab          # some corpus tokens no query uses
    ptr, prow, pval, _, table, bm = sp.build_layout_fused(
        Cb, hotidx, n_hot, qmap=qmap, n_qv=int(qtok.numel()), sub=sub)
    ref = bs.build_bm(Q, ptr, prow, pval, (hotidx, table), n_rows, sub, plan=plan)
    assert bm.dtype == ref.dtype and torch.equal(bm, ref) and bool(bm.any())


def test_fused_layout_declines_what_it_cannot_build():
    Cb = _csr(40, 30, 0.2, seed=6)
    assert sp.fused_layout_reason(Cb, 384) is not None       # not a power of two
    if not (DEVICE.startswith("cuda") or sp._INTERPRETED):
        assert sp.fused_layout_reason(Cb, 512) is not None


@_KERNELS
@pytest.mark.parametrize("hot", [True, False])
def test_scores_identical_with_fused_layout(monkeypatch, hot):
    Cb = _csr(1100, 120, 0.1, seed=7)
    Q = _csr(9, 120, 0.05, seed=8)
    cmin = float(Cb.values().min()) if hot else None
    sp.reset()
    fused = sp.scores(Q, Cb, cmin=cmin)
    assert sp.usage()["fused_layout"]["slices"] == 1
    with monkeypatch.context() as m:
        _force_tensor_build(m)
        sp.reset()
        tensor = sp.scores(Q, Cb, cmin=cmin)
        assert sp.usage()["fused_layout"]["slices"] == 0
    assert sp._HOT_LAUNCHES == int(hot)
    assert torch.equal(fused.view(torch.int32), tensor.view(torch.int32))
    sp.reset()


@_KERNELS
def test_a_failed_fused_build_falls_back_for_the_run(monkeypatch):
    Cb = _csr(300, 60, 0.1, seed=9)
    Q = _csr(4, 60, 0.1, seed=10)
    with monkeypatch.context() as m:
        _force_tensor_build(m)
        sp.reset()
        want = sp.scores(Q, Cb, cmin=float(Cb.values().min()))
    sp.reset()

    def boom(*a, **k):
        raise RuntimeError("no layout (test)")

    monkeypatch.setattr(sp, "build_layout_fused", boom)
    got = sp.scores(Q, Cb, cmin=float(Cb.values().min()))
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    u = sp.usage()["fused_layout"]
    assert u["slices"] == 0 and "no layout" in u["disabled"]
    assert sp.fused_layout_reason(Cb) is not None
    sp.reset()
    assert sp.usage()["fused_layout"]["disabled"] is None


# --- ascending rank ------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 4097])
def test_seeded_rank_equals_rank_of(n):
    ordinals = 12345 + torch.arange(n, dtype=torch.int64, device=DEVICE)
    cache = {}
    compute._seed_ascending_rank(cache, ordinals)
    got = compute._rank_for(cache, ordinals)
    want = topk_triton.rank_of(ordinals)
    assert got.dtype == want.dtype and torch.equal(got, want)
    other = ordinals.clone()                       # another tensor: not served
    assert compute._rank_for(cache, other) is not got


def test_likely_to_skip_follows_the_gate_without_changing_it(monkeypatch):
    sp.reset()
    bs.configure("on", sub=64)
    assert bs.likely_to_skip()                       # no sample yet
    bs._ADAPT["frac"] = 1.0
    assert bs.likely_to_skip()
    bs._ADAPT["frac"] = 0.0
    before = dict(bs._ADAPT)
    seen = []
    for _ in range(bs._reprobe() + 1):
        guess = bs.likely_to_skip()
        assert dict(bs._ADAPT) == {**before, "since_probe": bs._ADAPT["since_probe"]}
        seen.append((guess, not bs._adaptive_skip()))
    assert all(g == real for g, real in seen) and any(g for g, _ in seen)
    sp.reset()
