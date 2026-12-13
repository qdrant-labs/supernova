"""Block skip's device-side bookkeeping: the bound kernel adds each
slice's dead sub-blocks and dead posting-kernel programs to run-wide device
counters, `book` makes them the booked totals, and a bound whose slice was
not scored skipped is taken out again. Every count is compared with a
brute-force count over the bound's own verdict. The kernel checks need a GPU
(`NOVA_BF_DEVICE=cuda`) or Triton's interpreter (`TRITON_INTERPRET=1`)."""

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nova_bf import sparse_posting_triton as sp  # noqa: E402

DEVICE = os.environ.get("NOVA_BF_DEVICE", "cpu")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    pytest.skip("NOVA_BF_DEVICE asks for a GPU this machine does not have",
                allow_module_level=True)


def _csr(n_rows, vocab, density, seed, col_dtype=torch.int32, empty_rows=()):
    """A CSR slice as the scan builds it: per-row sorted, unique columns."""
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


_KERNELS = pytest.mark.skipif(
    sp._posting_scores is None or not (DEVICE.startswith("cuda") or sp._INTERPRETED),
    reason="needs triton on a GPU, or TRITON_INTERPRET=1")


def _bound_inputs(n_q, vocab, n_sub, seed):
    from nova_bf.tiebreak import pack

    g = torch.Generator().manual_seed(seed)
    Q = _csr(n_q, vocab, 0.06, seed=seed)
    bm = torch.rand(vocab * n_sub, generator=g).to(DEVICE)
    bm[torch.rand(vocab * n_sub, generator=g).to(DEVICE) < 0.5] = 0.0
    thr = (torch.rand(n_q, generator=g) * 6).to(DEVICE)
    thr[0] = float("-inf")                 # a row that skips nothing
    thr[-1] = float("inf")                 # a row that skips everything
    key = pack(thr.float(), torch.zeros(n_q, dtype=torch.int64, device=DEVICE))
    return Q, bm.view(torch.int32), key


def _dead_programs(live, sub):
    """Dead (query, DOC_BLOCK) programs of a verdict, counted on the host: a
    program is dead iff every in-slice sub-block it covers is dead."""
    n_q, n_sub = live.shape
    nsb = max(1, sp.DOC_BLOCK // sub)
    return sum(int(not live[q, b0:b0 + nsb].any())
               for q in range(n_q) for b0 in range(0, n_sub, nsb))


@_KERNELS
@pytest.mark.parametrize("n_q,vocab,n_sub,sub", [
    (7, 60, 128, 64),     # whole programs
    (5, 40, 13, 64),      # ragged last program, padded bound vector
    (4, 30, 3, 64),       # fewer sub-blocks than one program holds
    (6, 50, 70, 16),      # more sub-blocks per program
    (3, 20, 1, 512),      # one sub-block per program
])
def test_bound_counters_equal_its_verdict(n_q, vocab, n_sub, sub):
    """The bound's device counters equal the dead sub-blocks and dead
    programs of its own verdict; a bound that was never booked is not
    carried into the next, and a scratch counter pair keeps a run out of
    the run's counters."""
    from nova_bf import sparse_block_skip as bs

    Q, bm, key = _bound_inputs(n_q, vocab, n_sub, seed=n_sub * 31 + n_q)
    sp.reset()
    bs.configure("on", sub=sub)
    first = bs.run_bound(Q, bm, n_sub, key)
    again = bs.run_bound(Q, bm, n_sub, key)          # the first was never booked
    cnt = bs._DEVCNT["cnt"].tolist()
    scratch = torch.zeros(2, dtype=torch.int64, device=DEVICE)
    bs.run_bound(Q, bm, n_sub, key, cnt=scratch)
    assert bs._DEVCNT["cnt"].tolist() == cnt          # scratch run not counted
    for a, b in zip(first, again):
        assert a.dtype == b.dtype and torch.equal(a, b)
    live, rowany, deadcnt = (t.cpu() for t in first)
    live = live.view(n_q, n_sub)
    assert 0 < int((live == 0).sum()) < live.numel()         # both verdicts occur
    assert bs._flags_consistent(live, rowany, deadcnt)
    assert cnt == [int((live == 0).sum()), _dead_programs(live, sub)]
    assert scratch.tolist() == cnt
    sp.reset()


@_KERNELS
def test_book_and_usage_count_the_booked_slices():
    """`book` + `usage` report brute-force counts of the booked slices, and
    the adaptive probe reads the dead fraction since the previous probe."""
    from nova_bf import sparse_block_skip as bs

    n_q, vocab, n_sub, sub = 6, 50, 37, 64
    Q, bm, key = _bound_inputs(n_q, vocab, n_sub, seed=5)
    sp.reset()
    bs.configure("on", sub=sub)
    fracs = []
    for _ in range(3):
        live, rowany, deadcnt = bs.run_bound(Q, bm, n_sub, key)
        ctx = bs.SkipMask(live, live, rowany, deadcnt, key, sub, n_sub,
                          n_sub * sub, True, None)
        bs.book(ctx, n_q)
        if DEVICE.startswith("cuda"):
            torch.cuda.synchronize()
        bs._poll_probes()
        fracs.append(bs._ADAPT["frac"])
    lv = live.view(n_q, n_sub).cpu()
    dead = int((lv == 0).sum())
    nsb = max(1, sp.DOC_BLOCK // sub)
    u = bs.usage()
    assert dead > 0
    assert {k: u[k] for k in ("slices", "subblocks", "dead", "programs", "dead_programs",
                              "elided_slices")} == {
        "slices": 3, "subblocks": 3 * n_q * n_sub, "dead": 3 * dead,
        "programs": 3 * n_q * -(-n_sub // nsb), "dead_programs": 3 * _dead_programs(lv, sub),
        "elided_slices": 3}
    # the same slice three times: every sample is that slice's dead fraction
    assert fracs == [dead / (n_q * n_sub)] * 3
    sp.reset()


def test_skip_threshold_single_slice_reader_keys():
    """One reader over a slice of query rows: its rows take its threshold
    and every other row the sentinel, as the general path builds them."""
    from nova_bf import sparse_block_skip as bs
    from nova_bf.compute import _skip_threshold
    from nova_bf.tiebreak import sentinel_key

    thr = {0: torch.tensor([5, -7, 9], dtype=torch.int64, device=DEVICE)}
    sp.reset()
    bs.configure("on")
    got = _skip_threshold([0], thr, {0: slice(2, 5)}, 7, DEVICE)
    want = sentinel_key((7,), DEVICE).clone()
    want[2:5] = thr[0]
    assert got.dtype == want.dtype and torch.equal(got, want)
    # the general path (two readers, one of which selects nothing) agrees
    general = _skip_threshold([0, 1], {**thr, 1: thr[0][:0]},
                              {0: slice(2, 5), 1: slice(7, 7)}, 7, DEVICE)
    assert torch.equal(general, want)
    # a reader of every row, in order, is handed its own state
    assert _skip_threshold([0], thr, {0: None}, 3, DEVICE) is thr[0]
    assert _skip_threshold([0], thr, {0: slice(0, 3)}, 3, DEVICE) is thr[0]
    sp.reset()


@_KERNELS
def test_counters_hold_only_booked_slices():
    """A slice whose bound ran but which was never booked (its skip was
    abandoned) is not in the statistics, wherever it falls among booked ones."""
    from nova_bf import sparse_block_skip as bs

    n_q, vocab, n_sub = 6, 50, 37
    Q, bm, key = _bound_inputs(n_q, vocab, n_sub, seed=5)
    sp.reset()
    bs.configure("on", sub=64)

    def bound(book):
        live, rowany, deadcnt = bs.run_bound(Q, bm, n_sub, key)
        if book:
            bs.book(bs.SkipMask(live, live, rowany, deadcnt, key, 64, n_sub,
                                n_sub * 64, True, None), n_q)
        return int(deadcnt.sum())

    one = bound(False)
    assert one > 0 and bs.usage()["dead"] == 0
    bound(True)
    assert bs.usage()["dead"] == one
    bound(False)
    bound(False)
    assert bs.usage()["dead"] == one
    bs._unbook()
    bound(True)
    u = bs.usage()
    assert u["dead"] == 2 * one and u["slices"] == 2 and u["dead_fraction"] <= 1
    sp.reset()
