"""--mv-block-mib: multi-vector files searched as several GPU blocks.

The split (multivec.block_ranges / split_packed: every range within the cap, a
single larger document alone, maximal ranges, zero-token / one-document /
empty-block cases), the part's zero-copy views and its device layout
(part_to_device + mv_views), the stream wrapper (loop.MvBlockStream: global
offsets, poll, close), the per-file trace merge (loop.merge_part_rows), and
byte-identical results against whole-file blocks for every PyLate mode, both
rerank result locations and every --h2d / --d2h transfer mode, on torch's CPU
device, with exactly representable token values (every dot product is exact
in float32, so no GEMM shape can change a score) and no tied scores near the
k-th place. Plus the overlap guard sized from the block, and the knob's
plumbing (system knob, CLI, CSV)."""

import csv
import types

import numpy as np
import pytest
import torch

import make_dummy
from bench.data.formats import multivector as multivec
from bench.data.sources import NOT_READY, Block
from bench.record import results_io, schema
from bench.systems import base as systems_base
from bench.systems import guards, loop, pylate_engine
from bench.systems import harness_cli as run
from bench.timing import Stages

COL = "multivector_embedding"
MODES = pylate_engine.PYLATE_MODES
DIM = 8


def _block(off, tok):
    x = multivec.new_packed(len(off) - 1, len(tok), tok.shape[1] if len(tok) else 0, tok.dtype)
    r = multivec.unpack(x)
    r.offsets[:] = off
    if len(tok):
        r.tokens[:] = tok
    return x


def exact_docs(rng, n, tok_mean, empty_frac=0.1, nonneg=False, big=None):
    """``n`` documents with token values in multiples of 1/16 (|v| <= 1), so every
    token dot product, max and query sum is exact in float32. ``big``: (index,
    tokens) of one long document."""
    lens = np.maximum(1, rng.poisson(tok_mean, n))
    lens[rng.random(n) < empty_frac] = 0
    if big is not None:
        lens[big[0]] = big[1]
    off = np.zeros(n + 1, np.int64)
    np.cumsum(lens, out=off[1:])
    lo = 0 if nonneg else -16
    tok = (rng.integers(lo, 17, (int(off[-1]), DIM)) / 16).astype(np.float32)
    return off, tok


def brute(q, d):
    """float64 MaxSim (exact here), -inf for an empty side."""
    (qo, qt), (do, dt) = q, d
    S = np.full((len(qo) - 1, len(do) - 1), -np.inf)
    for a in range(len(qo) - 1):
        qa = qt[qo[a]:qo[a + 1]].astype(np.float64)
        for b in range(len(do) - 1):
            db = dt[do[b]:do[b + 1]].astype(np.float64)
            if len(qa) and len(db):
                S[a, b] = (qa @ db.T).max(axis=1).sum()
    return S


def tie_free(S, k):
    """No two equal finite scores among any query's best k + 1."""
    for row in S:
        top = np.sort(row[np.isfinite(row)])[::-1][:k + 1]
        if len(np.unique(top)) != len(top):
            return False
    return True


def corpus(seed, k, nonneg, shapes):
    """Files (offsets, tokens) of the given (n, tok_mean, big) shapes and
    queries, drawn until no query has tied scores near its k-th place."""
    for s in range(200):
        rng = np.random.default_rng([seed, s])
        files = [exact_docs(rng, n, m, nonneg=nonneg, big=big) for n, m, big in shapes]
        q = exact_docs(rng, 6, 3, empty_frac=0.0, nonneg=nonneg)
        q = (np.concatenate([q[0][:3], q[0][2:]]), q[1])  # query 2: no tokens
        off = np.concatenate([np.zeros(1, np.int64)] + [
            f[0][1:] + sum(int(g[0][-1]) for g in files[:i]) for i, f in enumerate(files)])
        S = brute(q, (off, np.concatenate([f[1] for f in files])))
        if tie_free(S, k):
            return files, q, S
    raise AssertionError("no tie-free draw")


class Src:
    """An in-memory pass source (run_pass's iter(source) path)."""

    def __init__(self, blocks):
        self.blocks, self.stats = blocks, Stages()

    def __iter__(self):
        return iter(self.blocks)


def run_blocks(mode, files, q, k, cap, metric="ip", where="device", max_bytes=8192 << 20):
    b = pylate_engine.MvPylateBackend(k, mode, device="cpu", metric=metric, block_bytes=cap,
                                      rerank_results=where, max_bytes=max_bytes)
    b.setup(multivec.Queries(*q))
    blocks, base = [], 0
    for i, f in enumerate(files):
        blocks.append(Block(base, _block(*f), f"f{i}"))
        base += len(f[0]) - 1
    D, I, info = loop.run_pass(Src(blocks), b, len(q[0]) - 1, k)
    return D, I, info, b


# ------------------------------------------------------------------ split

def test_block_ranges_bounded_maximal_and_contiguous():
    rng = np.random.default_rng(1)
    off, tok = exact_docs(rng, 60, 5, empty_frac=0.2, big=(17, 90))
    x = _block(off, tok)
    one = multivec.packed_nbytes(1, 90 * DIM, 4)  # the long document alone
    for cap in (1, 700, 1500, 4000, one - 1, one, x.nbytes - 1, x.nbytes, 10 * x.nbytes):
        rng_ = multivec.block_ranges(x, cap)
        assert rng_[0][0] == 0 and rng_[-1][1] == 60
        assert all(b == c for (_, b), (c, _) in zip(rng_, rng_[1:]))
        for a, b in rng_:
            size = multivec.packed_nbytes(b - a, int(off[b] - off[a]) * DIM, 4)
            assert b - a >= 1
            assert size <= cap or b - a == 1  # over the cap only as a single document
            if b < 60:  # maximal: one more document would not fit
                assert multivec.packed_nbytes(b + 1 - a, int(off[b + 1] - off[a]) * DIM, 4) > cap
    assert multivec.block_ranges(x, 1) == [(i, i + 1) for i in range(60)]
    assert multivec.block_ranges(x, x.nbytes) == [(0, 60)]
    # the long document is a block of its own at any cap below its size
    assert (17, 18) in multivec.block_ranges(x, one - 1)


def test_block_ranges_edge_blocks():
    one = _block(np.array([0, 4]), np.ones((4, DIM), np.float32))
    assert multivec.block_ranges(one, 1) == [(0, 1)]
    assert multivec.split_packed(one, 1) is None  # one document: nothing to cut
    empty_docs = _block(np.zeros(6, np.int64), np.zeros((0, 0), np.float32))
    # zero-token documents cost their offsets only: 512 B for all five, 512 B for one
    assert multivec.block_ranges(empty_docs, 512) == [(0, 5)]
    assert multivec.block_ranges(empty_docs, 511) == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    none = multivec.new_packed(0, 0, 0, np.float32)
    assert multivec.block_ranges(none, 1) == [(0, 0)]
    x = _block(*exact_docs(np.random.default_rng(2), 30, 4))
    assert multivec.split_packed(x, 0) is None and multivec.split_packed(x, x.nbytes) is None
    parts = multivec.split_packed(x, x.nbytes // 3)
    assert [(p.index, p.count) for p in parts] == [(i, len(parts)) for i in range(len(parts))]
    assert all(p.packed_bytes <= x.nbytes // 3 for p in parts)


def test_part_views_are_zero_copy_and_device_layout_roundtrips():
    off, tok = exact_docs(np.random.default_rng(3), 25, 4, empty_frac=0.2)
    x = _block(off, tok)
    parts = multivec.split_packed(x, x.nbytes // 4)
    assert len(parts) > 2
    for p in parts:
        for v in (p.offsets_bytes(), p.token_bytes(), p.tokens()):
            assert v.size == 0 or np.shares_memory(v, x)  # views of the file, no copy
        np.testing.assert_array_equal(p.local_offsets(), off[p.d0:p.d1 + 1] - off[p.d0])
        np.testing.assert_array_equal(p.tokens(), tok[off[p.d0]:off[p.d1]])
        assert p.n_tok == off[p.d1] - off[p.d0] and p.file_rows == 25 and p.dim == DIM
        buf = pylate_engine.part_to_device(torch, p, "cpu", False)
        assert buf.numel() == p.device_nbytes and not np.shares_memory(buf.numpy(), x)
        o, t = pylate_engine.mv_views(torch, buf, p)
        np.testing.assert_array_equal(o.numpy(), p.local_offsets())
        np.testing.assert_array_equal(t.numpy(), p.tokens())


# ------------------------------------------------------- stream wrapper

class FakePoll:
    """A pollable stream: ``script`` items are blocks or NOT_READY."""

    def __init__(self, script):
        self.script, self.closed = list(script), False

    def __iter__(self):
        return self

    def __next__(self):
        while self.script and self.script[0] is NOT_READY:
            self.script.pop(0)
        if not self.script:
            raise StopIteration
        return self.script.pop(0)

    def poll(self):
        if not self.script:
            return None
        return self.script.pop(0)

    def close(self):
        self.closed = True


def test_block_stream_offsets_poll_and_close():
    rng = np.random.default_rng(4)
    a = _block(*exact_docs(rng, 20, 4))
    small = _block(*exact_docs(rng, 3, 1))
    cap = a.nbytes // 3
    s = loop.MvBlockStream(FakePoll([Block(100, a, "a"), NOT_READY, Block(120, small, "b")]), cap)
    first = next(s)
    assert isinstance(first.vectors, multivec.MvPart) and first.offset == 100
    got = [first]
    while True:
        p = s.poll()  # the file's parts are ready at once
        if p is NOT_READY or not isinstance(p.vectors, multivec.MvPart):
            break
        got.append(p)
    assert p is NOT_READY  # the next file not read yet: polled from the stream
    assert [g.offset - 100 for g in got] == [g.vectors.d0 for g in got]
    assert got[-1].vectors.d1 == 20 and all(g.path == "a" for g in got)
    b = s.poll()
    assert b.vectors is small and b.offset == 120  # fits: handed over as is
    assert s.poll() is None
    s.close()
    assert s._it.closed


def test_merge_part_rows_sums_per_file():
    f0 = ("a", 3, 0.5, 1.0, 0.1, 0.0, 1.0, {"w": 1}, (0.01, False), 0.0, (0.2, 0.1, 0))
    f1 = ("a", 4, 0.01, 2.0, 0.2, 1.0, 3.0, {"w": 1}, (0.02, True), 0.0, (0.3, 0.0, 1))
    g = ("b", 5, 0.2, 1.5, 0.1, 3.0, 4.5, None, (None, None), 0.0, (None, None, None))
    out = loop.merge_part_rows([f0, f1, g], [False, True, False])
    assert out[1] == g
    path, n, stall, call, merge, t_got, t_done, info, (wait, waited), build, h2d = out[0]
    assert (path, n, t_got, t_done, info, waited) == ("a", 7, 0.0, 3.0, {"w": 1}, True)
    assert (stall, call, merge, wait) == pytest.approx((0.51, 3.0, 0.3, 0.03))
    assert h2d == pytest.approx((0.5, 0.1, 1))


# --------------------------------------------------- identical results

SHAPES = [(40, 4, None), (1, 3, None), (12, 3, (5, 30)), (25, 2, None)]


@pytest.mark.parametrize("nonneg", [True, False])
@pytest.mark.parametrize("mode", MODES)
def test_sub_file_blocks_identical_to_whole_files(mode, nonneg):
    """Caps that cut files mid-way, below one long document's size, and below
    every document (one document a block), against one block per file: the same
    ids and scores, byte for byte, and equal to the exact brute force. Zero-token
    documents, a one-document file and a zero-token query included. Signed
    tokens skip rerank-released (its zero padding then depends on which
    documents share a call: the disclosed inexactness)."""
    if mode == "rerank-released" and not nonneg:
        pytest.skip("rerank-released is exact only when no token score is negative")
    k = 7
    files, q, S = corpus(11, k, nonneg, SHAPES)
    D0, I0, info0, _ = run_blocks(mode, files, q, k, 0)
    assert info0["gpu_blocks"] == len(files)
    long_doc = multivec.packed_nbytes(1, 30 * DIM, 4)
    for cap in (2500, 1200, long_doc - 1, 1):
        D, I, info, _ = run_blocks(mode, files, q, k, cap)
        assert info["gpu_blocks"] > len(files)
        np.testing.assert_array_equal(I, I0)
        np.testing.assert_array_equal(D, D0)
        # one trace row per file, rows summed back to the file's
        assert [t[1] for t in info["trace"][1]] == [len(f[0]) - 1 for f in files]
        assert info["rows"] == sum(len(f[0]) - 1 for f in files)
        assert info["rows_per_file"] == max(len(f[0]) - 1 for f in files)
        assert info["tokens"] == sum(int(f[0][-1]) for f in files)
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    ref = np.where(np.isfinite(np.take_along_axis(S, order, 1)), order, -1)
    np.testing.assert_array_equal(I0, ref)


@pytest.mark.parametrize("mode", [m for m in MODES if pylate_engine.pylate_released(m)])
def test_rerank_host_results_identical_with_blocks(mode):
    k = 6
    files, q, _ = corpus(12, k, True, SHAPES)
    D0, I0, _, _ = run_blocks(mode, files, q, k, 0, where="device")
    for where in pylate_engine.PYLATE_RERANK_RESULTS:
        for cap, budget in ((1500, 8192 << 20), (2500, 3000)):  # several rerank calls a block too
            D, I, _, b = run_blocks(mode, files, q, k, cap, where=where, max_bytes=budget)
            np.testing.assert_array_equal(I, I0)
            np.testing.assert_array_equal(D, D0)


@pytest.mark.parametrize("mode", ["rerank-released-ownpad", "scores-batched"])
def test_cosine_identical_with_blocks(mode):
    """Cosine: tokens normalised on the device per block (a part's buffer is its
    own, so in place, and the normalised tokens are bit-identical to a whole
    file's); the same ids as whole files, scores within float32 rounding."""
    k = 5
    files, q, _ = corpus(13, k, False, SHAPES[:2] + SHAPES[3:])
    D0, I0, _, _ = run_blocks(mode, files, q, k, 0, metric="cosine")
    D, I, _, _ = run_blocks(mode, files, q, k, 1500, metric="cosine")
    np.testing.assert_array_equal(I, I0)
    # unit tokens are not exact in float32, so a score may move by an ulp with
    # the shape of the engine's own GEMM (as with --pylate-max-mib)
    np.testing.assert_allclose(D, D0, rtol=4e-7, atol=0)
    for f in files:  # the host blocks were never written
        assert np.abs(f[1]).max() <= 1.0


@pytest.fixture(scope="module")
def mv_files(tmp_path_factory):
    out = tmp_path_factory.mktemp("mvb")
    (out / "c").mkdir()
    k = 6
    files, q, S = corpus(21, k, True, [(40, 4, None), (1, 2, None), (30, 3, (4, 25)),
                                       (20, 3, None)])
    for i, f in enumerate(files):
        make_dummy.write_multivector(str(out / "c" / f"p{i}.parquet"), f, row_group_size=7)
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    gt = np.where(np.isfinite(np.take_along_axis(S, order, 1)), order, -1)
    import pyarrow as pa
    qp = make_dummy.write_multivector(str(out / "q.parquet"), q,
                                      extra={"gt_ids": pa.array(list(gt), pa.list_(pa.int64()))})
    return str(out / "c"), qp, files, k


def _backend(block_bytes):
    def make(args, dtype):
        return pylate_engine.MvPylateBackend(args.k, args.pylate_mode, device="cpu",
                                             events=not args.no_gpu_events, metric=args.metric,
                                             max_bytes=args.pylate_max_mib << 20,
                                             rerank_results=args.pylate_rerank_results or "device",
                                             block_bytes=block_bytes)
    return make


TRANSFER = {
    "pageable": [],
    "h2d_overlap": ["--h2d", "pinned", "--h2d-overlap"],
    "d2h_overlap": ["--d2h", "pinned", "--d2h-overlap"],
    "all_overlap": ["--h2d", "pinned", "--h2d-overlap", "--d2h", "pinned", "--d2h-overlap"],
}


def _rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.slow
@pytest.mark.parametrize("events", [True, False])
@pytest.mark.parametrize("tmode", sorted(TRANSFER))
@pytest.mark.parametrize("mode", MODES)
def test_cli_blocks_every_transfer_mode(mv_files, monkeypatch, tmp_path, mode, tmode, events):
    """Through the harness (reader processes, ring slots, poll-ahead uploads,
    the pipelined copy back): 1500-byte blocks against one block per file give
    byte-identical saved results, --verify ok, recall 1; the trace keeps one row
    per file with the file's rows, gpu_blocks counts the blocks, and with
    --h2d-overlap blocks are uploaded ahead (more of them than files)."""
    cdir, qp, files, k = mv_files
    res = {}
    for cap in (0, 1500):
        monkeypatch.setattr(run, "make_backend", _backend(cap))
        out = tmp_path / f"r{cap}.csv"
        run.main(["--modality", "multivector", "--corpus", cdir, "--column", COL,
                  "--query-file", qp, "--query-column", COL, "--k", str(k), "--csv", str(out),
                  "--backend", "pylate", "--pylate-mode", mode, "--regime", "stream",
                  "--warmup", "1", "--repeats", "1", "--verify", "--gt-ids-column", "gt_ids",
                  "--prefetch", "2", "--save-results", str(tmp_path / f"res{cap}_{{engine}}"),
                  *([] if events else ["--no-gpu-events"]), *TRANSFER[tmode]])
        rows = _rows(out)
        assert {r["verified"] for r in rows} == {"ok"}
        assert {float(r["gt_recall"]) for r in rows} == {1.0}
        r = rows[-1]
        blocks = int(r["gpu_blocks"])
        assert (blocks == len(files)) == (cap == 0)
        trows = [t for t in _rows(results_io.trace_path(str(out))) if t["warmup"] == "0"]
        assert [int(t["rows"]) for t in trows] == [len(f[0]) - 1 for f in files]
        assert int(r["rows_per_file"]) == max(len(f[0]) - 1 for f in files)
        if events and "--h2d-overlap" in TRANSFER[tmode]:
            assert int(r["h2d_overlapped"]) == sum(int(t["h2d_overlapped"]) for t in trows)
            assert float(r["h2d_s"]) == pytest.approx(sum(float(t["h2d_s"]) for t in trows))
            if cap:
                assert int(r["h2d_overlapped"]) >= blocks - len(files)
        res[cap] = np.load(tmp_path / f"res{cap}_pylate.npz")
    np.testing.assert_array_equal(res[1500]["I"], res[0]["I"])
    np.testing.assert_array_equal(res[1500]["D"], res[0]["D"])


# ---------------------------------------------------------------- guard

def _foot(rows, values, bits=32):
    return types.SimpleNamespace(num_rows=rows, mv_values=values, mv_value_bits=bits)


@pytest.mark.parametrize("bits", [32, 16])
def test_overlap_guard_sized_from_the_block(bits):
    """A file of 3000 x 366 x 1024 values (PubMed's shape) at the default cap:
    two blocks of 1 GiB (not two files), the device widen of one block for
    fp16 (at most 2 x the cap), the outputs, PyLate's default scratch and the
    margin; one byte less free memory refuses, naming the cap."""
    vals = 3000 * 366 * 1024
    refs = [types.SimpleNamespace(path="p")]
    footers = {"p": _foot(3000, vals, bits)}
    a = types.SimpleNamespace(widen="device", pylate_mode="scores-batched",
                              pylate_max_mib=pylate_engine.PYLATE_DEFAULT_MAX_MIB, k=1000,
                              backend="pylate", mv_block_mib=pylate_engine.MV_BLOCK_DEFAULT_MIB)
    nq = 1000
    cap = pylate_engine.MV_BLOCK_DEFAULT_MIB << 20
    whole = multivec.CODEC.block_bytes(footers["p"], None)
    assert whole > cap
    assert guards.mv_overlap_block_bytes(a, footers["p"], None) == cap
    widen = 2 * cap if bits == 16 else 0
    need = (2 * cap + widen + nq * 1000 * guards.OVERLAP_RESULT_BYTES_PER_CELL
            + (pylate_engine.PYLATE_DEFAULT_MAX_MIB << 20) + nq * 1000 * 12
            + guards.OVERLAP_GPU_MARGIN)
    src = types.SimpleNamespace(files=refs)
    guards._mv_overlap_guard(a, src, footers, nq, need, need)
    with pytest.raises(SystemExit, match="two GPU blocks of <= 1.00 GiB \\(--mv-block-mib 1024"):
        guards._mv_overlap_guard(a, src, footers, nq, need - 1, need)
    a.mv_block_mib = 0  # one block per file: the whole packed file, as before
    assert guards.mv_overlap_block_bytes(a, footers["p"], None) == whole
    with pytest.raises(SystemExit, match="two packed multi-vector blocks"):
        guards._mv_overlap_guard(a, src, footers, nq, need, need)


# ------------------------------------------------------------ plumbing

def test_knob_cli_and_record(mv_files, tmp_path, capsys):
    spec = systems_base.SYSTEMS["pylate"]
    assert "mv_block_mib" in spec.knobs
    assert systems_base.harness_knob_args(spec, {"mv_block_mib": 512}, ["mv_block_mib"]) == \
        ["--mv-block-mib", "512"]
    assert systems_base.resolve("p", {"system": "pylate", "mv_block_mib": 256})["knobs"] == \
        {"mv_block_mib": 256}
    with pytest.raises(systems_base.SystemError_):
        systems_base.resolve("p", {"system": "pylate", "mv_block_mib": "big"})
    assert "mv_block_mib" not in systems_base.SYSTEMS["cpu"].knobs
    cdir, qp, _, _ = mv_files
    base = ["--modality", "multivector", "--corpus", cdir, "--column", COL, "--query-file", qp,
            "--query-column", COL, "--csv", str(tmp_path / "r.csv"), "--regime", "stream"]
    a = run.parse_args(base + ["--backend", "pylate", "--pylate-mode", "scores-batched"])
    assert a.mv_block_mib == pylate_engine.MV_BLOCK_DEFAULT_MIB
    assert run.mv_block_bytes(a) == pylate_engine.MV_BLOCK_DEFAULT_MIB << 20
    a = run.parse_args(base + ["--backend", "pylate", "--pylate-mode", "rerank-released",
                               "--mv-block-mib", "0"])
    assert run.mv_block_bytes(a) == 0
    for extra, match in ((["--backend", "pylate", "--pylate-mode", "scores-batched",
                           "--mv-block-mib", "-1"], ">= 0"),
                         (["--backend", "cpu", "--mv-block-mib", "64"], "--backend pylate options")):
        with pytest.raises(SystemExit):
            run.parse_args(base + extra)
        assert match in capsys.readouterr().err
    assert "gpu_blocks" in schema.CSV_FIELDS
    with pytest.raises(ValueError, match="block_bytes"):
        pylate_engine.MvPylateBackend(5, "scores-batched", device="cpu", block_bytes=-1)
