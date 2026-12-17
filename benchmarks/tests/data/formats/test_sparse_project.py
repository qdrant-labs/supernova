"""--sparse-project query-vocab (the fairness ablation: the sparse baselines
given nova-bf's own query-vocabulary projection, imported from
nova_bf.compute), CPU only.

Checked: the projected block is exactly what nova-bf's ``_remap_sparse_file``
returns for the same file (sorted, unsorted / duplicate and float64 inputs,
several row groups), the stored / kept nonzero counts against numpy, the
projected queries; run.main end to end for the scipy engine (every reader
kind, the native read path), cuVS (call faked on torch's
CPU device, as tests/test_sparse.py) and every SPARe mode (real, torch CPU):
--verify passes and the scores equal the unprojected run's and a float64
brute force; rows whose entries are all dropped stay eligible as zero-score
results; the CSV / trace columns; the refusals; cuVS refuses an all-empty
projected block; with the flag off nothing of nova-bf is imported and the
results equal the projected run's. The GPU run is owed.

The per-file remap is nova-bf's Rust one (rust_fetch) with its Python fallback: both give
byte-identical blocks (forced Python via NOVA_BF_NO_SPARSE_NATIVE_REMAP) for uint32 / int32
ids, rows that need coalescing, all-dropped rows, an empty input, non-finite values and
several row groups, on the Arrow and the native decode paths; the per-file counters reach
the CSV; a missing / stale extension is counted and refused."""

import json
import pickle
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bench.systems import harness_cli as run
from bench.systems import loop
from bench.record import results_io
from bench.systems import cpu_reference, cuvs_engine, spare_engine
from bench.data.formats import sparse
from bench.data.sources import InMemorySource, Stages, list_parquet, read_file
from test_sparse import (K, VOCAB, brute, csr_parts, fake_cuvs_pkg,  # noqa: F401
                         fake_knn, read_rows, sparse_corpus)

compute = pytest.importorskip("nova_bf.compute")
COL = "sparse_embedding"


def vocab_of(qp, nq=None):
    q, _ = sparse.load_queries(qp, COL, nq)
    return compute._build_query_vocab(q.indices)


def nova_bf_block(path, vocab):
    """nova-bf's own decode + projection of one file (io.sparse_to_coo_parts,
    then compute._remap_sparse_file with its run-wide LUT)."""
    from nova_bf.io import sparse_to_coo_parts
    t = pq.read_table(path, columns=[COL])
    offs, idx, val = sparse_to_coo_parts(t[COL])
    return compute._remap_sparse_file(offs, idx, val, vocab, compute._build_vocab_lut(vocab))


def _struct_file(path, rows, vtyp=pa.float32(), rg=None, ityp=pa.uint32()):
    """A file of explicit (indices, values) rows (any order, duplicates allowed)."""
    arr = pa.StructArray.from_arrays(
        [pa.array([r[0] for r in rows], pa.list_(ityp)),
         pa.array([r[1] for r in rows], pa.list_(vtyp))], ["indices", "values"])
    pq.write_table(pa.table({COL: arr}), path, row_group_size=rg or len(rows))
    return path


# ------------------------------------------------------------ the block

@pytest.mark.parametrize("mode", ["arrow", "native"])
def test_block_equals_nova_bf_remap_and_counts(sparse_corpus, mode):
    cdir, qp, parts, _ = sparse_corpus
    vocab = vocab_of(qp)
    codec = sparse.ProjectingCodec(vocab)
    fs, refs = list_parquet(cdir)
    for ref, p in zip(refs, parts):
        st = Stages()
        x = read_file(fs, ref.path, COL, stats=st, size=ref.size, mode=mode, codec=codec)
        c = sparse.unpack(x)
        offs, idx, val = nova_bf_block(ref.path, vocab)
        np.testing.assert_array_equal(c.indptr, offs)
        np.testing.assert_array_equal(c.indices, idx)
        np.testing.assert_array_equal(c.values, val)
        assert c.values.dtype == np.float32 and c.n_cols == len(vocab)
        # counts against numpy: stored = the file's, kept = entries in the vocab
        assert sparse.packed_stored_nnz(x) == len(p[1])
        assert c.nnz == sparse.packed_nnz(x) == int(np.isin(p[1], vocab).sum())
        assert sparse.is_projected(x) and c.n_rows == len(p[0]) - 1
        d = st.as_dict()
        assert 0 <= d["project"] <= d["convert"]


def test_unsorted_duplicate_and_f64_rows_match_nova_bf(tmp_path):
    """Rows nova-bf must coalesce (unsorted columns, a duplicate column),
    float64 values (narrowed before the remap, as nova-bf), two row groups,
    a row whose entries are all outside the vocabulary and an empty row."""
    rows = [([5, 1, 9], [1.0, 2.0, 3.0]), ([7, 7, 2], [0.5, 0.25, 4.0]),
            ([100, 200], [1.0, 1.0]), ([], []), ([2, 5, 900], [1.5, -2.0, 3.0])]
    path = _struct_file(str(tmp_path / "a.parquet"), rows, pa.float64(), rg=2)
    vocab = np.array([1, 2, 5, 7, 9], np.uint32)
    fs, refs = list_parquet(path)
    x = read_file(fs, refs[0].path, COL, codec=sparse.ProjectingCodec(vocab))
    c = sparse.unpack(x)
    offs, idx, val = nova_bf_block(path, vocab)
    np.testing.assert_array_equal(c.indptr, offs)
    np.testing.assert_array_equal(c.indices, idx)
    np.testing.assert_array_equal(c.values, val)
    assert c.indptr.tolist() == [0, 3, 5, 5, 5, 7]     # every row kept, two empty
    assert c.indices[3:5].tolist() == [1, 3]           # (2, 7+7) sorted, summed
    assert c.values[3:5].tolist() == [4.0, 0.75]
    assert sparse.packed_stored_nnz(x) == 11 and c.nnz == 7


def test_codec_pickles_without_its_lut_and_rebuilds_it():
    vocab = np.array([3, 8, 40], np.int32)
    codec = sparse.ProjectingCodec(vocab)
    blob = pickle.dumps(codec)
    assert len(blob) < 2000                       # the vocabulary only
    back = pickle.loads(blob)
    assert back.lut is not None and back.lut.vocab is back.vocab
    np.testing.assert_array_equal(back.lut.table, codec.lut.table)


def test_projected_queries():
    q = sparse.Queries(*sparse.canonical(np.array([0, 3, 3, 5]), np.array([40, 3, 8, 3, 3]),
                                         np.array([1, 2, 3, 4, 5], np.float32)), n_cols=41)
    pq_, vocab = sparse.project_queries(q)
    assert vocab.tolist() == [3, 8, 40] and pq_.n_cols == 3
    assert pq_.indptr.tolist() == [0, 3, 3, 4] and pq_.indices.tolist() == [0, 1, 2, 0]
    assert pq_.values.tolist() == [2, 3, 1, 9]     # canonical sums kept
    assert pq_.indices.dtype == np.int32 and pq_.indptr.dtype == np.int32


# ------------------------------------------------------------ run.main

def cli(cdir, qp, out, *extra, backend="cpu"):
    return ["--modality", "sparse", "--backend", backend, "--corpus", cdir, "--column", COL,
            "--query-file", qp, "--query-column", COL, "--k", str(K), "--csv", str(out),
            "--warmup", "0", "--repeats", "1", "--workers", "2", *extra]


def pair(tmp_path, cdir, qp, *extra, backend="cpu", name="r"):
    """The unprojected and the projected run (--verify, --save-results);
    returns their CSV rows and saved results."""
    rows, res = {}, {}
    for proj in ("off", "query-vocab"):
        out = tmp_path / f"{name}_{proj}.csv"
        run.main(cli(cdir, qp, out, "--verify", "--gt-ids-column", "gt_ids",
                     "--sparse-project", proj, "--save-results",
                     str(tmp_path / f"res_{name}_{proj}"), *extra, backend=backend))
        rows[proj] = read_rows(out)[-1]
        res[proj] = np.load(tmp_path / f"res_{name}_{proj}.npz")
    return rows, res


def check_pair(rows, res, parts, vocab, x, Q, exact_ids=True):
    off, on = rows["off"], rows["query-vocab"]
    assert off["verified"] == on["verified"] == "ok"
    assert (off["sparse_project"], on["sparse_project"]) == ("off", "query-vocab")
    stored = sum(len(p[1]) for p in parts)
    kept = sum(int(np.isin(p[1], vocab).sum()) for p in parts)
    assert int(off["nnz"]) == int(off["nnz_kept"]) == int(on["nnz"]) == stored
    assert int(on["nnz_kept"]) == kept < stored
    assert off["project_s"] == "" and float(on["project_s"]) >= 0
    # every file through nova-bf's Rust remap (none of the fixtures needs coalescing)
    assert int(on["project_native_files"]) == len(parts)
    assert int(on["project_fallback_files"]) == int(on["project_remap_unavailable"]) == 0
    assert on["project_fallback_reasons"] == "{}"
    assert all(off[c] == "" for c in ("project_native_files", "project_fallback_files",
                                      "project_remap_unavailable", "project_fallback_reasons"))
    assert float(on["project_s"]) <= float(on["convert_s"])
    assert int(on["d"]) == len(vocab) and on["rows"] == off["rows"]
    assert float(on["gt_recall"]) == float(off["gt_recall"]) == 1.0
    if exact_ids:  # the same products, the same order: bit-identical
        np.testing.assert_array_equal(res["query-vocab"]["D"], res["off"]["D"])
    else:  # SPARe: dropped zero products may regroup a device reduction
        np.testing.assert_allclose(res["query-vocab"]["D"], res["off"]["D"], rtol=1e-6,
                                   atol=1e-7)
    Dr, _ = brute(Q, x, K)
    np.testing.assert_allclose(res["query-vocab"]["D"], Dr, rtol=1e-5, atol=1e-6)
    I = res["query-vocab"]["I"]
    np.testing.assert_allclose(np.take_along_axis(Q @ x.T, I, 1), Dr, rtol=1e-5, atol=1e-6)
    if exact_ids:
        np.testing.assert_array_equal(I, res["off"]["I"])


def corpus_dense(sparse_corpus):
    cdir, qp, parts, x = sparse_corpus
    Q = sparse.load_queries(qp, COL)[0].matrix(VOCAB).toarray()
    return cdir, qp, parts, x, Q, vocab_of(qp)


@pytest.mark.parametrize("regime, extra", [
    ("stream", ["--prefetch", "2"]),
    ("stream", ["--prefetch", "0"]),
])
def test_cli_cpu_projected_equals_unprojected(sparse_corpus, tmp_path, regime, extra):
    cdir, qp, parts, x, Q, vocab = corpus_dense(sparse_corpus)
    rows, res = pair(tmp_path, cdir, qp, "--regime", regime, *extra)
    check_pair(rows, res, parts, vocab, x, Q)
    on = rows["query-vocab"]
    assert float(on["project_s"]) > 0     # measured in the readers (processes too)
    trows = read_rows(results_io.trace_path(str(tmp_path / "r_query-vocab.csv")))
    assert {t["sparse_project"] for t in trows} == {"query-vocab"}


def test_cli_native_read_path(sparse_corpus, tmp_path):
    pytest.importorskip("rust_fetch")
    cdir, qp, parts, x, Q, vocab = corpus_dense(sparse_corpus)
    rows, res = pair(tmp_path, cdir, qp, "--regime", "stream", "--read-mode", "native",
                     "--prefetch", "2")
    check_pair(rows, res, parts, vocab, x, Q)
    assert rows["query-vocab"]["read_mode_effective"] == "native"
    assert int(rows["query-vocab"]["native_fallbacks"]) == 0


def test_cli_cuvs_fake(sparse_corpus, fake_cuvs_pkg, monkeypatch, tmp_path):
    cdir, qp, parts, x, Q, vocab = corpus_dense(sparse_corpus)
    calls = []
    monkeypatch.setattr(run, "make_backend", lambda args, dtype: cuvs_engine.SparseCuvsBackend(
        args.k, device="cpu", events=not args.no_gpu_events, metric=args.metric,
        knn=fake_knn(calls)))
    rows, res = pair(tmp_path, cdir, qp, "--regime", "stream", "--prefetch", "2",
                     backend="cuvs")
    check_pair(rows, res, parts, vocab, x, Q)
    assert calls


@pytest.mark.slow
def test_cli_spare_every_mode(sparse_corpus, monkeypatch, tmp_path):
    pytest.importorskip("spare")
    from test_spare import spare_backend
    cdir, qp, parts, x, Q, vocab = corpus_dense(sparse_corpus)
    for mode in spare_engine.SPARE_MODES:
        monkeypatch.setattr(run, "make_backend", spare_backend(mode))
        rows, res = pair(tmp_path, cdir, qp, "--regime", "stream", "--prefetch", "2",
                         "--spare-mode", mode, backend="spare", name=mode)
        check_pair(rows, res, parts, vocab, x, Q, exact_ids=False)
        assert rows["query-vocab"]["spare_mode"] == mode


def test_fully_dropped_rows_stay_zero_score_results(tmp_path):
    """A corpus where only 2 rows share a column with the query, k = 10:
    the other 8 results are zero-score rows, most of them rows whose every
    entry the projection dropped; the projected run returns exactly the
    unprojected one (lowest-id ties, scipy engine) and --verify passes."""
    cdir = tmp_path / "c"
    cdir.mkdir()
    rows = [([50, 60], [1.0, 2.0])] * 6 + [([1, 70], [2.0, 1.0])] + [([], [])] * 3 + \
        [([80], [3.0])] * 4 + [([2, 90], [0.5, 9.0])]
    _struct_file(str(cdir / "a.parquet"), rows)
    _struct_file(str(cdir / "b.parquet"), [([55], [1.0])] * 5)
    qp = str(tmp_path / "q.parquet")
    qarr = pa.StructArray.from_arrays([pa.array([[1, 2]], pa.list_(pa.uint32())),
                                       pa.array([[1.0, 1.0]], pa.list_(pa.float32()))],
                                      ["indices", "values"])
    pq.write_table(pa.table({COL: qarr}), qp)
    res = {}
    for proj in ("off", "query-vocab"):
        out = tmp_path / f"{proj}.csv"
        run.main(cli(str(cdir), qp, out, "--regime", "stream", "--prefetch", "2",
                     "--verify", "--sparse-project", proj, "--save-results",
                     str(tmp_path / f"res_{proj}")))
        assert read_rows(out)[0]["verified"] == "ok"
        res[proj] = np.load(tmp_path / f"res_{proj}.npz")
    np.testing.assert_array_equal(res["query-vocab"]["I"], res["off"]["I"])
    np.testing.assert_array_equal(res["query-vocab"]["D"], res["off"]["D"])
    assert res["off"]["D"][0, :2].tolist() == [2.0, 0.5]
    assert (res["off"]["D"][0, 2:] == 0).all() and (res["off"]["I"][0] >= 0).all()


def test_cuvs_refuses_an_all_empty_projected_block(tmp_path, fake_cuvs_pkg):
    cdir = tmp_path / "c"
    cdir.mkdir()
    _struct_file(str(cdir / "a.parquet"), [([1, 2], [1.0, 1.0])] * 4)
    _struct_file(str(cdir / "b.parquet"), [([300], [1.0])] * 4)   # no query column
    q = sparse.Queries(np.array([0, 2], np.int32), np.array([1, 2], np.int32),
                       np.ones(2, np.float32), 3)
    qp_, vocab = sparse.project_queries(q)
    b = cuvs_engine.SparseCuvsBackend(K, device="cpu", knn=fake_knn([]))
    b.setup(qp_)
    src = InMemorySource.load(str(cdir), COL, codec=sparse.ProjectingCodec(vocab))
    # the refusal says what happened in the words of the label (+proj)
    with pytest.raises(ValueError, match="empty after query-vocab projection: it has no nonzeros left"):
        loop.run_pass(src, b, 1, K)
    # the cpu engine searches it (zero scores) without complaint
    cb = cpu_reference.SparseCpuBackend(K)
    cb.setup(qp_)
    D, I, _ = loop.run_pass(src, cb, 1, K)
    assert D[0, :4].tolist() == [2.0] * 4 and (D[0, 4:8] == 0).all()


# ------------------------------------------------------------ refusals / off

@pytest.mark.parametrize("extra, match", [
    (["--metric", "cosine"], "--metric ip only"),
    (["--modality", "dense", "--backend", "cpu"], "--modality sparse option"),
])
def test_refusals(sparse_corpus, tmp_path, capsys, extra, match):
    cdir, qp, _, _ = sparse_corpus
    with pytest.raises(SystemExit):
        run.parse_args(cli(cdir, qp, tmp_path / "r.csv", "--regime", "stream",
                           "--sparse-project", "query-vocab", *extra))
    assert match in capsys.readouterr().err


def test_off_imports_nothing_and_matches(sparse_corpus, tmp_path, monkeypatch):
    """Flag off: nova-bf's projection is never imported or run, no block is
    marked projected, the new columns read as without it."""
    cdir, qp, parts, _ = sparse_corpus

    def boom():
        raise AssertionError("nova-bf projection imported with --sparse-project off")
    monkeypatch.setattr(sparse, "nova_bf_projection", boom)
    out = tmp_path / "r.csv"
    run.main(cli(cdir, qp, out, "--regime", "stream", "--prefetch", "2", "--verify"))
    r = read_rows(out)[0]
    assert (r["sparse_project"], r["project_s"], r["verified"]) == ("off", "", "ok")
    assert int(r["nnz"]) == int(r["nnz_kept"]) == sum(len(p[1]) for p in parts)
    src = InMemorySource.load(cdir, COL, codec=sparse.CODEC)
    assert not any(sparse.is_projected(b.vectors) for b in src.blocks)
    assert sparse.packed_stored_nnz(src.blocks[0].vectors) == len(parts[0][1])


def test_dense_row_columns(corpus, tmp_path):
    out = tmp_path / "d.csv"
    run.main(["--backend", "cpu", "--regime", "stream", "--corpus", corpus[0], "--nq", "5",
              "--k", "3", "--csv", str(out), "--warmup", "0", "--repeats", "1"])
    r = read_rows(out)[0]
    assert (r["sparse_project"], r["project_s"], r["nnz"], r["nnz_kept"]) == ("n/a", "", "", "")


# ------------------------------------------------ nova-bf's Rust remap vs its Python fallback

FORCE_PY = "NOVA_BF_NO_SPARSE_NATIVE_REMAP"


@pytest.fixture
def native_remap():
    if sparse.native_remap_missing():
        pytest.skip(f"nova-bf's Rust remap unavailable: {sparse.native_remap_missing()}")


def _content(x):
    """A packed block's meaningful bytes: the header's slots (magic .. projection marks) and
    its offsets, indices and values (a new block's padding is uninitialised memory)."""
    c = sparse.unpack(x)
    return (x[:80].tobytes(), c.indptr.tobytes(), c.indices.tobytes(), c.values.tobytes(),
            str(c.values.dtype))


def _pack(pack, monkeypatch, force_py, offs, idx, val, vocab, vdt, out_bytes):
    """One pack into a fresh zeroed buffer (or a new array: out_bytes None); returns
    (the whole buffer's bytes, or None for a new array, the block's content, the counters)."""
    if force_py:
        monkeypatch.setenv(FORCE_PY, "1")
    else:
        monkeypatch.delenv(FORCE_PY, raising=False)
    out = None if out_bytes is None else np.zeros(out_bytes, np.uint8)
    st = Stages()
    x = pack(offs, idx, val, vocab, compute._build_vocab_lut(vocab), vdt, COL, out, st)
    return None if out is None else out.tobytes(), _content(x), st.as_dict()


def _rows(rows, ityp=np.uint32, vtyp=np.float32, otyp=np.int64):
    offs = np.concatenate([[0], np.cumsum([len(r[0]) for r in rows])]).astype(otyp)
    idx = np.array([i for r in rows for i in r[0]], ityp)
    val = np.array([v for r in rows for v in r[1]], vtyp)
    return offs, idx, val


VOC = np.array([1, 2, 5, 7, 9, 40], np.uint32)
SORTED = [([1, 3, 5, 9], [1.0, 2.0, 3.0, 4.0]), ([], []), ([2, 7, 40, 99999], [0.5, -1.0, 2.5, 7.0]),
          ([6, 8], [1.0, 1.0]), ([1, 2, 5, 7, 9, 40], [1, 2, 3, 4, 5, 6])]
NAT = sparse.NATIVE_DECLINED
CASES = {
    # name: (rows, index type, value type, offset type, vocab, fallback reason or None)
    "uint32": (SORTED, np.uint32, np.float32, np.int64, VOC, None),
    "int32": (SORTED, np.int32, np.float32, np.int64, VOC, None),
    "int32_offsets": (SORTED, np.uint32, np.float32, np.int32, VOC, None),
    "all_kept": ([([1, 5], [1.0, 2.0]), ([2, 40], [3.0, 4.0])], np.uint32, np.float32,
                 np.int64, VOC, None),
    "all_dropped": ([([3, 4], [1.0, 2.0]), ([], []), ([100], [1.0])], np.uint32, np.float32,
                    np.int64, VOC, None),
    "no_entries": ([([], []), ([], [])], np.uint32, np.float32, np.int64, VOC, None),
    "non_finite": ([([1, 2, 3], [np.nan, np.inf, np.nan]), ([5, 8, 40], [-np.inf, np.inf, 1.0])],
                   np.uint32, np.float32, np.int64, VOC, None),
    "coalesce": ([([5, 1, 9], [1.0, 2.0, 3.0]), ([7, 7, 2], [0.5, 0.25, 4.0]),
                  ([3, 900], [1.0, 1.0])], np.uint32, np.float32, np.int64, VOC, NAT),
    "coalesce_int32": ([([9, 9, 3, 1], [1.0, 2.0, 5.0, 3.0])], np.int32, np.float32, np.int64,
                       VOC, NAT),
    "int64_ids": (SORTED, np.int64, np.float32, np.int64, VOC, "token id type int64"),
    "float16": (SORTED, np.uint32, np.float16, np.int64, VOC, "value type float16"),
    "empty_vocab": (SORTED, np.uint32, np.float32, np.int64, np.array([], np.uint32),
                    "no lookup table"),
}


@pytest.mark.parametrize("out", ["slot", "new"])
@pytest.mark.parametrize("case", list(CASES))
def test_pack_native_equals_forced_python(case, out, native_remap, monkeypatch):
    """Byte-identical blocks (and, written into a zeroed slot, identical slots: a declined
    native attempt leaves nothing behind) from the Rust remap and the forced Python one,
    and each file counted with its path and reason."""
    rows, ityp, vtyp, otyp, vocab, reason = CASES[case]
    offs, idx, val = _rows(rows, ityp, vtyp, otyp)
    pack = sparse.nova_bf_remap()
    size = sparse.packed_nbytes(len(offs) - 1, len(idx), np.dtype(vtyp).itemsize) + 4096 \
        if out == "slot" else None
    nat = _pack(pack, monkeypatch, False, offs, idx, val, vocab, np.dtype(vtyp), size)
    py = _pack(pack, monkeypatch, True, offs, idx, val, vocab, np.dtype(vtyp), size)
    assert nat[0] == py[0] and nat[1] == py[1]
    # against nova-bf's Python remap called directly (the harness's previous path)
    want = compute._remap_sparse_file(offs.astype(np.int64), idx, val, vocab,
                                      compute._build_vocab_lut(vocab))
    _, ptr, ind, vals, vdt = nat[1]
    assert ptr == want[0].astype(np.int32).tobytes()
    assert ind == want[1].tobytes() and vals == want[2].tobytes()
    assert vdt == str(want[2].dtype)
    assert want[1].dtype == np.int32 and want[0].dtype == np.int64
    st, stp = nat[2], py[2]
    assert st[sparse.PROJECT_NATIVE] == int(reason is None)
    assert st[sparse.PROJECT_FALLBACK] == int(reason is not None)
    assert st[sparse.PROJECT_UNAVAILABLE] == stp[sparse.PROJECT_UNAVAILABLE] == 0
    assert sparse.fallback_reasons(st) == ({} if reason is None else {reason: 1})
    assert stp[sparse.PROJECT_NATIVE] == 0 and stp[sparse.PROJECT_FALLBACK] == 1
    assert sparse.fallback_reasons(stp) == {FORCE_PY: 1}


def test_pack_without_stats_and_kept_limit(native_remap, monkeypatch):
    offs, idx, val = _rows(SORTED)
    pack = sparse.nova_bf_remap()
    lut = compute._build_vocab_lut(VOC)
    a = pack(offs, idx, val, VOC, lut, np.dtype(np.float32), COL)        # stats None
    monkeypatch.setattr(sparse, "INT32_MAX", 3)
    with pytest.raises(ValueError, match="nonzeros kept in one file"):
        pack(offs, idx, val, VOC, lut, np.dtype(np.float32), COL)
    assert sparse.packed_nnz(a) == 12


def _int32_file(path, rows):
    return _struct_file(path, rows, ityp=pa.int32())


BLOCK_FILES = {
    "corpus": None,   # sparse_corpus's first file: several row groups, uint32
    "int32": (_int32_file, SORTED * 3, 4),
    "coalesce": (_struct_file, CASES["coalesce"][0] * 2, 2),
    "f64": (lambda p, r: _struct_file(p, r, pa.float64(), rg=2), SORTED, None),
    "f16": (lambda p, r: _struct_file(p, r, pa.float16()), SORTED, None),
    "dropped": (_struct_file, CASES["all_dropped"][0], None),
    "non_finite": (_struct_file, CASES["non_finite"][0], 1),
}


@pytest.mark.parametrize("mode", ["arrow", "native"])
@pytest.mark.parametrize("name", list(BLOCK_FILES))
def test_block_native_equals_forced_python(name, mode, sparse_corpus, tmp_path, native_remap,
                                           monkeypatch):
    """Whole packed blocks (header with the projection marks, offsets, indices, values),
    read through ProjectingCodec into a zeroed ring-slot-like buffer and into a new array,
    are byte-identical between the Rust remap and the forced Python one, on the Arrow and
    the native decode paths."""
    if mode == "native":
        pytest.importorskip("rust_fetch")
        if name == "f64":
            pytest.skip("the native decoder refuses float64 values (nova-bf reads them with "
                        "pyarrow)")
    spec = BLOCK_FILES[name]
    if spec is None:
        cdir, qp, _, _ = sparse_corpus
        vocab = vocab_of(qp)
        path = list_parquet(cdir)[1][0].path
    else:
        make, rows, rg = spec
        path = str(tmp_path / f"{name}.parquet")
        if rg is None:
            make(path, rows)
        else:
            _struct_file(path, rows, rg=rg, ityp=pa.int32() if name == "int32" else pa.uint32())
        vocab = VOC
    fs, refs = list_parquet(path)
    codec = sparse.ProjectingCodec(vocab)
    got = {}
    for force in (False, True):
        if force:
            monkeypatch.setenv(FORCE_PY, "1")
        else:
            monkeypatch.delenv(FORCE_PY, raising=False)
        for slot in (True, False):
            out = np.zeros(refs[0].size * 8 + (1 << 16), np.uint8) if slot else None
            st = Stages()
            x = read_file(fs, refs[0].path, COL, stats=st, size=refs[0].size, mode=mode,
                          codec=codec, out=out)
            assert sparse.is_projected(x)
            got[force, slot] = (_content(x), None if out is None else out.tobytes(),
                                st.as_dict())
    for slot in (True, False):
        assert got[False, slot][:2] == got[True, slot][:2]
        nat, py = got[False, slot][2], got[True, slot][2]
        assert py[sparse.PROJECT_FALLBACK] == 1 and sparse.fallback_reasons(py) == {FORCE_PY: 1}
        # f16 keeps its stored width, which the Rust remap does not take
        want_native = name not in ("coalesce", "f16")
        assert nat[sparse.PROJECT_NATIVE] == int(want_native), sparse.fallback_reasons(nat)
        if name == "coalesce":
            assert sparse.fallback_reasons(nat) == {sparse.NATIVE_DECLINED: 1}
        assert 0 <= nat["project"] <= nat["convert"]


def test_stale_or_missing_extension_counted_and_refused(sparse_corpus, tmp_path, monkeypatch,
                                                         caplog):
    """An extension without the remap (or none) falls back per file, counted in
    project_remap_unavailable (a leg check requires 0) with nova-bf's warning, which
    leg.py's FALLBACK pattern matches; the CLI refuses it up front, unless the Python
    remap is asked for on purpose."""
    from bench import leg
    assert "project_remap_unavailable" in leg.MUST_BE_ZERO
    monkeypatch.delenv(FORCE_PY, raising=False)
    offs, idx, val = _rows(SORTED)
    pack = sparse.nova_bf_remap()
    want = _pack(pack, monkeypatch, True, offs, idx, val, VOC, np.dtype(np.float32), None)
    monkeypatch.delenv(FORCE_PY, raising=False)
    for mod, reason in ((types.SimpleNamespace(), "extension lacks the remap"),
                        (None, "no rust_fetch extension")):
        monkeypatch.setattr(compute, "_RUST_FETCH_MOD", [mod])
        monkeypatch.setattr(compute, "_NATIVE_REMAP_WARNED", [])
        assert sparse.native_remap_missing() == reason
        caplog.clear()
        st = Stages()
        x = pack(offs, idx, val, VOC, compute._build_vocab_lut(VOC), np.dtype(np.float32),
                 COL, None, st)
        assert _content(x) == want[1]
        d = st.as_dict()
        assert d[sparse.PROJECT_UNAVAILABLE] == d[sparse.PROJECT_FALLBACK] == 1
        assert sparse.fallback_reasons(d) == {reason: 1}
        if mod is not None:
            assert leg.FALLBACK.search(caplog.text)
        cdir, qp, _, _ = sparse_corpus
        with pytest.raises(SystemExit, match="Rust remap is unavailable"):
            run.main(cli(cdir, qp, tmp_path / "r.csv", "--regime", "stream", "--prefetch", "0",
                         "--sparse-project", "query-vocab"))
        monkeypatch.setenv(FORCE_PY, "1")
        assert sparse.native_remap_missing() is None
        monkeypatch.delenv(FORCE_PY)


def test_cli_forced_python_equals_native(sparse_corpus, tmp_path, monkeypatch, native_remap):
    """The forced Python remap: the same results, every file counted as a fallback (reader
    processes inherit the switch)."""
    cdir, qp, parts, _ = sparse_corpus
    res, rows = {}, {}
    for force in (False, True):
        if force:
            monkeypatch.setenv(FORCE_PY, "1")
        out = tmp_path / f"r{force}.csv"
        run.main(cli(cdir, qp, out, "--regime", "stream", "--prefetch", "2",
                     "--sparse-project", "query-vocab", "--save-results",
                     str(tmp_path / f"res{force}")))
        rows[force] = read_rows(out)[-1]
        res[force] = np.load(tmp_path / f"res{force}.npz")
    np.testing.assert_array_equal(res[True]["I"], res[False]["I"])
    np.testing.assert_array_equal(res[True]["D"], res[False]["D"])
    py = rows[True]
    assert int(py["project_native_files"]) == 0
    assert int(py["project_fallback_files"]) == len(parts)
    assert int(py["project_remap_unavailable"]) == 0
    assert json.loads(py["project_fallback_reasons"]) == {FORCE_PY: len(parts)}
