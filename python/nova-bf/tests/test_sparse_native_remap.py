"""The native sparse remap must give exactly `_remap_sparse_file`'s arrays,
hand files it cannot take (rows that need coalescing, unsupported types) to
that function, and report non-finite values. Whole runs compare it with the
Python remap (forced by NOVA_BF_NO_SPARSE_NATIVE_REMAP).

Needs a `rust_fetch` extension with `remap_sparse_count` and
`remap_sparse_into`. Without `rust_fetch` the module is skipped; a
`rust_fetch` that imports but lacks them is a stale build (rebuild with
`make bf`), and the module fails instead of passing silently."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from nova_bf import compute, sparse_host_pool as shp  # noqa: E402
from nova_bf.config import (  # noqa: E402
    BruteForceConfig, CorpusConfig, OutputConfig, ParamsConfig, QueriesConfig,
    SearchSpec,
)
from nova_bf.host_pool import DenseHostPool  # noqa: E402

if compute._native_remap_fn() is None:
    if compute._rust_fetch_importable():
        pytest.fail("the installed rust_fetch has no remap_sparse_count / "
                    "remap_sparse_into: a stale build, rebuild it with `make bf`",
                    pytrace=False)
    pytest.skip("rust_fetch is not installed", allow_module_level=True)


@pytest.fixture(autouse=True)
def _fresh():
    compute._native_remap_reset()
    shp.reset()
    yield
    compute._native_remap_reset()
    shp.reset()


def _raw_file(n_rows, id_space, seed, idx_dtype=np.uint32, empty_rows=(), max_nnz=30):
    rng = np.random.default_rng(seed)
    offs, cols, vals = [0], [], []
    for r in range(n_rows):
        n = 0 if r in empty_rows else int(rng.integers(0, max_nnz))
        c = np.sort(rng.choice(id_space, size=min(n, id_space), replace=False))
        cols.append(c)
        vals.append(rng.random(len(c), dtype=np.float32) + np.float32(0.01))
        offs.append(offs[-1] + len(c))
    return (np.asarray(offs, np.int64), np.concatenate(cols).astype(idx_dtype),
            np.concatenate(vals).astype(np.float32))


def _vocab(id_space, n, seed, extra=()):
    rng = np.random.default_rng(seed)
    v = np.unique(np.concatenate([rng.choice(id_space, size=n, replace=False),
                                  np.asarray(extra, np.int64)])).astype(np.uint32)
    return v, compute._build_vocab_lut(v)


def _check_equal(offs, idx, val, vocab, lut, pool=None):
    assert compute._native_remap_reason(offs, idx, val, vocab, lut) is None
    want = compute._remap_sparse_file(offs, idx, val, vocab, lut)
    got, declined = compute._remap_sparse_native(offs, idx, val, vocab, lut, pool)
    assert got is not None and got["finite"] and not declined
    for a, b in zip((got["offsets"], got["indices"], got["values"]), want):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert got["values"].tobytes() == want[2].tobytes()
    assert got["range"] == compute._sparse_value_range(want[2])
    return got


@pytest.mark.parametrize("idx_dtype", [np.uint32, np.int32])
@pytest.mark.parametrize("n_vocab", [1, 40, 300])
def test_native_remap_equals_the_numpy_remap(idx_dtype, n_vocab):
    offs, idx, val = _raw_file(200, 300, seed=n_vocab, idx_dtype=idx_dtype,
                               empty_rows={0, 7, 199})
    vocab, lut = _vocab(300, n_vocab, seed=1)
    _check_equal(offs, idx, val, vocab, lut)
    assert compute._native_remap_usage()["files"] == 1


def test_ids_beyond_the_table_and_empty_results():
    offs, idx, val = _raw_file(50, 100, seed=2)
    idx = idx.copy()
    idx[::7] = np.uint32(4_000_000_000)          # far past the table: dropped
    idx[1::7] += np.uint32(1000)
    vocab, lut = _vocab(100, 30, seed=3)
    # rows stay sorted only if the remap of what is kept is; rebuild sorted rows
    for r in range(50):
        idx[offs[r]:offs[r + 1]].sort()
    _check_equal(offs, idx, val, vocab, lut)
    none, lut_none = np.array([900], np.uint32), None
    lut_none = compute._build_vocab_lut(none)
    got = _check_equal(offs, idx, val, none, lut_none)     # nothing kept
    assert got["indices"].size == 0 and got["range"] is None
    z = np.zeros(1, np.int64)
    _check_equal(z, np.zeros(0, np.uint32), np.zeros(0, np.float32), vocab, lut)


@pytest.mark.parametrize("case", ["unsorted", "duplicate"])
def test_rows_needing_a_coalesce_go_to_the_numpy_remap(case):
    offs, idx, val = _raw_file(30, 80, seed=4)
    vocab, lut = np.arange(80, dtype=np.uint32), None
    lut = compute._build_vocab_lut(vocab)
    r = next(r for r in range(30) if offs[r + 1] - offs[r] >= 2)
    a = int(offs[r])
    idx = idx.copy()
    if case == "unsorted":
        idx[a], idx[a + 1] = idx[a + 1], idx[a]
    else:
        idx[a + 1] = idx[a]
    pool = DenseHostPool(1, available=1 << 40, poison=False)
    assert compute._remap_sparse_native(offs, idx, val, vocab, lut, pool) == (None, False)
    u = compute._native_remap_usage()
    assert u["files"] == 0 and u["fallback"] == {"rows need coalescing": 1}
    pool.acquire(64).release()                    # its buffer went back
    pool.close()


def test_non_finite_values_are_reported_even_on_dropped_tokens():
    offs, idx, val = _raw_file(20, 50, seed=5)
    vocab, lut = _vocab(50, 10, seed=6)
    dropped = int(np.flatnonzero(~np.isin(idx, vocab))[0])
    for bad in (np.nan, np.inf, -np.inf):
        v = val.copy()
        v[dropped] = bad
        got, _ = compute._remap_sparse_native(offs, idx, v, vocab, lut)
        assert got is not None and not got["finite"]
    assert compute._remap_sparse_native(offs, idx, val, vocab, lut)[0]["finite"]


def test_unsupported_inputs_are_declined():
    offs, idx, val = _raw_file(10, 50, seed=7)
    vocab, lut = _vocab(50, 10, seed=8)
    reason = compute._native_remap_reason
    assert reason(offs, idx, val, vocab, None) is not None
    assert reason(offs, idx.astype(np.uint16), val, vocab, lut) is not None
    assert reason(offs, idx, val.astype(np.float64), vocab, lut) is not None
    assert reason(offs.astype(np.int32), idx, val, vocab, lut) is not None
    assert reason(offs, idx[::2], val[::2], vocab, lut) is not None
    assert reason(offs, idx, val, vocab, lut) is None
    # negative signed ids: refused by the extension, counted, numpy path
    neg = idx.astype(np.int32)
    neg[0] = -5
    assert compute._remap_sparse_native(offs, neg, val, vocab, lut)[0] is None
    assert any(k.startswith("refused") for k in compute._native_remap_usage()["fallback"])


def test_native_remap_writes_straight_into_the_pool():
    pool = DenseHostPool(1, available=1 << 40, poison=False)
    offs, idx, val = _raw_file(120, 300, seed=9, empty_rows={3})
    vocab, lut = _vocab(300, 120, seed=10)
    got = _check_equal(offs, idx, val, vocab, lut, pool)
    buf = got["buffer"]
    base = buf.array((buf.capacity,), np.uint8)
    assert np.shares_memory(got["indices"], base) and np.shares_memory(got["values"], base)
    assert np.array_equal(got["pool_offsets"], got["offsets"])
    st = shp.usage()
    assert st["files_pooled"] == 1 and st["files_direct"] == 1
    # the batch built on it hands the scorer the staged path's slices
    want = compute._remap_sparse_file(offs, idx, val, vocab, lut)
    V = np.arange(len(vocab), dtype=np.int64)
    ref = compute.SparseCorpusBatch(*want, None, V, False, False, None)
    b = compute.SparseCorpusBatch(got["offsets"], got["indices"], got["values"], None, V,
                                  False, False, None)
    b.attach_buffer(buf, got["pool_offsets"])
    for r0, r1 in [(0, 120), (0, 50), (50, 120), (3, 4)]:
        x, y = b.transfer(r0, r1, "cpu").Cb, ref.transfer(r0, r1, "cpu").Cb
        for p, q in zip((x.crow_indices(), x.col_indices(), x.values()),
                        (y.crow_indices(), y.col_indices(), y.values())):
            assert p.dtype == q.dtype and torch.equal(p, q)
    buf.release()
    pool.close()


def test_outputs_and_pool_buffers_hold_only_the_kept_entries():
    offs, idx, val = _raw_file(150, 300, seed=13, empty_rows={4})
    vocab, lut = _vocab(300, 100, seed=14)
    kept = int(np.isin(idx, vocab).sum())
    assert 0 < kept < len(idx)
    # arrays of their own: exactly the kept entries, not views of larger ones
    got = _check_equal(offs, idx, val, vocab, lut)
    for a in (got["indices"], got["values"]):
        assert a.base is None or a.base.nbytes == a.nbytes
        assert len(a) == kept
    # a pool buffer: sized by the layout of the kept entries, and counted
    # with the same measure as a packed file
    pool = DenseHostPool(1, available=1 << 40, poison=False)
    asked = []
    acquire = pool.acquire
    pool.acquire = lambda need: asked.append(need) or acquire(need)
    got = _check_equal(offs, idx, val, vocab, lut, pool)
    want_total = shp.layout(len(offs) - 1, kept, np.int32, np.float32)[3]
    assert asked == [want_total]
    assert len(got["indices"]) == len(got["values"]) == kept
    assert shp.usage()["bytes_pooled"] == want_total
    got["buffer"].release()
    shp.reset()
    packed = shp.pack(pool, *compute._remap_sparse_file(offs, idx, val, vocab, lut))
    assert shp.usage()["bytes_pooled"] == want_total
    packed[0].release()
    pool.close()


def test_a_non_finite_file_is_not_counted_as_remapped_or_pooled():
    pool = DenseHostPool(1, available=1 << 40, poison=False)
    offs, idx, val = _raw_file(20, 50, seed=15)
    vocab, lut = _vocab(50, 10, seed=16)
    v = val.copy()
    v[0] = np.nan
    got, _ = compute._remap_sparse_native(offs, idx, v, vocab, lut, pool)
    assert got is not None and not got["finite"]
    st = shp.usage()
    assert st["files_pooled"] == st["files_direct"] == st["bytes_pooled"] == 0
    assert compute._native_remap_usage()["files"] == 0
    got["buffer"].release()
    pool.close()


# ----------------------------------------------------------- whole runs


def _write(path, rows, **cols):
    data = {"sparse_embedding": pa.array(
        [{"indices": i, "values": v} for i, v in rows],
        type=pa.struct([pa.field("indices", pa.list_(pa.uint32())),
                        pa.field("values", pa.list_(pa.float32()))]))}
    data.update({k: pa.array(v) for k, v in cols.items()})
    pq.write_table(pa.table(data), str(path))


def _dataset(tmp, dup_file=False, nan_file=False):
    rng = np.random.default_rng(12)
    cdir = tmp / "corpus"
    cdir.mkdir()

    def row(vocab, lo=4, hi=24):
        n = int(rng.integers(lo, hi))
        idx = np.sort(rng.choice(vocab, size=n, replace=False))
        return idx.tolist(), (rng.random(n, dtype=np.float32) + 0.01).tolist()

    g = 0
    for fi, n in enumerate([23, 40, 17, 9]):
        rows = [row(55) for _ in range(n)]
        if fi == 1:
            rows[5] = ([], [])
        if dup_file and fi == 2:
            i, v = rows[3]
            rows[3] = (i + [i[0]], v + [0.5])        # a duplicate column: coalesced
        if nan_file and fi == 3:
            rows[2] = ([54], [float("nan")])
        _write(cdir / f"f{fi}.parquet", rows, id=[f"c{g + r}" for r in range(n)])
        g += n
    qpath = tmp / "queries.parquet"
    _write(qpath, [row(40, 3, 12) for _ in range(6)], qid=[f"q{i}" for i in range(6)])
    return str(cdir), str(qpath)


def _run(tmp, name, cdir, qpath, monkeypatch, *, native, pool, metric="dot"):
    # Both paths are on by default; their debug switches turn them off.
    for k, on in (("NOVA_BF_NO_SPARSE_NATIVE_REMAP", native),
                  ("NOVA_BF_NO_SPARSE_HOST_POOL", pool)):
        if on:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, "1")
    out = tmp / name
    out.mkdir()
    cfg = BruteForceConfig(
        corpus=CorpusConfig(path=cdir, sparse_column="sparse_embedding", id_column="id"),
        queries=QueriesConfig(path=qpath, sparse_column="sparse_embedding", id_column="qid"),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=2, sparse_batch_size=8),
        searches=[SearchSpec(name="s", k=7, metric=metric, vector_type="sparse")],
    )
    t = pq.read_table(compute.run_compute(cfg)["s"]).to_pydict()
    nnz = compute._remap_nnz_usage()
    assert nnz["files"] == 4 and 0 < nnz["nnz_kept"] < nnz["nnz_in"]
    assert nnz["kept_fraction"] == round(nnz["nnz_kept"] / nnz["nnz_in"], 6)
    return ((t["query_id"], t["hit_ids"], t["hit_scores"]),
            compute._native_remap_usage(), shp.usage(), nnz)


@pytest.mark.parametrize("metric", ["dot", "cosine"])
@pytest.mark.parametrize("pool", [False, True])
def test_run_outputs_are_identical(tmp_path, monkeypatch, metric, pool):
    cdir, qpath = _dataset(tmp_path)
    off, u0, _, n0 = _run(tmp_path, "off", cdir, qpath, monkeypatch, native=False, pool=pool,
                      metric=metric)
    on, u1, st, n1 = _run(tmp_path, "on", cdir, qpath, monkeypatch, native=True, pool=pool,
                      metric=metric)
    assert on == off and n0 == n1
    assert u0["files"] == 0 and u0["fallback"] == {"NOVA_BF_NO_SPARSE_NATIVE_REMAP": 4}
    assert u1["files"] == 4 and not u1["fallback"]
    if pool:
        assert st["files_pooled"] == 4 and st["files_direct"] == 4


def test_a_file_with_duplicate_columns_takes_the_numpy_remap(tmp_path, monkeypatch):
    cdir, qpath = _dataset(tmp_path, dup_file=True)
    off, _, _, _ = _run(tmp_path, "off", cdir, qpath, monkeypatch, native=False, pool=True)
    on, u, st, _ = _run(tmp_path, "on", cdir, qpath, monkeypatch, native=True, pool=True)
    assert on == off
    assert u["files"] == 3 and u["fallback"] == {"rows need coalescing": 1}
    assert st["files_pooled"] == 4 and st["files_direct"] == 3


def test_a_non_finite_value_is_the_same_error(tmp_path, monkeypatch):
    cdir, qpath = _dataset(tmp_path, nan_file=True)
    msgs = []
    for name, native in (("off", False), ("on", True)):
        with pytest.raises(Exception, match="NaN/inf") as e:
            _run(tmp_path, name, cdir, qpath, monkeypatch, native=native, pool=True)
        msgs.append(str(e.value))
    assert msgs[0] == msgs[1]


def test_a_pool_that_declined_a_file_counts_it_once(tmp_path, monkeypatch):
    """A file the pool could not take for the native remap, which then went
    to the Python remap (rows needing a coalesce), is one fallback, and is
    not offered to the pool a second time."""
    cdir, qpath = _dataset(tmp_path, dup_file=True)
    off, _, _, _ = _run(tmp_path, "off", cdir, qpath, monkeypatch, native=False, pool=False)
    from nova_bf import host_pool

    def refuse(self, nbytes, held):
        raise host_pool.HostPoolError("no room (test)")

    monkeypatch.setattr(host_pool.DenseHostPool, "_check_fits", refuse)
    on, u, st, _ = _run(tmp_path, "on", cdir, qpath, monkeypatch, native=True, pool=True)
    assert on == off
    assert u["fallback"] == {"rows need coalescing": 1}
    assert st["files_pooled"] == 0 and st["files_fallback"] == 4
    assert sum(st["fallback_reasons"].values()) == 4


def test_the_debug_switch_turns_the_native_remap_off(monkeypatch):
    offs, idx, val = _raw_file(10, 50, seed=7)
    vocab, lut = _vocab(50, 10, seed=8)
    assert compute._native_remap_reason(offs, idx, val, vocab, lut) is None
    monkeypatch.setenv("NOVA_BF_NO_SPARSE_NATIVE_REMAP", "1")
    assert (compute._native_remap_reason(offs, idx, val, vocab, lut)
            == "NOVA_BF_NO_SPARSE_NATIVE_REMAP")


def test_a_stale_extension_warns_once_per_run(monkeypatch, caplog):
    """A rust_fetch without the remap entry points declines every file and
    says so once, in words benchmark log checks count as a fallback."""
    import logging
    import re

    offs, idx, val = _raw_file(10, 50, seed=7)
    vocab, lut = _vocab(50, 10, seed=8)
    monkeypatch.setattr(compute, "_native_remap_fn", lambda: None)
    with caplog.at_level(logging.WARNING, logger=compute.logger.name):
        for _ in range(3):
            assert (compute._native_remap_reason(offs, idx, val, vocab, lut)
                    == "extension lacks the remap")
    warned = [r.getMessage() for r in caplog.records if "rust_fetch" in r.getMessage()]
    assert len(warned) == 1 and "make bf" in warned[0]
    # the pattern benchmarks/bench/leg.py's FALLBACK counter matches
    assert re.search(r"fell back to the slower Python remap", warned[0])
    compute._native_remap_reset()                   # a new run warns again
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=compute.logger.name):
        compute._native_remap_reason(offs, idx, val, vocab, lut)
    assert any("rust_fetch" in r.getMessage() for r in caplog.records)
