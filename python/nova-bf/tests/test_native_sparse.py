"""rust_fetch sparse read path (on by default; `params.rust_fetch_sparse`,
NOVA_BF_RUST_FETCH_SPARSE overrides; `Store.read_sparse_versioned`).

Contract: when it returns CSR parts, they equal `sparse_to_coo_parts` on the
pyarrow read (same dtypes, same values); when it can't reproduce that exactly,
it returns None and the reader falls back to pyarrow; and a whole
`run_compute` (which remaps the decoded file into the query vocabulary) produces
the same output files with the flag on as off -- with ids, filters, cosine norms
and a native dense column riding along.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

rust_fetch = pytest.importorskip("rust_fetch")

from nova_bf import io as nio  # noqa: E402
from nova_bf.io import Store, sparse_to_coo_parts  # noqa: E402

COL = "sparse_embedding"


@pytest.fixture(autouse=True)
def sparse_native_cfg(monkeypatch):
    """Built-in defaults (sparse on), no env overrides, restored afterwards."""
    for k in ("DENSE", "SPARSE", "COLUMNS", "CONC", "PART_MIB", "CHUNKS", "STAGING_MIB",
              "THREADS"):
        monkeypatch.delenv(f"NOVA_BF_RUST_FETCH_{k}", raising=False)
    monkeypatch.setattr(nio, "_NATIVE_CFG", dict(nio._NATIVE_DEFAULTS))
    monkeypatch.setattr(nio, "_NATIVE_READERS", {"io_workers": None})


def _sparse_col(rng, n, it=pa.uint32(), vt=pa.float32(), vocab=5000, mean=12, empty=(),
                null_rows=(), null_lists=()):
    lengths = rng.poisson(mean, n)
    lengths[list(empty) + list(null_rows) + list(null_lists)] = 0
    offs = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    idx = rng.integers(0, vocab, int(offs[-1])).astype(it.to_pandas_dtype())
    val = rng.standard_normal(int(offs[-1])).astype(vt.to_pandas_dtype())
    lmask = None
    if null_lists:
        lmask = np.zeros(n, bool)
        lmask[list(null_lists)] = True
        lmask = pa.array(lmask)
    il = pa.ListArray.from_arrays(pa.array(offs), pa.array(idx, it), mask=lmask)
    vl = pa.ListArray.from_arrays(pa.array(offs), pa.array(val, vt), mask=lmask)
    smask = None
    if null_rows:
        smask = np.zeros(n, bool)
        smask[list(null_rows)] = True
        smask = pa.array(smask)
    return pa.StructArray.from_arrays([il, vl], names=["indices", "values"], mask=smask)


def _write(path, col, **kw):
    kw.setdefault("row_group_size", 700)
    pq.write_table(pa.table({"id": pa.array(range(len(col))), COL: col}), str(path), **kw)


def _assert_same(got, path):
    assert got is not None, "native sparse read declined"
    (offs, idx, val), etag = got
    want = sparse_to_coo_parts(pq.read_table(str(path), columns=[COL])[COL])
    for a, b in zip((offs, idx, val), want):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    assert etag


LAYOUTS = {   # name: (column kwargs, write kwargs)
    "u32_f32_snappy": ({}, {}),
    "u32_f32_zstd_v2_plain": ({}, dict(compression="zstd", data_page_version="2.0",
                                       use_dictionary=False)),
    "i32_f16_none": (dict(it=pa.int32(), vt=pa.float16()), dict(compression="none")),
    "u16_f32_small_pages": (dict(it=pa.uint16(), vocab=600), dict(data_page_size=2048)),
    "one_row_group": ({}, dict(row_group_size=1_000_000)),
    "empty_and_null_rows": (dict(empty=[0, 5, 2999], null_rows=[1, 1500], null_lists=[7]), {}),
}


@pytest.mark.parametrize("chunks", ["1", "8"])
@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_read_sparse_matches_sparse_to_coo_parts(tmp_path, monkeypatch, name, chunks):
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_CHUNKS", chunks)
    ckw, wkw = LAYOUTS[name]
    p = tmp_path / "f.parquet"
    _write(p, _sparse_col(np.random.default_rng(len(name)), 3000, **ckw), **wkw)
    _assert_same(Store(str(tmp_path)).read_sparse_versioned(str(p), COL), p)


def test_empty_file(tmp_path):
    p = tmp_path / "e.parquet"
    _write(p, _sparse_col(np.random.default_rng(1), 0))
    _assert_same(Store(str(tmp_path)).read_sparse_versioned(str(p), COL), p)


def _rows_file(tmp_path, rows, it=pa.uint32(), vt=pa.float32(), name="r.parquet"):
    t = pa.struct([("indices", pa.list_(it)), ("values", pa.list_(vt))])
    p = tmp_path / name
    pq.write_table(pa.table({COL: pa.array(rows, type=t)}), str(p))
    return p


@pytest.mark.parametrize("kind", ["int64_indices", "float64_values", "null_element",
                                  "lengths_differ", "not_a_struct"])
def test_layouts_it_cannot_reproduce_fall_back(tmp_path, kind):
    """None (pyarrow reads it, or reports what is wrong with it), never different CSR."""
    rows = [{"indices": [1, 2], "values": [0.5, 0.25]}, {"indices": [3], "values": [1.0]}]
    it, vt = pa.uint32(), pa.float32()
    if kind == "int64_indices":
        it = pa.int64()
    elif kind == "float64_values":
        vt = pa.float64()
    elif kind == "null_element":
        rows[0]["values"] = [0.5, None]
    elif kind == "lengths_differ":
        rows[1]["values"] = [1.0, 2.0]
    if kind == "not_a_struct":
        p = tmp_path / "d.parquet"
        pq.write_table(pa.table({COL: pa.array([[1.0, 2.0]], pa.list_(pa.float32()))}), str(p))
    else:
        p = _rows_file(tmp_path, rows, it, vt)
    assert Store(str(tmp_path)).read_sparse_versioned(str(p), COL) is None
    if kind == "lengths_differ":   # and the pyarrow decode reports it
        with pytest.raises(ValueError, match="differ in length"):
            sparse_to_coo_parts(pq.read_table(str(p))[COL])


def _narrow_file(tmp_path, itype, stored, name="n.parquet"):
    """One row, ``itype`` indices [7, 11, 13] with the second stored 32-bit value patched to
    ``stored`` (outside ``itype``'s range: pyarrow reads its cast, another number)."""
    p = tmp_path / name
    t = pa.struct([("indices", pa.list_(itype)), ("values", pa.list_(pa.float32()))])
    pq.write_table(pa.table({COL: pa.array([{"indices": [7, 11, 13], "values": [1.0, 2.0, 3.0]}],
                                           type=t)}),
                   str(p), compression="none", use_dictionary=False, write_statistics=False)
    b = bytearray(p.read_bytes())
    pat = np.array([7, 11, 13], "<i4").tobytes()
    i = b.find(pat)
    assert i > 0 and b.find(pat, i + 1) < 0
    b[i + 4:i + 8] = np.array([stored], "<i4").tobytes()
    p.write_bytes(bytes(b))
    return p


@pytest.mark.parametrize("itype,stored", [(pa.uint8(), 427), (pa.uint16(), 70000),
                                          (pa.int8(), -200), (pa.int16(), 40000)])
def test_narrow_index_out_of_range_falls_back(tmp_path, itype, stored):
    """The decoder would give the stored value, pyarrow its cast: fall back, never differ."""
    p = _narrow_file(tmp_path, itype, stored)
    store = Store(str(tmp_path))
    assert sparse_to_coo_parts(pq.read_table(str(p))[COL])[1][1] != stored
    assert store.read_sparse_versioned(str(p), COL) is None
    # in range: native, and pyarrow's parts
    p = _narrow_file(tmp_path, itype, 100, "ok.parquet")
    _assert_same(store.read_sparse_versioned(str(p), COL), p)


def test_rust_fetch_build_without_sparse_decoder_falls_back(tmp_path, monkeypatch, caplog):
    """An older rust_fetch build (no sparse_plan / read_sparse_into) reads with pyarrow,
    warning once, instead of failing the read."""
    p = tmp_path / "f.parquet"
    _write(p, _sparse_col(np.random.default_rng(6), 50))

    class Old:
        pass
    monkeypatch.setattr(nio, "_native_client", lambda *a, **k: Old())
    monkeypatch.setitem(nio._NATIVE, "warned", set())
    store = Store(str(tmp_path))
    with caplog.at_level("WARNING", logger=nio.logger.name):
        assert store.read_sparse_versioned(str(p), COL) is None
        assert store.read_sparse_versioned(str(p), COL) is None
    assert sum("no native sparse decoder" in r.getMessage() for r in caplog.records) == 1
    assert not store._native_failed


def test_fallback_logged_once_per_reason(tmp_path, monkeypatch, caplog):
    """Files refused for one reason at different rows log it once."""
    monkeypatch.setitem(nio._NATIVE, "warned", set())
    store = Store(str(tmp_path))
    ok = {"indices": [1], "values": [1.0]}
    # the same totals, so the decoder names the row whose two lists differ
    bad = [{"indices": [3, 4], "values": [1.0]}, {"indices": [5], "values": [1.0, 2.0]}]
    with caplog.at_level("WARNING", logger=nio.logger.name):
        for n in (1, 5):
            p = _rows_file(tmp_path, [ok] * n + bad, name=f"r{n}.parquet")
            assert store.read_sparse_versioned(str(p), COL) is None
    assert sum("fell back to pyarrow" in r.getMessage() for r in caplog.records) == 1


def test_arrow_schema_disagreeing_with_the_parquet_types_falls_back(tmp_path, monkeypatch):
    """The decoder reads the parquet types; when the Arrow schema pyarrow decodes by names
    other ones (e.g. a stale ARROW:schema), the native read defers to pyarrow."""
    p = _rows_file(tmp_path, [{"indices": [1], "values": [1.0]}])
    store = Store(str(tmp_path))
    _assert_same(store.read_sparse_versioned(str(p), COL), p)
    other = pa.schema([pa.field(COL, pa.struct([("indices", pa.list_(pa.int32())),
                                                 ("values", pa.list_(pa.float32()))]))])
    monkeypatch.setattr(nio.pq, "read_schema", lambda *a, **k: other)
    assert store.read_sparse_versioned(str(p), COL) is None


def test_disabled_by_config_and_env(tmp_path, monkeypatch):
    p = tmp_path / "f.parquet"
    _write(p, _sparse_col(np.random.default_rng(2), 100))
    store = Store(str(tmp_path))
    assert nio.rust_fetch_sparse_enabled() and nio.rust_fetch_settings()["sparse"] is True
    nio.configure_rust_fetch(sparse=False)
    assert store.read_sparse_versioned(str(p), COL) is None
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "1")
    assert store.read_sparse_versioned(str(p), COL) is not None
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    assert store.read_sparse_versioned(str(p), COL) is None
    assert nio.rust_fetch_settings()["sparse"] is False


def test_hive_dirs_and_dunder_columns_defer(tmp_path):
    d = tmp_path / "k=v"
    d.mkdir()
    p = d / "f.parquet"
    _write(p, _sparse_col(np.random.default_rng(3), 50))
    store = Store(str(tmp_path))
    assert store.read_sparse_versioned(str(p), COL) is None
    assert store.read_sparse_versioned(str(p), "__x") is None


def test_pinned_to_another_reads_version(tmp_path):
    """etag (the dense read's): None unless the file is still that version."""
    p = tmp_path / "f.parquet"
    _write(p, _sparse_col(np.random.default_rng(4), 200))
    store = Store(str(tmp_path))
    got = store.read_sparse_versioned(str(p), COL)
    assert store.read_sparse_versioned(str(p), COL, etag=got[1]) is not None
    assert store.read_sparse_versioned(str(p), COL, etag='"not-it"') is None


def test_transport_failure_switches_the_store_to_pyarrow(tmp_path, monkeypatch):
    p = tmp_path / "f.parquet"
    _write(p, _sparse_col(np.random.default_rng(5), 200))
    store = Store(str(tmp_path))
    real = nio._native_client

    class Wrap:
        def __init__(self, c):
            self.c = c

        def __getattr__(self, a):
            return getattr(self.c, a)

        def read_sparse_into(self, *a, **k):
            raise OSError("connection reset")
    monkeypatch.setattr(nio, "_native_client", lambda *a, **k: Wrap(real(*a, **k)))
    assert store.read_sparse_versioned(str(p), COL) is None
    assert store._native_failed
    monkeypatch.setattr(nio, "_native_client", real)
    assert store.read_sparse_versioned(str(p), COL) is None   # stays on pyarrow


def test_staging_pool_sized_from_the_chunks(tmp_path, monkeypatch):
    p = tmp_path / "f.parquet"
    _write(p, _sparse_col(np.random.default_rng(6), 3000))
    nio.configure_rust_fetch(io_workers=3, chunks=2, decode_threads=1, backlog_mib=1)
    raised = []
    real = nio._native_client

    class Wrap:
        def __init__(self, c):
            self.c = c

        def __getattr__(self, a):
            return getattr(self.c, a)

        def sparse_plan(self, *a, **k):
            plan = self.c.sparse_plan(*a, **k)
            c, n = plan.max_chunk_bytes, plan.num_chunks
            # downloading, waiting (the 1 MiB backlog or one chunk) and decoding (one
            # decode thread), at most every reader's whole file
            raised.append(min(3 * n * c, 3 * min(2, n) * c + max(1 << 20, c) + min(1, 3 * n) * c))
            return plan

        def raise_staging_pool_bytes(self, n):
            raised.append(n)
            return self.c.raise_staging_pool_bytes(n)
    monkeypatch.setattr(nio, "_native_client", lambda *a, **k: Wrap(real(*a, **k)))
    _assert_same(Store(str(tmp_path)).read_sparse_versioned(str(p), COL), p)
    assert len(raised) == 2 and raised[0] == raised[1] > 0


# --- whole runs: outputs identical with the native sparse read on vs off -------------

torch_needed = pytest.mark.skipif(
    __import__("importlib").util.find_spec("torch") is None, reason="run_compute needs torch")


def _corpus(root, rng):
    cdir = root / "c"
    cdir.mkdir(parents=True)
    g = 0
    for fi, n in enumerate((37, 1, 50, 23)):
        rows = []
        for r in range(n):
            k = int(rng.integers(0, 5)) if (g + r) % 9 else 0     # some empty rows
            rows.append({"indices": [int(i) for i in rng.choice(40, k, replace=False)],
                         "values": [float(x) for x in rng.random(k)]})
        sparse = pa.array(rows, pa.struct([("indices", pa.list_(pa.uint32())),
                                           ("values", pa.list_(pa.float32()))]))
        dense = pa.array(list(rng.standard_normal((n, 6)).astype(np.float32)),
                         pa.list_(pa.float32()))
        pq.write_table(pa.table({
            "sid": pa.array([f"d{g + r}" for r in range(n)]),
            "dense_embedding": dense,
            "lang": pa.array(rng.choice(["en", "de"], n)),
            COL: sparse,
        }), str(cdir / f"f{fi}.parquet"), row_group_size=16)
        g += n
    q = [{"indices": [int(i) for i in rng.choice(40, 4, replace=False)],
          "values": [float(x) for x in rng.random(4)]} for _ in range(6)]
    qpath = root / "q.parquet"
    pq.write_table(pa.table({
        "qid": pa.array([f"q{i}" for i in range(6)]),
        "want": pa.array(["en", "de"] * 3),
        "dense_embedding": pa.array(list(rng.standard_normal((6, 6)).astype(np.float32)),
                                    pa.list_(pa.float32())),
        COL: pa.array(q, pa.struct([("indices", pa.list_(pa.uint32())),
                                    ("values", pa.list_(pa.float32()))])),
    }), str(qpath))
    return cdir, qpath


def _run(cdir, qpath, out, searches, id_column="sid"):
    from nova_bf.compute import run_compute
    from nova_bf.config import (BruteForceConfig, CorpusConfig, OutputConfig, ParamsConfig,
                                QueriesConfig)
    out.mkdir()
    run_compute(BruteForceConfig(
        corpus=CorpusConfig(path=str(cdir), id_column=id_column),
        queries=QueriesConfig(path=str(qpath), id_column="qid", payload_fields=["want"]),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=2, sparse_batch_size=16, dense_batch_size=16),
        searches=searches,
    ))
    return {p.name: pq.read_table(str(p)).to_pydict() for p in sorted(out.glob("*.parquet"))}


def _searches(which):
    from nova_bf.config import SearchSpec
    return {
        "sparse_dot": [SearchSpec(name="s", k=5, metric="dot", vector_type="sparse")],
        "sparse_cosine": [SearchSpec(name="s", k=5, metric="cosine", vector_type="sparse")],
        "sparse_filtered": [
            SearchSpec(name="s", k=5, metric="dot", vector_type="sparse"),
            SearchSpec(name="f", k=3, metric="dot", vector_type="sparse",
                       filter={"must": [{"field": "lang", "match_from_query": "want"}]}),
        ],
        "dense_and_sparse": [
            SearchSpec(name="d", k=4, metric="dot"),
            SearchSpec(name="s", k=5, metric="dot", vector_type="sparse"),
        ],
    }[which]


@torch_needed
@pytest.mark.parametrize("id_column", ["sid", None])
@pytest.mark.parametrize("which", ["sparse_dot", "sparse_cosine", "sparse_filtered",
                                   "dense_and_sparse"])
def test_run_outputs_identical_flag_on_vs_off(tmp_path, monkeypatch, which, id_column):
    monkeypatch.setenv("NOVA_BF_DEVICE", __import__("os").environ.get("NOVA_BF_TEST_DEVICE", "cpu"))
    cdir, qpath = _corpus(tmp_path, np.random.default_rng(11))
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    off = _run(cdir, qpath, tmp_path / "off", _searches(which), id_column)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "1")
    calls = []
    real = Store.read_sparse_versioned

    def spy(self, *a, **k):
        r = real(self, *a, **k)
        calls.append(r is not None)
        return r
    monkeypatch.setattr(Store, "read_sparse_versioned", spy)
    on = _run(cdir, qpath, tmp_path / "on", _searches(which), id_column)
    assert calls and all(calls), calls
    assert off and off == on
