"""The bulk point-id path (`point_ids_array`) must give exactly the bytes of
`make_point_id`, natively and in its pure-Python fallback, and a compute run
without `corpus.id_column` must write the same results either way."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nova_bf import ids as ids_mod
from nova_bf.compute import MAX_ROWS_PER_FILE
from nova_bf.ids import make_point_id, point_ids_array

KEYS = [
    "corpus/part-00000.parquet",
    "s3://bucket/some/prefix/part-00001.parquet",
    "a:b:c.parquet",                       # ':' is also the key/row separator
    "dir/sub/ünïcødé-€-😀-日本語.parquet",   # multi-byte UTF-8
    "",
    "x" * 200,                             # spans several md5 blocks
]


def _reset_native() -> None:
    ids_mod._NATIVE_POINT_IDS = ids_mod._UNSET


def _native_available() -> bool:
    _reset_native()
    return ids_mod._native_point_ids_fn() is not None


def _encoded_hits(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    files = rng.integers(0, len(KEYS), n)
    rows = rng.integers(0, MAX_ROWS_PER_FILE, n)
    # Small rows too, and both ends of the row range for every file.
    rows[: n // 4] = rng.integers(0, 1000, n // 4)
    edge_files = np.repeat(np.arange(len(KEYS)), 3)
    edge_rows = np.tile([0, 1, MAX_ROWS_PER_FILE - 1], len(KEYS))
    files = np.concatenate([files, edge_files])
    rows = np.concatenate([rows, edge_rows])
    return files.astype(np.int64) * MAX_ROWS_PER_FILE + rows


def _reference(enc) -> list[str]:
    return [make_point_id(KEYS[e // MAX_ROWS_PER_FILE], e % MAX_ROWS_PER_FILE)
            for e in np.asarray(enc).tolist()]


@pytest.fixture(params=["native", "fallback"])
def mode(request, monkeypatch):
    if request.param == "native":
        if not _native_available():
            pytest.skip("rust_fetch extension with point_ids_into is not installed")
    else:
        monkeypatch.setenv("NOVA_BF_NO_NATIVE_POINT_IDS", "1")
    yield request.param
    _reset_native()


def test_matches_make_point_id(mode):
    enc = _encoded_hits(100_000)  # enough for the native path to use several threads
    got = point_ids_array(KEYS, enc, MAX_ROWS_PER_FILE)
    assert got.type == pa.large_string()
    assert got.null_count == 0
    assert got.to_pylist() == _reference(enc)


def test_dtypes_and_views(mode):
    enc = _encoded_hits(1_000, seed=1)
    want = _reference(enc)
    # uint64 / non-contiguous inputs are accepted
    assert point_ids_array(KEYS, enc.astype(np.uint64), MAX_ROWS_PER_FILE).to_pylist() == want
    doubled = np.repeat(enc, 2)[::2]
    assert not doubled.flags.c_contiguous
    assert point_ids_array(KEYS, doubled, MAX_ROWS_PER_FILE).to_pylist() == want


def test_empty(mode):
    got = point_ids_array(KEYS, np.zeros(0, np.int64), MAX_ROWS_PER_FILE)
    assert got.type == pa.large_string() and len(got) == 0
    assert len(point_ids_array([], np.zeros(0, np.int64), MAX_ROWS_PER_FILE)) == 0


def test_small_max_rows(mode):
    enc = np.arange(len(KEYS) * 10, dtype=np.int64)
    want = [make_point_id(KEYS[e // 10], e % 10) for e in enc.tolist()]
    assert point_ids_array(KEYS, enc, 10).to_pylist() == want


def test_rejects_out_of_range(mode):
    with pytest.raises(ValueError):
        point_ids_array(KEYS[:1], np.array([MAX_ROWS_PER_FILE], np.int64), MAX_ROWS_PER_FILE)
    with pytest.raises(ValueError):
        point_ids_array(KEYS[:1], np.array([-1], np.int64), MAX_ROWS_PER_FILE)
    with pytest.raises(ValueError):
        point_ids_array(KEYS[:1], np.array([0], np.int64), 0)


def test_native_rejects_foreign_byte_order():
    if not _native_available():
        pytest.skip("rust_fetch extension with point_ids_into is not installed")
    import rust_fetch
    other = ">i8" if np.little_endian else "<i8"
    enc = np.array([1, 2], dtype=other)
    with pytest.raises(ValueError, match="byte order"):
        rust_fetch.point_ids_into(KEYS[:1], enc, MAX_ROWS_PER_FILE,
                                  np.empty(2 * ids_mod.POINT_ID_LEN, np.uint8))


def test_old_extension_falls_back(monkeypatch):
    """An installed extension without `point_ids_into` uses the Python path."""
    import types
    import sys
    monkeypatch.setitem(sys.modules, "rust_fetch", types.ModuleType("rust_fetch"))
    _reset_native()
    try:
        assert ids_mod._native_point_ids_fn() is None
        enc = _encoded_hits(200, seed=2)
        assert point_ids_array(KEYS, enc, MAX_ROWS_PER_FILE).to_pylist() == _reference(enc)
    finally:
        _reset_native()


def test_compute_output_identical_native_vs_fallback(tmp_path, monkeypatch):
    """A run without `corpus.id_column` writes the same results whether the
    hit ids come from the extension or from `make_point_id`."""
    pytest.importorskip("torch")
    if not _native_available():
        pytest.skip("rust_fetch extension with point_ids_into is not installed")
    from nova_bf.compute import run_compute
    from nova_bf.config import (BruteForceConfig, CorpusConfig, OutputConfig,
                                ParamsConfig, QueriesConfig, SearchSpec)

    rng = np.random.default_rng(3)
    dim = 8
    cdir = tmp_path / "corpus"
    (cdir / "sub dir").mkdir(parents=True)
    for name, n in [("a.parquet", 40), ("sub dir/b:ü.parquet", 25), ("c.parquet", 33)]:
        v = rng.standard_normal((n, dim)).astype(np.float32)
        pq.write_table(pa.table({"emb": pa.array(v.tolist(), pa.list_(pa.float32()))}),
                       str(cdir / name))
    q = rng.standard_normal((6, dim)).astype(np.float32)
    qpath = tmp_path / "queries.parquet"
    pq.write_table(pa.table({"emb": pa.array(q.tolist(), pa.list_(pa.float32()))}), str(qpath))

    def run(name):
        out = tmp_path / name
        out.mkdir()
        cfg = BruteForceConfig(
            corpus=CorpusConfig(path=str(cdir), dense_column="emb"),
            queries=QueriesConfig(path=str(qpath), dense_column="emb"),
            output=OutputConfig(path=str(out)),
            params=ParamsConfig(io_workers=2),
            searches=[SearchSpec(name="s", k=10, metric="dot")],
        )
        return pq.read_table(run_compute(cfg)["s"])

    native = run("native")
    monkeypatch.setenv("NOVA_BF_NO_NATIVE_POINT_IDS", "1")
    fallback = run("fallback")
    assert native.column("hit_ids").type == fallback.column("hit_ids").type
    assert native.equals(fallback, check_metadata=True)
    assert native.column("hit_ids").to_pylist() == fallback.column("hit_ids").to_pylist()
