"""The multivector tile-size estimate read from parquet footers
(`compute._sample_mean_doc_tokens`)."""

from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from nova_bf import compute
from nova_bf.io import Store

D = 8


def _write(path, toks, rng, row_group_size=None, col="mv"):
    docs = [None if t is None else [rng.random(D, dtype=np.float32).tolist() for _ in range(t)]
            for t in toks]
    t = pa.table({"id": list(range(len(toks))),
                  col: pa.array(docs, pa.list_(pa.list_(pa.float32())))})
    pq.write_table(t, path, row_group_size=row_group_size)
    return path


def _mine(paths):
    return [(i, SimpleNamespace(read_path=str(p))) for i, p in enumerate(paths)]


def test_footer_mean_matches_the_counted_mean(tmp_path):
    rng = np.random.default_rng(0)
    toks = [5, 3, 7, 1, 9, 4]
    p = _write(tmp_path / "a.parquet", toks, rng, row_group_size=2)   # several row groups
    store = Store(str(tmp_path))
    got = compute._sample_mean_doc_tokens(store, _mine([p]), "mv", D)
    assert got == sum(toks) / len(toks)
    assert got == compute._counted_mean_doc_tokens(store, _mine([p]), "mv")


def test_empty_and_null_documents_only_raise_the_estimate_slightly(tmp_path):
    rng = np.random.default_rng(1)
    toks = [5, 0, 3, None, 7, 1]
    p = _write(tmp_path / "b.parquet", toks, rng)
    store = Store(str(tmp_path))
    got = compute._sample_mean_doc_tokens(store, _mine([p]), "mv", D)
    true = sum(t or 0 for t in toks) / len(toks)
    # one placeholder value per empty / null document, divided by D
    assert got == (sum(t or 0 for t in toks) * D + 2) / D / len(toks)
    assert true <= got <= true + 2 / D / len(toks) + 1e-12


def test_the_mean_covers_every_sampled_file(tmp_path):
    rng = np.random.default_rng(2)
    a = _write(tmp_path / "a.parquet", [2, 2], rng)
    b = _write(tmp_path / "b.parquet", [10, 10, 10, 10], rng)
    store = Store(str(tmp_path))
    got = compute._sample_mean_doc_tokens(store, _mine([a, b]), "mv", D)
    assert got == (2 + 2 + 40) / 6


def test_no_vectors_are_read_when_the_footer_has_the_count(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    p = _write(tmp_path / "c.parquet", [4, 4], rng)
    store = Store(str(tmp_path))

    def boom(*a, **k):
        raise AssertionError("read_columns must not be called")
    monkeypatch.setattr(store, "read_columns", boom)
    assert compute._sample_mean_doc_tokens(store, _mine([p]), "mv", D) == 4.0


def test_a_column_without_one_leaf_falls_back_to_counting(tmp_path, caplog):
    rng = np.random.default_rng(4)
    p = _write(tmp_path / "d.parquet", [3, 5], rng)
    store = Store(str(tmp_path))
    calls = []
    real = store.read_columns

    def spy(*a, **k):
        calls.append(a)
        return real(*a, **k)
    store.read_columns = spy
    # a footer that cannot be used for the count
    got = compute._sample_mean_doc_tokens(store, _mine([p]), "mv", 0)
    assert got == 4.0 and len(calls) == 1


def test_no_files_or_no_tokens_give_the_floor(tmp_path):
    rng = np.random.default_rng(5)
    p = _write(tmp_path / "e.parquet", [0, 0], rng)
    store = Store(str(tmp_path))
    assert compute._sample_mean_doc_tokens(store, [], "mv", D) == 1.0
    # empty documents store one placeholder each, which must not pass for tokens
    assert compute._sample_mean_doc_tokens(store, _mine([p]), "mv", D) == 1.0
