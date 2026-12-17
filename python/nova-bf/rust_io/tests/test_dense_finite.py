"""The dense reader's opt-in finite check (`read_dense_into(.., check_finite=True)`).

Every value of the file counts, whatever row it is in. A dictionary page is
checked once: while it is all finite its data pages are not scanned (the
`finite_dict_pages_skipped` counter); a dictionary holding a NaN/inf has its
pages' decoded values scanned, so only an entry a row actually uses fails.
PLAIN pages (no dictionary, or after pyarrow's dictionary fallback) are
scanned as they decode. Without the flag nothing is checked: the harness's
reads keep decoding NaN/inf bit-for-bit.
"""

import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import rust_fetch
from rust_fetch import NonFiniteValues, read_dense

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pqw import (  # noqa: E402
    STD_SCHEMA, def_levels_rle, dict_page, packed_run, rep_levels_rle, v1_page, write_file,
)

DIM = 8


def _client():
    # A fresh client per test: its decode counters then count this test only.
    return rust_fetch.Client(concurrency=8, part_size=1 << 16)


def _write(path, v, dictionary, **kw):
    vt = pa.float16() if v.dtype == np.float16 else pa.float32()
    col = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1), type=vt), v.shape[1])
    pq.write_table(pa.table({"e": col}), path, use_dictionary=dictionary,
                   row_group_size=kw.pop("row_group_size", 64),
                   data_page_size=kw.pop("data_page_size", 512), **kw)


def _ref(path):
    col = pq.read_table(path, columns=["e"])["e"].combine_chunks()
    return col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1)


def _few_values(n, dtype, seed=0):
    """`n` rows drawn from 16 distinct finite values: pyarrow keeps these
    dictionary-encoded."""
    rng = np.random.default_rng(seed)
    pool = np.linspace(-2, 2, 16).astype(dtype)
    return pool[rng.integers(0, 16, size=(n, DIM))]


def _many_values(n, dtype, seed=0):
    return np.random.default_rng(seed).standard_normal((n, DIM)).astype(dtype)


def _read(client, path, check):
    plan = client.dense_plan(path, "e")
    out = np.empty((plan.n_rows, plan.dim), dtype=plan.dtype)
    client.read_dense_into(plan, out.reshape(-1).view(np.uint8), 4, check_finite=check)
    return out


DTYPES = [np.float32, np.float16]
BAD = [np.nan, np.inf, -np.inf]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dictionary", [False, True])
def test_finite_file_passes_and_matches_pyarrow(tmp_path, dtype, dictionary):
    v = (_few_values if dictionary else _many_values)(300, dtype)
    p = str(tmp_path / "f.parquet")
    _write(p, v, dictionary)
    c = _client()
    got = _read(c, p, True)
    assert got.tobytes() == _ref(p).tobytes()
    st = c.decode_stats()
    if dictionary:
        # Every page is dictionary-encoded and its dictionary all finite.
        assert st["dict_pages"] > 0
        assert st["finite_dict_pages_skipped"] == st["dict_pages"]
        assert st["finite_pages_scanned"] == 0 and st["finite_dicts_nonfinite"] == 0
    else:
        assert st["dict_pages"] == 0 and st["finite_dict_pages_skipped"] == 0
        assert st["finite_pages_scanned"] > 0
        assert st["finite_values_scanned"] == v.size


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("where", ["first", "last", "middle"])
def test_nonfinite_value_fails_with_its_row(tmp_path, dtype, dictionary, bad, where):
    n = 300
    v = (_few_values if dictionary else _many_values)(n, dtype)
    row = {"first": 0, "last": n - 1, "middle": 137}[where]
    v[row, DIM - 1 if where == "last" else 0] = bad
    p = str(tmp_path / "f.parquet")
    _write(p, v, dictionary)
    c = _client()
    plan = c.dense_plan(p, "e")
    out = np.empty((plan.n_rows, plan.dim), dtype=plan.dtype)
    with pytest.raises(NonFiniteValues, match=rf"\(first at row {row};") as ei:
        c.read_dense_into(plan, out.reshape(-1).view(np.uint8), 4, check_finite=True)
    assert isinstance(ei.value, ValueError)  # callers catching ValueError still see it
    assert p in str(ei.value) and "`e`" in str(ei.value)
    # The read finished before raising: the destination holds the whole file.
    assert out.tobytes() == _ref(p).tobytes()
    st = c.decode_stats()
    if dictionary:
        assert st["finite_dicts_nonfinite"] >= 1


@pytest.mark.parametrize("dtype", DTYPES)
def test_first_bad_row_is_the_smallest_across_row_groups(tmp_path, dtype):
    """Row groups decode in any order; the reported row is the file's first."""
    v = _many_values(400, dtype)
    for r in (390, 250, 70):
        v[r, 3] = np.nan
    p = str(tmp_path / "f.parquet")
    _write(p, v, False, row_group_size=50)
    with pytest.raises(NonFiniteValues, match=r"\(first at row 70;"):
        _read(_client(), p, True)


@pytest.mark.parametrize("dtype", DTYPES)
def test_dictionary_fallback_plain_pages_are_scanned(tmp_path, dtype):
    """pyarrow falls back to PLAIN once a chunk's dictionary grows past its
    page limit: the chunk then holds a dictionary page, dictionary data pages
    and PLAIN data pages. A NaN in a PLAIN page after the fallback fails."""
    n = 2000
    v = _many_values(n, dtype)
    v[n - 5, 2] = np.nan
    p = str(tmp_path / "f.parquet")
    _write(p, v, True, row_group_size=n, dictionary_pagesize_limit=256)
    meta = pq.ParquetFile(p).metadata.row_group(0).column(0)
    assert meta.has_dictionary_page and "PLAIN" in meta.encodings, meta.encodings
    c = _client()
    with pytest.raises(NonFiniteValues, match=rf"\(first at row {n - 5};"):
        _read(c, p, True)
    st = c.decode_stats()
    assert st["dict_pages"] > 0 and st["finite_pages_scanned"] > 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_in_a_row_a_filter_would_drop_still_fails(tmp_path, dtype):
    """The check covers the decoded file, before any filtering: the reader
    knows nothing about which rows a scan keeps."""
    v = _few_values(200, dtype)
    v[199, 0] = np.inf
    p = str(tmp_path / "f.parquet")
    _write(p, v, True)
    with pytest.raises(NonFiniteValues, match=r"\(first at row 199;"):
        _read(_client(), p, True)


def _crafted_dict_file(path, dict_vals, indices, rows):
    """One row group of `rows` rows x DIM values: a float32 dictionary page
    holding `dict_vals`, then one v1 data page of RLE_DICTIONARY `indices`."""
    dpg = dict_page(np.asarray(dict_vals, np.float32).tobytes(), len(dict_vals))
    n = rows * DIM
    assert len(indices) == n and n % 8 == 0
    bw = max(1, (len(dict_vals) - 1).bit_length())
    idx = bytes([bw]) + packed_run(list(indices), bw)
    pg = v1_page(idx, n, rep_levels_rle(n, DIM), def_levels_rle(n, 3), encoding=8, maxdef=3)
    write_file(path, STD_SCHEMA, [dict(pages=dpg + pg, n_rows=rows, num_values=n,
                                       has_dict=True, dict_len=len(dpg))])


def test_unused_nonfinite_dictionary_entry_passes(tmp_path):
    """A dictionary entry no row uses is not a value of the file."""
    p = str(tmp_path / "unused.parquet")
    rows = 4
    _crafted_dict_file(p, [1.0, 2.0, 3.0, np.nan], [i % 3 for i in range(rows * DIM)], rows)
    c = _client()
    got = _read(c, p, True)
    assert got.tobytes() == _ref(p).tobytes()
    st = c.decode_stats()
    assert st["finite_dicts_nonfinite"] == 1          # the dictionary was flagged ...
    assert st["finite_pages_scanned"] == 1            # ... so its page's values were scanned
    assert st["finite_dict_pages_skipped"] == 0


def test_used_nonfinite_dictionary_entry_fails(tmp_path):
    p = str(tmp_path / "used.parquet")
    rows = 4
    idx = [i % 3 for i in range(rows * DIM)]
    idx[2 * DIM + 5] = 3                              # row 2 uses the NaN entry
    _crafted_dict_file(p, [1.0, 2.0, 3.0, np.nan], idx, rows)
    with pytest.raises(NonFiniteValues, match=r"\(first at row 2;"):
        _read(_client(), p, True)


@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_without_the_flag_nothing_is_checked(tmp_path, dictionary, dtype):
    """The harness's calls pass no flag: NaN/inf decode bit-for-bit, no
    error, and no finite counter moves."""
    v = (_few_values if dictionary else _many_values)(300, dtype)
    v[0, 0], v[150, 3], v[299, DIM - 1] = np.nan, np.inf, -np.inf
    p = str(tmp_path / "f.parquet")
    _write(p, v, dictionary)
    c = _client()
    plan = c.dense_plan(p, "e")
    out = np.empty((plan.n_rows, plan.dim), dtype=plan.dtype)
    c.read_dense_into(plan, out.reshape(-1).view(np.uint8), 4)   # positional, as the harness calls it
    assert out.tobytes() == _ref(p).tobytes()
    assert read_dense(c, p, "e").tobytes() == _ref(p).tobytes()
    st = c.decode_stats()
    assert all(st[k] == 0 for k in ("finite_pages_scanned", "finite_values_scanned",
                                    "finite_dict_pages_skipped", "finite_dicts_nonfinite"))


def test_read_dense_helper_passes_the_flag(tmp_path):
    v = _many_values(64, np.float32)
    v[10, 1] = np.nan
    p = str(tmp_path / "f.parquet")
    _write(p, v, False)
    with pytest.raises(NonFiniteValues, match=r"\(first at row 10;"):
        read_dense(_client(), p, "e", check_finite=True)


def test_v2_pages_in_place_are_scanned(tmp_path):
    """Compressed v2 PLAIN pages decompress straight into the output (the
    in-place path); those values are scanned too."""
    v = _few_values(500, np.float32)                  # compressible, so pages are compressed
    v[333, 4] = np.nan
    p = str(tmp_path / "f.parquet")
    _write(p, v, False, compression="snappy", data_page_version="2.0")
    c = _client()
    with pytest.raises(NonFiniteValues, match=r"\(first at row 333;"):
        _read(c, p, True)
    assert c.decode_stats()["pages_in_place"] > 0
