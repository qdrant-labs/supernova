"""rust_fetch multivector read path (on by default; `params.rust_fetch_multivector`,
NOVA_BF_RUST_FETCH_MULTIVECTOR overrides; `Store.read_multivector_versioned`).

Contract: when it returns parts, they equal `multivector_to_ragged` on the pyarrow read
(offsets int64, float32 tokens, float16 widened); when it can't reproduce that exactly it
returns None and the reader falls back to pyarrow, which then gives its own result or its
own exception; and the scan's reader (`_read_corpus_file`) gives the same vectors, ids and
row counts with the flag on as off, with an id column read beside it.
"""

from __future__ import annotations

import logging

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

rust_fetch = pytest.importorskip("rust_fetch")

from nova_bf import compute
from nova_bf import io as nio
from nova_bf.config import BruteForceConfig
from nova_bf.io import Store, multivector_to_ragged

ENV = "NOVA_BF_RUST_FETCH_MULTIVECTOR"


@pytest.fixture
def native_on(monkeypatch):
    monkeypatch.setenv(ENV, "1")


def _mv(rng, n, dim=6, vt=pa.float32(), nulls=(), empties=(), inner=pa.list_):
    np_t = np.float16 if vt == pa.float16() else np.float32
    docs = [None if i in nulls else [] if i in empties
            else rng.standard_normal((int(rng.integers(1, 6)), dim)).astype(np_t).tolist()
            for i in range(n)]
    it = pa.list_(vt, dim) if inner == "fixed" else inner(vt)
    return pa.array(docs, pa.list_(it))


def _ref(path, col="mv"):
    return multivector_to_ragged(pq.read_table(path, columns=[col])[col])


def _same(got, want):
    (go, gf), (wo, wf) = got, want
    assert go.dtype == wo.dtype == np.int64 and np.array_equal(go, wo)
    assert gf.dtype == wf.dtype == np.float32 and gf.shape == wf.shape
    assert gf.flags.c_contiguous and gf.tobytes() == wf.tobytes()


@pytest.mark.parametrize("vt", [pa.float32(), pa.float16()])
@pytest.mark.parametrize("kw", [{}, {"row_group_size": 13, "data_page_size": 500},
                                {"compression": "zstd", "data_page_version": "2.0"}])
def test_store_read_matches_multivector_to_ragged(tmp_path, native_on, vt, kw):
    rng = np.random.default_rng(1)
    path = str(tmp_path / "a.parquet")
    pq.write_table(pa.table({"mv": _mv(rng, 90, vt=vt, nulls={0, 7}, empties={8, 89}),
                             "id": np.arange(90)}), path, **kw)
    got = Store(str(tmp_path)).read_multivector_versioned(path, "mv")
    assert got is not None
    _same(got[0], _ref(path))


def test_zero_rows_and_no_tokens(tmp_path, native_on):
    for name, arr in (("z", _mv(np.random.default_rng(0), 0)),
                      ("e", _mv(np.random.default_rng(0), 5, nulls={0, 1}, empties={2, 3, 4}))):
        path = str(tmp_path / f"{name}.parquet")
        pq.write_table(pa.table({"mv": arr}), path)
        got = Store(str(tmp_path)).read_multivector_versioned(path, "mv")
        _same(got[0], _ref(path))


def test_on_by_default_and_off_by_param_or_env(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    nio.configure_rust_fetch()
    assert nio.rust_fetch_multivector_enabled() is True
    assert nio.rust_fetch_settings()["multivector"] is True
    path = str(tmp_path / "a.parquet")
    pq.write_table(pa.table({"mv": _mv(np.random.default_rng(2), 10)}), path)
    nio.configure_rust_fetch(multivector=False)
    try:
        assert nio.rust_fetch_settings()["multivector"] is False
        assert nio.rust_fetch_multivector_enabled() is False
        assert Store(str(tmp_path)).read_multivector_versioned(path, "mv") is None
        nio.configure_rust_fetch()
        monkeypatch.setenv(ENV, "0")
        assert nio.rust_fetch_multivector_enabled() is False
        assert Store(str(tmp_path)).read_multivector_versioned(path, "mv") is None
    finally:
        nio.configure_rust_fetch()


def _null_token(path):
    pq.write_table(pa.table({"mv": pa.array([[[1.0, 2.0], None]], pa.list_(pa.list_(pa.float32())))}),
                   path)


@pytest.mark.parametrize("kind", ["fixed_inner", "float64", "null_token", "mixed_width",
                                  "no_stats_missing_doc"])
def test_declines_what_it_cannot_reproduce(tmp_path, native_on, kind, caplog):
    path = str(tmp_path / f"{kind}.parquet")
    rng = np.random.default_rng(3)
    if kind == "fixed_inner":
        pq.write_table(pa.table({"mv": _mv(rng, 10, inner="fixed")}), path)
    elif kind == "float64":
        pq.write_table(pa.table({"mv": _mv(rng, 10, vt=pa.float64())}), path)
    elif kind == "null_token":
        _null_token(path)
    elif kind == "mixed_width":
        pq.write_table(pa.table({"mv": pa.array([[[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]],
                                                pa.list_(pa.list_(pa.float32())))}), path)
    else:
        pq.write_table(pa.table({"mv": _mv(rng, 10, nulls={3})}), path, write_statistics=False)
    with caplog.at_level(logging.WARNING, logger="nova_bf"):
        assert Store(str(tmp_path)).read_multivector_versioned(path, "mv") is None


def test_old_build_without_the_decoder_falls_back(tmp_path, native_on, monkeypatch):
    class Old:
        def __getattr__(self, name):
            if name in ("multivector_plan", "read_multivector_into"):
                raise AttributeError(name)
            raise AssertionError(f"called {name}")
    monkeypatch.setattr(nio, "_native_client", lambda *a, **kw: Old())
    path = str(tmp_path / "a.parquet")
    pq.write_table(pa.table({"mv": _mv(np.random.default_rng(4), 5)}), path)
    assert Store(str(tmp_path)).read_multivector_versioned(path, "mv") is None


def test_another_version_than_the_callers_is_declined(tmp_path, native_on):
    path = str(tmp_path / "a.parquet")
    pq.write_table(pa.table({"mv": _mv(np.random.default_rng(5), 5)}), path)
    assert Store(str(tmp_path)).read_multivector_versioned(path, "mv", etag="nope") is None


# ------------------------------------------------------------ the scan's reader

SIZES = [30, 7, 51, 12, 3]


def _corpus(root, sizes=SIZES, vt=pa.float32()):
    rng = np.random.default_rng(6)
    root.mkdir(exist_ok=True)
    for i, n in enumerate(sizes):
        pq.write_table(pa.table({"mv": _mv(rng, n, vt=vt, nulls={1}, empties={2}),
                                 "id": [f"{i}-{r}" for r in range(n)]}),
                       str(root / f"f{i:02d}.parquet"), row_group_size=10)
    return root


def _cfg(root, id_column="id"):
    return BruteForceConfig.model_validate({
        "corpus": {"path": str(root), "multivector_column": "mv", "id_column": id_column},
        "queries": {"path": str(root.parent / "q.parquet"), "multivector_column": "mv"},
        "output": {"path": str(root / "out")},
        "params": {"io_workers": 2, "rust_fetch_concurrency": 24, "rust_fetch_part_mib": 2},
        "searches": [{"name": "s", "vector_type": "multivector", "metric": "dot", "k": 3}]})


def _scan_files(monkeypatch, root, id_column="id"):
    """`_read_corpus_file`'s results for every file: (rows, offsets, tokens, ids), plus the
    multivector reads that came back native."""
    out, native = {}, []
    real = compute._read_corpus_file

    def spy(rd, gidx, f, *a, **kw):
        r = real(rd, gidx, f, *a, **kw)
        off, tok = r[3]["multivector"]
        out[gidx] = (r[5], off.copy(), tok.copy(), None if r[4] is None else r[4].to_pylist())
        return r
    real_mv = Store.read_multivector_versioned

    def mv_spy(self, *a, **kw):
        r = real_mv(self, *a, **kw)
        native.append(r is not None)
        return r
    monkeypatch.setattr(compute, "_read_corpus_file", spy)
    monkeypatch.setattr(Store, "read_multivector_versioned", mv_spy)
    got = [n for _g, _f, n in compute.read_corpus(_cfg(root, id_column))]
    monkeypatch.undo()
    return got, out, native


@pytest.mark.parametrize("vt", [pa.float32(), pa.float16()])
@pytest.mark.parametrize("ahead,overlap", [("0", "0"), ("1", "1")])
def test_scan_reader_same_with_the_flag_on_and_off(tmp_path, monkeypatch, vt, ahead, overlap):
    root = _corpus(tmp_path / "c", vt=vt)
    runs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(ENV, flag)
        monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", ahead)
        monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", overlap)
        runs[flag] = _scan_files(monkeypatch, root)
        if flag == "1":
            res = compute._READ_AHEAD_CFG["resolved"]
            # the id column's fetch runs beside the native multivector read when set
            assert res["overlap"] is (overlap == "1")
    (n0, out0, nat0), (n1, out1, nat1) = runs["0"], runs["1"]
    assert n0 == n1 == SIZES
    assert nat0 == [] and nat1 == [True] * len(SIZES)
    for g in out0:
        r0, r1 = out0[g], out1[g]
        assert r0[0] == r1[0] and r0[3] == r1[3]
        _same((r1[1], r1[2]), (r0[1], r0[2]))


def test_scan_reader_without_other_columns(tmp_path, monkeypatch):
    """Only the multivector column: no table at all, rows from the native offsets."""
    root = _corpus(tmp_path / "c")
    monkeypatch.setenv(ENV, "1")
    n, out, native = _scan_files(monkeypatch, root, id_column=None)
    assert n == SIZES and native == [True] * len(SIZES)


def test_scan_reader_fallback_raises_as_without(tmp_path, monkeypatch):
    """A file the decoder refuses is read by pyarrow: the same exception as with the flag
    off (here a null token, which multivector_to_ragged's reshape refuses)."""
    root = tmp_path / "c"
    root.mkdir()
    _null_token(str(root / "f00.parquet"))
    errs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(ENV, flag)
        with pytest.raises(Exception) as e:
            list(compute.read_corpus(_cfg(root, id_column=None)))
        errs[flag] = (type(e.value), str(e.value))
    assert errs["0"] == errs["1"]


# ---- a dictionary page after a data page (crafted by moving pyarrow's dictionary page) ----

def _varint(b, i):
    v = s = 0
    while True:
        x = b[i]
        i += 1
        v |= (x & 0x7f) << s
        s += 7
        if not x & 0x80:
            return v, i


def _skip(b, i, t):
    """Past one thrift-compact value of type `t` at b[i]."""
    if t in (1, 2):
        return i
    if t == 3:
        return i + 1
    if t in (4, 5, 6):
        return _varint(b, i)[1]
    if t == 7:
        return i + 8
    if t == 8:
        n, i = _varint(b, i)
        return i + n
    if t in (9, 10):
        n, et = b[i] >> 4, b[i] & 0x0f
        i += 1
        if n == 15:
            n, i = _varint(b, i)
        for _ in range(n):
            i = i + 1 if et in (1, 2) else _skip(b, i, et)
        return i
    if t == 12:
        while True:
            h = b[i]
            i += 1
            if h == 0:
                return i
            if h >> 4 == 0:
                i = _varint(b, i)[1]
            i = _skip(b, i, h & 0x0f)
    raise ValueError(f"thrift type {t}")


def _page_len(b, i):
    """Bytes of the page (header and body) at b[i]: the header, then its
    compressed_page_size (field 3)."""
    end, j, fid = _skip(b, i, 12), i, 0
    while True:
        h = b[j]
        j += 1
        fid += h >> 4
        if fid == 3:
            v = _varint(b, j)[0]
            return end - i + ((v >> 1) ^ -(v & 1))
        j = _skip(b, j, h & 0x0f)


def _zz(v):
    v, out = (v << 1) ^ (v >> 63), bytearray()
    while True:
        x, v = v & 0x7f, v >> 7
        out.append(x | 0x80 if v else x)
        if not v:
            return bytes(out)


def _late_dictionary(path):
    """A one-chunk multivector file whose dictionary page sits between its first and second
    data pages (pages: data, dictionary, data...), the footer's offsets moved to match."""
    docs = [[[float(i), float(i + 1)] for i in range(r, r + 3)] for r in range(40)]
    pq.write_table(pa.table({"mv": pa.array(docs, pa.list_(pa.list_(pa.float32())))}), path,
                   compression="none", data_page_size=64, write_statistics=False)
    b = open(path, "rb").read()
    md = pq.ParquetFile(path).metadata.row_group(0).column(0)
    dict_off, data_off = md.dictionary_page_offset, md.data_page_offset
    end = dict_off + md.total_compressed_size
    first = _page_len(b, data_off)
    assert dict_off == 4 and data_off + first < end   # a dictionary and two or more data pages
    flen = int.from_bytes(b[-8:-4], "little")
    foot = b[-8 - flen:-8]
    # ColumnMetaData's data_page_offset (field 9) and dictionary_page_offset (field 11)
    old = b"\x26" + _zz(data_off) + b"\x26" + _zz(dict_off)
    assert foot.count(old) == 1
    foot = foot.replace(old, b"\x26" + _zz(4) + b"\x26" + _zz(4 + first))
    pages = b[data_off:data_off + first] + b[4:data_off] + b[data_off + first:end]
    with open(path, "wb") as f:
        f.write(b[:4] + pages + b[end:-8 - flen] + foot + len(foot).to_bytes(4, "little") + b"PAR1")
    md = pq.ParquetFile(path).metadata.row_group(0).column(0)
    assert (md.data_page_offset, md.dictionary_page_offset) == (4, 4 + first)


def test_dictionary_page_after_data_is_refused_as_pyarrow_refuses_it(tmp_path, monkeypatch):
    """The decoder refuses the file (its pages decode after the header walk, so a late
    dictionary would reach the pages before it); the reader falls back to pyarrow, which
    raises its own error, the same with the flag on as off."""
    root = tmp_path / "c"
    root.mkdir()
    path = str(root / "f00.parquet")
    _late_dictionary(path)
    with pytest.raises(OSError, match="[Dd]ictionary page must be before data page"):
        pq.read_table(path)
    with pytest.raises(rust_fetch.UnsupportedLayout, match="dictionary page after a data page"):
        rust_fetch.read_multivector(rust_fetch.Client(), path, "mv")
    monkeypatch.setenv(ENV, "1")
    assert Store(str(root)).read_multivector_versioned(path, "mv") is None
    errs = {}
    for flag in ("0", "1"):
        monkeypatch.setenv(ENV, flag)
        with pytest.raises(Exception) as e:
            list(compute.read_corpus(_cfg(root, id_column=None)))
        errs[flag] = (type(e.value), str(e.value))
    assert errs["0"] == errs["1"]
    assert "ictionary page must be before data page" in errs["1"][1]
