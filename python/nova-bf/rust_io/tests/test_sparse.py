"""Native sparse decode (`rust_fetch.sparse_plan` / `decode_sparse_into`) vs the pyarrow
paths it would replace: the benchmark harness's `table_csr` (packed CSR block, compared
section by section) and nova-bf's `sparse_to_coo_parts`.

The two adapters below are the sketches of how each caller would use the native decoder."""
import io
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import rust_fetch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def _harness_sparse():
    """bench.data.formats.sparse from this checkout (skips if it does not import)."""
    path = os.path.join(_REPO, "benchmarks")
    if path not in sys.path:
        sys.path.insert(0, path)
    return pytest.importorskip("bench.data.formats.sparse")


def _novabf_io():
    path = os.path.join(_REPO, "python", "nova-bf", "src")
    if path not in sys.path:
        sys.path.insert(0, path)
    return pytest.importorskip("nova_bf.io")


# ------------------------------------------------------------------ adapters

def harness_decode(S, image, column, out=None, threads=0, use_histograms=True):
    """Native twin of the harness's ``table_csr``: one packed block, decoded straight into
    ``out`` (a ring slot) or a new array, refusing what ``table_csr`` refuses."""
    plan = rust_fetch.sparse_plan_from_image(image, column, use_histograms)
    if plan.n_rows == 0:
        raise ValueError(f"column {column!r} has no rows")
    vdt = np.dtype(plan.value_dtype)
    x = S.new_packed(plan.n_rows, plan.capacity, vdt, out)
    c = S.unpack(x)
    nnz, n_cols, null_rows, null_lists = rust_fetch.decode_sparse_into(
        plan, image, c.indptr, c.indices.view(np.uint8), c.values.view(np.uint8), threads)
    if null_rows:
        raise ValueError(f"column {column!r} has {null_rows} null rows")
    if null_lists:
        raise ValueError(f"column {column!r}: null indices / values lists")
    if n_cols > S.INT32_MAX + 1:
        raise ValueError(f"column {column!r}: indices outside [0, 2^31)")
    if nnz < plan.capacity:
        # sized by the footer's upper bound: move the values down to the exact layout
        vals = c.values
        x = S.new_packed(plan.n_rows, nnz, vdt, x)
        np.copyto(S.unpack(x).values, vals[:nnz])
    S.set_n_cols(x, n_cols)
    return x


def novabf_decode(image, column, threads=0):
    """Native twin of nova-bf's ``sparse_to_coo_parts``: (row_offsets int64, indices in
    their stored 32-bit dtype, values float32). Narrower index / float16 value columns raise
    UnsupportedLayout (nova-bf keeps the stored width / widens; left to pyarrow)."""
    plan = rust_fetch.sparse_plan_from_image(image, column)
    if plan.index_dtype not in ("int32", "uint32") or plan.value_dtype != "float32":
        raise rust_fetch.UnsupportedLayout(f"{plan.index_dtype} / {plan.value_dtype}")
    indptr, indices, values, _, _, _ = rust_fetch.decode_sparse(image, column, threads,
                                                                "int64", plan)
    return indptr, indices, values


# ------------------------------------------------------------------ data

def sparse_array(rng, n, vocab=30_000, mean_nnz=50, idx_type=pa.uint32(),
                 val_type=pa.float32(), nullable=True, null_rows=(), null_lists=(),
                 empty_rows=(), distinct_values=None, idx_override=None):
    lengths = rng.poisson(mean_nnz, n).astype(np.int64)
    lengths[list(empty_rows) + list(null_lists) + list(null_rows)] = 0  # pyarrow refuses null lists with entries
    offs = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    total = int(offs[-1])
    idx = rng.integers(0, vocab, total).astype(idx_type.to_pandas_dtype())
    if idx_override is not None:
        for pos, v in idx_override.items():
            idx[pos] = v
    if distinct_values:
        vals = rng.integers(0, distinct_values, total).astype(np.float32) / 7
    else:
        vals = rng.standard_normal(total).astype(np.float32)
    vals = vals.astype(val_type.to_pandas_dtype())
    lmask = None
    if null_lists:
        lmask = np.zeros(n, bool)
        lmask[list(null_lists)] = True
        lmask = pa.array(lmask)
    ef = lambda t: pa.field("element", t, nullable=nullable)  # noqa: E731
    il = pa.ListArray.from_arrays(pa.array(offs), pa.array(idx, idx_type), mask=lmask,
                                  type=pa.list_(ef(idx_type)))
    vl = pa.ListArray.from_arrays(pa.array(offs), pa.array(vals, val_type), mask=lmask,
                                  type=pa.list_(ef(val_type)))
    smask = None
    if null_rows:
        smask = np.zeros(n, bool)
        smask[list(null_rows)] = True
        smask = pa.array(smask)
    fields = [pa.field("indices", il.type, nullable=nullable),
              pa.field("values", vl.type, nullable=nullable)]
    return pa.StructArray.from_arrays([il, vl], fields=fields, mask=smask)


def write(arr, nullable=True, **kw):
    """(image uint8 array, table pyarrow reads back) for a one-column file."""
    kw.setdefault("compression", "snappy")
    kw.setdefault("row_group_size", 100_000)
    schema = pa.schema([pa.field("sparse_embedding", arr.type, nullable=nullable)])
    b = io.BytesIO()
    pq.write_table(pa.table({"sparse_embedding": arr}, schema=schema), b, **kw)
    raw = b.getvalue()
    return np.frombuffer(raw, np.uint8), pq.read_table(io.BytesIO(raw))


def assert_packed_equal(S, a, b):
    ca, cb = S.unpack(a), S.unpack(b)
    assert (ca.n_rows, ca.n_cols, ca.nnz) == (cb.n_rows, cb.n_cols, cb.nnz)
    assert S.packed_nbytes(ca.n_rows, ca.nnz, ca.values.itemsize) == \
        S.packed_nbytes(cb.n_rows, cb.nnz, cb.values.itemsize)
    assert np.array_equal(S._header(a), S._header(b))
    for f in ("indptr", "indices", "values"):
        x, y = getattr(ca, f), getattr(cb, f)
        assert x.dtype == y.dtype, f
        assert x.tobytes() == y.tobytes(), f


COL = "sparse_embedding"


# ------------------------------------------------------------------ tests

@pytest.mark.parametrize("page_version", ["1.0", "2.0"])
@pytest.mark.parametrize("compression", ["snappy", "none", "zstd"])
@pytest.mark.parametrize("dictionary", [True, False])
@pytest.mark.parametrize("page_size", [None, 4096])
def test_matches_table_csr(page_version, compression, dictionary, page_size):
    S = _harness_sparse()
    rng = np.random.default_rng(hash((page_version, compression, dictionary, page_size)) % 2**32)
    arr = sparse_array(rng, 30_000, empty_rows=range(0, 30_000, 997))
    kw = dict(data_page_version=page_version, compression=compression,
              use_dictionary=dictionary, row_group_size=7_000)
    if page_size:
        kw["data_page_size"] = page_size
    image, table = write(arr, **kw)
    want = S.table_csr(table, COL)
    for threads in (1, 4):
        for hist in (True, False):
            got = harness_decode(S, image, COL, threads=threads, use_histograms=hist)
            assert_packed_equal(S, got, want)


def test_fineweb_shaped_row_groups_and_dictionary():
    """100k-row groups, vocab 30k (indices dictionary-encoded), random float values (their
    dictionary overflows, so chunks switch to PLAIN mid-way), long rows, a slot `out`."""
    S = _harness_sparse()
    rng = np.random.default_rng(7)
    arr = sparse_array(rng, 250_000, mean_nnz=20)
    image, table = write(arr)
    md = pq.ParquetFile(io.BytesIO(image.tobytes())).metadata
    assert md.num_row_groups == 3
    enc = md.row_group(0).column(0).encodings
    assert "RLE_DICTIONARY" in enc and md.row_group(0).column(0).has_dictionary_page
    want = S.table_csr(table, COL)
    slot = np.zeros(S.packed_nbytes(250_000, arr.field("indices").offsets[-1].as_py(), 4) + 4096,
                    np.uint8)
    got = harness_decode(S, image, COL, out=slot)
    assert got.ctypes.data == slot.ctypes.data
    assert_packed_equal(S, got, want)


def test_quantized_values_fully_dictionary_encoded():
    S = _harness_sparse()
    arr = sparse_array(np.random.default_rng(3), 20_000, distinct_values=200)
    image, table = write(arr, row_group_size=6_000)
    assert_packed_equal(S, harness_decode(S, image, COL), S.table_csr(table, COL))


@pytest.mark.parametrize("vt", [pa.float16(), pa.float32()])
@pytest.mark.parametrize("it", [pa.uint32(), pa.int32(), pa.uint16()])
def test_value_and_index_types(it, vt):
    S = _harness_sparse()
    arr = sparse_array(np.random.default_rng(5), 5_000, vocab=60_000 if it != pa.uint16() else 600,
                       idx_type=it, val_type=vt)
    image, table = write(arr, row_group_size=2_000)
    assert_packed_equal(S, harness_decode(S, image, COL), S.table_csr(table, COL))


def test_required_fields():
    S = _harness_sparse()
    arr = sparse_array(np.random.default_rng(11), 5_000, nullable=False, empty_rows=[3, 4])
    image, table = write(arr, nullable=False, row_group_size=2_000)
    plan = rust_fetch.sparse_plan_from_image(image, COL)
    assert plan.n_rows == 5_000
    assert_packed_equal(S, harness_decode(S, image, COL), S.table_csr(table, COL))


@pytest.mark.parametrize("page_version", ["1.0", "2.0"])
def test_nulls_refused_like_table_csr_and_empty_like_nova_bf(page_version):
    S = _harness_sparse()
    nb = _novabf_io()
    arr = sparse_array(np.random.default_rng(13), 8_000, null_rows=[0, 17, 7999],
                       null_lists=[5, 4000], empty_rows=[6, 7, 3000])
    image, table = write(arr, data_page_version=page_version, row_group_size=3_000)
    with pytest.raises(ValueError, match="null"):
        S.table_csr(table, COL)
    with pytest.raises(ValueError, match="null"):
        harness_decode(S, image, COL)
    want = nb.sparse_to_coo_parts(table[COL])
    for hist in (True, False):
        plan = rust_fetch.sparse_plan_from_image(image, COL, hist)
        ip, ix, v, n_cols, null_rows, null_lists = rust_fetch.decode_sparse(image, COL, plan=plan)
        assert (null_rows, null_lists) == (3, 4)  # 2 rows x (indices, values)
        for a, b in zip((ip, ix, v), want):
            assert a.dtype == b.dtype and np.array_equal(a, b)
        assert n_cols == int(want[1].max()) + 1


def test_index_at_or_above_2_31_refused():
    S = _harness_sparse()
    nb = _novabf_io()
    arr = sparse_array(np.random.default_rng(17), 3_000, idx_override={123: 2**31, 9: 2**32 - 1})
    image, table = write(arr, row_group_size=1_000)
    with pytest.raises(ValueError, match=r"outside \[0, 2\^31\)"):
        S.table_csr(table, COL)
    with pytest.raises(ValueError, match=r"outside \[0, 2\^31\)"):
        harness_decode(S, image, COL)
    # nova-bf keeps the stored uint32 values as they are
    got, want = novabf_decode(image, COL), nb.sparse_to_coo_parts(table[COL])
    for a, b in zip(got, want):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    # just below the limit is fine
    arr = sparse_array(np.random.default_rng(17), 3_000, idx_override={5: 2**31 - 1})
    image, table = write(arr, row_group_size=1_000)
    got = harness_decode(S, image, COL)
    assert S.unpack(got).n_cols == 2**31
    assert_packed_equal(S, got, S.table_csr(table, COL))


def test_signed_negative_index_refused():
    S = _harness_sparse()
    arr = sparse_array(np.random.default_rng(19), 2_000, idx_type=pa.int32(),
                       idx_override={77: -1})
    image, table = write(arr)
    with pytest.raises(ValueError, match="outside"):
        S.table_csr(table, COL)
    with pytest.raises(ValueError, match="outside"):
        harness_decode(S, image, COL)


@pytest.mark.parametrize("page_version", ["1.0", "2.0"])
def test_nova_bf_sparse_to_coo_parts(page_version):
    nb = _novabf_io()
    arr = sparse_array(np.random.default_rng(23), 40_000, empty_rows=[0, 1, 39_999])
    image, table = write(arr, data_page_version=page_version, row_group_size=15_000)
    want = nb.sparse_to_coo_parts(table[COL])
    for threads in (1, 3):
        got = novabf_decode(image, COL, threads)
        for a, b in zip(got, want):
            assert a.dtype == b.dtype and np.array_equal(a, b)


def test_mismatched_lengths_refused():
    t = pa.struct([("indices", pa.list_(pa.uint32())), ("values", pa.list_(pa.float32()))])
    rows = [{"indices": [1, 2], "values": [0.5, 0.25]}, {"indices": [3], "values": [1.0, 2.0]}]
    image, table = write(pa.array(rows, type=t))
    with pytest.raises(rust_fetch.InvalidData, match="differ in length"):
        rust_fetch.decode_sparse(image, COL)
    rows = [{"indices": [1, 2], "values": [0.5, 0.25]}, {"indices": [3, 4], "values": [1.0]},
            {"indices": [5], "values": [1.0, 2.0]}]
    image, table = write(pa.array(rows, type=t))
    with pytest.raises(rust_fetch.InvalidData, match="row 1: .*differ in length"):
        rust_fetch.decode_sparse(image, COL)


def test_null_element_unsupported():
    t = pa.struct([("indices", pa.list_(pa.uint32())), ("values", pa.list_(pa.float32()))])
    rows = [{"indices": [1, None], "values": [0.5, 0.25]}]
    image, _ = write(pa.array(rows, type=t))
    with pytest.raises(rust_fetch.UnsupportedLayout, match="null element"):
        rust_fetch.decode_sparse(image, COL)


def test_all_rows_empty():
    S = _harness_sparse()
    arr = sparse_array(np.random.default_rng(29), 500, empty_rows=range(500))
    image, table = write(arr)
    assert_packed_equal(S, harness_decode(S, image, COL), S.table_csr(table, COL))


def test_not_a_sparse_column():
    image, _ = write(pa.array([[1.0, 2.0]], pa.list_(pa.float32())))
    with pytest.raises(rust_fetch.UnsupportedLayout):
        rust_fetch.sparse_plan_from_image(image, COL)
    t = pa.struct([("indices", pa.list_(pa.int64())), ("values", pa.list_(pa.float32()))])
    image, _ = write(pa.array([{"indices": [1], "values": [1.0]}], type=t))
    with pytest.raises(rust_fetch.UnsupportedLayout, match="index type"):
        rust_fetch.sparse_plan_from_image(image, COL)


def test_buffers_checked():
    arr = sparse_array(np.random.default_rng(31), 100)
    image, _ = write(arr)
    plan = rust_fetch.sparse_plan_from_image(image, COL)
    ip = np.empty(plan.n_rows + 1, np.int64)
    ix = np.empty(plan.capacity, np.int32)
    v = np.empty(plan.capacity, np.float32)
    with pytest.raises(rust_fetch.InvalidData):
        rust_fetch.decode_sparse_into(plan, image, ip[:-1], ix.view(np.uint8), v.view(np.uint8))
    with pytest.raises(rust_fetch.InvalidData):
        rust_fetch.decode_sparse_into(plan, image, ip, ix[:-1].view(np.uint8), v.view(np.uint8))
    with pytest.raises(ValueError, match="overlap"):
        rust_fetch.decode_sparse_into(plan, image, ip, v.view(np.uint8), v.view(np.uint8))
    with pytest.raises(rust_fetch.InvalidData):  # image missing the column chunks
        rust_fetch.decode_sparse_into(plan, image[:100], ip, ix.view(np.uint8), v.view(np.uint8))


# ------------------------------------------------------ narrow index types (8 / 16 bits)
#
# Parquet stores them as 32-bit integers. A conforming writer keeps every value in range;
# a stored value outside it reads differently in pyarrow (cast to the narrow type) than
# its 32-bit pattern, so the decoder refuses it rather than pick one.

NARROW_STORED = [7, 11, 13]


def narrow_image(itype, stored=None):
    """(image, table) of one row with indices NARROW_STORED as ``itype``, the second index's
    stored 32-bit value replaced by ``stored`` (a byte patch of the PLAIN page)."""
    t = pa.struct([("indices", pa.list_(itype)), ("values", pa.list_(pa.float32()))])
    image, table = write(pa.array([{"indices": NARROW_STORED, "values": [1.0, 2.0, 3.0]}], type=t),
                         compression="none", use_dictionary=False, write_statistics=False)
    if stored is None:
        return image, table
    b = bytearray(image.tobytes())
    pat = np.array(NARROW_STORED, "<i4").tobytes()
    i = b.find(pat)
    assert i > 0 and b.find(pat, i + 1) < 0
    b[i + 4:i + 8] = np.array([stored], "<i4").tobytes()
    image = np.frombuffer(bytes(b), np.uint8)
    return image, pq.read_table(io.BytesIO(image.tobytes()))


NARROW_CASES = [  # (type, in-range edge values, out-of-range stored values)
    (pa.uint8(), [0, 255], [256, 427, -1]),
    (pa.uint16(), [0, 65535], [65536, -1]),
    (pa.int8(), [-128, 127], [128, -129, 2**31 - 1]),
    (pa.int16(), [-32768, 32767], [32768, -32769]),
]


@pytest.mark.parametrize("itype,ok,bad", NARROW_CASES)
def test_narrow_index_range(tmp_path, itype, ok, bad):
    nb = _novabf_io()
    c = rust_fetch.Client()
    for v in ok:
        image, table = narrow_image(itype, v)
        want = nb.sparse_to_coo_parts(table[COL])[1]
        got = rust_fetch.decode_sparse(image, COL)[1]
        assert got.astype(np.int64).tolist() == want.astype(np.int64).tolist() == [7, v, 13]
    for v in bad:
        image, table = narrow_image(itype, v)
        # pyarrow reads another number than the stored one
        assert table[COL].to_pylist()[0]["indices"][1] != v
        with pytest.raises(rust_fetch.UnsupportedLayout, match="does not fit"):
            rust_fetch.decode_sparse(image, COL)
        path = _to_file(tmp_path, image, f"bad{v}.parquet")
        for k in (1, 8):
            with pytest.raises(rust_fetch.UnsupportedLayout, match="does not fit"):
                rust_fetch.read_sparse(c, path, COL, chunks_in_flight=k)


# ------------------------------------------------- fetch + decode (Client.read_sparse_into)
#
# The pipelined read fetches each column chunk and decodes it as soon as it lands; it must
# give exactly the image decode's CSR (itself checked against the pyarrow paths above) for
# every number of chunks in flight and both output sizings.

def _to_file(tmp_path, image, name="f.parquet"):
    p = tmp_path / name
    p.write_bytes(image.tobytes())
    return str(p)


def assert_read_equals_image_decode(tmp_path, image, indptr_dtype="int64",
                                    chunks=(1, 2, 3, 8, 64)):
    path = _to_file(tmp_path, image)
    c = rust_fetch.Client(concurrency=8, part_size=1 << 16)
    for hist in (True, False):
        want = rust_fetch.decode_sparse(image, COL, 2, indptr_dtype,
                                        rust_fetch.sparse_plan_from_image(image, COL, hist))
        plan = c.sparse_plan(path, COL, use_histograms=hist)
        assert plan.url == path and plan.etag is not None
        assert plan.num_chunks == 2 * plan.num_row_groups
        assert plan.max_chunk_bytes == max([n for _, n in plan.spans] or [0])
        for k in chunks:
            got = rust_fetch.read_sparse(c, path, COL, chunks_in_flight=k,
                                         indptr_dtype=indptr_dtype, plan=plan)
            for a, b in zip(got[:3], want[:3]):
                assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), (hist, k)
            assert got[3:] == want[3:], (hist, k)
    return want


@pytest.mark.parametrize("page_version", ["1.0", "2.0"])
@pytest.mark.parametrize("compression", ["snappy", "none", "zstd"])
@pytest.mark.parametrize("dictionary", [True, False])
def test_read_matches_image_decode(tmp_path, page_version, compression, dictionary):
    rng = np.random.default_rng(hash((page_version, compression, dictionary)) % 2**32)
    arr = sparse_array(rng, 12_000, mean_nnz=15, empty_rows=range(0, 12_000, 211))
    image, table = write(arr, data_page_version=page_version, compression=compression,
                         use_dictionary=dictionary, row_group_size=2_500, data_page_size=8192)
    assert_read_equals_image_decode(tmp_path, image)
    # and the packed harness block from the fetched CSR equals table_csr's
    S = _harness_sparse()
    assert_packed_equal(S, harness_decode(S, image, COL), S.table_csr(table, COL))


def test_read_fineweb_shaped_one_row_group(tmp_path):
    """One large row group (two column chunks, decoded concurrently), dictionary-encoded
    indices whose values chunk falls back to PLAIN mid-way."""
    arr = sparse_array(np.random.default_rng(37), 60_000, mean_nnz=30)
    image, _ = write(arr, row_group_size=1_000_000)
    assert pq.ParquetFile(io.BytesIO(image.tobytes())).metadata.num_row_groups == 1
    assert_read_equals_image_decode(tmp_path, image, chunks=(1, 2, 8))


@pytest.mark.parametrize("vt", [pa.float16(), pa.float32()])
@pytest.mark.parametrize("it", [pa.uint32(), pa.int32(), pa.uint16()])
def test_read_value_and_index_types(tmp_path, it, vt):
    arr = sparse_array(np.random.default_rng(41), 4_000, vocab=60_000 if it != pa.uint16() else 600,
                       idx_type=it, val_type=vt)
    image, _ = write(arr, row_group_size=900)
    assert_read_equals_image_decode(tmp_path, image, indptr_dtype="int32", chunks=(1, 3, 64))


def test_read_nulls_and_empty_rows(tmp_path):
    arr = sparse_array(np.random.default_rng(43), 6_000, null_rows=[0, 2_999, 5_999],
                       null_lists=[7, 3_000], empty_rows=[1, 2, 4_000])
    image, _ = write(arr, row_group_size=1_000)
    want = assert_read_equals_image_decode(tmp_path, image)
    assert want[4:] == (3, 4)


def test_read_all_rows_empty_and_one_row(tmp_path):
    arr = sparse_array(np.random.default_rng(47), 300, empty_rows=range(300))
    image, _ = write(arr, row_group_size=100)
    assert assert_read_equals_image_decode(tmp_path, image)[3] == 0
    arr = sparse_array(np.random.default_rng(48), 1)
    image, _ = write(arr)
    assert_read_equals_image_decode(tmp_path, image)


def test_read_errors_match_the_image_decode(tmp_path):
    t = pa.struct([("indices", pa.list_(pa.uint32())), ("values", pa.list_(pa.float32()))])
    c = rust_fetch.Client()
    rows = [{"indices": [1, 2], "values": [0.5, 0.25]}, {"indices": [3, 4], "values": [1.0]}]
    image, _ = write(pa.array(rows * 50, type=t), row_group_size=30)
    path = _to_file(tmp_path, image, "len.parquet")
    for k in (1, 8):
        with pytest.raises(rust_fetch.InvalidData, match="row 1: .*differ in length"):
            rust_fetch.read_sparse(c, path, COL, chunks_in_flight=k)
    image, _ = write(pa.array([{"indices": [1, None], "values": [0.5, 0.25]}], type=t))
    with pytest.raises(rust_fetch.UnsupportedLayout, match="null element"):
        rust_fetch.read_sparse(c, _to_file(tmp_path, image, "nul.parquet"), COL)
    image, _ = write(pa.array([[1.0, 2.0]], pa.list_(pa.float32())))
    with pytest.raises(rust_fetch.UnsupportedLayout):
        c.sparse_plan(_to_file(tmp_path, image, "dense.parquet"), COL)
    with pytest.raises(FileNotFoundError):
        c.sparse_plan(str(tmp_path / "absent.parquet"), COL)


def test_read_buffers_checked(tmp_path):
    image, _ = write(sparse_array(np.random.default_rng(53), 100))
    path = _to_file(tmp_path, image)
    c = rust_fetch.Client()
    plan = c.sparse_plan(path, COL)
    ip = np.empty(plan.n_rows + 1, np.int64)
    ix = np.empty(plan.capacity, np.int32)
    v = np.empty(plan.capacity, np.float32)
    with pytest.raises(rust_fetch.InvalidData):
        c.read_sparse_into(plan, ip[:-1], ix.view(np.uint8), v.view(np.uint8))
    with pytest.raises(rust_fetch.InvalidData):
        c.read_sparse_into(plan, ip, ix.view(np.uint8), v[:-1].view(np.uint8))
    with pytest.raises(ValueError, match="overlap"):
        c.read_sparse_into(plan, ip, v.view(np.uint8), v.view(np.uint8))
    with pytest.raises(ValueError, match="no url"):   # an image plan names no object
        c.read_sparse_into(rust_fetch.sparse_plan_from_image(image, COL), ip,
                           ix.view(np.uint8), v.view(np.uint8))
    with pytest.raises(ValueError, match="read-only"):
        c.read_sparse_into(plan, ip, np.frombuffer(bytes(ix.nbytes), np.uint8),
                           v.view(np.uint8))


def test_read_pinned_to_the_planned_version(tmp_path):
    """A file rewritten between plan and read is refused (UnsupportedLayout: callers fall
    back to pyarrow, which reads the current version), never stitched together."""
    image, _ = write(sparse_array(np.random.default_rng(59), 3_000), row_group_size=500)
    path = _to_file(tmp_path, image)
    c = rust_fetch.Client()
    plan = c.sparse_plan(path, COL)
    import time
    time.sleep(0.01)
    other, _ = write(sparse_array(np.random.default_rng(60), 3_000), row_group_size=500)
    _to_file(tmp_path, other)
    with pytest.raises(rust_fetch.UnsupportedLayout, match="changed"):
        rust_fetch.read_sparse(c, path, COL, plan=plan)
    with pytest.raises(rust_fetch.UnsupportedLayout, match="changed|expected"):
        c.sparse_plan(path, COL, size=len(image) + 1)


def test_read_staging_reused_and_capped(tmp_path):
    """Chunks stage through the client's pool: after a read the pool holds at most its cap,
    and a second read of the same file (reusing those buffers) is identical."""
    image, _ = write(sparse_array(np.random.default_rng(61), 8_000), row_group_size=1_000)
    path = _to_file(tmp_path, image)
    c = rust_fetch.Client(staging_pool_bytes=1 << 20)
    a = rust_fetch.read_sparse(c, path, COL, chunks_in_flight=4)
    n, held = c.staging_retained()
    assert n >= 1 and held <= 1 << 20
    b = rust_fetch.read_sparse(c, path, COL, chunks_in_flight=4)
    assert all(x.tobytes() == y.tobytes() for x, y in zip(a[:3], b[:3]))
