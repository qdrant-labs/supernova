"""Native multivector decode (`rust_fetch.multivector_plan` / `decode_multivector_into`, and
`Client.multivector_plan` / `read_multivector_into`) vs the pyarrow paths it replaces:
nova-bf's `multivector_to_ragged` (offsets + float32 token matrix) and the benchmark
harness's `table_ragged` (packed block, tokens in the stored dtype).

Every case is decoded from a file image (1, 2 and 8 threads) and through a Client (the
pipelined read of a local file) and must give the same bytes. Layouts and data the decoder
does not reproduce must be refused (UnsupportedLayout / CorruptParquet), never decoded
differently."""
import io
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import rust_fetch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
COL = "mv"
PUBMED_COL = "bge_m3_multivector_embedding"


def _novabf_io():
    path = os.path.join(_REPO, "python", "nova-bf", "src")
    if path not in sys.path:
        sys.path.insert(0, path)
    return pytest.importorskip("nova_bf.io")


def _harness_mv():
    path = os.path.join(_REPO, "benchmarks")
    if path not in sys.path:
        sys.path.insert(0, path)
    return pytest.importorskip("bench.data.formats.multivector")


# ------------------------------------------------------------------ data

def mv_table(rng, n, dim=8, vt=pa.float32(), mean_tok=5, nulls=(), empties=(), one_token=False,
             big=(), outer=pa.list_, inner=pa.list_, nullable=(True, True, True), extra=None):
    """A `list<list<vt>>` column of `n` documents (`nulls` / `empties`: rows that are null /
    empty; `big`: rows with many tokens)."""
    np_t = np.float16 if vt == pa.float16() else np.float32
    docs = []
    for i in range(n):
        if i in nulls:
            docs.append(None)
        elif i in empties:
            docs.append([])
        else:
            t = 1 if one_token else (400 if i in big else int(rng.integers(1, 2 * mean_tok)))
            docs.append(rng.standard_normal((t, dim)).astype(np_t))
    vf = pa.field("element", vt, nullable=nullable[2])
    it = pa.list_(vf, dim) if inner == "fixed" else inner(vf)
    tf = pa.field("element", it, nullable=nullable[1])
    typ = outer(tf)
    arr = pa.array([None if d is None else [list(t) for t in d] for d in docs], typ)
    cols = {COL: arr}
    if extra:
        cols.update(extra)
    schema = pa.schema([pa.field(COL, typ, nullable=nullable[0])]
                       + [pa.field(k, v.type) for k, v in (extra or {}).items()])
    return pa.Table.from_arrays(list(cols.values()), schema=schema)


def write(tmp_path, table, name="a.parquet", **kw):
    path = str(tmp_path / name)
    pq.write_table(table, path, **kw)
    return path


# ------------------------------------------------------------------ decoders

def ref_ragged(path, column=COL):
    nio = _novabf_io()
    return nio.multivector_to_ragged(pq.read_table(path, columns=[column])[column])


def image_of(path):
    return np.fromfile(path, dtype=np.uint8)


def native_image(path, threads, column=COL, widen=True):
    o, f, _, _ = rust_fetch.decode_multivector(image_of(path), column, threads=threads,
                                               widen=widen)
    return o, f


def native_client(path, column=COL, widen=True, decode_threads=4, chunks=8):
    c = rust_fetch.Client(decode_threads=decode_threads)
    o, f, _, _ = rust_fetch.read_multivector(c, path, column, chunks_in_flight=chunks,
                                             widen=widen)
    return o, f


def same(a, b):
    (oa, fa), (ob, fb) = a, b
    assert oa.dtype == ob.dtype == np.int64
    assert np.array_equal(oa, ob)
    assert fa.dtype == fb.dtype and fa.shape == fb.shape
    assert fa.flags.c_contiguous and fb.flags.c_contiguous
    assert fa.tobytes() == fb.tobytes()


def check_all(path, column=COL):
    ref = ref_ragged(path, column)
    for th in (1, 2, 8):
        same(native_image(path, th, column), ref)
    same(native_client(path, column), ref)
    same(native_client(path, column, decode_threads=1, chunks=1), ref)
    return ref


def harness_block(path, column=COL, widen=False, list_size=None):
    M = _harness_mv()
    c = rust_fetch.Client(decode_threads=4)
    plan = c.multivector_plan(path, column)

    def read_into(offsets, values, w):
        return c.read_multivector_into(plan, offsets, values, 8, w)
    return M.native_ragged(read_into, plan, column, None, widen, list_size)


def same_block(a, b):
    M = _harness_mv()
    assert M.header_fields(a) == M.header_fields(b)
    ra, rb = M.unpack(a), M.unpack(b)
    assert np.array_equal(ra.offsets, rb.offsets)
    assert ra.tokens.dtype == rb.tokens.dtype and ra.tokens.tobytes() == rb.tokens.tobytes()
    assert a.nbytes == b.nbytes


# ------------------------------------------------------------------ the matrix

WRITERS = {
    "default": {},
    "uncompressed": dict(compression="none"),
    "zstd": dict(compression="zstd"),
    "gzip": dict(compression="gzip"),
    "lz4": dict(compression="lz4"),
    "v2": dict(data_page_version="2.0"),
    "v2_none": dict(data_page_version="2.0", compression="none"),
    "v2_zstd_tiny": dict(data_page_version="2.0", compression="zstd", data_page_size=1000),
    "no_dict": dict(use_dictionary=False),
    "dict_overflows": dict(dictionary_pagesize_limit=512),
    "tiny_pages": dict(data_page_size=600),
    "tiny_batches": dict(data_page_size=2000, write_batch_size=7),
    "huge_pages": dict(data_page_size=1 << 30),
    "row_groups": dict(row_group_size=37, data_page_size=1500),
}
DOCS = {
    "full": dict(),
    "nulls": dict(nulls={0, 7, 50, 199}),
    "empties": dict(empties={3, 4, 199}),
    "both": dict(nulls={0, 9, 10, 11, 12}, empties={1, 13, 14, 15, 198, 199}),
    "page_of_missing": dict(nulls=set(range(40, 120, 2)), empties=set(range(41, 121, 2))),
    "big_doc": dict(big={5, 100}),
    "one_token": dict(one_token=True),
}


@pytest.mark.parametrize("writer", sorted(WRITERS))
@pytest.mark.parametrize("vt", ["f32", "f16"])
def test_writer_matrix(tmp_path, writer, vt):
    rng = np.random.default_rng(len(writer))
    t = mv_table(rng, 200, dim=8, vt=pa.float16() if vt == "f16" else pa.float32(),
                 nulls={2, 3}, empties={150})
    check_all(write(tmp_path, t, **WRITERS[writer]))


@pytest.mark.parametrize("docs", sorted(DOCS))
@pytest.mark.parametrize("writer", ["default", "tiny_pages", "v2", "row_groups"])
def test_document_matrix(tmp_path, docs, writer):
    rng = np.random.default_rng(len(docs) * 7 + len(writer))
    t = mv_table(rng, 200, dim=4, **DOCS[docs])
    check_all(write(tmp_path, t, **WRITERS[writer]))


@pytest.mark.parametrize("dim", [1, 3, 128])
@pytest.mark.parametrize("vt", ["f32", "f16"])
def test_dims(tmp_path, dim, vt):
    rng = np.random.default_rng(dim)
    t = mv_table(rng, 120, dim=dim, vt=pa.float16() if vt == "f16" else pa.float32(),
                 nulls={5}, empties={6})
    for w in ("default", "tiny_pages", "no_dict"):
        check_all(write(tmp_path, t, name=f"{w}.parquet", **WRITERS[w]))


@pytest.mark.parametrize("which", ["all_null", "all_empty", "first_last_missing"])
def test_missing_everywhere(tmp_path, which):
    n = 50
    kw = {"all_null": dict(nulls=set(range(n))), "all_empty": dict(empties=set(range(n))),
          "first_last_missing": dict(nulls={0}, empties={n - 1})}[which]
    t = mv_table(np.random.default_rng(1), n, **kw)
    for w in ("default", "row_groups", "v2"):
        ref = check_all(write(tmp_path, t, name=f"{w}.parquet", **WRITERS[w]))
        if which != "first_last_missing":
            assert ref[1].shape == (0, 0)


@pytest.mark.parametrize("nullable", [(False, True, True), (True, False, True),
                                      (True, True, False), (False, False, False)])
def test_required_levels(tmp_path, nullable):
    t = mv_table(np.random.default_rng(2), 150, empties={4}, nullable=nullable)
    for w in ("default", "tiny_pages", "v2"):
        check_all(write(tmp_path, t, name=f"{w}.parquet", **WRITERS[w]))


@pytest.mark.parametrize("outer,inner", [(pa.large_list, pa.list_), (pa.list_, pa.large_list),
                                         (pa.large_list, pa.large_list)])
def test_large_lists(tmp_path, outer, inner):
    t = mv_table(np.random.default_rng(3), 100, outer=outer, inner=inner, nulls={1})
    check_all(write(tmp_path, t))


def test_zero_row_file_and_zero_row_groups(tmp_path):
    t = mv_table(np.random.default_rng(4), 60, nulls={3})
    empty = t.slice(0, 0)
    path = str(tmp_path / "z.parquet")
    with pq.ParquetWriter(path, t.schema) as w:
        w.write_table(empty)
        w.write_table(t.slice(0, 30))
        w.write_table(empty)
        w.write_table(t.slice(30))
    assert pq.ParquetFile(path).metadata.num_row_groups >= 3
    check_all(path)
    path0 = write(tmp_path, empty, name="zero.parquet")
    plan = rust_fetch.multivector_plan_from_image(image_of(path0), COL)
    assert plan.n_rows == 0 and plan.value_bound == 0
    o, f, _, _ = rust_fetch.decode_multivector(image_of(path0), COL)
    assert o.tolist() == [0] and f.shape == (0, 0)


def test_other_columns_around_and_row_alignment(tmp_path):
    rng = np.random.default_rng(5)
    n = 300
    extra = {"id": pa.array(np.arange(n)), "text": pa.array([f"doc {i}" * 30 for i in range(n)])}
    t = mv_table(rng, n, nulls={10}, empties={11}, extra=extra)
    path = write(tmp_path, t, row_group_size=64, data_page_size=4000)
    o, f = check_all(path)
    assert len(o) - 1 == pq.read_table(path, columns=["id"]).num_rows
    c = rust_fetch.Client()
    plan = c.multivector_plan(path, COL)
    md = pq.read_metadata(path)
    mv_bytes = sum(md.row_group(i).column(0).total_compressed_size
                   for i in range(md.num_row_groups))
    assert plan.column_bytes == mv_bytes and plan.num_chunks == md.num_row_groups


def test_randomised_combinations(tmp_path):
    rng = np.random.default_rng(99)
    for i in range(12):
        n = int(rng.integers(1, 400))
        vt = [pa.float32(), pa.float16()][int(rng.integers(2))]
        nulls = set(rng.choice(n, int(rng.integers(0, max(1, n // 5))), replace=False).tolist())
        empties = set(rng.choice(n, int(rng.integers(0, max(1, n // 5))), replace=False).tolist())
        t = mv_table(rng, n, dim=int(rng.integers(1, 40)), vt=vt, nulls=nulls,
                     empties=empties - nulls)
        kw = dict(compression=["snappy", "none", "zstd", "lz4", "gzip"][int(rng.integers(5))],
                  data_page_version=["1.0", "2.0"][int(rng.integers(2))],
                  data_page_size=int(rng.integers(200, 50_000)),
                  use_dictionary=bool(rng.integers(2)),
                  row_group_size=int(rng.integers(1, 500)))
        check_all(write(tmp_path, t, name=f"r{i}.parquet", **kw))


def test_stored_dtype_without_widen(tmp_path):
    """widen=False keeps float16 bits as stored (the harness's block dtype)."""
    t = mv_table(np.random.default_rng(6), 80, vt=pa.float16(), nulls={1})
    path = write(tmp_path, t, data_page_size=1000)
    col = pq.read_table(path)[COL].combine_chunks()
    want = col.values.values.to_numpy()
    for th in (1, 4):
        o, f = native_image(path, th, widen=False)
        assert f.dtype == np.float16 and f.reshape(-1).tobytes() == want.tobytes()
    o, f = native_client(path, widen=False)
    assert f.dtype == np.float16 and f.reshape(-1).tobytes() == want.tobytes()


def test_f16_widening_exhaustive(tmp_path):
    """Every float16 bit pattern widens to numpy's float32 (NaNs stay NaN)."""
    bits = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    docs = pa.array([[list(bits[i:i + 64]) for i in range(j, j + 1024, 64)]
                     for j in range(0, 1 << 16, 1024)],
                    pa.list_(pa.list_(pa.float16())))
    path = write(tmp_path, pa.table({COL: docs}), use_dictionary=False)
    o, f = native_image(path, 4)
    want = bits.astype(np.float32)
    got = f.reshape(-1)
    nan = np.isnan(want)
    assert np.array_equal(np.isnan(got), nan)
    assert got[~nan].tobytes() == want[~nan].tobytes()


# ------------------------------------------------------------------ harness parity

@pytest.mark.parametrize("vt", ["f32", "f16"])
@pytest.mark.parametrize("writer", ["default", "row_groups", "v2"])
def test_harness_block_identical(tmp_path, vt, writer):
    M = _harness_mv()
    vtype = pa.float16() if vt == "f16" else pa.float32()
    t = mv_table(np.random.default_rng(7), 150, vt=vtype, nulls={4}, empties={8})
    path = write(tmp_path, t, **WRITERS[writer])
    same_block(harness_block(path), M.table_ragged(pq.read_table(path), COL))
    # widened in the decode == the arrow block widened on the host
    want = M.widen_packed(M.table_ragged(pq.read_table(path), COL), np.float32)
    same_block(harness_block(path, widen=vt == "f16"), want)


def test_harness_accepts_fixed_size_list_tokens(tmp_path):
    M = _harness_mv()
    t = mv_table(np.random.default_rng(8), 90, dim=6, inner="fixed", nulls={3})
    path = write(tmp_path, t)
    same_block(harness_block(path, list_size=6), M.table_ragged(pq.read_table(path), COL))
    with pytest.raises(ValueError, match="fixed_size_list"):
        harness_block(path, list_size=5)


# ------------------------------------------------------------------ refusals

def refused(path, column=COL):
    """The decoder refuses `path` both from the plan / image and through a Client."""
    with pytest.raises((rust_fetch.UnsupportedLayout, rust_fetch.CorruptParquet)):
        native_image(path, 2, column)
    with pytest.raises((rust_fetch.UnsupportedLayout, rust_fetch.CorruptParquet)):
        native_client(path, column)


def _raw(path, docs, typ, **kw):
    pq.write_table(pa.table({COL: pa.array(docs, typ)}), path, **kw)
    return path


LL = pa.list_(pa.list_(pa.float32()))


@pytest.mark.parametrize("kind", ["null_token", "empty_token", "null_value", "widths_divisible",
                                  "widths_not_divisible", "zero_width", "float64",
                                  "byte_stream_split", "struct", "flat_list"])
def test_refused(tmp_path, kind):
    p = str(tmp_path / f"{kind}.parquet")
    ok = [[1.0, 2.0], [3.0, 4.0]]
    if kind == "null_token":
        _raw(p, [ok, [[1.0, 2.0], None]], LL)
    elif kind == "empty_token":
        _raw(p, [ok, [[1.0, 2.0], []]], LL)
    elif kind == "null_value":
        _raw(p, [ok, [[1.0, None]]], LL)
    elif kind == "widths_divisible":      # 2 + 1 + 3 = 3 tokens x 2
        _raw(p, [[[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]], LL)
    elif kind == "widths_not_divisible":
        _raw(p, [[[1.0, 2.0], [3.0, 4.0, 5.0]]], LL)
    elif kind == "zero_width":
        _raw(p, [[[], []], [[]]], LL)
    elif kind == "float64":
        _raw(p, [ok], pa.list_(pa.list_(pa.float64())))
    elif kind == "byte_stream_split":
        _raw(p, [ok] * 20, LL, use_dictionary=False,
             column_encoding={f"{COL}.list.element.list.element": "BYTE_STREAM_SPLIT"})
    elif kind == "struct":
        pq.write_table(pa.table({COL: pa.array([{"a": 1.0}], pa.struct([("a", pa.float32())]))}), p)
    elif kind == "flat_list":
        _raw(p, [[1.0, 2.0]], pa.list_(pa.float32()))
    refused(p)


def test_statistics_off(tmp_path):
    """Without page statistics a page's null count is unknown: a file with missing
    documents is refused, one without decodes."""
    t = mv_table(np.random.default_rng(9), 100, nulls={4})
    refused(write(tmp_path, t, name="m.parquet", write_statistics=False))
    t = mv_table(np.random.default_rng(9), 100)
    check_all(write(tmp_path, t, name="f.parquet", write_statistics=False))


def test_object_changed_after_plan(tmp_path):
    t = mv_table(np.random.default_rng(10), 50)
    path = write(tmp_path, t)
    c = rust_fetch.Client()
    plan = c.multivector_plan(path, COL)
    write(tmp_path, mv_table(np.random.default_rng(11), 70))
    o = np.empty(plan.n_rows + 1, np.int64)
    v = np.empty(plan.value_bound, np.float32)
    with pytest.raises((rust_fetch.UnsupportedLayout, OSError)):
        c.read_multivector_into(plan, o, v.view(np.uint8))


def test_buffers_checked(tmp_path):
    t = mv_table(np.random.default_rng(12), 30)
    path = write(tmp_path, t)
    img = image_of(path)
    plan = rust_fetch.multivector_plan_from_image(img, COL)
    o = np.empty(plan.n_rows + 1, np.int64)
    with pytest.raises(rust_fetch.InvalidData):
        rust_fetch.decode_multivector_into(plan, img, o, np.empty(plan.value_bound * 4 - 1,
                                                                    np.uint8))
    with pytest.raises(rust_fetch.InvalidData):
        rust_fetch.decode_multivector_into(plan, img, o[:-1],
                                           np.empty(plan.value_bound * 4, np.uint8))
    # widen needs 4 bytes a value even for float16
    t = mv_table(np.random.default_rng(12), 30, vt=pa.float16())
    path = write(tmp_path, t, name="h.parquet")
    img = image_of(path)
    plan = rust_fetch.multivector_plan_from_image(img, COL)
    with pytest.raises(rust_fetch.InvalidData):
        rust_fetch.decode_multivector_into(plan, img, o, np.empty(plan.value_bound * 2,
                                                                    np.uint8), widen=True)


def test_concurrent_reads_on_one_client(tmp_path):
    """Many reads at once on one client: every result right, permits back to idle."""
    import concurrent.futures as cf
    paths, refs = [], []
    for i in range(6):
        t = mv_table(np.random.default_rng(20 + i), 300, dim=16, nulls={i})
        paths.append(write(tmp_path, t, name=f"c{i}.parquet", data_page_size=2000,
                           row_group_size=[300, 70][i % 2]))
        refs.append(ref_ragged(paths[-1]))
    for dt in (1, 2, 8):
        c = rust_fetch.Client(decode_threads=dt)
        with cf.ThreadPoolExecutor(6) as ex:
            got = list(ex.map(lambda p: rust_fetch.read_multivector(c, p, COL, widen=True)[:2],
                              paths * 2))
        for g, r in zip(got, refs * 2):
            same(g, r)
        st = c.decode_stats()
        assert st["mv_pages"] > 0 and st["peak_page_decodes"] <= dt


# ------------------------------------------------------------------ a PubMed-MV-shaped file

PUBMED_ROWS = 40


@pytest.fixture(scope="module")
def pubmed_like(tmp_path_factory):
    """A small file laid out like a PubMed-MV corpus file: pyarrow's default writer (snappy,
    dictionary encoding that falls back to plain), one row group, the bge-m3 multivector column
    (nullable `list<list<float32>>`, 1024 dims, ragged token counts) among other columns."""
    rng = np.random.default_rng(7)
    dim = 1024
    docs = [rng.standard_normal((int(rng.integers(8, 41)), dim)).astype(np.float32)
            for _ in range(PUBMED_ROWS)]
    mv = pa.array([[list(tok) for tok in d] for d in docs],
                  pa.list_(pa.list_(pa.float32())))
    dense = pa.array([rng.standard_normal(dim).astype(np.float32) for _ in range(PUBMED_ROWS)],
                     pa.list_(pa.float32()))
    table = pa.table({"id": pa.array([f"doc{i}" for i in range(PUBMED_ROWS)]),
                      "content": pa.array(["text"] * PUBMED_ROWS),
                      "bge_m3_dense_embedding": dense,
                      PUBMED_COL: mv})
    path = str(tmp_path_factory.mktemp("pubmed") / "shard.parquet")
    pq.write_table(table, path, compression="snappy")
    return path


def test_pubmed_like_row_subset(tmp_path, pubmed_like):
    """The first rows of a PubMed-MV-shaped file, rewritten the same way (snappy, one row
    group), and the whole file's plan."""
    pf = pq.ParquetFile(pubmed_like)
    batch = next(pf.iter_batches(batch_size=15, columns=[PUBMED_COL]))
    path = write(tmp_path, pa.Table.from_batches([batch]), compression="snappy")
    check_all(path, PUBMED_COL)
    plan = rust_fetch.Client().multivector_plan(pubmed_like, PUBMED_COL)
    assert (plan.n_rows, plan.value_dtype, plan.num_chunks) == (PUBMED_ROWS, "float32", 1)


def test_pubmed_like_whole(pubmed_like):
    ref = ref_ragged(pubmed_like, PUBMED_COL)
    same(native_client(pubmed_like, PUBMED_COL, decode_threads=8), ref)
