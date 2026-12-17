"""A Client keeps the staging buffers `read_dense_into` downloads column
chunks into, and reuses them for later reads (`staging_pool_bytes` caps
what it keeps). These check that a reused buffer never leaks an earlier
read's bytes into a later output: reads of different sizes, codecs and
layouts in a row on one client, a failed read followed by more reads,
many threads at once, and the cap.

Each output is compared byte for byte with pyarrow's decode. A build with
the crate's `pool-poison` feature hands out every buffer filled with 0xAA,
which makes any read of bytes not fetched for the current chunk loud; these
tests pass on both builds.
"""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import rust_fetch
from rust_fetch import UnsupportedLayout, read_dense


def _write(path, n, dim, seed, dtype=np.float32, **kw):
    v = np.random.default_rng(seed).standard_normal((n, dim)).astype(dtype)
    vt = pa.float16() if dtype == np.float16 else pa.float32()
    col = pa.ListArray.from_arrays(pa.array(np.arange(0, n * dim + 1, dim, dtype=np.int32)),
                                   pa.array(v.reshape(-1), type=vt))
    pq.write_table(pa.table({"id": np.arange(n), "e": col}), path, **kw)
    return str(path)


def _reference(path):
    col = pq.read_table(path, columns=["e"])["e"].combine_chunks()
    return col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1)


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """Files of very different chunk sizes and layouts, with their references."""
    d = tmp_path_factory.mktemp("pool")
    specs = [
        ("big", 4000, 128, {"compression": "snappy"}),
        ("small", 300, 128, {"compression": "snappy"}),
        ("tiny", 3, 7, {"compression": "none"}),
        ("zstd_rgs", 2500, 64, {"compression": "zstd", "row_group_size": 400}),
        ("dict", 1500, 32, {"compression": "snappy", "use_dictionary": True}),
        ("half", 3000, 96, {"compression": "gzip"}),
        ("bigger", 5000, 160, {"compression": "none", "row_group_size": 5000}),
        ("v2", 800, 128, {"compression": "lz4", "data_page_version": "2.0"}),
    ]
    out = []
    for i, (name, n, dim, kw) in enumerate(specs):
        dtype = np.float16 if name == "half" else np.float32
        p = _write(d / f"{name}.parquet", n, dim, i, dtype, **kw)
        out.append((p, _reference(p)))
    return out


def _check(client, path, ref):
    got = read_dense(client, path, "e")
    assert got.dtype == ref.dtype and got.shape == ref.shape
    assert got.tobytes() == ref.tobytes(), path


def test_reads_in_a_row_on_one_client_are_byte_identical(corpus):
    c = rust_fetch.Client(concurrency=8, part_size=1 << 16)
    for _ in range(3):
        for path, ref in corpus:
            _check(c, path, ref)
        for path, ref in reversed(corpus):
            _check(c, path, ref)
    n, held = c.staging_retained()
    assert n >= 1 and 0 < held <= c.staging_pool_bytes


def test_failed_read_then_reuse(corpus, tmp_path):
    c = rust_fetch.Client(concurrency=8, part_size=1 << 16)
    src, ref = corpus[0]
    # A copy has the same chunk layout, so the buffer a failed read gets
    # back already holds bytes that would decode to the right answer:
    # the read must still fail, never decode them.
    dup = str(tmp_path / "dup.parquet")
    shutil.copy(src, dup)
    _check(c, src, ref)
    plan = c.dense_plan(dup, "e")
    with open(dup, "r+b") as f:
        f.truncate(plan.column_bytes // 2)
    out = np.empty((plan.n_rows, plan.dim), np.dtype(plan.dtype))
    with pytest.raises(UnsupportedLayout, match="changed"):
        c.read_dense_into(plan, out.reshape(-1).view(np.uint8))
    for path, r in corpus:
        _check(c, path, r)
    # A corrupt chunk (decode error, after a complete fetch) then reuse.
    bad = str(tmp_path / "bad.parquet")
    shutil.copy(src, bad)
    data = bytearray(open(bad, "rb").read())
    start = int(pq.ParquetFile(bad).metadata.row_group(0).column(1).data_page_offset)
    data[start:start + 64] = b"\xff" * 64
    open(bad, "wb").write(bytes(data))
    with pytest.raises((rust_fetch.CorruptParquet, UnsupportedLayout)):
        read_dense(c, bad, "e")
    for path, r in corpus:
        _check(c, path, r)


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-0 file anyway")
def test_transport_error_then_reuse(corpus, tmp_path):
    # The object version is unchanged (same ETag) but its chunk cannot be
    # read: a plain transport error, which must be raised as such -- not a
    # decode of what the reused buffer held from the identical earlier file.
    c = rust_fetch.Client(concurrency=8, part_size=1 << 16, retries=0)
    src, ref = corpus[0]
    dup = str(tmp_path / "dup.parquet")
    shutil.copy(src, dup)
    _check(c, src, ref)
    plan = c.dense_plan(dup, "e")
    os.chmod(dup, 0)
    try:
        out = np.zeros((plan.n_rows, plan.dim), np.dtype(plan.dtype))
        with pytest.raises(OSError) as ei:
            c.read_dense_into(plan, out.reshape(-1).view(np.uint8))
        assert type(ei.value) is OSError, ei.value  # not CorruptParquet / cancelled
        assert "ermission" in str(ei.value), ei.value
    finally:
        os.chmod(dup, 0o644)
    for path, r in corpus:
        _check(c, path, r)


def test_concurrent_reads_on_one_client(corpus):
    for cap in (1 << 30, 3 << 20, 0):
        c = rust_fetch.Client(concurrency=16, part_size=1 << 16, staging_pool_bytes=cap)

        def job(i):
            path, ref = corpus[(i * 5) % len(corpus)]
            _check(c, path, ref)

        with ThreadPoolExecutor(16) as ex:
            list(ex.map(job, range(160)))
        assert c.staging_retained()[1] <= cap


def test_pool_cap_is_honoured(corpus):
    path, ref = corpus[0]  # one row group: one staging buffer per read
    chunk = rust_fetch.Client().dense_plan(path, "e").column_bytes
    for cap, kept in [(0, 0), (chunk - 1, 0), (chunk, 1), (1 << 30, 1)]:
        c = rust_fetch.Client(staging_pool_bytes=cap)
        assert c.staging_pool_bytes == cap
        for _ in range(3):
            _check(c, path, ref)
        n, held = c.staging_retained()
        assert n == kept and held <= cap, (cap, n, held)
    assert rust_fetch.Client().staging_pool_bytes == 1 << 30
