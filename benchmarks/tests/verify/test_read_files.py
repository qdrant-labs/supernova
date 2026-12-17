"""exact.py's file-level read parallelism: single-row-group files are rescored READ_FILES at a
time and prefetched by the scan; the parallel row-group rule looks only at the read column."""

import numpy as np
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

from bench.verify import exact as X


def _corpus(tmp_path, n_files, rows, d=8, one_group=True, seed=0):
    rng = np.random.default_rng(seed)
    paths, off = [], [0]
    for i in range(n_files):
        x = rng.standard_normal((rows, d)).astype(np.float32)
        t = pa.table({"text": pa.array(["x" * 2000] * rows),          # a wide column never read
                      "v": pa.array(list(x), pa.list_(pa.float32()))})
        p = str(tmp_path / f"part-{i:02d}.parquet")
        pq.write_table(t, p, row_group_size=rows if one_group else max(1, rows // 3))
        paths.append(p)
        off.append(off[-1] + rows)
    return X.Corpus(pafs.LocalFileSystem(), paths, off)


def test_column_bytes_counts_only_the_read_column(tmp_path):
    c = _corpus(tmp_path, 1, 50)
    md = pq.read_metadata(c.paths[0])
    v = X.column_bytes(md, 0, "v")
    assert 0 < v < md.row_group(0).total_byte_size                  # the text column is excluded
    assert X.column_bytes(md, 0, "v") + X.column_bytes(md, 0, "text") == md.row_group(0).total_byte_size


@pytest.mark.parametrize("one_group", [True, False])
def test_pairs_read_several_files_at_once_with_the_same_scores(tmp_path, monkeypatch, one_group):
    c = _corpus(tmp_path, 7, 40, one_group=one_group)
    q = np.random.default_rng(1).standard_normal((5, 8))
    sc = X.Dense(q, "cosine", "v")
    rng = np.random.default_rng(2)
    qs = rng.integers(0, 5, 300)
    gs = rng.integers(0, c.rows, 300)
    e1, a1 = X.score_pairs(sc, c, qs, gs)
    monkeypatch.setattr(X, "READ_FILES", 1)                         # one file at a time
    e2, a2 = X.score_pairs(sc, c, qs, gs)
    assert np.array_equal(e1, e2) and np.array_equal(a1, a2)


@pytest.mark.parametrize("one_group", [True, False])
def test_the_scan_prefetch_gives_the_same_reference(tmp_path, monkeypatch, one_group):
    c = _corpus(tmp_path, 9, 60, one_group=one_group)
    q = np.random.default_rng(3).standard_normal((6, 8))
    monkeypatch.setenv("BENCH_CHECK_DEVICE", "cpu")
    r1 = X.build_reference(X.Dense(q, "ip", "v"), c, 7)
    assert not X._PREFETCH                                           # nothing left behind
    monkeypatch.setattr(X, "READ_FILES", 1)
    monkeypatch.setattr(X, "prefetch_files", _no_prefetch)
    r2 = X.build_reference(X.Dense(q, "ip", "v"), c, 7)
    for k in ("D", "I", "N", "P", "PI"):
        assert np.array_equal(r1[k], r2[k], equal_nan=(k == "N")), k


import contextlib  # noqa: E402


@contextlib.contextmanager
def _no_prefetch(corpus, vcol):
    yield lambda f: None


def _pools(monkeypatch):
    """Record the worker counts of every thread pool score_pairs opens."""
    import concurrent.futures as cf
    pools, real = [], cf.ThreadPoolExecutor
    monkeypatch.setattr(cf, "ThreadPoolExecutor", lambda *a, **k: pools.append(a[0] if a else k.get("max_workers")) or real(*a, **k))
    return pools


def test_the_large_file_pool_fits_the_copy_dir(tmp_path, monkeypatch):
    """No more large files at once than the copy dir has room for (two copies' worth each), at
    least one."""
    import shutil
    c = _corpus(tmp_path, 6, 30)
    monkeypatch.setattr(X, "BIG_GROUP_BYTES", 1)
    monkeypatch.setattr(X, "LARGE_FILES", 4)
    size = max(c.fs.get_file_info(p).size for p in c.paths)
    sc = X.Dense(np.random.default_rng(1).standard_normal((3, 8)), "ip", "v")
    for room, want in ((5 * size, 2), (size, 1)):
        monkeypatch.setattr(shutil, "disk_usage", lambda p, r=room: shutil._ntuple_diskusage(10 * r, 0, r))
        pools = _pools(monkeypatch)
        X.score_pairs(sc, c, np.zeros(20, np.int64), np.arange(20) * 9)
        assert pools == [want], (room, pools)


def test_needed_rows_stop_at_the_last_one_with_the_same_values(tmp_path, monkeypatch):
    """needed_arrays stops streaming after its last needed row: the same pieces as reading on."""
    c = _corpus(tmp_path, 1, 200)
    monkeypatch.setattr(X, "STREAM_BATCH_BYTES", 8 * 4 * 7)       # 7-row batches
    sc = X.Dense(np.random.default_rng(1).standard_normal((3, 8)), "ip", "v")
    local = np.array([3, 4, 50, 51, 52, 90])
    seen = []
    real = X.stream_batches

    def counting(*a, **k):
        for b in real(*a, **k):
            seen.append(b.num_rows)
            yield b
    monkeypatch.setattr(X, "stream_batches", counting)
    got = X.needed_rows(sc, c.paths[0], c.fs, local)
    want = pq.read_table(c.paths[0], columns=["v"]).column("v").combine_chunks()
    import pyarrow as pa
    want = sc.batch_rows(want.take(pa.array(local)), c.paths[0])
    assert np.array_equal(got, want)
    assert sum(seen) < 200 and sum(seen) >= 91                     # stopped after row 90


def test_the_large_file_pool_fits_half_the_available_memory(tmp_path, monkeypatch):
    """No more large files at once than half the available memory holds (each: its needed
    rows at PAIR_ROW_COPIES of their stored bytes, plus its copy's GETs in flight), at least one."""
    c = _corpus(tmp_path, 6, 30)
    monkeypatch.setattr(X, "BIG_GROUP_BYTES", 1)
    monkeypatch.setattr(X, "LARGE_FILES", 4)
    sc = X.Dense(np.random.default_rng(1).standard_normal((3, 8)), "ip", "v")
    gids = np.arange(20) * 9
    gets = X.COPY_PART_BYTES * X.COPY_GETS        # a file's copy GETs in flight (its rows are tiny)
    for avail, want in ((5 * gets, 2), (1, 1)):    # half of 5 holds two files; of 1 none -> one
        monkeypatch.setattr(X, "_mem_available", lambda a=avail: a)
        pools = _pools(monkeypatch)
        X.score_pairs(sc, c, np.zeros(20, np.int64), gids)
        assert pools == [want], (avail, pools)


@pytest.mark.parametrize("value", ["abc", "0", "-2", "1.5"])
def test_a_bad_setting_fails_clearly_when_used(monkeypatch, value):
    monkeypatch.setenv("BENCH_CHECK_LARGE_FILES", value)
    with pytest.raises(ValueError, match="BENCH_CHECK_LARGE_FILES"):
        X._setting("BENCH_CHECK_LARGE_FILES", 4)


def test_an_unset_or_empty_setting_is_the_default(monkeypatch):
    monkeypatch.delenv("BENCH_CHECK_COPY_GETS", raising=False)
    assert X._setting("BENCH_CHECK_COPY_GETS", 32) == 32
    monkeypatch.setenv("BENCH_CHECK_COPY_GETS", " ")
    assert X._setting("BENCH_CHECK_COPY_GETS", 32) == 32
    monkeypatch.setenv("BENCH_CHECK_COPY_GETS", "64")
    assert X._setting("BENCH_CHECK_COPY_GETS", 32) == 64
