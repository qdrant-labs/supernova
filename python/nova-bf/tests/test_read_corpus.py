"""`read_corpus`: nova-bf's corpus reads alone (no queries, no search, no torch), through the
same reader code the scan runs (`_ScanReads`, `_read_corpus_file`)."""

from __future__ import annotations

import re
import subprocess
import sys
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nova_bf import compute
from nova_bf import io as nio
from nova_bf.config import BruteForceConfig

SIZES = [30, 7, 51, 12, 3, 40]


def _corpus(root, sizes=SIZES, ids=False):
    rng = np.random.default_rng(1)
    root.mkdir(exist_ok=True)
    for i, n in enumerate(sizes):
        cols = {"emb": pa.array(list(rng.standard_normal((n, 8), dtype=np.float32)),
                                pa.list_(pa.float32()))}
        if ids:
            cols["id"] = [f"{i}-{r}" for r in range(n)]
        pq.write_table(pa.table(cols), str(root / f"f{i:02d}.parquet"), row_group_size=10)
    return root


def _cfg(root, io_workers=2, id_column=None, **search):
    return BruteForceConfig.model_validate({
        "corpus": {"path": str(root), "dense_column": "emb", "id_column": id_column},
        "queries": {"path": str(root.parent / "q.parquet"), "dense_column": "emb"},
        "output": {"path": str(root / "out")},
        "params": {"io_workers": io_workers, "rust_fetch_concurrency": 24,
                   "rust_fetch_part_mib": 2},
        "searches": [{"name": "s", "vector_type": "dense", "metric": "dot", "k": 3, **search}]})


def test_reads_every_file_in_order_with_its_rows(tmp_path):
    root = _corpus(tmp_path / "c")
    got = list(compute.read_corpus(_cfg(root, io_workers=3)))
    assert [g for g, _f, _n in got] == list(range(len(SIZES)))
    assert [f.key.rsplit("/", 1)[-1] for _g, f, _n in got] == [f"f{i:02d}.parquet"
                                                               for i in range(len(SIZES))]
    assert [n for _g, _f, n in got] == SIZES


def test_reads_the_files_given_in_their_order(tmp_path):
    root = _corpus(tmp_path / "c")
    files = [str(root / f"f{i:02d}.parquet") for i in (4, 0, 2)]
    got = list(compute.read_corpus(_cfg(root), files=files))
    assert [f.read_path for _g, f, _n in got] == files
    assert [n for _g, _f, n in got] == [SIZES[4], SIZES[0], SIZES[2]]
    assert len(list(compute.read_corpus(_cfg(root), max_files=2))) == 2


def test_configures_the_run_as_run_compute_does(tmp_path, monkeypatch):
    """rust_fetch settings and the reader count from params; every dense read native"""
    root = _corpus(tmp_path / "c")
    native = []
    real = nio.Store._read_dense_native
    monkeypatch.setattr(nio.Store, "_read_dense_native",
                        lambda self, *a: native.append(a[2]) or real(self, *a))
    list(compute.read_corpus(_cfg(root, io_workers=5)))
    r = nio.rust_fetch_settings()
    assert (r["concurrency"], r["part_mib"], nio._NATIVE_READERS["io_workers"]) == (24, 2, 5)
    assert len(native) == len(SIZES)
    # an io_workers argument wins over params, as in run_compute
    list(compute.read_corpus(_cfg(root, io_workers=5), io_workers=2))
    assert nio._NATIVE_READERS["io_workers"] == 2


def test_the_side_columns_are_read_too(tmp_path, monkeypatch):
    root = _corpus(tmp_path / "c", ids=True)
    seen = []
    real = nio.Store.read_columns_fetched
    monkeypatch.setattr(nio.Store, "read_columns_fetched",
                        lambda self, p, cols, **kw: seen.append(cols) or real(self, p, cols, **kw))
    assert [n for _g, _f, n in compute.read_corpus(_cfg(root, id_column="id"))] == SIZES
    assert seen == [["id"]] * len(SIZES)


def test_the_window_bounds_the_files_in_flight(tmp_path, monkeypatch):
    """io_workers readers (two threads each with read-ahead), never more than 2 x io_workers
    files between the start of a read and the consumer taking it"""
    root = _corpus(tmp_path / "c", sizes=[5] * 24)
    lock, live, peak, threads = threading.Lock(), [0], [0], set()
    real = compute._read_corpus_file

    def counted(rd, gidx, f, **kw):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
            threads.add(threading.get_ident())
        return real(rd, gidx, f, **kw)
    monkeypatch.setattr(compute, "_read_corpus_file", counted)
    it = compute.read_corpus(_cfg(root, io_workers=3))
    for _ in it:
        with lock:                # taken: its permit is back, as in the scan
            live[0] -= 1
        time.sleep(0.02)          # a slow consumer: the readers fill the window
    # the window is reached; one more read may start between a permit's return and the count
    assert peak[0] in (6, 7) and len(threads) <= 6


def test_runs_the_scans_own_reader(tmp_path, monkeypatch):
    """run_compute reads each file through the same `_read_corpus_file` and `_ScanReads`"""
    pytest.importorskip("torch")
    root = _corpus(tmp_path / "c")
    q = np.random.default_rng(2).standard_normal((4, 8), dtype=np.float32)
    pq.write_table(pa.table({"emb": pa.array(list(q), pa.list_(pa.float32()))}),
                   str(tmp_path / "q.parquet"))
    cfg = _cfg(root)
    calls, takes = [], []
    real_read, real_take = compute._read_corpus_file, compute._ScanReads.take
    monkeypatch.setattr(compute, "_read_corpus_file",
                        lambda rd, g, f, **kw: calls.append(g) or real_read(rd, g, f, **kw))
    monkeypatch.setattr(compute._ScanReads, "take",
                        lambda self, g: takes.append(g) or real_take(self, g))
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    compute.run_compute(cfg)
    assert sorted(calls) == list(range(len(SIZES))) and takes == list(range(len(SIZES)))


def test_closing_early_stops_the_readers(tmp_path):
    root = _corpus(tmp_path / "c", sizes=[5] * 30)
    before = {t for t in threading.enumerate() if t.name == "bf-read"}
    it = compute.read_corpus(_cfg(root, io_workers=4))
    next(it)
    time.sleep(0.5)               # the window fills: readers wait for a permit
    closer = threading.Thread(target=it.close, daemon=True)
    closer.start()
    closer.join(timeout=20)
    assert not closer.is_alive(), "closing hung on readers waiting for the window"
    assert {t for t in threading.enumerate() if t.name == "bf-read"} <= before


def test_a_reader_failure_is_raised(tmp_path):
    """as in the scan: the reader's exception, with the file it failed on"""
    root = _corpus(tmp_path / "c")
    bad = np.full((4, 8), np.nan, dtype=np.float32)
    pq.write_table(pa.table({"emb": pa.array(list(bad), pa.list_(pa.float32()))}),
                   str(root / "f03.parquet"))
    with pytest.raises(RuntimeError, match="reader thread failed.*f03.parquet"):
        list(compute.read_corpus(_cfg(root)))


def test_a_filtered_config_reads_the_filter_fields_too(tmp_path, monkeypatch):
    """as the scan's readers: the vectors through the native dense read, then the filter fields
    through the native column fetch pinned to that read's version; no filter is evaluated"""
    rng = np.random.default_rng(5)
    root = tmp_path / "c"
    root.mkdir()
    for i, n in enumerate(SIZES):
        pq.write_table(pa.table({
            "emb": pa.array(list(rng.standard_normal((n, 8), dtype=np.float32)),
                            pa.list_(pa.float32())),
            "x": [("a", "b")[r % 2] for r in range(n)],
            "y": list(range(n)), "unused": [0.5] * n}),
            str(root / f"f{i:02d}.parquet"), row_group_size=10)
    fetched = []
    real_fetch = nio.Store.read_columns_fetched
    monkeypatch.setattr(nio.Store, "read_columns_fetched",
                        lambda self, p, cols, **kw: fetched.append((cols, kw.get("etag")))
                        or real_fetch(self, p, cols, **kw))
    cfg = _cfg(root, filter={"must": [{"field": "x", "match": "a"},
                                      {"field": "y", "range": {"gte": 2}}]})
    got = list(compute.read_corpus(cfg))
    assert [n for _g, _f, n in got] == SIZES
    assert [c for c, _e in fetched] == [["x", "y"]] * len(SIZES)
    assert all(e is not None for _c, e in fetched)          # pinned to the dense read's version


def test_a_filtered_field_the_corpus_lacks_is_named(tmp_path):
    root = _corpus(tmp_path / "c")
    cfg = _cfg(root, filter={"must": [{"field": "x", "match": "a"}]})
    with pytest.raises(RuntimeError, match=r"filter field\(s\) `x`.*absent"):
        list(compute.read_corpus(cfg))


def _sparse_mv_corpus(root, sizes=SIZES):
    """Files with a sparse struct<indices, values> column and a multivector list<list<float>>
    column, rows of varying length (empty ones included)."""
    rng = np.random.default_rng(3)
    root.mkdir(exist_ok=True)
    for i, n in enumerate(sizes):
        nnz = rng.integers(0, 6, n)
        sp = [{"indices": sorted(rng.choice(1000, k, replace=False).tolist()),
               "values": rng.random(k, dtype=np.float32).tolist()} for k in nnz]
        ntok = rng.integers(0, 4, n)
        mv = [rng.standard_normal((t, 4), dtype=np.float32).tolist() for t in ntok]
        pq.write_table(pa.table({
            "sp": pa.array(sp, pa.struct([("indices", pa.list_(pa.int32())),
                                          ("values", pa.list_(pa.float32()))])),
            "mv": pa.array(mv, pa.list_(pa.list_(pa.float32())))}),
            str(root / f"f{i:02d}.parquet"), row_group_size=10)
    return root


def _vt_cfg(root, vt):
    col = {"sparse": "sparse_column", "multivector": "multivector_column"}[vt]
    name = {"sparse": "sp", "multivector": "mv"}[vt]
    return BruteForceConfig.model_validate({
        "corpus": {"path": str(root), col: name},
        "queries": {"path": str(root.parent / "q.parquet"), col: name},
        "output": {"path": str(root / "out")},
        "params": {"io_workers": 2, "rust_fetch_concurrency": 24, "rust_fetch_part_mib": 2},
        "searches": [{"name": "s", "vector_type": vt, "metric": "dot", "k": 3}]})


@pytest.mark.parametrize("vt,col,mv_native", [("sparse", "sp", None), ("multivector", "mv", True),
                                               ("multivector", "mv", False)])
def test_sparse_and_multivector_read_their_column_as_the_scan_does(tmp_path, monkeypatch, vt, col,
                                                                   mv_native):
    """only the search's vector column, as the scan reads it: sparse through the native sparse
    read (`rust_fetch_sparse`), multivector through the native multivector read
    (`rust_fetch_multivector`, the default) or, with NOVA_BF_RUST_FETCH_MULTIVECTOR=0, the
    native column fetch decoded by the scan's own decoder (the sparse one without the
    query-vocabulary projection: no queries here)"""
    root = _sparse_mv_corpus(tmp_path / "c")
    if mv_native is False:
        monkeypatch.setenv("NOVA_BF_RUST_FETCH_MULTIVECTOR", "0")
    else:
        monkeypatch.delenv("NOVA_BF_RUST_FETCH_MULTIVECTOR", raising=False)
    fetched, decoded, native = [], [], []
    real_fetch = nio.Store.read_columns_fetched
    monkeypatch.setattr(nio.Store, "read_columns_fetched",
                        lambda self, p, cols, **kw: fetched.append(cols) or real_fetch(self, p, cols, **kw))
    real_sparse = nio.Store.read_sparse_versioned

    def sparse_spy(self, p, c, **kw):
        r = real_sparse(self, p, c, **kw)
        native.append((c, None if r is None else len(r[0][0]) - 1))
        return r
    monkeypatch.setattr(nio.Store, "read_sparse_versioned", sparse_spy)
    real_mv = nio.Store.read_multivector_versioned

    def mv_spy(self, p, c, **kw):
        r = real_mv(self, p, c, **kw)
        native.append((c, None if r is None else len(r[0][0]) - 1))
        return r
    monkeypatch.setattr(nio.Store, "read_multivector_versioned", mv_spy)
    dec = {"sparse": "sparse_to_coo_parts", "multivector": "multivector_to_ragged"}[vt]
    real_dec = getattr(compute, dec)
    monkeypatch.setattr(compute, dec, lambda c, *a, **kw: decoded.append(len(c)) or real_dec(c, *a, **kw))
    monkeypatch.setattr(compute, "_remap_sparse_file",
                        lambda *a, **kw: pytest.fail("projected without a query vocabulary"))
    got = list(compute.read_corpus(_vt_cfg(root, vt)))
    assert [n for _g, _f, n in got] == SIZES
    if vt == "sparse":
        assert fetched == [] and decoded == []
        assert sorted(native) == sorted((col, n) for n in SIZES)
    elif mv_native:
        assert fetched == [] and decoded == []
        assert sorted(native) == sorted((col, n) for n in SIZES)
    else:
        assert native == []
        assert fetched == [[col]] * len(SIZES) and sorted(decoded) == sorted(SIZES)


def test_sparse_falls_back_to_the_column_fetch(tmp_path, monkeypatch):
    """`rust_fetch_sparse: false`: the sparse column goes through the native column fetch and
    `sparse_to_coo_parts`, with the same rows"""
    root = _sparse_mv_corpus(tmp_path / "c")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    fetched, decoded = [], []
    real_fetch = nio.Store.read_columns_fetched
    monkeypatch.setattr(nio.Store, "read_columns_fetched",
                        lambda self, p, cols, **kw: fetched.append(cols) or real_fetch(self, p, cols, **kw))
    real_dec = compute.sparse_to_coo_parts
    monkeypatch.setattr(compute, "sparse_to_coo_parts",
                        lambda c, *a, **kw: decoded.append(len(c)) or real_dec(c, *a, **kw))
    got = list(compute.read_corpus(_vt_cfg(root, "sparse")))
    assert [n for _g, _f, n in got] == SIZES
    assert fetched == [["sp"]] * len(SIZES) and sorted(decoded) == sorted(SIZES)


def test_needs_no_torch(tmp_path):
    root = _corpus(tmp_path / "c")
    code = ("import sys; sys.modules['torch'] = None; sys.modules['triton'] = None\n"
            "from nova_bf.compute import read_corpus\n"
            "from nova_bf.config import BruteForceConfig\n"
            f"cfg = BruteForceConfig.model_validate({_cfg(root).model_dump(mode='json')!r})\n"
            "print(sum(n for _g, _f, n in read_corpus(cfg)))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-1] == str(sum(SIZES))


def test_native_dense_rows_must_match_the_side_columns(tmp_path, monkeypatch):
    """the scan's guard: vectors from the native read never pair with another row count"""
    root = _corpus(tmp_path / "c", ids=True)
    real = nio.Store.read_columns_fetched

    def short(self, p, cols, **kw):
        t, *rest = real(self, p, cols, **kw)
        return (t.slice(1), *rest)
    monkeypatch.setattr(nio.Store, "read_columns_fetched", short)
    with pytest.raises(RuntimeError) as e:
        list(compute.read_corpus(_cfg(root, id_column="id")))
    # whichever file a reader reaches first: one row more than the other columns
    m = re.search(r"native dense read gave (\d+) rows but the other columns have (\d+)",
                  str(e.value))
    assert m and int(m[1]) == int(m[2]) + 1


def test_sizes_the_pyarrow_pools_from_params(tmp_path):
    """as run_compute does (configure_thread_pools), before any read"""
    root = _corpus(tmp_path / "c")
    cfg = _cfg(root)
    cfg.params.cpu_thread_count, cfg.params.io_thread_count = 3, 5
    cpu, io_ = pa.cpu_count(), pa.io_thread_count()
    try:
        list(compute.read_corpus(cfg))
        assert (pa.cpu_count(), pa.io_thread_count()) == (3, 5)
    finally:
        pa.set_cpu_count(cpu)
        pa.set_io_thread_count(io_)


@pytest.mark.parametrize("vt", ["sparse", "multivector"])
def test_sparse_and_multivector_need_no_torch(tmp_path, vt):
    root = _sparse_mv_corpus(tmp_path / "c")
    code = ("import sys; sys.modules['torch'] = None; sys.modules['triton'] = None\n"
            "from nova_bf.compute import read_corpus\n"
            "from nova_bf.config import BruteForceConfig\n"
            f"cfg = BruteForceConfig.model_validate({_vt_cfg(root, vt).model_dump(mode='json')!r})\n"
            "print(sum(n for _g, _f, n in read_corpus(cfg)))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-1] == str(sum(SIZES))


# --- read-ahead (params.io_read_ahead) ----------------------------------------


def _scan(root, tmp_path, monkeypatch, out, **params):
    pytest.importorskip("torch")
    q = np.random.default_rng(2).standard_normal((4, 8), dtype=np.float32)
    pq.write_table(pa.table({"emb": pa.array(list(q), pa.list_(pa.float32()))}),
                   str(tmp_path / "q.parquet"))
    cfg = _cfg(root, id_column="id", **params)
    cfg.output.path = str(tmp_path / out)
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    compute.run_compute(cfg)
    return {p.name: pq.read_table(str(p)).to_pydict()
            for p in sorted((tmp_path / out).glob("*.parquet"))}


def test_read_ahead_outputs_identical(tmp_path, monkeypatch):
    root = _corpus(tmp_path / "c", ids=True)
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "0")
    off = _scan(root, tmp_path, monkeypatch, "off")
    off_read = [(g, n) for g, _f, n in compute.read_corpus(_cfg(root, io_workers=1))]
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    on = _scan(root, tmp_path, monkeypatch, "on")
    assert off and off == on
    assert [(g, n) for g, _f, n in compute.read_corpus(_cfg(root, io_workers=1))] == off_read


class _Recorded(nio.FileDownloads):
    """FileDownloads that keeps every instance, in the order the gates hand them out."""
    made: list = []

    def __init__(self):
        super().__init__()
        _Recorded.made.append(self)


@pytest.mark.parametrize("scan", [False, True], ids=["read_corpus", "run_compute"])
def test_next_file_downloads_while_the_last_one_finishes(tmp_path, monkeypatch, scan):
    """One io_worker: the end of file i's read body (after its downloads and decode)
    waits until file i+1's dense read has started -- only possible with
    read-ahead. The
    worker never downloads two files at once: file i+1's read starts only once every
    download of file i has landed."""
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    root = _corpus(tmp_path / "c", ids=True)
    n = len(SIZES)
    started = [threading.Event() for _ in range(n)]
    early = []
    monkeypatch.setattr(_Recorded, "made", [])
    monkeypatch.setattr(compute, "FileDownloads", _Recorded)
    real_dense = nio.Store.read_dense_versioned

    def dense(self, read_path, column, **kw):
        i = int(read_path.rsplit("f", 1)[1][:2])
        # one gate: the gate hands out one FileDownloads per claimed file, in order
        if i and not _Recorded.made[i - 1].done():
            early.append(i)
        started[i].set()
        return real_dense(self, read_path, column, **kw)
    monkeypatch.setattr(nio.Store, "read_dense_versioned", dense)
    real_body = compute._read_corpus_file_body

    def body(rd, gidx, f, downloads, held):
        # Runs on every read path (the native dense one included), on the
        # worker, after everything else the file's read does.
        out = real_body(rd, gidx, f, downloads, held)
        i = int(f.read_path.rsplit("f", 1)[1][:2])
        if i + 1 < n:
            assert started[i + 1].wait(30), f"file {i + 1} did not start before {i} ended"
        return out
    monkeypatch.setattr(compute, "_read_corpus_file_body", body)
    if scan:
        _scan(root, tmp_path, monkeypatch, "o", io_workers=1)
    else:
        assert [m for _g, _f, m in compute.read_corpus(_cfg(root, io_workers=1))] == SIZES
    assert not early, f"files {early} started before the previous file's downloads landed"


@pytest.mark.parametrize("overlap", ["0", "1"])
def test_gate_opens_when_the_downloads_land_not_after_the_decode(tmp_path, monkeypatch,
                                                                 overlap):
    """One io_worker, the id column read by rust_fetch's download + a pyarrow decode
    (after the dense read, or beside it): each file's pyarrow decode is held until the
    next file's dense read has started. That read can only start once the gate opens at
    the downloads' end, before the decode; a gate held to the end of the file deadlocks
    (the wait times out)."""
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", overlap)
    root = _corpus(tmp_path / "c", ids=True)
    n = len(SIZES)
    started = [threading.Event() for _ in range(n)]
    real_dense = nio.Store.read_dense_versioned

    def dense(self, read_path, column, **kw):
        started[int(read_path.rsplit("f", 1)[1][:2])].set()
        return real_dense(self, read_path, column, **kw)
    monkeypatch.setattr(nio.Store, "read_dense_versioned", dense)
    real_fetched = nio.Store.read_columns_fetched
    real_read_table = nio.pq.read_table
    late, cur = [], threading.local()

    def fetched(self, read_path, columns, **kw):
        cur.i = int(read_path.rsplit("f", 1)[1][:2])
        try:
            return real_fetched(self, read_path, columns, **kw)
        finally:
            cur.i = None

    def read_table(*a, **k):
        i = getattr(cur, "i", None)   # set only inside a column fetch, on its thread
        if i is not None and i + 1 < n and not started[i + 1].wait(10):
            late.append(i)
        return real_read_table(*a, **k)
    monkeypatch.setattr(nio.pq, "read_table", read_table)
    monkeypatch.setattr(nio.Store, "read_columns_fetched", fetched)
    assert [m for _g, _f, m in compute.read_corpus(_cfg(root, io_workers=1,
                                                         id_column="id"))] == SIZES
    assert not late, f"files {late}: the next file did not start during their decode"


@pytest.mark.parametrize("ahead", ["0", "1"])
def test_read_ahead_failure_is_raised_as_without(tmp_path, monkeypatch, ahead):
    root = _corpus(tmp_path / "c", ids=True)
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", ahead)
    real = nio.Store.read_dense_versioned

    def dense(self, read_path, column, **kw):
        if read_path.endswith("f02.parquet"):
            raise OSError("injected download failure")
        return real(self, read_path, column, **kw)
    monkeypatch.setattr(nio.Store, "read_dense_versioned", dense)
    with pytest.raises(RuntimeError, match="injected download failure"):
        list(compute.read_corpus(_cfg(root, io_workers=2)))
    with pytest.raises(RuntimeError, match="injected download failure"):
        _scan(root, tmp_path, monkeypatch, "o" + ahead)


def test_read_ahead_is_recorded(tmp_path, monkeypatch):
    import json
    root = _corpus(tmp_path / "c", ids=True)
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "0")
    _scan(root, tmp_path, monkeypatch, "o")
    docs = [json.loads(p.read_text()) for p in (tmp_path / "o").rglob("*.json")]
    assert any(d.get("params", {}).get("io_read_ahead") is False for d in docs), docs


@pytest.mark.parametrize("ahead, overlap, want", [
    ("1", None, True), ("0", None, False), ("0", "1", True), ("1", "0", False)])
def test_the_columns_overlap_follows_read_ahead_unless_set(tmp_path, monkeypatch, ahead,
                                                           overlap, want):
    """params.rust_fetch_overlap auto: each file's id column is fetched beside its dense read
    exactly when the scan reads ahead; NOVA_BF_RUST_FETCH_OVERLAP overrides it. The scan
    records the effective value (and the setting)"""
    root = _corpus(tmp_path / "c", ids=True)
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", ahead)
    if overlap is None:
        monkeypatch.delenv("NOVA_BF_RUST_FETCH_OVERLAP", raising=False)
    else:
        monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", overlap)
    seen = []
    real = compute._read_corpus_file

    def spy(rd, *a, **kw):
        seen.append(rd.overlap_fetch)
        return real(rd, *a, **kw)
    monkeypatch.setattr(compute, "_read_corpus_file", spy)
    got = [n for _g, _f, n in compute.read_corpus(_cfg(root, io_workers=2, id_column="id"))]
    assert got == SIZES and set(seen) == {want}
    res = compute._READ_AHEAD_CFG["resolved"]
    assert res["on"] is (ahead == "1") and res["overlap"] is want
    assert res["overlap_setting"] == ("auto" if overlap is None else overlap == "1")


def test_no_columns_to_overlap_records_the_overlap_off(tmp_path, monkeypatch):
    """only the dense column read (no id column, no filters): nothing can run beside the
    dense read, so the recorded overlap is off even when set on"""
    root = _corpus(tmp_path / "c")
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", "1")
    list(compute.read_corpus(_cfg(root, io_workers=2)))
    res = compute._READ_AHEAD_CFG["resolved"]
    assert res["on"] is True and res["overlap"] is False and res["overlap_setting"] is True


def test_read_ahead_auto_leaves_the_id_column_out(tmp_path, monkeypatch):
    """auto weighs the filter columns only, as the harness does: an id column, however
    large against the limit, never turns read-ahead off"""
    root = _corpus(tmp_path / "c", ids=True)
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "auto")
    monkeypatch.setattr(compute, "READ_AHEAD_AUTO_MAX_COLUMN_BYTES", 0)
    list(compute.read_corpus(_cfg(root, io_workers=2, id_column="id")))
    res = compute._READ_AHEAD_CFG["resolved"]
    assert res["on"] is True and res["why"] == "no columns besides the vectors"


def test_the_effective_overlap_is_recorded(tmp_path, monkeypatch):
    import json
    root = _corpus(tmp_path / "c", ids=True)
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "0")
    monkeypatch.delenv("NOVA_BF_RUST_FETCH_OVERLAP", raising=False)
    _scan(root, tmp_path, monkeypatch, "o")
    docs = [json.loads(p.read_text()) for p in (tmp_path / "o").rglob("*.json")]
    params = [d["params"] for d in docs if "rust_fetch_overlap" in d.get("params", {})]
    assert params and params[0]["rust_fetch_overlap"] is False
    assert params[0]["rust_fetch"]["overlap"] == "auto"
    assert isinstance(params[0]["rust_fetch"]["fetch_stats"], dict)
