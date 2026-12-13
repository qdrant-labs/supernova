"""The sparse host pool: a file's CSR arrays live in a reused pool buffer and
slices are copied to the device straight from it. Every check compares
against the staging path (what a run takes with NOVA_BF_NO_SPARSE_HOST_POOL
set): the arrays reaching the scorer and the run's outputs must be identical.

Runs on CPU; `NOVA_BF_DEVICE=cuda` runs the device checks on a GPU, including
the buffer-lifetime test that needs real page-locked memory and CUDA events."""

import os
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from nova_bf import compute, sparse_host_pool as shp  # noqa: E402
from nova_bf.config import (  # noqa: E402
    BruteForceConfig, CorpusConfig, Filter, FilterCondition, OutputConfig,
    ParamsConfig, QueriesConfig, SearchSpec,
)
from nova_bf.host_pool import DenseHostPool  # noqa: E402

DEVICE = os.environ.get("NOVA_BF_DEVICE", "cpu")
if DEVICE.startswith("cuda") and not torch.cuda.is_available():
    pytest.skip("NOVA_BF_DEVICE asks for a GPU this machine does not have",
                allow_module_level=True)
ON_GPU = DEVICE.startswith("cuda")


class FakeEvent:
    """A CUDA event stand-in: `synchronize` blocks until `finish` ran."""

    def __init__(self):
        self._done = threading.Event()

    def query(self):
        return self._done.is_set()

    def synchronize(self):
        assert self._done.wait(timeout=30)

    def finish(self):
        self._done.set()


@pytest.fixture(autouse=True)
def _fresh_stats():
    shp.reset()
    yield
    shp.reset()


def _pool(count, **kw):
    kw.setdefault("available", 1 << 40)
    kw.setdefault("poison", False)
    if ON_GPU and "cudart" not in kw:
        torch.cuda.init()
        kw["cudart"] = torch.cuda.cudart()
    return DenseHostPool(count, **kw)


def _file(n_rows, vocab, seed, idx_dtype=np.int32, empty_rows=()):
    """A remapped file's CSR arrays: per-row sorted unique columns."""
    rng = np.random.default_rng(seed)
    offs, cols, vals = [0], [], []
    for r in range(n_rows):
        n = 0 if r in empty_rows else int(rng.integers(0, min(vocab, 40)))
        c = np.sort(rng.choice(vocab, size=n, replace=False))
        cols.append(c)
        vals.append(rng.random(n, dtype=np.float32) + np.float32(0.01))
        offs.append(offs[-1] + n)
    return (np.asarray(offs, np.int64),
            np.concatenate(cols).astype(idx_dtype),
            np.concatenate(vals).astype(np.float32))


def _batch(offs, cols, vals, vocab):
    return compute.SparseCorpusBatch(
        offs, cols, vals, None, np.arange(vocab, dtype=np.int64), False, False, None)


def _pooled_batch(pool, offs, cols, vals, vocab):
    packed = shp.pack(pool, offs, cols, vals)
    assert packed is not None
    buf, p_offs, p_cols, p_vals = packed
    b = _batch(offs, p_cols, p_vals, vocab)
    b.attach_buffer(buf, p_offs)
    return b


def _parts(Cb):
    return Cb.crow_indices(), Cb.col_indices(), Cb.values()


def _same(a, b):
    assert a.shape == b.shape
    for x, y in zip(_parts(a), _parts(b)):
        assert x.dtype == y.dtype and x.device == y.device
        assert torch.equal(x, y)


# ------------------------------------------------------------------- pack


@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_pack_holds_the_same_arrays(idx_dtype):
    pool = _pool(2)
    offs, cols, vals = _file(50, 300, 0, idx_dtype)
    buf, p_offs, p_cols, p_vals = shp.pack(pool, offs, cols, vals)
    assert p_offs.dtype == p_cols.dtype == np.dtype(idx_dtype)
    assert np.array_equal(p_offs, offs)
    assert np.array_equal(p_cols, cols) and p_vals.tobytes() == vals.tobytes()
    base = buf.array((buf.capacity,), np.uint8)
    for a in (p_offs, p_cols, p_vals):
        assert np.shares_memory(a, base) or a.size == 0
        assert not np.shares_memory(a, cols) and not np.shares_memory(a, vals)
    assert not np.shares_memory(p_offs, p_cols) and not np.shares_memory(p_cols, p_vals)
    st = shp.usage()
    assert st["files_pooled"] == 1 and st["files_fallback"] == 0
    buf.release()
    pool.close()


def test_pack_of_an_empty_file():
    pool = _pool(1)
    offs = np.zeros(4, np.int64)
    b = _pooled_batch(pool, offs, np.zeros(0, np.int32), np.zeros(0, np.float32), 10)
    ref = _batch(offs, np.zeros(0, np.int32), np.zeros(0, np.float32), 10)
    _same(b.transfer(0, 3, DEVICE).Cb, ref.transfer(0, 3, DEVICE).Cb)
    b.buffer.release()
    pool.close()


@pytest.mark.parametrize("case", ["uint32 columns", "float64 values", "bad offsets"])
def test_unsupported_arrays_fall_back(case):
    pool = _pool(1)
    offs, cols, vals = _file(10, 100, 1)
    if case == "uint32 columns":
        cols = cols.astype(np.uint32)
    elif case == "float64 values":
        vals = vals.astype(np.float64)
    else:
        offs = offs + 1
    assert shp.pack(pool, offs, cols, vals) is None
    st = shp.usage()
    assert st["files_pooled"] == 0 and st["files_fallback"] == 1
    assert len(st["fallback_reasons"]) == 1 and st["disabled"] is None
    # nothing is checked out: the single buffer is still available
    pool.acquire(64).release()
    pool.close()


def test_a_buffer_the_host_cannot_hold_switches_the_pool_off():
    pool = _pool(2, available=1 << 16)
    offs, cols, vals = _file(400, 400, 2)
    assert shp.pack(pool, offs, cols, vals) is None
    assert shp.pack(pool, *_file(3, 10, 3)) is None      # stays off
    st = shp.usage()
    assert st["disabled"] and st["files_fallback"] == 2 and st["files_pooled"] == 0
    pool.close()


def test_no_pool_means_no_packing():
    assert shp.pack(None, *_file(3, 10, 0)) is None
    assert shp.usage()["files_fallback"] == 0


# ------------------------------------------------- slices reaching the scorer


@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_pooled_slices_equal_staged_slices(idx_dtype):
    pool = _pool(1)
    offs, cols, vals = _file(97, 500, 4, idx_dtype, empty_rows=(0, 30, 31, 96))
    ref = _batch(offs, cols, vals, 500)
    b = _pooled_batch(pool, offs, cols, vals, 500)
    for r0, r1 in [(0, 97), (0, 16), (16, 32), (30, 32), (32, 97), (96, 97), (40, 40)]:
        _same(b.transfer(r0, r1, DEVICE).Cb, ref.transfer(r0, r1, DEVICE).Cb)
    st = shp.usage()
    assert st["slices_pooled"] == 7 and st["slices_staged"] == 7
    b.buffer.release()
    pool.close()


def test_slices_do_not_see_the_buffer_after_its_reuse():
    """A slice already handed out keeps its values when the buffer is
    released and another file is packed into the same memory."""
    pool = _pool(1, poison=True)
    offs, cols, vals = _file(60, 400, 5)
    ref = _batch(offs, cols, vals, 400)
    b = _pooled_batch(pool, offs, cols, vals, 400)
    got = [b.transfer(r0, r0 + 20, DEVICE).Cb for r0 in (0, 20, 40)]
    b.buffer.release()
    other = _pooled_batch(pool, *_file(60, 400, 6), 400)     # waits for the copies
    for i, r0 in enumerate((0, 20, 40)):
        _same(got[i], ref.transfer(r0, r0 + 20, DEVICE).Cb)
    with pytest.raises(RuntimeError, match="released"):
        b.transfer(0, 20, DEVICE)
    other.buffer.release()
    pool.close(sync=compute._device_sync(DEVICE))


def test_compact_and_detached_leave_the_buffer():
    pool = _pool(1)
    offs, cols, vals = _file(40, 200, 7)
    ref = _batch(offs, cols, vals, 200)
    b = _pooled_batch(pool, offs, cols, vals, 200)
    b.value_range = ref.value_range = (0.5, 0.01)
    base = b.buffer.array((b.buffer.capacity,), np.uint8)
    for keep in (np.ones(40, bool), np.arange(40) % 3 == 0, np.zeros(40, bool)):
        c, rows = b.compact(keep)
        rc, rrows = ref.compact(keep)
        assert c.buffer is None and np.array_equal(rows, rrows)
        assert not np.shares_memory(c.indices, base) and not np.shares_memory(c.values, base)
        assert np.array_equal(c.row_offsets, rc.row_offsets)
        assert np.array_equal(c.indices, rc.indices) and np.array_equal(c.values, rc.values)
        assert c.value_range == rc.value_range
    d = b.detached()
    assert d.buffer is None and d.value_range == b.value_range
    assert not np.shares_memory(d.indices, base) and np.array_equal(d.indices, cols)
    b.buffer.release()
    _same(d.transfer(0, 40, DEVICE).Cb, ref.transfer(0, 40, DEVICE).Cb)
    pool.close()


def test_single_batch_concat_keeps_the_buffer():
    pool = _pool(1)
    offs, cols, vals = _file(20, 100, 8)
    b = _pooled_batch(pool, offs, cols, vals, 100)
    out = compute._concat_sparse_batches([b])
    assert out.buffer is b.buffer
    _same(out.transfer(3, 17, DEVICE).Cb, _batch(offs, cols, vals, 100).transfer(3, 17, DEVICE).Cb)
    b.buffer.release()
    pool.close()


# ------------------------------------------------- reuse and back-pressure


def test_a_tiny_pool_holds_readers_back_until_the_copies_ran():
    """One buffer, three files: each next file's reader waits until the
    scan released the buffer and every copy recorded on it has completed."""
    pool = _pool(1)
    files = [_file(30, 200, 10 + i) for i in range(3)]
    first = shp.pack(pool, *files[0])
    ev = FakeEvent()
    first[0].record_read(ev)
    packed, errors = [], []

    def reader():
        try:
            for f in files[1:]:
                p = shp.pack(pool, *f)
                packed.append((p[0], [a.copy() for a in p[1:]]))
                p[0].release()
        except BaseException as exc:  # noqa: BLE001 - reported by the test
            errors.append(exc)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    time.sleep(0.2)
    assert not packed                      # the buffer is still checked out
    first[0].release()
    time.sleep(0.2)
    assert not packed                      # released, but its copy has not run
    ev.finish()
    t.join(timeout=20)
    assert not t.is_alive() and not errors
    assert len(packed) == 2
    for (_, got), f in zip(packed, files[1:]):
        for a, b in zip(got, f):
            assert np.array_equal(a, b)
    st = pool.usage()
    assert st["buffers"] == 1
    assert shp.usage()["files_pooled"] == 3
    pool.close()


def test_pool_count_covers_the_files_in_flight():
    assert shp.pool_count(8) == compute._dense_pool_count(8) == 17


# ----------------------------------------------------------- whole runs


VOCAB, K = 40, 7


def _write(path, rows, **cols):
    data = {"sparse_embedding": pa.array(
        [{"indices": i, "values": v} for i, v in rows],
        type=pa.struct([pa.field("indices", pa.list_(pa.uint32())),
                        pa.field("values", pa.list_(pa.float32()))]))}
    data.update({k: pa.array(v) for k, v in cols.items()})
    pq.write_table(pa.table(data), str(path))


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sparse_host_pool")
    rng = np.random.default_rng(11)
    cdir = tmp / "corpus"
    cdir.mkdir()

    def row(vocab, lo=4, hi=24):
        n = int(rng.integers(lo, hi))
        idx = np.sort(rng.choice(vocab, size=n, replace=False))
        return idx.tolist(), (rng.random(n, dtype=np.float32) + 0.01).tolist()

    g = 0
    for fi, n in enumerate([23, 1, 40, 17, 31, 9]):
        # corpus token ids beyond the query vocabulary are dropped by the remap
        rows = [row(VOCAB + 15) for _ in range(n)]
        if fi == 2:
            rows[5] = ([], [])
        _write(cdir / f"f{fi}.parquet", rows, id=[f"c{g + r}" for r in range(n)],
               language=[["en", "de", "fr"][(g + r) % 3] for r in range(n)])
        g += n
    qpath = tmp / "queries.parquet"
    _write(qpath, [row(VOCAB, 3, 12) for _ in range(6)], qid=[f"q{i}" for i in range(6)])
    return {"tmp": tmp, "cdir": str(cdir), "qpath": str(qpath)}


def _run(ds, name, monkeypatch, *, pool, searches, batch=8, io_workers=2):
    if pool:
        monkeypatch.delenv("NOVA_BF_NO_SPARSE_HOST_POOL", raising=False)
    else:
        monkeypatch.setenv("NOVA_BF_NO_SPARSE_HOST_POOL", "1")
    out = ds["tmp"] / name
    out.mkdir()
    cfg = BruteForceConfig(
        corpus=CorpusConfig(path=ds["cdir"], sparse_column="sparse_embedding", id_column="id"),
        queries=QueriesConfig(path=ds["qpath"], sparse_column="sparse_embedding",
                              id_column="qid"),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=io_workers, sparse_batch_size=batch),
        searches=searches,
    )
    paths = compute.run_compute(cfg)
    res = {}
    for s in searches:
        t = pq.read_table(paths[s.name]).to_pydict()
        res[s.name] = (t["query_id"], t["hit_ids"], t["hit_scores"])
    return res, shp.usage()


def _spec(name, metric="dot", filt=None):
    return SearchSpec(name=name, k=K, metric=metric, vector_type="sparse", filter=filt)


_EN = Filter(must=[FilterCondition(field="language", match="en")])


@pytest.mark.parametrize("metric", ["dot", "cosine"])
@pytest.mark.parametrize("batch", [8, 1000])
def test_run_outputs_are_identical(ds, monkeypatch, metric, batch):
    tag = f"{metric}_{batch}"
    off, st_off = _run(ds, f"off_{tag}", monkeypatch, pool=False,
                       searches=[_spec("s", metric)], batch=batch)
    on, st_on = _run(ds, f"on_{tag}", monkeypatch, pool=True,
                     searches=[_spec("s", metric)], batch=batch)
    assert on == off
    assert not st_off["enabled"] and st_off["slices_pooled"] == 0
    assert st_on["enabled"] and st_on["disabled"] is None
    assert st_on["files_pooled"] == 6 and st_on["files_fallback"] == 0
    assert st_on["slices_pooled"] > 0 and st_on["slices_staged"] == 0
    assert st_on["pool"]["buffers"] >= 1


def test_run_with_one_reader_reuses_buffers(ds, monkeypatch):
    off, _ = _run(ds, "off_io1", monkeypatch, pool=False, searches=[_spec("s")],
                  io_workers=1)
    on, st = _run(ds, "on_io1", monkeypatch, pool=True, searches=[_spec("s")],
                  io_workers=1)
    assert on == off and st["files_pooled"] == 6
    assert st["pool"]["buffers"] <= shp.pool_count(1)
    assert st["pool"]["reused"] >= 6 - shp.pool_count(1)


def test_run_with_a_filtered_search_beside_a_plain_one(ds, monkeypatch):
    searches = [_spec("plain"), _spec("en", filt=_EN), _spec("cos", "cosine")]
    off, _ = _run(ds, "off_mixed", monkeypatch, pool=False, searches=searches)
    on, st = _run(ds, "on_mixed", monkeypatch, pool=True, searches=searches)
    assert on == off and st["files_pooled"] == 6 and st["slices_pooled"] > 0


def test_a_filtered_only_run_does_not_use_the_pool(ds, monkeypatch):
    off, _ = _run(ds, "off_filt", monkeypatch, pool=False, searches=[_spec("en", filt=_EN)])
    on, st = _run(ds, "on_filt", monkeypatch, pool=True, searches=[_spec("en", filt=_EN)])
    assert on == off
    assert not st["enabled"] and "filtered" in st["disabled"]
    assert st["files_pooled"] == 0 and st["slices_pooled"] == 0


def test_a_run_falls_back_when_the_pool_cannot_get_memory(ds, monkeypatch):
    off, _ = _run(ds, "off_nomem", monkeypatch, pool=False, searches=[_spec("s")])
    from nova_bf import host_pool

    def refuse(self, nbytes, held):
        raise host_pool.HostPoolError("no room (test)")

    monkeypatch.setattr(host_pool.DenseHostPool, "_check_fits", refuse)
    on, st = _run(ds, "on_nomem", monkeypatch, pool=True, searches=[_spec("s")])
    assert on == off
    assert st["disabled"] and st["files_pooled"] == 0 and st["files_fallback"] == 6
    assert st["slices_pooled"] == 0 and st["slices_staged"] > 0


def test_the_pool_is_kept_for_the_next_scan(ds, monkeypatch):
    off, _ = _run(ds, "off_keep", monkeypatch, pool=False, searches=[_spec("s")])
    first, st1 = _run(ds, "on_keep1", monkeypatch, pool=True, searches=[_spec("s")])
    assert st1["pool"]["kept_for_next_scan"] and len(shp._IDLE) == 1
    kept = shp._IDLE[0][1]
    again, st2 = _run(ds, "on_keep2", monkeypatch, pool=True, searches=[_spec("s")])
    assert first == off and again == off
    assert shp._IDLE and shp._IDLE[0][1] is kept
    assert st2["pool"]["carried_over"] and st2["pool"]["reused"] >= 1
    assert st2["pool"]["created"] + st2["pool"]["reused"] + st2["pool"]["grown"] == 6
    # a scan that cannot use it gives its memory back
    _run(ds, "on_keep3", monkeypatch, pool=True, searches=[_spec("en", filt=_EN)])
    assert not shp._IDLE and kept.closed


def test_latest_read_replaces_earlier_reads_of_one_stream():
    pool = _pool(1)
    buf = pool.acquire(64)
    a, b = FakeEvent(), FakeEvent()
    buf.record_read(a)
    buf.record_latest_read(b)
    buf.release()
    assert pool.usage()["buffers"] == 1
    got = []
    t = threading.Thread(target=lambda: got.append(pool.acquire(64)), daemon=True)
    t.start()
    time.sleep(0.2)
    assert not got                     # waits for the latest read only
    b.finish()
    t.join(timeout=20)
    assert got and not a.query()
    got[0].release()
    pool.close()


def test_the_debug_switch_turns_the_pool_off(monkeypatch):
    monkeypatch.setenv("NOVA_BF_NO_SPARSE_HOST_POOL", "1")
    assert shp.make_pool(4, "cpu", True) is None
    st = shp.usage()
    assert not st["enabled"] and st["disabled"] == "NOVA_BF_NO_SPARSE_HOST_POOL"


def test_no_sparse_pinned_keeps_the_pool_pageable(monkeypatch):
    """NOVA_BF_NO_SPARSE_PINNED applies to the pool as to the staging ring:
    a CUDA device gets a pageable pool (nothing here touches CUDA)."""
    monkeypatch.delenv("NOVA_BF_NO_SPARSE_HOST_POOL", raising=False)
    monkeypatch.setenv("NOVA_BF_NO_SPARSE_PINNED", "1")
    pool = shp.make_pool(2, "cuda:0", True)
    try:
        assert pool is not None and not pool.pinned and shp.usage()["enabled"]
        assert pool.sparse_key[0] is False
    finally:
        pool.close()


# ------------------------------------------------------------------ GPU


@pytest.mark.skipif(not ON_GPU, reason="needs page-locked memory and CUDA events "
                                       "(NOVA_BF_DEVICE=cuda)")
def test_gpu_buffer_is_rewritten_only_after_its_copies_ran():
    """Many slices are enqueued from one page-locked buffer, the buffer is
    released at once, and other files are packed into the same memory while
    the device may still be copying. Every slice must hold the first file's
    values."""
    pool = _pool(1, poison=True)
    assert pool.pinned
    vocab = 3000
    for rnd in range(4):
        offs, cols, vals = _file(20000, vocab, 20 + rnd)
        b = _pooled_batch(pool, offs, cols, vals, vocab)
        assert b.buffer.pinned
        step = 1024
        got = [(r0, b.transfer(r0, min(r0 + step, 20000), DEVICE).Cb)
               for r0 in range(0, 20000, step)]
        b.buffer.release()
        nxt = shp.pack(pool, *_file(20000, vocab, 90 + rnd))   # same memory
        assert nxt is not None
        nxt[0].release()
        for r0, Cb in got:
            r1 = min(r0 + step, 20000)
            lo, hi = int(offs[r0]), int(offs[r1])
            crow, col, val = (x.cpu().numpy() for x in _parts(Cb))
            assert np.array_equal(crow, offs[r0:r1 + 1] - lo)
            assert np.array_equal(col, cols[lo:hi])
            assert val.tobytes() == vals[lo:hi].tobytes()
    assert pool.usage()["buffers"] == 1
    pool.close(sync=compute._device_sync(DEVICE))
