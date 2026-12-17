"""Threshold-exchange publish/fold scheduling: WHEN and WHERE the snapshot and
the fold happen (the exchange's file format and I/O are covered by
test_threshold_exchange.py).

  * `fp16_floor_tensor` (the device-side rounding) is bit-identical to
    `thresholds.fp16_floor` on adversarial values;
  * the snapshot interval grows with elapsed time within its bounds, and the
    fold interval follows it under its own, lower cap;
  * `union_kth` picks the k-th best of unsorted own and peer lists;
  * `SnapshotPublisher` never has more than one snapshot in flight, never
    publishes a value above its source, and reports background errors; its
    copy stream is distinct from the scan's other streams;
  * end to end: 2 ranks with the exchange on equal a single run and the
    exchange-off sharded run, with the interval forced tiny or huge and
    background publishing on or off, and with the snapshot taken in many
    row chunks; at 3 ranks a rank publishes the best `publish_width` of its
    own top-k; the per-file fold is skipped while no peer list changed, and
    rate-limited by its interval; the applied bound never goes down from
    one fold to the next.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import pyarrow.parquet as pq

from nova_bf import compute as C
from nova_bf import thresholds
from nova_bf.compute import run_compute
from nova_bf.io import Store
from nova_bf.merge import run_merge
from nova_bf.thresholds import SnapshotPublisher, ThresholdExchange

from test_threshold_exchange import (  # sibling test module (tests/ is on sys.path)
    RUN, TEST_DEVICE, _assert_same, _cfg, _dataset, _manifests, _wait_for,
)


# ------------------------------------------------------------- fp16 floor

def _adversarial_f32() -> np.ndarray:
    f16 = np.arange(0, 1 << 16, dtype=np.uint32).astype(np.uint16).view(np.float16)
    f16 = f16[np.isfinite(f16)].astype(np.float32)
    nxt = np.nextafter(f16, np.float32(np.inf))
    prv = np.nextafter(f16, np.float32(-np.inf))
    # Exact midpoints between neighbouring float16 values (ties).
    s16 = np.sort(np.unique(f16))
    mid = ((s16[:-1].astype(np.float64) + s16[1:]) / 2).astype(np.float32)
    special = np.array([
        0.0, -0.0, np.inf, -np.inf, np.nan, -np.nan,
        65504.0, 65504.01, 65519.99, 65520.0, 65536.0, 1e6, 3.4e38,
        -65504.0, -65504.01, -65520.0, -1e6, -3.4e38,
        5.96e-8, 2.98e-8, 2.9802322e-08, 1e-9, -1e-9, -5.96e-8, 6.1e-5, 6.097e-5,
        np.finfo(np.float32).tiny, np.finfo(np.float32).tiny / 8,    # float32 subnormal
        -np.finfo(np.float32).tiny / 8,
    ], np.float32)
    rng = np.random.default_rng(0)
    rnd = np.concatenate([rng.standard_normal(20000), rng.uniform(-7e4, 7e4, 20000),
                          rng.uniform(-1e-4, 1e-4, 20000)]).astype(np.float32)
    return np.concatenate([f16, nxt, prv, mid, special, rnd])


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fp16_floor_tensor_is_bit_identical_to_numpy(dev):
    a = _adversarial_f32()
    want = thresholds.fp16_floor(a)
    got = thresholds.fp16_floor_tensor(torch.from_numpy(a).to(dev)).cpu().numpy()
    assert got.dtype == np.float16
    np.testing.assert_array_equal(got.view(np.uint16), want.view(np.uint16))
    fin = np.isfinite(a)
    assert (got.astype(np.float32)[fin] <= a[fin]).all()
    assert (got[~fin] == -np.inf).all()
    # Input untouched, 2-D shapes too.
    a2 = a[: (a.size // 7) * 7].reshape(-1, 7)
    t = torch.from_numpy(a2.copy()).to(dev)
    got2 = thresholds.fp16_floor_tensor(t).cpu().numpy()
    np.testing.assert_array_equal(got2.view(np.uint16), thresholds.fp16_floor(a2).view(np.uint16))
    np.testing.assert_array_equal(t.cpu().numpy(), a2)


# ------------------------------------------------------- growing interval

def _ex(tmp_path, rank=0, nj=2, sizes=None, **kw):
    kw.setdefault("refresh_s", 3600.0)
    kw.setdefault("publish_min_interval_s", 0.0)
    return ThresholdExchange(Store(str(tmp_path)), RUN, rank, nj, sizes or {"d": (6, 3)}, **kw)


def test_snapshot_interval_grows_within_bounds(tmp_path, monkeypatch):
    for k in ("NOVA_BF_THR_PUBLISH_MIN_S", "NOVA_BF_THR_PUBLISH_MAX_S",
              "NOVA_BF_THR_PUBLISH_GROWTH", "NOVA_BF_THR_APPLY_MAX_S"):
        monkeypatch.delenv(k, raising=False)
    ex = _ex(tmp_path, refresh_s=5.0, publish_min_interval_s=1.0)
    try:
        assert ex.snapshot_min_s == 2.5 and ex.snapshot_max_s == 30.0
        assert ex.apply_max_s == 10.0
        ap = [ex.apply_interval(t) for t in (0, 50, 99, 100, 300, 1e6, -5)]
        assert ap == [2.5, 5.0, pytest.approx(9.9), 10.0, 10.0, 10.0, 2.5]
        iv = [ex.snapshot_interval(t) for t in (0, 10, 25, 50, 100, 299, 300, 1e6, -5)]
        assert iv[0] == 2.5 and iv[1] == 2.5 and iv[-1] == 2.5
        assert iv[3] == 5.0 and iv[4] == 10.0 and iv[6] == 30.0 and iv[7] == 30.0
        assert all(b >= a for a, b in zip(iv[:-1], iv[1:-1]))       # non-decreasing in time
        assert all(2.5 <= x <= 30.0 for x in iv)
    finally:
        ex.close(final=False)
    monkeypatch.setenv("NOVA_BF_THR_PUBLISH_MIN_S", "4")
    monkeypatch.setenv("NOVA_BF_THR_PUBLISH_MAX_S", "2")        # below min: clamped up to min
    monkeypatch.setenv("NOVA_BF_THR_PUBLISH_GROWTH", "bogus")   # invalid: default kept
    monkeypatch.setenv("NOVA_BF_THR_APPLY_MAX_S", "1")          # below min: clamped up to min
    ex = _ex(tmp_path / "b", refresh_s=5.0)
    try:
        assert (ex.snapshot_min_s, ex.snapshot_max_s, ex.snapshot_growth) == (4.0, 4.0, 0.1)
        assert ex.snapshot_interval(0) == ex.snapshot_interval(1e9) == 4.0
        assert ex.apply_max_s == 4.0 and ex.apply_interval(1e9) == 4.0
    finally:
        ex.close(final=False)


# -------------------------------------------------------------- union_kth

@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if TEST_DEVICE.startswith("cuda") else []))
def test_union_kth_is_the_kth_best_of_unsorted_lists(dev, monkeypatch):
    """Own and peer lists arrive in no particular order (a peer's list is a
    `topk(sorted=False)` result); the bound is the k-th best of their union,
    which a reference that sorts everything must reproduce exactly."""
    real_topk = torch.topk

    def topk(x, k, *a, sorted=True, **kw):
        # CPU torch returns unsorted top-k in order anyway; shuffle it the
        # way CUDA may, so relying on that order fails on every device.
        r = real_topk(x, k, *a, sorted=sorted, **kw)
        if sorted:
            return r
        perm = torch.randperm(r.values.shape[-1], device=r.values.device)
        return type(r)((r.values[..., perm], r.indices[..., perm]))

    monkeypatch.setattr(torch, "topk", topk)
    rng = np.random.default_rng(3)
    h, k = 37, 9
    own = rng.standard_normal((h, 5)).astype(np.float32)
    peers = [rng.standard_normal((h, 4)).astype(np.float16),
             rng.standard_normal((h, 3)).astype(np.float16)]
    own[0, 2] = np.nan; own[1, :] = -np.inf; peers[0][2, 1] = np.inf  # non-finite: -inf
    got = thresholds.union_kth(torch.from_numpy(own).to(dev), peers, k, dev,
                               chunk=8).cpu().numpy()
    cat = np.concatenate([own] + [p.astype(np.float32) for p in peers], axis=1)
    cat = np.where(np.isfinite(cat), cat, -np.inf)
    want = -np.sort(-cat, axis=1)[:, k - 1]
    np.testing.assert_array_equal(got, want)
    # Fewer candidates than k in total: no bound.
    assert (thresholds.union_kth(torch.from_numpy(own).to(dev), peers[1:], k, dev)
            .cpu().numpy() == -np.inf).all()


# ----------------------------------------------------- SnapshotPublisher

class _FakePublish:
    """Records what it is handed; `gate` blocks the hand-over, `fail` raises."""

    def __init__(self):
        self.gate = threading.Event(); self.gate.set()
        self.fail = None
        self.handed = []
        self.inflight = 0
        self.max_inflight = 0
        self.lock = threading.Lock()

    def __call__(self, arrays):
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            self.gate.wait(30)
            if self.fail is not None:
                raise self.fail
            self.handed.append({n: np.array(a) for n, a in arrays.items()})
        finally:
            with self.lock:
                self.inflight -= 1


def test_snapshot_publisher_one_in_flight_never_above_source():
    fx = _FakePublish()
    pub = SnapshotPublisher(fx)
    rng = np.random.default_rng(3)
    src = rng.standard_normal((50, 8)).astype(np.float32)
    src[0, 0] = np.nan; src[1, 1] = np.inf; src[2, 2] = 1e6
    fx.gate.clear()
    snap = thresholds.fp16_floor_tensor(torch.from_numpy(src))
    assert pub.submit({"d": snap})
    assert _wait_for(lambda: fx.inflight == 1)
    assert pub.busy
    # While one is in flight, more submits are dropped, not queued.
    for _ in range(5):
        assert not pub.submit({"d": snap})
    assert pub.stats["dropped_busy"] == 5
    with pytest.raises(RuntimeError):
        pub.run_inline({"d": snap})
    fx.gate.set()
    assert pub.wait(10) and not pub.busy
    # Many quick submits of rising lists: never two at once, never above.
    for i in range(1, 200):
        pub.submit({"d": thresholds.fp16_floor_tensor(torch.from_numpy(src + i * 1e-3))})
    assert pub.wait(10)
    assert fx.max_inflight == 1
    fin = np.isfinite(src)
    for got in fx.handed:
        g = got["d"]
        assert g.dtype == np.float16
        assert (g.astype(np.float32)[fin] <= (src + 0.2)[fin]).all()
    first = fx.handed[0]["d"]
    np.testing.assert_array_equal(first.view(np.uint16), thresholds.fp16_floor(src).view(np.uint16))
    assert first[0, 0] == -np.inf and first[1, 1] == -np.inf and first[2, 2] == np.float16(65504)
    assert pub.stats["completed"] == len(fx.handed) and pub.take_error() is None


def test_snapshot_publisher_reports_background_errors_once():
    fx = _FakePublish()
    pub = SnapshotPublisher(fx)
    fx.fail = OSError("injected")
    snap = {"d": torch.zeros((3, 2), dtype=torch.float16)}
    for n in (1, 2):
        assert pub.submit(snap) and pub.wait(10)
        assert pub.consecutive_failures == n
    err = pub.take_error()
    assert isinstance(err, OSError) and pub.take_error() is None
    assert pub.stats["failed"] == 2 and not pub.busy
    fx.fail = None
    assert pub.submit(snap) and pub.wait(10) and pub.take_error() is None
    assert pub.consecutive_failures == 0          # a success resets the count
    pub.close()
    assert not pub.submit(snap)                    # closed: refused
    pub.run_inline(snap)                           # the final publish still works
    assert len(fx.handed) == 2


def test_snapshot_stream_is_distinct_from_the_scan_streams(monkeypatch):
    """Pooled CUDA streams can alias; the snapshot's copy stream must not be
    the pass-one or H2D stream, or the copy would serialise with them."""

    class Stream:
        # Pool of 3: the snapshot's first two draws collide with the others.
        draws = iter([7, 8, 7, 8, 9, 7, 8, 9])

        def __init__(self, device=None):
            self.cuda_stream = next(Stream.draws)

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(C, "_DEVICE_STREAMS", {})
    monkeypatch.setattr(C, "_SNAPSHOT_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    snap = C._thr_snapshot_stream("cuda")
    taken = {s_.cuda_stream for s_ in C._device_streams(torch.device("cuda", 0))}
    assert taken == {7, 8} and snap.cuda_stream == 9
    assert C._thr_snapshot_stream("cuda:0") is snap
    assert C._thr_snapshot_stream("cpu") is None


# --------------------------------------------------------------- end to end

def _single(tmp_path, cdir, qpath, multi=True):
    out = tmp_path / "single"; out.mkdir()
    return {n: pq.read_table(p).to_pydict()
            for n, p in run_compute(_cfg(cdir, qpath, out, False, multi=multi),
                                    num_jobs=None).items()}


def _sharded(tmp_path, name, cdir, qpath, exchange, nj=2, multi=True):
    out = tmp_path / name; out.mkdir()
    cfg = _cfg(cdir, qpath, out, exchange, multi=multi)
    assert cfg.params.trim_partials
    for r in range(nj):
        run_compute(cfg, num_jobs=nj, job_rank=r)
    merged = {n: pq.read_table(p).to_pydict() for n, p in run_merge(cfg).items()}
    return merged, _manifests(str(out)), cfg


def _interval(monkeypatch, v: str):
    monkeypatch.setenv("NOVA_BF_THR_PUBLISH_MIN_S", v)
    monkeypatch.setenv("NOVA_BF_THR_PUBLISH_MAX_S", v)


@pytest.mark.parametrize("interval", ["tiny", "huge"])
@pytest.mark.parametrize("background", [True, False])
def test_two_ranks_identical_whatever_the_publish_schedule(tmp_path, monkeypatch,
                                                           interval, background):
    monkeypatch.setenv("NOVA_BF_DEVICE", TEST_DEVICE)
    _interval(monkeypatch, "0" if interval == "tiny" else "1000000")
    monkeypatch.setattr(C, "_snapshot_in_background", lambda device: background)
    cdir, qpath = _dataset(tmp_path, n_files=8, rows=30, n_q=24, seed=11)
    single = _single(tmp_path, cdir, qpath)
    off, _, _ = _sharded(tmp_path, "off", cdir, qpath, False)
    on, mans, _ = _sharded(tmp_path, "on", cdir, qpath, True)
    _assert_same(off, single)
    _assert_same(on, single)
    stats = [m["params"]["threshold_exchange_stats"] for m in mans]
    for st in stats:
        nf = st["publish_calls"] - 1
        assert st["enabled"] and st["publish_failures"] == 0 and st["apply_failures"] == 0
        sn = st["snapshots"]
        taken = sn["submitted"] + sn["inline"]
        if interval == "tiny":
            # Every file boundary takes a snapshot unless one is in flight.
            assert st["publish_skipped_interval"] == 0
            assert taken + st["publish_skipped_busy"] >= nf + 1
        else:
            # Only the first file boundary and the final publish.
            assert st["publish_skipped_interval"] == nf - 1
            assert taken == 2
        assert (st["publish_snapshots_async"] >= 1) == background
        assert st["publishes"] >= 1
    assert stats[1]["versions_applied"] >= 1


def test_two_ranks_identical_with_the_snapshot_in_many_row_chunks(tmp_path, monkeypatch):
    """The snapshot is built a chunk of query rows at a time; a chunk size
    that does not divide the row count must still publish every row."""
    monkeypatch.setenv("NOVA_BF_DEVICE", TEST_DEVICE)
    _interval(monkeypatch, "0")
    monkeypatch.setattr(C, "_THR_CHUNK_ROWS", 7)
    cdir, qpath = _dataset(tmp_path, n_files=9, rows=30, n_q=24, seed=13)
    single = _single(tmp_path, cdir, qpath)
    on, mans, _ = _sharded(tmp_path, "on", cdir, qpath, True, nj=3)
    _assert_same(on, single)
    stats = [m["params"]["threshold_exchange_stats"] for m in mans]
    assert all(st["publish_failures"] == 0 and st["apply_failures"] == 0 for st in stats)
    assert sum(st["versions_applied"] for st in stats) >= 1


@pytest.mark.parametrize("chunk_rows", [8192, 7])
def test_three_ranks_publish_the_best_of_the_own_top_k(tmp_path, monkeypatch, chunk_rows):
    """At 3 ranks the published width is below k, so the snapshot keeps the
    best `publish_width` of each query's own top-k: rounded toward -inf, they
    must equal the highest scores the rank's own partial reports (keeping the
    worst ones instead would still be sound, but would show up here)."""
    monkeypatch.setenv("NOVA_BF_DEVICE", TEST_DEVICE)
    _interval(monkeypatch, "0")
    monkeypatch.setattr(C, "_THR_CHUNK_ROWS", chunk_rows)
    cdir, qpath = _dataset(tmp_path, n_files=9, rows=30, n_q=20, seed=17)
    out = tmp_path / "o"; out.mkdir()
    cfg = _cfg(cdir, qpath, out, True, multi=True)
    seen = []
    real = ThresholdExchange.publish

    def spy(self, arrays):
        seen.append({n: np.array(a) for n, a in arrays.items()})
        return real(self, arrays)

    monkeypatch.setattr(ThresholdExchange, "publish", spy)
    # Alone (no peer has published), nothing is trimmed from the partial.
    parts = run_compute(cfg, num_jobs=3, job_rank=0)
    final = seen[-1]
    for spec in cfg.searches:
        w = thresholds.publish_width(spec.k, 3)
        assert w < spec.k
        got = final[spec.name]
        assert got.dtype == np.float16 and got.shape[1] == w
        scores = pq.read_table(parts[spec.name]).to_pydict()["hit_scores"]
        assert got.shape[0] == len(scores)
        for row, hits in zip(got, scores):
            best = np.sort(np.asarray(hits, np.float32))[::-1][:w]
            want = np.full(w, -np.inf, np.float16)
            want[:best.size] = thresholds.fp16_floor(best)
            np.testing.assert_array_equal(np.sort(row)[::-1].view(np.uint16),
                                          want.view(np.uint16))


def _count_union(monkeypatch):
    calls = {"n": 0}
    real = thresholds.union_kth

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(thresholds, "union_kth", spy)
    return calls


def _rank1_stats(out):
    return [m for m in _manifests(str(out))
            if m["sharding"]["job_rank"] == 1][0]["params"]["threshold_exchange_stats"]


def test_fold_is_skipped_while_no_peer_list_changed(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_BF_DEVICE", TEST_DEVICE)
    _interval(monkeypatch, "0")
    cdir, qpath = _dataset(tmp_path, n_files=8, rows=30, n_q=20, seed=2)
    out = tmp_path / "o"; out.mkdir()
    cfg = _cfg(cdir, qpath, out, True, multi=True)
    run_compute(cfg, num_jobs=2, job_rank=0)        # rank 0 finished: its list is final
    calls = _count_union(monkeypatch)
    run_compute(cfg, num_jobs=2, job_rank=1)
    st = _rank1_stats(out)
    # One fold at startup (rank 0's list arrives) and the forced end-of-scan
    # one; every per-file apply in between found nothing new.
    assert st["versions"] == 1
    assert calls["n"] == 2 * len(cfg.searches), (calls, st)
    assert st["applies"] == 2
    assert st["apply_skipped_unchanged"] == st["apply_calls"] - 2 >= 1
    assert st["apply_skipped_interval"] == 0


class _AlwaysNewer(ThresholdExchange):
    """Reports a newer peer version at every check, as with many peers
    publishing: only the rate limit can then skip a fold."""

    def current_version(self):
        self._fake = getattr(self, "_fake", 0) + 1
        return self._version + self._fake


@pytest.mark.parametrize("interval", ["0", "1000000"])
def test_fold_is_rate_limited_by_the_snapshot_interval(tmp_path, monkeypatch, interval):
    monkeypatch.setenv("NOVA_BF_DEVICE", TEST_DEVICE)
    _interval(monkeypatch, interval)
    cdir, qpath = _dataset(tmp_path, n_files=8, rows=30, n_q=20, seed=4)
    single = _single(tmp_path, cdir, qpath)
    out = tmp_path / "o"; out.mkdir()
    cfg = _cfg(cdir, qpath, out, True, multi=True)
    run_compute(cfg, num_jobs=2, job_rank=0)
    monkeypatch.setattr(thresholds, "ThresholdExchange", _AlwaysNewer)
    calls = _count_union(monkeypatch)
    run_compute(cfg, num_jobs=2, job_rank=1)
    st = _rank1_stats(out)
    per_file = st["apply_calls"] - 2                 # minus startup and final
    n = len(cfg.searches)
    assert st["apply_skipped_unchanged"] == 0 and per_file >= 1
    if interval == "0":
        assert st["apply_skipped_interval"] == 0
        assert calls["n"] == n * (per_file + 2)
    else:
        # Startup fold, then nothing until the forced end-of-scan fold.
        assert st["apply_skipped_interval"] == per_file
        assert calls["n"] == 2 * n
    merged = {nm: pq.read_table(p).to_pydict() for nm, p in run_merge(cfg).items()}
    _assert_same(merged, single)


def test_applied_bound_never_goes_down_between_folds(tmp_path, monkeypatch):
    """A later fold may compute a LOWER bound than an earlier one (here: the
    peer's list is gone by then). The kept bound must stay the higher one:
    replacing it instead of taking the maximum would show up as a lower
    `applied_threshold` than the startup fold produced."""
    monkeypatch.setenv("NOVA_BF_DEVICE", TEST_DEVICE)
    _interval(monkeypatch, "0")
    cdir, qpath = _dataset(tmp_path, n_files=8, rows=30, n_q=20, seed=6)
    single = _single(tmp_path, cdir, qpath, multi=False)
    out = tmp_path / "o"; out.mkdir()
    cfg = _cfg(cdir, qpath, out, True, multi=False)
    run_compute(cfg, num_jobs=2, job_rank=0)
    real = thresholds.union_kth
    first = []

    def union(own, peers, k, device, **kw):
        if not first:                       # the startup fold: the real bound
            first.append(real(own, peers, k, device, **kw).cpu().numpy())
            return real(own, peers, k, device, **kw)
        # Every later fold: no bound at all (valid, and lower).
        return torch.full((own.shape[0],), float("-inf"), device=own.device)

    monkeypatch.setattr(thresholds, "union_kth", union)
    monkeypatch.setattr(thresholds, "ThresholdExchange", _AlwaysNewer)
    run_compute(cfg, num_jobs=2, job_rank=1)
    st = _rank1_stats(out)
    assert st["applies"] >= 3                       # startup, mid-scan, final
    (p1,) = [p for p in (out.rglob("rank001.parquet"))]
    applied = pq.read_table(p1, columns=["applied_threshold"]).column(0).to_numpy()
    want = thresholds.lower_for_slack(first[0], DIM_FOR_SLACK)
    fin = np.isfinite(want)
    assert fin.any()
    np.testing.assert_array_equal(applied[fin], want[fin])
    merged = {nm: pq.read_table(p).to_pydict() for nm, p in run_merge(cfg).items()}
    _assert_same(merged, single)


DIM_FOR_SLACK = 8      # `_dataset`'s vector dimension (dense: the scored dimension)
