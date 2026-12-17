"""io_tune: file selection (nova-bf's include/exclude), the recommendation rule,
and one end-to-end sweep on a tiny local sharded corpus (native reads of local
paths, no GPU, no S3)."""
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bench.data import io_tune, sources
from bench.data.sources import FileRef

pytest.importorskip("rust_fetch")


def _fake_cgroup_parent(tmp_path, monkeypatch):
    """A directory that looks like a cgroup v2 parent with the memory controller (plain files:
    nothing is enforced), whose cgroups are plain directories."""
    import shutil
    parent = tmp_path / "cg"
    parent.mkdir(exist_ok=True)
    (parent / "cgroup.controllers").write_text("cpu memory pids\n")
    (parent / "cgroup.subtree_control").write_text("memory pids\n")
    monkeypatch.setattr(io_tune.contain._Writer, "rmdir", lambda self, p: shutil.rmtree(p))
    monkeypatch.setenv(io_tune.contain.PARENT_ENV, str(parent))
    return parent


@pytest.fixture(autouse=True)
def _hermetic(tmp_path, monkeypatch):
    """No test here touches the machine's real cgroups or the real ring-segment cleanup: the
    cleanup looks in a private directory, and each setting runs in its own process inside a
    fake cgroup parent (the containment path, nothing enforced) unless a test says otherwise."""
    shm = tmp_path / "shm"
    shm.mkdir()
    monkeypatch.setattr(io_tune, "SHM_DIR", str(shm))
    return _fake_cgroup_parent(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def _no_host_nic(request, monkeypatch):
    """The corpora here are local files, so no NIC carries their reads, yet the tune samples
    the host's default-route NIC and checks each pass's rate against it. At the few MB/s these
    tiny corpora read at, unrelated traffic on that NIC can pass the check's minimum share and
    get an honest pass excluded, failing tests at random. So no NIC is sampled here. The NIC
    check's own tests feed it synthetic traces and never consult the host's NIC; a test that
    needs real sampling opts out with ``@pytest.mark.real_nic``."""
    if request.node.get_closest_marker("real_nic") is None:
        monkeypatch.setattr(io_tune, "default_iface", lambda: None)


def _uncontained(monkeypatch, why="no cgroup v2 at /x"):
    monkeypatch.setattr(io_tune.contain, "detect", lambda cap: (None, why))


def _in_process(monkeypatch):
    """Each harness setting runs in this process (sweep_one as its child would run it), so a
    monkeypatch of the read path reaches it; the cap a contained setting would get is passed
    the same way."""
    def run_setting(cfg, a, fs, files, footers, iface, cont, system="harness"):
        return io_tune.sweep_one(cfg, a, fs, files, footers, iface, system,
                                 mem_cap_bytes=io_tune.setting_cap(a) if cont is not None
                                 else None)
    monkeypatch.setattr(io_tune, "run_setting", run_setting)


def _corpus(root, shards=2, per=6, rows=100, d=16, dtype=np.float32):
    """12 files by default: enough for a steady window (io_tune.steady_window) at two
    downloads with three waves."""
    rng = np.random.default_rng(0)
    for s in range(shards):
        os.makedirs(root / f"data/{s:03d}", exist_ok=True)
        for f in range(per):
            x = rng.standard_normal((rows, d), dtype=np.float32).astype(dtype)
            pq.write_table(pa.table({"id": [f"{s}-{f}-{i}" for i in range(rows)],
                                     "emb": pa.array(list(x), pa.list_(pa.from_numpy_dtype(dtype)))}),
                           str(root / f"data/{s:03d}/f{f}.parquet"), row_group_size=rows)
    return root / "data"


def test_filter_files_is_nova_bfs_rule():
    files = [FileRef(p, 1) for p in ("b/000/x.parquet", "b/001/y.parquet", "b/prep/z.parquet")]
    keep = lambda inc, exc: [f.path for f in io_tune.filter_files(files, inc, exc)]
    assert keep(r"/\d{3}/", None) == ["b/000/x.parquet", "b/001/y.parquet"]
    assert keep(None, "/prep/") == ["b/000/x.parquet", "b/001/y.parquet"]
    assert keep(r"/\d{3}/", "/001/") == ["b/000/x.parquet"]  # include first, then exclude
    assert keep(None, None) == [f.path for f in files]


def _t(p, c, gbps, readers=None, m=16, mem=None, lo=None, hi=None):
    return {"prefetch": p, "conc": c, "part_mib": m, "readers": readers or p, "GBps": gbps,
            "GBps_min": gbps if lo is None else lo, "GBps_max": gbps if hi is None else hi,
            "mem_peak_GB": mem, "wall_s": 1.0}


TABLE = [_t(4, 512, 1.0), _t(8, 512, 2.9), _t(16, 512, 3.0), _t(8, 1024, 2.95)]


def test_recommend_picks_the_cheapest_setting_that_is_good_enough():
    # no ceiling: within 3% of the best median (3.0 -> 2.91): 8/512 is too slow by a hair,
    # 8/1024 and 16/512 qualify; fewer files in flight wins
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.03)
    assert (rec["prefetch"], rec["conc"]) == (8, 1024) and bar == pytest.approx(2.91)
    assert basis == "best"
    # with a need the cheapest setting meeting it wins
    rec, _, basis = io_tune.recommend(TABLE, 0.9, 0.03)
    assert (rec["prefetch"], rec["conc"]) == (4, 512) and basis == "gpu"
    # nothing meets it: the fastest, so the verdict can say NOT SUSTAINED
    rec, _, _ = io_tune.recommend(TABLE, 5.0, 0.03)
    assert rec["GBps"] == 3.0


def test_recommend_bar_is_within_of_the_lower_of_ceiling_and_best():
    # ceiling at the best: bar = 0.95 x 3.0 = 2.85; 8/512 (2.9) is the smallest setting at or
    # above it, although 16/512 is faster
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.05, ceiling=3.0)
    assert (rec["prefetch"], rec["conc"]) == (8, 512) and bar == pytest.approx(2.85)
    assert basis == "best"
    # a ceiling above the best does not raise the bar (the best is at or under the network)
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.03, ceiling=10.0)
    assert basis == "best" and bar == pytest.approx(2.91) and (rec["prefetch"], rec["conc"]) == (8, 1024)
    # a ceiling below the best caps the bar: 0.99 x 2.93 = 2.9007, which 8/1024 reaches;
    # 0.99 x the best (3.0) would be 2.97, which only 16/512 reaches
    rec, bar, basis = io_tune.recommend(TABLE, None, 0.01, ceiling=2.93)
    assert (rec["prefetch"], rec["conc"]) == (8, 1024) and basis == "ceiling"
    assert bar == pytest.approx(0.99 * 2.93)
    # a median exactly at the bar counts (no ceiling, 25 %: bar 0.75 x 4.0 = 3.0)
    t = TABLE + [_t(32, 512, 4.0)]
    rec, bar, _ = io_tune.recommend(t, None, 0.25)
    assert bar == 3.0 and (rec["prefetch"], rec["conc"]) == (16, 512)


def test_recommend_cost_order():
    # fewer files in flight first, then fewer GETs, readers, smaller parts
    tie = [_t(16, 512, 3.0), _t(8, 1024, 3.0), _t(8, 512, 3.0, m=32), _t(8, 512, 3.0, m=16),
           _t(8, 512, 3.0, readers=4, m=64)]
    rec, _, _ = io_tune.recommend(tie, None, 0.03, ceiling=3.0)
    assert (rec["prefetch"], rec["conc"], rec["readers"], rec["part_mib"]) == (8, 512, 4, 64)
    rec, _, _ = io_tune.recommend(tie[:4], None, 0.03, ceiling=3.0)
    assert (rec["prefetch"], rec["conc"], rec["part_mib"]) == (8, 512, 16)


def test_recommend_is_monotone_in_the_ceiling():
    """a higher ceiling never makes the pick cheaper, and no ceiling's pick costs more than
    the no-ceiling pick (the bar never exceeds (1 - within) x the best median)"""
    rng = np.random.default_rng(3)
    for _ in range(200):
        table = [_t(int(p), int(c), float(g)) for p, c, g in
                 zip(rng.choice([2, 4, 8, 16, 32], 8), rng.choice([256, 512, 1024], 8),
                     rng.uniform(0.5, 3.0, 8))]
        free, _, _ = io_tune.recommend(table, None, 0.03)
        prev = None
        for ceiling in np.linspace(0.1, 4.0, 40):
            rec, bar, _ = io_tune.recommend(table, None, 0.03, ceiling=float(ceiling))
            assert io_tune.cost(rec) <= io_tune.cost(free)
            assert bar <= 0.97 * max(t["GBps"] for t in table) + 1e-12
            if prev is not None:
                assert io_tune.cost(rec) >= io_tune.cost(prev)
            prev = rec


def test_recommend_skips_settings_over_the_memory_cap():
    table = [_t(4, 512, 3.0, mem=50.0), _t(8, 512, 3.0, mem=10.0)]
    rec, _, _ = io_tune.recommend(table, None, 0.03, ceiling=3.0, mem_cap=20.0)
    assert rec["prefetch"] == 8
    assert io_tune.recommend(table, None, 0.03, ceiling=3.0, mem_cap=5.0) == (None, None, None)


def test_close_calls_are_the_settings_within_their_spread_of_the_bar():
    table = [_t(4, 512, 2.80, lo=2.70, hi=2.95),   # 0.1 below the bar, spread 0.25: close
             _t(8, 512, 2.95, lo=2.94, hi=2.96),   # 0.05 above, spread 0.02: clear
             _t(16, 512, 2.92, lo=2.88, hi=2.93),  # 0.02 above, spread 0.05: close
             _t(32, 512, 2.50)]                    # one value, far below: clear
    got = {t["prefetch"] for t in io_tune.close_calls(table, 2.90)}
    assert got == {4, 16}
    lines = io_tune.format_table(table, 3.0, 4, bar=2.90)
    assert [l.endswith("close call") for l in lines[1:]] == [False, True, True, False]
    assert "min" in lines[0] and "max" in lines[0] and "% ceiling" in lines[0]


def test_ceiling_is_the_best_floor_median():
    rows = [{"files_in_flight": 4, "conc": 1, "part_mib": 1, "GBps": g, "wall_s": 1.0}
            for g in (1.0, 9.0, 2.0)] + \
           [{"files_in_flight": 8, "conc": 1, "part_mib": 1, "GBps": g, "wall_s": 1.0}
            for g in (3.0, 3.0, 3.0)] + \
           [{"files_in_flight": 16, "conc": 1, "part_mib": 1, "error": "x"}]
    ft = io_tune.summarise(rows, ["files_in_flight", "conc", "part_mib"])
    assert io_tune.ceiling_of(ft) == 3.0          # the 4-file median is 2.0 despite one 9.0
    assert {t["files_in_flight"]: (t["GBps_min"], t["GBps_max"]) for t in ft} == \
        {4: (1.0, 9.0), 8: (3.0, 3.0)}
    assert io_tune.ceiling_of([]) is None


def test_pick_files_lasts_the_pass_and_two_waves():
    files = [FileRef(f"f{i}", 10**9) for i in range(100)]
    got, why = io_tune.pick_files(files, 0, 20, 3.0, 8)
    assert len(got) == 60 and "20 s" in why                   # 60 GB at 3 GB/s
    assert len(io_tune.pick_files(files, 0, 20, 3.0, 64)[0]) == 64   # two waves of 32
    assert len(io_tune.pick_files(files, 7, 20, 3.0, 64)[0]) == 7    # explicit wins
    assert len(io_tune.pick_files(files, 0, 0, 3.0, 64)[0]) == 100   # no rule: all
    assert len(io_tune.pick_files(files[:5], 0, 20, 3.0, 8)[0]) == 5


class _FakeClient:
    def __init__(self):
        self.heads, self.reads = [], []

    def head(self, url):
        self.heads.append(url)
        return 0, f"etag-{url}"

    def read_ranges_into(self, url, buf, ranges, if_match=None):
        (off, n, dst), = ranges
        assert dst == 0 and n <= len(buf) and if_match == f"etag-{url}"
        self.reads.append((url, off, n, len(buf)))
        return n


class _StatsClient(_FakeClient):
    """A client whose download counters grow: one stall and two retries per object."""

    stall_timeout_s = 10.0

    def __init__(self):
        super().__init__()
        self.n = {"gets": 0, "retries": 0, "stalls": 0, "part_timeouts": 0, "errors": 0,
                  "failed_parts": 0, "head_failures": 0}

    def head(self, url):
        self.n["stalls"] += 1
        self.n["retries"] += 2
        return super().head(url)

    def fetch_stats(self):
        return dict(self.n)


def test_floor_rows_record_each_object_and_the_clients_stalls():
    """per pass: every object's start and end (the receipts file), the slowest object, the
    idle tail after the last one, and the client's counters over the pass alone"""
    files = [FileRef(f"/o{i}", 2**20) for i in range(6)]
    url = {r.path: r.path for r in files}
    rows = io_tune.floor_one(files, url, _StatsClient(), 2, 4, 1, 2, None, 0.15, 1)
    for r in rows:
        assert (r["fetch_stalls"], r["fetch_retries"], r["fetch_errors"]) == (6, 12, 0)
        assert r["stall_timeout_s"] == 10.0
        spans = r["file_spans"]
        assert sorted(p for p, _, _ in spans) == sorted(url) and all(b <= e for _, b, e in spans)
        assert r["max_file_s"] == pytest.approx(max(e - b for _, b, e in spans))
        assert 0 <= r["tail_idle_s"] <= r["wall_s"]
    # a client without counters: blank, not zero
    (r,) = io_tune.floor_one(files, url, _FakeClient(), 2, 4, 1, 1, None, 0.15, 1)
    assert r["fetch_stalls"] is None and r["stall_timeout_s"] is None


def test_floor_reads_each_object_in_ranges_into_bounded_buffers():
    files = [FileRef(f"/o{i}", 10 * 2**20 + i) for i in range(5)]
    url = {r.path: r.path for r in files}
    c = _FakeClient()
    rows = io_tune.floor_one(files, url, c, 2, 4, 1, 3, None)
    assert [r["pass"] for r in rows] == [0, 1, 2] and all(r["files_in_flight"] == 2 for r in rows)
    # the whole pass is every object's bytes over the pass's wall; 5 objects at 2 in flight
    # leave no steady window with the default three waves: GBps blank, never the whole pass
    total = sum(r.size for r in files)
    assert all(r["bytes"] == total and r["GBps_pass"] == pytest.approx(total / r["wall_s"] / 1e9)
               for r in rows)
    assert all(r["steady"] is False and r["GBps"] is None for r in rows)
    assert all(r["buffers"] == 2 * io_tune.BUFFERS_PER_THREAD for r in rows)
    # buffers: each thread's share of the GETs (4 / 2 = 2 parts of 1 MiB), not the object
    assert io_tune.floor_buffer_bytes(2, 4, 2**20, 10 * 2**20) == 2 * 2**20
    assert {b for *_, b in c.reads} == {2 * 2**20}
    # one HEAD per object read: the warm-up's 2 objects, then every object in every pass
    assert len(c.heads) == 2 + 3 * len(files)
    # every pass covers every object exactly, front to back
    for r in files:
        spans = sorted((o, n) for u, o, n, _ in c.reads if u == r.path)
        per_read = [x for x in spans]
        covered = {}
        for o, n in per_read:
            covered[o] = covered.get(o, 0) + 1
        offs = sorted(covered)
        reads = 1 + 3 if r.path in ("/o0", "/o1") else 3
        assert all(covered[o] == reads for o in offs)
        assert sum(n for o, n in spans) == reads * r.size
    # a small object fits one buffer: one read per object
    assert io_tune.floor_buffer_bytes(1, 1024, 16 << 20, 1000) == 1000


def test_a_short_floor_read_fails_the_setting():
    class Short(_FakeClient):
        def read_ranges_into(self, url, buf, ranges, if_match=None):
            return super().read_ranges_into(url, buf, ranges, if_match) - 1
    files = [FileRef("/o0", 3 * 2**20)]
    with pytest.raises(IOError, match="got"):
        io_tune.floor_one(files, {"/o0": "/o0"}, Short(), 1, 1, 1, 1, None)


def test_a_failed_floor_setting_is_an_error_row(monkeypatch):
    calls = []

    def one(files, url, client, nf, *a):
        calls.append(nf)
        if nf == 4:
            raise MemoryError("no room")
        return [{"files_in_flight": nf, "conc": 1, "part_mib": 1, "pass": 0, "GBps": 1.0,
                 "wall_s": 1.0}]
    monkeypatch.setattr(io_tune, "floor_one", one)
    monkeypatch.setattr(io_tune.sources, "native_client", lambda *a: object())
    monkeypatch.setattr(io_tune, "native_url", lambda fs, p: (p, None))
    rows = io_tune.floor([FileRef("/a", 1)], None, [8, 4, 2], 1, 1, 1, None, None)
    assert calls == [8, 4, 2]                                 # the tune went on
    assert [("error" in r, r["files_in_flight"]) for r in rows] == [(False, 8), (True, 4), (False, 2)]


FLOOR_RSS = """
import resource, sys
from bench.data import io_tune
from bench.data.sources import list_parquet, native_import
native_import()
fs, files = list_parquet(sys.argv[1])
r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
io_tune.floor(files, fs, [len(files)], 4, 1, 1, None, None)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0) * 1024)
"""


def test_floor_memory_does_not_grow_with_the_object_size(tmp_path):
    """the old floor held one whole object per file in flight; this one holds GETs x part
    size. Two incompressible 48 MiB objects, 4 GETs of 1 MiB: the peak grows by far less than
    one object."""
    d = tmp_path / "big"
    d.mkdir()
    rng = np.random.default_rng(1)
    for i in range(2):
        pq.write_table(pa.table({"b": [rng.bytes(1 << 20) for _ in range(48)]}),
                       str(d / f"f{i}.parquet"), compression="none")
    size = min(os.path.getsize(d / f) for f in os.listdir(d))
    p = subprocess.run([sys.executable, "-c", FLOOR_RSS, str(d) + "/"], capture_output=True,
                       text=True, timeout=300, cwd=os.path.dirname(os.path.dirname(
                           os.path.dirname(os.path.abspath(__file__)))))
    assert p.returncode == 0, p.stderr[-2000:]
    grew = int(p.stdout.split()[-1])
    assert grew < size / 4, (grew, size)


def test_gpu_rate_from_harness_csv_and_novabf_log(tmp_path):
    c = tmp_path / "h.csv"
    c.write_text("warmup,bytes,engine_call_s,merge_s\n1,1e9,9,0\n0,4e9,1.5,0.5\n0,4e9,3.5,0.5\n")
    assert io_tune.gpu_rate_from(str(c)) == pytest.approx((2.0 + 1.0) / 2)  # warmup row ignored
    log = tmp_path / "log"
    log.write_text("bf-bench io_workers=4 gb=1.0 wall_s=9 io_wait_s=1 compute_stage_s=9\n"
                   "bf-bench io_workers=4 gb=10.0 wall_s=5 io_wait_s=1 compute_stage_s=4.0\n")
    assert io_tune.gpu_rate_from(str(log)) == pytest.approx(2.5)  # the LAST (timed) line
    old = tmp_path / "old_log"          # older logs spell the field gpu_s: still accepted
    old.write_text("bf-bench io_workers=4 gb=10.0 wall_s=5 io_wait_s=1 gpu_s=4.0\n")
    assert io_tune.gpu_rate_from(str(old)) == pytest.approx(2.5)


def test_end_to_end_sweep_on_a_sharded_corpus(tmp_path):
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    rc = io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                       "--prefetch", "1", "2", "--conc", "16", "--passes", "1",
                       "--warmup-files", "1", "--gpu-rate", "0.000001"])
    assert rc == 0
    s = json.load(open(out / "summary.json"))
    assert s["files"] == 12  # recursive listing found every shard
    assert {t["prefetch"] for t in s["sweep"]} == {1, 2}
    assert all(t["GBps"] > 0 for t in s["sweep"]) and s["floor"]
    rec = s["recommended"]
    assert rec["prefetch"] == 1  # a tiny GPU rate: the cheapest setting suffices
    assert all(t["mem_peak_GB"] > 0 for t in s["sweep"])  # measured, not estimated
    # a memory cap below every measured peak leaves nothing to recommend
    assert io_tune.recommend(s["sweep"], None, 0.03, mem_cap=1e-6) == (None, None, None)
    assert s["basis"] == "gpu" and s["ceiling_GBps"] > 0
    txt = open(out / "summary.txt").read()
    assert "verdict: SUSTAINED" in txt and "--prefetch 1 " in txt and "io_workers: 1" in txt
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 2  # one pass per setting
    assert all(r["rows"] == "1200" for r in rows)  # every pass read the whole corpus: 12 x 100
    assert s["ceiling_GBps"] == max(t["GBps"] for t in io_tune.ranked(s["floor"]))


def test_flat_listing_without_recursive_finds_nothing(tmp_path):
    data = _corpus(tmp_path)
    with pytest.raises(FileNotFoundError):
        io_tune.main([str(data), "--column", "emb", "--out", str(tmp_path / "o"), "--no-floor"])


@pytest.mark.slow
def test_nova_bf_config_drives_selection_columns_and_baseline(tmp_path):
    pytest.importorskip("nova_bf.config")
    data = _corpus(tmp_path)
    cfg = tmp_path / "nb.yaml"
    cfg.write_text(f"""
corpus: {{path: {data}, dense_column: emb, id_column: id, include: '/000/'}}
queries: {{path: {tmp_path}/q.parquet, dense_column: emb}}
output: {{path: {tmp_path}/o}}
params: {{io_workers: 3, rust_fetch_concurrency: 24, rust_fetch_part_mib: 8}}
searches: [{{vector_type: dense, metric: cosine, k: 5}}]
""")
    nb = io_tune.from_nova_bf_config(str(cfg))
    assert (nb["column"], nb["side_columns"], nb["io_workers"], nb["conc"], nb["part_mib"]) \
        == ("emb", ["id"], 3, 24, 8)
    out = tmp_path / "out"
    assert io_tune.main(["--config", str(cfg), "--out", str(out), "--prefetch", "1",
                         "--conc", "16", "--part-mib", "16", "--passes", "1",
                         "--warmup-files", "0", "--no-floor"]) == 0
    s = json.load(open(out / "summary.json"))
    assert s["files"] == 6  # include '/000/' kept one shard of two
    # the config's own setting was swept alongside the flags' grid
    got = {(t["prefetch"], t["conc"], t["part_mib"]) for t in s["sweep"]}
    assert (3, 24, 8) in got and (1, 16, 16) in got
    txt = open(out / "summary.txt").read()
    assert "side columns nova-bf also fetches: id" in txt and "your config (io_workers 3" in txt


def _rec_source(monkeypatch):
    """Record what every ParquetSource of the sweep is built with (the real one is built)."""
    seen = []
    real = io_tune.ParquetSource

    def make(*a, **kw):
        seen.append((a, kw))
        return real(*a, **kw)
    monkeypatch.setattr(io_tune, "ParquetSource", make)
    return seen


@pytest.mark.parametrize("scope,per_reader", [("total", 8), ("per-file", 16)])
def test_the_sweep_reads_as_a_gpu_leg(tmp_path, monkeypatch, scope, per_reader):
    """stored dtype (float16 here, never widened on the host), the GET scope and the overlap
    slots given, and a ring that counts them"""
    _in_process(monkeypatch)
    data = _corpus(tmp_path, dtype=np.float16)
    seen = _rec_source(monkeypatch)
    drains = []
    real_drain = io_tune.drain
    monkeypatch.setattr(io_tune, "drain",
                        lambda s, f, n=None, *rest: drains.append(n) or real_drain(s, f, n, *rest))
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "2", "--conc", "16", "--passes", "2", "--warmup-files", "1",
                         "--no-floor", "--range-scope", scope, "--extra-slots", "2"]) == 0
    (a, kw), = seen
    assert a[4] is None                                       # dtype: the stored one
    assert kw["range_scope"] == scope and kw["extra_slots"] == 2 and kw["read_mode"] == "native"
    assert kw["range_concurrency"] == 16 and kw["range_bytes"] == 16 << 20
    assert drains == [1, None, None]                          # warm-up first, then the passes
    s = json.load(open(out / "summary.json"))
    t, = s["sweep"]
    # 2 in flight + 1 held + 2 overlap slots of 100 x 16 float16 values
    assert t["ring_GB"] == pytest.approx((2 + 1 + 2) * 100 * 16 * 2 / 1e9)
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert {int(r["per_reader_conc"]) for r in rows} == {per_reader}


def test_ceiling_and_rule_in_main(tmp_path, monkeypatch):
    """the ceiling is the best floor median, and caps the bar when it reads below the pipeline;
    with no floor at all the bar is the best median's"""
    data = _corpus(tmp_path)
    meds = {1: (1e-6, 3e-6, 2e-6), 2: (1e-6, 1e-6, 1e-6)}

    def one(files, url, client, nf, conc, part_mib, passes, *a):
        return [{"files_in_flight": nf, "conc": conc, "part_mib": part_mib, "pass": i,
                 "GBps": g, "wall_s": 1.0} for i, g in enumerate(meds[nf])]
    monkeypatch.setattr(io_tune, "floor_one", one)
    out = tmp_path / "out"
    args = [str(data), "--column", "emb", "--recursive", "--prefetch", "1", "2", "--conc", "16",
            "--passes", "1", "--warmup-files", "0", "--within", "0.05"]
    assert io_tune.main(args + ["--out", str(out)]) == 0
    s = json.load(open(out / "summary.json"))
    assert s["ceiling_GBps"] == 2e-6 and s["basis"] == "ceiling"
    assert s["target_GBps"] == pytest.approx(0.95 * 2e-6)
    assert s["recommended"]["prefetch"] == 1                  # the cheapest clears a tiny bar
    txt = open(out / "summary.txt").read()
    assert "within 5% of the network ceiling" in txt
    # a ceiling below the pipeline cannot be a true ceiling: shouted, and recorded
    assert any(w.startswith(io_tune.FLOOR_BELOW) for w in s["warnings"])
    assert "WARNING: " + io_tune.FLOOR_BELOW in txt

    def broken(*a):
        raise OSError("no network")
    monkeypatch.setattr(io_tune, "floor_one", broken)
    out2 = tmp_path / "out2"
    assert io_tune.main(args + ["--out", str(out2)]) == 0
    s = json.load(open(out2 / "summary.json"))
    best = max(t["GBps"] for t in s["sweep"])
    assert s["ceiling_GBps"] is None and s["basis"] == "best"
    assert s["target_GBps"] == pytest.approx(0.95 * best)
    txt = open(out2 / "summary.txt").read()
    assert "2 floor setting(s) failed" in txt and "no network ceiling measured" in txt
    assert s["warnings"] == [io_tune.FLOOR_NONE] and "WARNING: " + io_tune.FLOOR_NONE in txt
    # no floor asked for: nothing to warn about
    out3 = tmp_path / "out3"
    assert io_tune.main(args + ["--out", str(out3), "--no-floor"]) == 0
    assert json.load(open(out3 / "summary.json"))["warnings"] == []


def test_a_ring_over_the_available_ram_is_an_error_row(tmp_path, monkeypatch):
    """the ring must fit in the available RAM with --mem-margin kept free"""
    _in_process(monkeypatch)
    _uncontained(monkeypatch)
    data = _corpus(tmp_path)
    o = tmp_path / "fits"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(o),
                         "--prefetch", "2", "--conc", "16", "--passes", "1", "--no-floor"]) == 0
    ring = json.load(open(o / "summary.json"))["sweep"][0]["ring_GB"] * 1e9
    # fits in MemAvailable, but not in the 85 % of it the margin leaves
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(ring / 0.9))
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "2", "--conc", "16", "--passes", "1",
                         "--no-floor"]) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 1 and all("MemoryError" in r["error"] and "ring" in r["error"] for r in rows)
    s = json.load(open(out / "summary.json"))
    assert s["recommended"] is None


def test_the_order_is_seeded_random_and_recorded(tmp_path):
    data = _corpus(tmp_path)
    got = []
    for i in range(2):
        out = tmp_path / f"o{i}"
        assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                             "--prefetch", "1", "2", "3", "--conc", "8", "16", "--passes", "1",
                             "--warmup-files", "0", "--seed", "7", "--point", "4", "8", "1"]) == 0
        got.append(json.load(open(out / "summary.json")))
    a, b = got
    assert a["seed"] == 7 and a["sweep_order"] == b["sweep_order"] and a["floor_order"] == b["floor_order"]
    want = sorted([[p, c, 16] for p in (1, 2, 3) for c in (8, 16)] + [[4, 8, 1]])
    assert sorted(a["sweep_order"]) == want and a["sweep_order"] != want
    assert sorted(a["floor_order"]) == [1, 2, 3, 4] and a["floor_order"] != [1, 2, 3, 4]
    # the order the settings ran in is the recorded one, floor included
    rows = list(csv.DictReader(open(tmp_path / "o0" / "sweep.csv")))
    assert [[int(r["prefetch"]), int(r["conc"]), int(r["part_mib"])] for r in rows] == a["sweep_order"]
    rows = list(csv.DictReader(open(tmp_path / "o0" / "floor.csv")))
    assert [int(r["files_in_flight"]) for r in rows if r["pass"] == "0"] == a["floor_order"]
    # with no seed one is drawn and recorded
    out = tmp_path / "o2"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--conc", "8", "--passes", "1", "--no-floor"]) == 0
    assert isinstance(json.load(open(out / "summary.json"))["seed"], int)


class _SlowClient(_FakeClient):
    """Reads take a while; counts the reads in flight per object at once."""
    def __init__(self):
        super().__init__()
        self.lock, self.now, self.peak = threading.Lock(), {}, {}

    def read_ranges_into(self, url, buf, ranges, if_match=None):
        with self.lock:
            self.now[url] = self.now.get(url, 0) + 1
            self.peak[url] = max(self.peak.get(url, 0), self.now[url])
        time.sleep(0.02)
        try:
            return super().read_ranges_into(url, buf, ranges, if_match)
        finally:
            with self.lock:
                self.now[url] -= 1


def test_the_floor_keeps_two_ranges_in_flight_per_object():
    """the next range of an object is already streaming while the current one completes: no
    gap between ranges, so large objects are not under-read"""
    files = [FileRef(f"/o{i}", 8 * 2**20) for i in range(3)]
    c = _SlowClient()
    io_tune.floor_one(files, {r.path: r.path for r in files}, c, 3, 3, 1, 1, None)
    assert all(c.peak[r.path] == io_tune.BUFFERS_PER_THREAD for r in files), c.peak
    # and never more than that: two buffers per thread is the memory bound
    assert max(c.peak.values()) <= io_tune.BUFFERS_PER_THREAD


def test_the_floor_checks_all_its_buffers_against_the_available_ram(monkeypatch):
    files = [FileRef(f"/o{i}", 4 * 2**20) for i in range(4)]
    url = {r.path: r.path for r in files}
    one = io_tune.floor_buffer_bytes(4, 4, 2**20, 4 * 2**20)    # one part each
    # room for one buffer per thread, not two: refused
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(4 * one / 0.85) + 1)
    with pytest.raises(MemoryError, match="floor buffers 8 x"):
        io_tune.floor_one(files, url, _FakeClient(), 4, 4, 1, 1, None)
    # room for both (the margin kept): runs
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(8 * one / 0.85) + 1)
    assert io_tune.floor_one(files, url, _FakeClient(), 4, 4, 1, 1, None)


def test_the_floor_never_runs_more_downloads_than_objects():
    files = [FileRef(f"/o{i}", 2**20) for i in range(3)]
    rows = io_tune.floor_one(files, {r.path: r.path for r in files}, _FakeClient(), 8, 8, 1, 1,
                             None)
    assert rows[0]["files_in_flight"] == 3 and rows[0]["buffers"] == 3 * io_tune.BUFFERS_PER_THREAD


def test_a_floor_whose_client_cannot_be_made_is_error_rows(monkeypatch):
    def broken(*a):
        raise OSError("no client")
    monkeypatch.setattr(io_tune.sources, "native_client", broken)
    monkeypatch.setattr(io_tune, "native_url", lambda fs, p: (p, None))
    rows = io_tune.floor([FileRef("/a", 1)], None, [2, 1], 1, 1, 1, None, None)
    assert [r["files_in_flight"] for r in rows] == [2, 1] and all("no client" in r["error"] for r in rows)


def test_a_setting_that_fails_part_way_is_never_recommended(tmp_path, monkeypatch):
    """its earlier passes are not a result: the setting counts as failed"""
    _in_process(monkeypatch)
    data = _corpus(tmp_path)
    calls = {"n": 0}
    real = io_tune.drain

    def drain(src, files, n_files=None, *rest):
        if n_files is None and src.window == 1:
            calls["n"] += 1
            if calls["n"] == 3:
                raise RuntimeError("reader died on pass 3")
        return real(src, files, n_files, *rest)
    monkeypatch.setattr(io_tune, "drain", drain)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--no-floor", "--prefetch", "1", "2", "--conc", "4", "--part-mib", "1",
                         "--passes", "3", "--warmup-files", "0", "--seed", "1"]) == 0
    s = json.load(open(out / "summary.json"))
    assert [t["prefetch"] for t in s["sweep"]] == [2] and s["recommended"]["prefetch"] == 2
    assert "1 setting(s) failed" in open(out / "summary.txt").read()


def test_recommend_only_counts_settings_with_every_pass():
    t = [dict(_t(1, 512, 3.0), n=2), dict(_t(2, 512, 2.0), n=3)]
    for x in t:
        x.setdefault("n", 3)
    assert io_tune.recommend(t, None, 0.03, passes=3)[0]["prefetch"] == 2
    assert io_tune.recommend(t, None, 0.03)[0]["prefetch"] == 1


def test_the_file_count_gives_three_waves_of_the_largest_in_flight_floor_included(tmp_path):
    """a steady window of one wave (--steady-min-waves 1) between the fill and the drain
    (io_tune.steady_window)"""
    data = _corpus(tmp_path, per=7)                  # 14 files
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--floor-files", "4", "--conc", "4", "--part-mib", "1",
                         "--passes", "1", "--warmup-files", "0", "--min-pass-s", "1e-9",
                         "--line-gbps", "1", "--steady-min-waves", "1"]) == 0
    s = json.load(open(out / "summary.json"))
    assert s["files"] == 12 and "at least 12 files" in s["files_rule"]


def test_the_floor_runs_at_the_largest_gets_and_part_size(tmp_path):
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--conc", "8", "16", "--part-mib", "1", "2",
                         "--passes", "1", "--warmup-files", "0"]) == 0
    rows = list(csv.DictReader(open(out / "floor.csv")))
    assert {(r["conc"], r["part_mib"]) for r in rows} == {("16", "2")}


def test_a_setting_short_of_its_passes_is_never_recommended(tmp_path, monkeypatch):
    """a setting with fewer timed passes than asked (and no error row) is not a full result"""
    _in_process(monkeypatch)
    data = _corpus(tmp_path)
    real = io_tune.sweep_one

    def one(cfg, *a, **kw):
        rows = real(cfg, *a, **kw)
        return rows[:-1] if cfg["prefetch"] == 1 else rows
    monkeypatch.setattr(io_tune, "sweep_one", one)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--no-floor", "--prefetch", "1", "2", "--conc", "4", "--part-mib", "1",
                         "--passes", "2", "--warmup-files", "0", "--within", "0.99"]) == 0
    assert json.load(open(out / "summary.json"))["recommended"]["prefetch"] == 2


def test_a_setting_is_reported_in_the_experiments_own_knobs():
    """readers -> io.files_in_flight (nova-bf io_workers), ring slots -> io.window_per_reader x
    readers; slots that are not a whole multiple of the readers have no io form"""
    k = io_tune.experiment_knobs({"prefetch": 64, "workers": 32, "conc": 512, "part_mib": 16})
    assert k == {"files_in_flight": 32, "slots": 64, "window_per_reader": 2}
    # workers above the slots: the readers are the slots (as ParquetSource caps them)
    assert io_tune.experiment_knobs({"prefetch": 8, "workers": 64})["files_in_flight"] == 8
    # no workers recorded: one reader per slot
    assert io_tune.experiment_knobs({"prefetch": 8}) == \
        {"files_in_flight": 8, "slots": 8, "window_per_reader": 1}
    assert io_tune.experiment_knobs({"prefetch": 48, "workers": 32})["window_per_reader"] is None
    lines = io_tune.knob_lines({"prefetch": 64, "workers": 32, "conc": 512, "part_mib": 16}, "total")
    assert lines[0] == ("  experiment io: files_in_flight: 32, window_per_reader: 2, gets: 512, "
                        "part_mib: 16")
    assert "--prefetch 64 --workers 32 " in lines[1]
    assert "io_workers: 32," in lines[2] and "2 x io_workers = 64 files" in lines[2]
    bad = io_tune.knob_lines({"prefetch": 48, "workers": 32, "conc": 512, "part_mib": 16}, "total")
    assert "NOT EXPRESSIBLE" in bad[0] and "48 ring slots over 32 readers" in bad[0]
    assert "--prefetch 48 --workers 32 " in bad[1] and "io_workers: 32," in bad[2]


def test_a_point_with_a_window_runs_that_many_slots_per_reader(tmp_path):
    data = _corpus(tmp_path)
    out = tmp_path / "o"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "1", "--conc", "8", "--passes", "1", "--no-floor",
                         "--warmup-files", "0", "--point", "2", "8", "16", "2"]) == 0
    s = json.load(open(out / "summary.json"))
    got = {(t["prefetch"], t["workers"], t["readers"]) for t in s["sweep"]}
    assert got == {(1, 1, 1), (4, 2, 2)}
    with pytest.raises(SystemExit):
        io_tune.main([str(data), "--out", str(tmp_path / "x"), "--point", "2", "8"])
    with pytest.raises(SystemExit):
        io_tune.main([str(data), "--out", str(tmp_path / "x"), "--point", "2", "8", "16", "0"])


# ---------------------------------------------------------------- nova-bf's own reader
NB_CFG = """
corpus: {path: ${NOVABF_CORPUS}, dense_column: emb}
queries: {path: /nonexistent/q.parquet, dense_column: emb}
output: {path: /nonexistent/out}
params:
  io_workers: IO_WORKERS
  rust_fetch_concurrency: ${NOVABF_RUST_FETCH_CONC:-512}
  rust_fetch_part_mib: ${NOVABF_RUST_FETCH_PART_MIB:-16}
  cpu_thread_count: 2
searches: [{name: s, vector_type: dense, metric: cosine, k: 5}]
"""


def _nb_cfg(tmp_path, io_workers="${NOVABF_IO_WORKERS:-64}"):
    p = tmp_path / "nb.yaml"
    p.write_text(NB_CFG.replace("IO_WORKERS", io_workers))
    return p


def _novabf_args(data, out, cfg, *extra):
    return [str(data), "--column", "emb", "--recursive", "--out", str(out), "--conc", "16",
            "--passes", "2", "--warmup-files", "1", "--no-floor", "--novabf-config", str(cfg),
            *extra]


@pytest.mark.slow
def test_novabf_reads_the_same_files_through_its_own_reader(tmp_path):
    """every setting (--novabf-points all): nova-bf's knobs from the setting, the whole corpus
    each pass, its passes after fresh harness passes at exactly that setting (never both at
    once), and compared with those; no torch, nothing left naming the files"""
    pytest.importorskip("nova_bf.compute")
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1", "2",
                                     "--point", "1", "16", "16", "2",
                                     "--novabf-points", "all")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    by = {}
    for r in rows:
        by.setdefault(r["system"], []).append(r)
    assert len(by["harness"]) == len(by["harness_paired"]) == len(by["novabf"]) == 6
    nb = by["novabf"]
    assert all(r["rows"] == "1200" and r["fallbacks"] == "0" and r["torch_imported"] == "False"
               and float(r["first_block_s"]) > 0 for r in nb)
    # rust_fetch's decode counters for each pass: every pass decoded pages of its own
    pages = ("rust_fetch_pages_in_place", "rust_fetch_pages_via_scratch",
             "rust_fetch_pages_uncompressed")
    assert all(sum(int(r[k]) for k in pages) > 0 and int(r["rust_fetch_peak_decodes"]) >= 1
               for r in nb)
    # per setting: the harness's passes, then nova-bf's (pass start times)
    for key in {(r["prefetch"], r["workers"]) for r in nb}:
        seq = sorted((float(r["started"]), r["system"], r["pass"])
                     for r in by["harness_paired"] + nb if (r["prefetch"], r["workers"]) == key)
        assert [(x[1], x[2]) for x in seq] == [("harness_paired", "0"), ("harness_paired", "1"),
                                               ("novabf", "0"), ("novabf", "1")]
    s = json.load(open(out / "summary.json"))
    t = {(x["prefetch"], x["workers"]): x for x in s["novabf"]["table"]}
    assert set(t) == {(1, 1), (2, 2), (2, 1)}               # 1 reader with 2 ring slots too
    assert t[(2, 1)]["io_workers"] == 1 and t[(2, 1)]["novabf_window"] == 2
    paired = [r for r in by["harness_paired"]]
    for (p, w), x in t.items():
        assert x["n"] == 2 and (x["harness"]["prefetch"], x["harness"]["workers"]) == (p, w)
        mine = [float(r["GBps"]) for r in paired if (r["prefetch"], r["workers"]) == (str(p), str(w))]
        assert x["harness"]["GBps"] == pytest.approx(sorted(mine)[0] / 2 + sorted(mine)[1] / 2)
        assert x["pct_of_harness"] == pytest.approx(x["GBps"] / x["harness"]["GBps"])
        assert x["process_cores"] >= 0 and x["mem_peak_GB"] > 0
    # the recommendation comes from the sweep's own rows only
    assert len(s["sweep"]) == 3 and all(x["n"] == 2 for x in s["sweep"])
    assert all(x["first_block_s"] for x in s["sweep"])
    txt = open(out / "summary.txt").read()
    assert "never both at once" in txt and "nova-bf io_workers 1 (window 2 files)" in txt
    assert "upper bound of nova-bf's read speed inside a search" in txt
    assert not list(out.glob("novabf_files*"))


@pytest.mark.slow
def test_novabf_runs_at_the_recommended_setting_by_default(tmp_path):
    pytest.importorskip("nova_bf.compute")
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    # seed 1 runs the 2-reader setting first: the recommendation is the 1-reader one
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1", "2",
                                     "--gpu-rate", "0.000001", "--seed", "1")) == 0
    s = json.load(open(out / "summary.json"))
    (t,) = s["novabf"]["table"]
    rec = s["recommended"]
    assert [t[k] for k in io_tune.SETTING_KEYS] == [rec[k] for k in io_tune.SETTING_KEYS]
    assert t["io_workers"] == rec["readers"] == 1
    out2 = tmp_path / "out2"
    assert io_tune.main(_novabf_args(data, out2, _nb_cfg(tmp_path), "--prefetch", "1",
                                     "--novabf-points", "none")) == 0
    assert json.load(open(out2 / "summary.json"))["novabf"]["table"] == []
    rows = list(csv.DictReader(open(out2 / "sweep.csv")))
    assert {r["system"] for r in rows} == {"harness"}


def test_a_config_that_ignores_the_io_variables_is_an_error_row(tmp_path):
    """nova-bf at its config's own io_workers is not the setting: never compared; the harness
    passes it was paired with still run"""
    pytest.importorskip("nova_bf.compute")
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path, "3"), "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert s["novabf"]["table"] == [] and "does not take" in f["error"] and "'readers': 3" in f["error"]
    assert "1 nova-bf setting(s) failed" in open(out / "summary.txt").read()
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert sum(r["system"] == "harness_paired" and not r.get("error") for r in rows) == 2
    assert not list(out.glob("novabf_files*"))


def test_novabf_env_sets_only_the_variables_the_config_takes():
    text = "a: ${NOVABF_IO_WORKERS:-4}\nb: ${NOVABF_CORPUS}"
    env = io_tune.novabf_env(text, {"readers": 8, "conc": 512, "part_mib": 16}, "/c", "emb",
                             base={"NOVABF_RUST_FETCH_CONC": "1"})
    assert env == {"NOVABF_IO_WORKERS": "8", "NOVABF_CORPUS": "/c", "NOVABF_RUST_FETCH_CONC": "1"}
    # a corpus the caller set (bench tune: the experiment's) is kept
    env = io_tune.novabf_env(text, {"readers": 8, "conc": 512, "part_mib": 16}, "/c", "emb",
                             base={"NOVABF_CORPUS": "/exp"})
    assert env["NOVABF_CORPUS"] == "/exp"


def _row(system, p, w, gbps, i=0):
    r = {"system": system, "prefetch": p, "workers": w, "conc": 16, "part_mib": 16,
         "GBps": gbps, "wall_s": 1.0, "pass": i}
    if system == "novabf":
        r.update({"io_workers": w, "novabf_window": 2 * w, "files_per_s": 1.0,
                  "process_cores": 1.0, "first_block_s": 0.1, "fallbacks": 0})
    else:
        r.update({"readers": w, "ring_GB": 0.1, "reader_cores": 1.0, "files_per_s": 1.0,
                  "first_block_s": 0.1})
    return r


def test_novabf_is_flagged_when_more_than_within_below_its_paired_harness():
    """beside the harness passes at exactly its setting (not another ring size)"""
    paired = [_row("harness_paired", 2, 2, 2.0), _row("harness_paired", 2, 2, 2.0, 1),
              _row("harness_paired", 4, 2, 9.0), _row("harness_paired", 8, 4, 9.0)]
    nb = [_row("novabf", 2, 2, 1.95), _row("novabf", 2, 2, 1.94, 1),
          _row("novabf", 8, 4, 8.6), _row("novabf", 1, 1, 1.0)]
    nbt = {(t["prefetch"], t["workers"]): t for t in io_tune.novabf_table(nb, paired, 10.0, 0.03)}
    assert nbt[(2, 2)]["harness"]["GBps"] == 2.0 and not nbt[(2, 2)]["below"]   # >= 0.97 x 2
    assert nbt[(2, 2)]["GBps"] == pytest.approx(1.945)
    assert nbt[(8, 4)]["below"] and nbt[(8, 4)]["pct_of_harness"] == pytest.approx(8.6 / 9.0)
    assert nbt[(1, 1)]["harness"] is None and not nbt[(1, 1)]["below"]
    assert nbt[(2, 2)]["pct_of_ceiling"] == pytest.approx(0.1945)
    w = io_tune.novabf_warnings(list(nbt.values()), 0.03)
    assert len(w) == 1 and "8 ring slots / 4 readers / 16 GETs / 16 MiB" in w[0]
    lines = io_tune.novabf_lines(list(nbt.values()), 0.03)
    assert sum("BELOW THE HARNESS" in x for x in lines) == 1
    assert any("harness no harness passes" in x for x in lines)
    assert any("nova-bf io_workers 4 (window 8 files)" in x for x in lines)


@pytest.mark.slow
@pytest.mark.parametrize("var,val,says", [("NOVA_BF_RUST_FETCH_CONC", "7", "'conc': 7"),
                                          ("NOVA_BF_RUST_FETCH_DENSE", "0", "dense False")])
def test_an_inherited_rust_fetch_override_is_an_error_row(tmp_path, monkeypatch, var, val, says):
    """the settings nova-bf RESOLVED are checked, so an environment override the config cannot
    see (or the native dense read off) is never compared as the setting"""
    pytest.importorskip("nova_bf.compute")
    monkeypatch.setenv(var, val)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1",
                                     "--novabf-points", "all")) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert s["novabf"]["table"] == [] and says in f["error"] and "NOVA_BF_RUST_FETCH_" in f["error"]


def test_the_harness_releases_its_readers_and_ring_before_novabf_starts(tmp_path, monkeypatch):
    """nova-bf's pass starts only once the paired harness's reader processes are reaped and its
    shared-memory ring is unlinked, after all of the harness's timed passes: the two never hold
    memory at the same time"""
    _in_process(monkeypatch)
    from bench.data import sources
    made, seen = [], []
    real_source = io_tune.ParquetSource

    def make(*a, **kw):
        src = real_source(*a, **kw)
        real_start = src.start

        def start():
            real_start()
            procs = [e[0] for e in src._procs.procs if e is not None]
            made.append({"src": src, "procs": procs, "prefix": src.shm_prefix,
                         "segments": glob.glob(sources._shm_path(src.shm_prefix) + "*")})
        src.start = start
        return src
    monkeypatch.setattr(io_tune, "ParquetSource", make)

    class Child:
        def __init__(self, cfg, a, files, footers, iface, popen=None, expect=None):
            h = made[-1]
            self.proc = None
            seen.append({"closed": h["src"]._procs is None, "popen": popen,
                         "alive": [p.pid for p in h["procs"] if p.is_alive()],
                         "segments": glob.glob(sources._shm_path(h["prefix"]) + "*"),
                         "had": (len(h["procs"]), len(h["segments"]))})
            self.cfg = cfg

        def one_pass(self, p, harness_row=None):
            seen[-1].setdefault("harness_passes", []).append(harness_row["pass"])

        def close(self, passes):
            return [{**self.cfg, "system": "novabf", "error": "stub"}]
    monkeypatch.setattr(io_tune, "NovabfChild", Child)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    (x,) = seen
    assert x["had"][0] > 0 and x["had"][1] > 0           # the harness had readers and a ring
    assert x["closed"] and x["alive"] == [] and x["segments"] == []
    assert x["harness_passes"] == [0, 1]                 # every harness pass ran first
    # nova-bf starts in its own capped cgroup too
    assert x["popen"] is not None and x["popen"].__self__.path.startswith(
        os.environ[io_tune.contain.PARENT_ENV])


def test_a_harness_that_keeps_its_memory_gets_no_novabf_pass(tmp_path, monkeypatch):
    """a reader or ring segment outliving the harness's close: an error row each side, and
    nova-bf is never started"""
    _in_process(monkeypatch)
    monkeypatch.setattr(io_tune, "release", lambda src: (src.close(), ["reader pid 1"])[1])
    started = []
    monkeypatch.setattr(io_tune, "NovabfChild", lambda *a, **k: started.append(1))
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    assert started == []
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert any(r["system"] == "harness_paired" and "still held" in r["error"] for r in rows)
    assert any(r["system"] == "novabf" and "not released" in r["error"] for r in rows)


def test_a_hung_child_is_killed_and_the_tune_goes_on(tmp_path, monkeypatch):
    """no record within the start deadline: killed at once, an error row"""
    from types import SimpleNamespace
    monkeypatch.setattr(io_tune, "NOVABF_READ_CMD", [sys.executable, "-c",
                                                     "import time; time.sleep(600)"])
    monkeypatch.setattr(io_tune, "NB_START_TIMEOUT_S", 1)
    monkeypatch.setattr(io_tune, "NB_CLOSE_TIMEOUT_S", 30)
    cfg = tmp_path / "nb.yaml"
    cfg.write_text("x: 1\n")
    a = SimpleNamespace(out=str(tmp_path), novabf_config=str(cfg), corpus="c", column="emb",
                        warmup_files=0)
    files = [FileRef("f.parquet", 1)]
    t0 = time.monotonic()
    ch = io_tune.NovabfChild({"prefetch": 1, "workers": 1, "conc": 8, "part_mib": 1}, a, files,
                             {"f.parquet": SimpleNamespace(column_bytes=1)}, None)
    ch.one_pass(0)
    (row,) = ch.close(1)
    assert time.monotonic() - t0 < 10 and ch.proc.poll() is not None
    assert "TimeoutError" in row["error"] and "settings" in row["error"]
    assert not list(tmp_path.glob("novabf_files*"))


@pytest.mark.slow
def test_a_pass_past_its_deadline_is_an_error_row(tmp_path, monkeypatch):
    pytest.importorskip("nova_bf.compute")
    monkeypatch.setattr(io_tune, "NB_PASS_TIMEOUT_MIN_S", 0)
    monkeypatch.setattr(io_tune, "NB_PASS_TIMEOUT_X", 0)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "1",
                                     "--novabf-points", "all")) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert "no pass record" in f["error"]
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert sum(r["system"] == "harness_paired" and not r.get("error") for r in rows) == 2


# ---------------------------------------------------------------- sparse and multivector
def _codec_corpus(root, modality, shards=2, per=6, rows=40):
    """A sharded corpus of one sparse struct<indices, values> or multivector list<list<float>>
    column, rows of varying length (empty ones included), two row groups a file; returns
    (data dir, {path: the column as python lists})."""
    rng = np.random.default_rng(5)
    want = {}
    for s in range(shards):
        os.makedirs(root / f"data/{s:03d}", exist_ok=True)
        for f in range(per):
            if modality == "sparse":
                col = [{"indices": sorted(rng.choice(5000, k, replace=False).tolist()),
                        "values": rng.random(k, dtype=np.float32).tolist()}
                       for k in rng.integers(0, 12, rows)]
                typ = pa.struct([("indices", pa.list_(pa.int32())),
                                 ("values", pa.list_(pa.float32()))])
            else:
                col = [rng.standard_normal((t, 8), dtype=np.float32).tolist()
                       for t in rng.integers(0, 6, rows)]
                typ = pa.list_(pa.list_(pa.float32()))
            path = str(root / f"data/{s:03d}/f{f}.parquet")
            pq.write_table(pa.table({"id": [f"{s}-{f}-{i}" for i in range(rows)],
                                     "vec": pa.array(col, typ)}), path, row_group_size=rows // 2)
            want[path] = col
    return root / "data", want


def _as_lists(modality, x):
    """A packed block's rows as python lists (the harness engines' input, decoded)."""
    if modality == "sparse":
        c = sparse.unpack(x)
        return [{"indices": c.indices[c.indptr[i]:c.indptr[i + 1]].tolist(),
                 "values": c.values[c.indptr[i]:c.indptr[i + 1]].tolist()}
                for i in range(c.n_rows)]
    r = multivec.unpack(x)
    return [r.tokens[r.offsets[i]:r.offsets[i + 1]].tolist() for i in range(r.n_rows)]


from bench.data.formats import multivector as multivec  # noqa: E402
from bench.data.formats import sparse  # noqa: E402


@pytest.mark.parametrize("ahead", ["0", "1"], ids=["plain", "read_ahead"])
@pytest.mark.parametrize("modality", ["sparse", "multivector"])
def test_the_sweep_times_the_modalitys_own_harness_read(tmp_path, monkeypatch, modality, ahead):
    """the source is built as a GPU leg of that modality builds it (its codec, the stored
    dtype), and every timed pass hands the consumer exactly the rows and values in the files,
    in order; rows and bytes are counted per row, not per packed byte. With read-ahead the
    same, from twice the reader processes and a wider ring, and the rows say so"""
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", ahead)
    _in_process(monkeypatch)
    data, want = _codec_corpus(tmp_path, modality)
    seen, passes = [], []
    real_source = io_tune.ParquetSource

    def make(*a, **kw):
        seen.append((a, kw))
        src = real_source(*a, **kw)
        real_iter = src._iter_processes

        def recorded(files=None, ctl=None):
            got = []
            passes.append(got)
            for b in real_iter(files, ctl):
                got.append((b.path, _as_lists(modality, b.vectors)))   # before the slot is reused
                yield b
        src._iter_processes = recorded
        return src
    monkeypatch.setattr(io_tune, "ParquetSource", make)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out), "--prefetch", "2", "--conc", "16", "--passes", "2",
                         "--warmup-files", "1", "--no-floor", "--extra-slots", "2",
                         # 12 files hold one wave of read-ahead's 4 in flight, not the default 3,
                         # and the settings must rank for the recommendation's nova-bf lines
                         "--steady-min-waves", "1"]) == 0
    (a, kw), = seen
    assert a[4] is None and kw["codec"] is io_tune.CODECS[modality]
    assert kw["codec"] is {"sparse": sparse.CODEC, "multivector": multivec.CODEC}[modality]
    assert len(passes) == 3 and len(passes[0]) == 1                 # the warm-up file, then 2 passes
    for p in passes[1:]:
        assert [path for path, _ in p] == sorted(want)              # every file, in order
        for path, rows in p:
            if modality == "sparse":
                assert rows == [{"indices": r["indices"],
                                 "values": pytest.approx(r["values"])} for r in want[path]]
            else:
                assert rows == want[path]
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert [int(r["rows"]) for r in rows] == [480, 480]             # 12 files x 40 rows
    on = ahead == "1"
    window = 4 if on else 2                                         # max(prefetch, 2 x downloads)
    assert all((r["read_ahead"], r["downloads"], r["readers"], r["reader_procs"], r["window"])
               == (str(on), "2", "2", "4" if on else "2", str(window)) for r in rows)
    s = json.load(open(out / "summary.json"))
    assert s["modality"] == modality and s["column"] == "vec"
    # the ring: the window + 1 held + 2 overlap slots of the largest packed block
    foot = {p: io_tune.read_footer(*io_tune.list_parquet(str(data), recursive=True)[:1], p, "vec")
            for p in want}
    block = max(io_tune.CODECS[modality].block_bytes(f, None) for f in foot.values())
    assert s["sweep"][0]["ring_GB"] == pytest.approx((window + 3) * block / 1e9)
    assert float(rows[0]["column_bytes"]) == sum(f.column_bytes for f in foot.values())
    txt = open(out / "summary.txt").read()
    key = io_tune.NOVABF_NATIVE_KEY[modality]   # sparse: rust_fetch_sparse; multivector: _columns
    assert txt.startswith(f"{modality} corpus ") and f"rust_fetch_{key}: true" in txt


def test_a_column_of_another_modality_is_refused(tmp_path):
    data, _ = _codec_corpus(tmp_path, "sparse")
    with pytest.raises(SystemExit, match="not a multivector column"):
        io_tune.main([str(data), "--column", "vec", "--modality", "multivector", "--recursive",
                      "--out", str(tmp_path / "o"), "--no-floor"])
    dense = _corpus(tmp_path / "d")
    with pytest.raises(SystemExit, match="not a sparse column"):
        io_tune.main([str(dense), "--column", "emb", "--modality", "sparse", "--recursive",
                      "--out", str(tmp_path / "o2"), "--no-floor"])


def _dense_src(prefetch, pool, cpus=32):
    """A dense ParquetSource's reader layout (process readers) without starting it."""
    from types import SimpleNamespace
    downloads, readers, window = sources.reader_layout(prefetch, prefetch, 100)
    cpu, io = sources.reader_pool_threads(cpus, 0, downloads, pool)
    block = 1_200_000 * 1024 * 2
    src = SimpleNamespace(codec=None, reader="process", readers=readers, downloads=downloads,
                          window=window, extra_slots=0, reader_pa_threads=(cpu, io),
                          reader_split=False, rust_fetch_overlap=True,
                          max_block_bytes=lambda: block, read_footers=lambda: {})
    src.client_decode = lambda: sources.ParquetSource.client_decode(src)
    return src


def test_dense_readers_memory_accepts_and_refuses(monkeypatch):
    """a synthetic, realistically sized dense corpus (1.2M rows of 1024-D fp16 per file in 12
    Snappy row groups of 200 MB) on 100 GB of MemAvailable, 15 % kept free: every reader process
    gets nova-bf's whole decode thread count (reader_decode_threads), so with nova-bf's 16 on
    32 CPUs each of 16 readers may decode all 12 chunks of its file at once, and does not fit;
    with NOVA_BF_RUST_FETCH_DECODE_THREADS=1 each decodes one chunk at a time and fits. Each
    reader process may hold every chunk of its file (8 downloading, its decoding ones and the
    rest waiting in its backlog), and 64 MiB of scratch per decoding chunk."""
    for k in ("NOVA_BF_RUST_FETCH_DECODE_THREADS", "NOVA_BF_RUST_FETCH_THREADS",
              "NOVA_BF_RUST_FETCH_BACKLOG_MIB", "NOVA_BF_RUST_FETCH_STAGING_MIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sources, "novabf_cpus", lambda: 32)
    big = sources.Footer(1_200_000, 12, 12 * 200_000_000, 1024, "halffloat", 16, 100_000,
                         "list", "SNAPPY")
    footers = {"a": big, "b": sources.Footer(100, 1, 400_000, 1024, "halffloat", 16, 100,
                                             "list", "SNAPPY")}
    c, scratch, ring = 200_000_000, 64 << 20, 17 * 1_200_000 * 1024 * 2
    room = 0.85 * 100e9
    src = _dense_src(16, "split")
    assert io_tune.ring_bytes(src, 100) == ring
    # nova-bf's 16 decode threads in every process: all 12 chunks of a file may decode at once
    assert io_tune.reader_transient_bytes(src, footers) == 16 * (12 * c + 12 * scratch)
    assert ring + io_tune.reader_transient_bytes(src, footers) > room
    # one decode thread per process: one chunk decoding at a time
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DECODE_THREADS", "1")
    assert io_tune.reader_transient_bytes(src, footers) == 16 * (12 * c + 1 * scratch)
    assert ring + io_tune.reader_transient_bytes(src, footers) <= room
    monkeypatch.delenv("NOVA_BF_RUST_FETCH_DECODE_THREADS")
    # the inline reader: rust_fetch's defaults (a decode thread per usable CPU)
    monkeypatch.setattr(sources, "usable_cpu_count", lambda: 4)
    inline = _dense_src(16, "split")
    inline.reader = "inline"
    assert io_tune.reader_transient_bytes(inline, footers) == 12 * c + 4 * scratch


def test_the_readers_decode_memory_counts_against_the_available_ram(tmp_path, monkeypatch):
    """a codec column's readers hold the fetched chunks and the decoded table besides the ring:
    a setting whose ring fits but whose readers do not is an error row"""
    _in_process(monkeypatch)
    _uncontained(monkeypatch)
    data, _ = _codec_corpus(tmp_path, "multivector")
    o = tmp_path / "fits"
    args = [str(data), "--column", "vec", "--modality", "multivector", "--recursive",
            "--prefetch", "2", "--conc", "16", "--passes", "1", "--no-floor"]
    assert io_tune.main(args + ["--out", str(o)]) == 0
    ring = json.load(open(o / "summary.json"))["sweep"][0]["ring_GB"] * 1e9
    monkeypatch.setattr(io_tune, "mem_available_bytes", lambda: int(ring / 0.8))
    out = tmp_path / "out"
    assert io_tune.main(args + ["--out", str(out)]) == 0
    (r,) = list(csv.DictReader(open(out / "sweep.csv")))
    assert "MemoryError" in r["error"] and "readers" in r["error"]


NB_CODEC_CFG = """
corpus: {path: ${NOVABF_CORPUS}, COLKEY: ${NOVABF_VCOL}, id_column: id}
queries: {path: /nonexistent/q.parquet, COLKEY: vec}
output: {path: /nonexistent/out}
params:
  io_workers: ${NOVABF_IO_WORKERS:-4}
  rust_fetch_columns: true
  rust_fetch_concurrency: ${NOVABF_RUST_FETCH_CONC:-512}
  rust_fetch_part_mib: ${NOVABF_RUST_FETCH_PART_MIB:-16}
  cpu_thread_count: 2
searches: [{name: s, vector_type: VT, metric: dot, k: 5}]
"""


def _nb_codec_cfg(tmp_path, vt):
    p = tmp_path / f"nb_{vt}.yaml"
    p.write_text(NB_CODEC_CFG.replace("COLKEY", f"{vt}_column").replace("VT", vt))
    return p


def test_the_readers_record_the_multivector_decoder_only_where_it_reads(monkeypatch):
    """reader_knobs: the native multivector switch as the harness readers resolve it
    ($NOVA_BF_RUST_FETCH_MULTIVECTOR, unset on) for a native multivector read, None for any
    other read (nothing to compare)"""
    src = types.SimpleNamespace(read_ahead=False, read_ahead_setting="auto",
                                read_ahead_why="x", rust_fetch_overlap=False,
                                codec=multivec.CODEC, read_mode_effective="native")
    monkeypatch.delenv("NOVA_BF_RUST_FETCH_MULTIVECTOR", raising=False)
    assert io_tune.reader_knobs(src)["rust_fetch_multivector"] is True
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_MULTIVECTOR", "0")
    assert io_tune.reader_knobs(src)["rust_fetch_multivector"] is False
    for other in (dict(codec=sparse.CODEC), dict(codec=None), dict(read_mode_effective="arrow")):
        assert io_tune.reader_knobs(
            types.SimpleNamespace(**{**vars(src), **other}))["rust_fetch_multivector"] is None


def test_novabf_must_resolve_the_multivector_decoder_as_the_harness():
    """the harness readers on (variable unset), nova-bf off (its config): refused, naming
    the switch and the variable; matched either way passes; None (not multivector) skips"""
    ch = object.__new__(io_tune.NovabfChild)
    ch.cfg_path = "nb.yaml"
    ch.expect = {"read_ahead": True, "rust_fetch_overlap": None, "rust_fetch_multivector": True}
    with pytest.raises(ValueError, match="rust_fetch_multivector: harness True, nova-bf False"
                       ".*NOVA_BF_RUST_FETCH_MULTIVECTOR"):
        ch._check_knobs({"read_ahead": True, "rust_fetch_multivector": False})
    ch._check_knobs({"read_ahead": True, "rust_fetch_multivector": True})
    ch.expect["rust_fetch_multivector"] = False
    ch._check_knobs({"read_ahead": True, "rust_fetch_multivector": False})
    ch.expect["rust_fetch_multivector"] = None
    ch._check_knobs({"read_ahead": True, "rust_fetch_multivector": True})


@pytest.mark.slow
def test_a_novabf_without_the_multivector_decoder_the_harness_uses_is_refused(tmp_path,
                                                                              monkeypatch):
    """nova-bf's config turns the native multivector decoder off, the harness's environment
    leaves it on: an error row naming the switch, never a comparison; the variable set
    for both pairs them"""
    pytest.importorskip("nova_bf.compute")
    monkeypatch.delenv("NOVA_BF_RUST_FETCH_MULTIVECTOR", raising=False)
    data, _ = _codec_corpus(tmp_path, "multivector")
    cfg = _nb_codec_cfg(tmp_path, "multivector")
    cfg.write_text(cfg.read_text().replace("rust_fetch_columns: true",
                                           "rust_fetch_columns: true\n  rust_fetch_multivector: false"))
    args = [str(data), "--column", "vec", "--modality", "multivector", "--recursive",
            "--conc", "16", "--prefetch", "2", "--passes", "1", "--warmup-files", "1",
            "--no-floor", "--novabf-config", str(cfg)]
    out = tmp_path / "on"
    assert io_tune.main(args + ["--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert all(r["rust_fetch_multivector"] == "True" for r in rows if r["system"] != "novabf")
    (bad,) = [r for r in rows if r["system"] == "novabf"]
    assert "rust_fetch_multivector: harness True, nova-bf False" in bad["error"]
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_MULTIVECTOR", "0")
    out = tmp_path / "off"
    assert io_tune.main(args + ["--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert all(r["rust_fetch_multivector"] == "False" and not r.get("error") for r in rows)
    assert json.load(open(out / "summary.json"))["novabf"]["table"]


@pytest.mark.slow
@pytest.mark.parametrize("modality", ["sparse", "multivector"])
def test_novabf_reads_the_modalitys_column_through_its_own_reader(tmp_path, monkeypatch, modality):
    """nova-bf's read pass at the setting: its configured column (and id column) through the
    native column download, every row of every file, no fallback, no torch; the same config
    for another modality's column is an error row, never compared"""
    pytest.importorskip("nova_bf.compute")
    data, _ = _codec_corpus(tmp_path, modality)
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out), "--conc", "16", "--prefetch", "2", "--passes", "2",
                         "--warmup-files", "1", "--no-floor",
                         "--novabf-config", str(_nb_codec_cfg(tmp_path, modality))]) == 0
    rows = [r for r in csv.DictReader(open(out / "sweep.csv")) if r["system"] == "novabf"]
    assert len(rows) == 2 and all(
        r["rows"] == "480" and r["fallbacks"] == "0" and r["torch_imported"] == "False"
        and r["rust_fetch_columns"] == "True" and not r.get("error") for r in rows)
    (t,) = json.load(open(out / "summary.json"))["novabf"]["table"]
    assert t["io_workers"] == 2 and t["harness"]["GBps"] > 0
    # a config searching the other modality reads another column: an error row
    other = {"sparse": "multivector", "multivector": "sparse"}[modality]
    out2 = tmp_path / "out2"
    monkeypatch.setenv("NOVABF_VCOL", "id")
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out2), "--conc", "16", "--prefetch", "2", "--passes", "1",
                         "--warmup-files", "0", "--no-floor",
                         "--novabf-config", str(_nb_codec_cfg(tmp_path, other))]) == 0
    (f,) = json.load(open(out2 / "summary.json"))["novabf"]["failed"]
    assert "not the tuned" in f["error"]


@pytest.mark.slow
@pytest.mark.parametrize("modality", ["sparse", "multivector"])
def test_a_codec_config_with_its_native_column_read_off_is_an_error_row(tmp_path, modality):
    """sparse goes through rust_fetch_sparse and multivector through rust_fetch_columns, not
    rust_fetch_dense: with the modality's switch off (the dense one left on) the setting is an
    error row, never compared"""
    pytest.importorskip("nova_bf.compute")
    data, _ = _codec_corpus(tmp_path, modality)
    cfg = _nb_codec_cfg(tmp_path, modality)
    key = io_tune.NOVABF_NATIVE_KEY[modality]
    cfg.write_text(cfg.read_text().replace(
        "rust_fetch_columns: true",
        f"rust_fetch_columns: true\n  rust_fetch_{key}: false\n  rust_fetch_dense: true"))
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "vec", "--modality", modality, "--recursive",
                         "--out", str(out), "--conc", "16", "--prefetch", "2", "--passes", "1",
                         "--warmup-files", "0", "--no-floor", "--novabf-config", str(cfg)]) == 0
    s = json.load(open(out / "summary.json"))
    (f,) = s["novabf"]["failed"]
    assert s["novabf"]["table"] == [] and f"rust_fetch {key} False" in f["error"]


@pytest.mark.slow
def test_a_nova_bf_config_sets_the_modality_and_its_column(tmp_path):
    pytest.importorskip("nova_bf.config")
    data, _ = _codec_corpus(tmp_path, "sparse")
    cfg = tmp_path / "nb.yaml"
    cfg.write_text(f"""
corpus: {{path: {data}, sparse_column: vec}}
queries: {{path: {tmp_path}/q.parquet, sparse_column: vec}}
output: {{path: {tmp_path}/o}}
params: {{io_workers: 2, rust_fetch_concurrency: 16, rust_fetch_part_mib: 16}}
searches: [{{vector_type: sparse, metric: dot, k: 5}}]
""")
    nb = io_tune.from_nova_bf_config(str(cfg))
    assert (nb["modality"], nb["column"]) == ("sparse", "vec")
    out = tmp_path / "out"
    assert io_tune.main(["--config", str(cfg), "--out", str(out), "--prefetch", "2", "--conc",
                         "16", "--passes", "1", "--warmup-files", "0", "--no-floor",
                         "--novabf-points", "none"]) == 0
    s = json.load(open(out / "summary.json"))
    assert (s["modality"], s["column"]) == ("sparse", "vec") and s["sweep"]
    # the header names the switch the sparse read goes through
    txt = open(out / "summary.txt").read()
    assert "(rust_fetch_sparse True)" in txt and "rust_fetch_dense" not in txt


# ---------------------------------------------------------------- memory containment
# the columns a harness pass row has always had
PASS_COLUMNS = {"prefetch", "workers", "conc", "part_mib", "system", "started", "readers",
                "per_reader_conc", "pass", "wall_s", "rows", "column_bytes", "GBps",
                "nic_rx_GBps", "files_per_s", "reader_cores", "parent_cores", "fallbacks",
                "ring_GB", "start_s", "first_block_s", "mem_base_GB", "mem_peak_GB"}
# the reader layout, the read knobs each pass ran with, the whole-pass rates and the steady
# window's (the steady rate is GBps / files_per_s)
PASS_COLUMNS |= {"downloads", "reader_procs", "window", "read_ahead", "read_ahead_setting",
                 "read_ahead_why", "rust_fetch_overlap", "GBps_pass", "files_per_s_pass", "vector_GBps", "steady", "steady_GBps", "steady_bytes",
                 "steady_files", "steady_files_per_s", "steady_k", "steady_s", "steady_waves"}
# the overlap's setting, the window's ends and its span-based rate, the NIC's check of it and
# the readers' rust_fetch download counters
PASS_COLUMNS |= {"rust_fetch_overlap_setting", "steady_t_lo", "steady_t_hi", "steady_GBps_span",
                 "nic_steady_GBps", "nic_peak_1s_GBps", "steady_nic_flag",
                 "steady_nic_excluded", *io_tune.FETCH_STAT_KEYS}
# the readers' rust_fetch decode threads, in all and per process
PASS_COLUMNS |= {"rust_fetch_decode_threads", "reader_rust_fetch_decode_threads"}
# the native multivector decoder switch (blank but for a native multivector read)
PASS_COLUMNS |= {"rust_fetch_multivector"}
SUMMARY_KEYS = {"corpus", "modality", "column", "nova_bf_config", "files", "bytes", "instance",
                "omp_num_threads", "nic_GBps", "floor", "sweep", "gpu_rate_GBps",
                "ceiling_GBps", "target_GBps", "basis", "within", "close_band", "recommended",
                "close_calls",
                "warnings", "novabf", "seed", "floor_order", "sweep_order", "files_rule",
                "line_rate_GBps", "passes", "args",
                "read_ahead", "collapsed", "ceiling_pass_GBps", "steady_min_waves",
                "steady_min_files"}
CHILD = "--setting-child"


def _args(data, out, *extra):
    return [str(data), "--column", "emb", "--recursive", "--out", str(out), "--conc", "16",
            "--part-mib", "1", "--passes", "2", "--warmup-files", "1", "--no-floor", *extra]


def _cgroups_left():
    return [p for p in os.scandir(os.environ[io_tune.contain.PARENT_ENV]) if p.is_dir()]


def test_a_normal_run_records_the_same_columns_contained_or_in_process(tmp_path, monkeypatch):
    """each setting in its own capped process: the same rows, columns, sweep table and
    recommendation as the harness pass run in the tune's own process; nothing left behind"""
    data = _corpus(tmp_path)
    parent = os.environ[io_tune.contain.PARENT_ENV]
    out = tmp_path / "out"
    assert io_tune.main(_args(data, out, "--prefetch", "1", "2", "--seed", "3")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert set(rows[0]) == PASS_COLUMNS and len(rows) == 4
    assert all(r["rows"] == "1200" and float(r["GBps"]) > 0 for r in rows)
    s = json.load(open(out / "summary.json"))
    assert set(s) == SUMMARY_KEYS | {"containment"} and s["warnings"] == []
    assert s["containment"]["kind"].startswith(f"cgroup v2 under {parent} (direct)")
    assert s["recommended"] and "memory: cgroup v2 under" in open(out / "summary.txt").read()
    assert not _cgroups_left() and not list(out.glob(".setting.*"))  # nothing left behind
    _in_process(monkeypatch)
    out2 = tmp_path / "out2"
    assert io_tune.main(_args(data, out2, "--prefetch", "1", "2", "--seed", "3")) == 0
    rows2 = list(csv.DictReader(open(out2 / "sweep.csv")))
    assert list(rows2[0]) == list(rows[0])
    assert [(r["prefetch"], r["pass"], r["rows"]) for r in rows2] == \
        [(r["prefetch"], r["pass"], r["rows"]) for r in rows]
    s2 = json.load(open(out2 / "summary.json"))
    assert [set(t) for t in s2["sweep"]] == [set(t) for t in s["sweep"]]
    assert set(s2["recommended"]) == set(s["recommended"])


def test_the_estimate_no_longer_refuses_a_contained_setting(tmp_path, monkeypatch, capfd):
    """a cap below the ring + reader estimate: the setting still runs (the cgroup, not the
    estimate, enforces memory), its rows carry the estimate as a note"""
    data = _corpus(tmp_path)
    monkeypatch.setattr(io_tune, "setting_cap", lambda a: 1 << 10)
    out = tmp_path / "out"
    assert io_tune.main(_args(data, out, "--prefetch", "2")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 2 and not any(r.get("error") for r in rows)
    assert all(r["rows"] == "1200" and "over the setting's memory cap" in r["mem_estimate_note"]
               for r in rows)
    assert json.load(open(out / "summary.json"))["recommended"]["prefetch"] == 2
    assert "NOTE: memory estimate" in capfd.readouterr().out


def test_without_containment_the_tune_says_so_and_runs_uncapped(tmp_path, monkeypatch, capfd):
    """no usable cgroup: a loud warning, each setting still in its own (uncapped) process,
    the same columns (the estimate still refuses there: see the refusal tests above)"""
    _uncontained(monkeypatch)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_args(data, out, "--prefetch", "1")) == 0
    assert "MEMORY CONTAINMENT UNAVAILABLE (no cgroup v2 at /x)" in capfd.readouterr().err
    s = json.load(open(out / "summary.json"))
    assert s["containment"] == {"kind": None, "why_not": "no cgroup v2 at /x"}
    assert len(s["warnings"]) == 1 and "MEMORY CONTAINMENT UNAVAILABLE" in s["warnings"][0]
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert set(rows[0]) == PASS_COLUMNS and s["recommended"]


def _kill_first_setting(monkeypatch, nth=0):
    """Setting process number `nth` killed right after it starts, with a ring segment of its own
    left in the shared-memory directory, as the kernel kills a cgroup at its cap (its
    memory.events and memory.peak say so). Returns [(pid, segment)]."""
    import signal
    real_popen = io_tune.contain.Cgroup.popen
    killed, seen = [], []

    def popen(self, argv, **kw):
        p = real_popen(self, argv, **kw)
        if CHILD in argv and len(seen) == nth and not killed:
            seg = f"{io_tune.SHM_DIR}/{sources.SHM_PREFIX}{p.pid}-test-slot"
            open(seg, "w").close()
            killed.append((p.pid, seg))
            with open(os.path.join(self.path, "memory.events"), "w") as f:
                f.write("low 0\nhigh 0\nmax 12\noom 1\noom_kill 1\noom_group_kill 1\n")
            with open(os.path.join(self.path, "memory.peak"), "w") as f:
                f.write(str(3 << 30))
            os.kill(p.pid, signal.SIGKILL)
        if CHILD in argv:
            seen.append(p.pid)
        return p
    monkeypatch.setattr(io_tune.contain.Cgroup, "popen", popen)
    return killed


def test_a_setting_killed_at_its_cap_is_recorded_and_the_next_runs(tmp_path, monkeypatch):
    """the kernel's kill inside a setting's cgroup (simulated on a fake cgroup): that setting is
    one out-of-memory row with its peak, never recommended; its ring segment and cgroup are
    removed; the next setting runs and is recommended"""
    killed = _kill_first_setting(monkeypatch)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_args(data, out, "--prefetch", "1", "2", "--seed", "1")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    oom = [r for r in rows if r.get("oom") == "True"]
    assert len(oom) == 1 and oom[0]["error"].startswith("OutOfMemory: killed at the memory cap")
    assert "peak 3.0 GiB" in oom[0]["error"] and float(oom[0]["cg_peak_GiB"]) == 3.0
    assert oom[0]["contained"] == "True" and float(oom[0]["mem_cap_GiB"]) > 0
    ok = [r for r in rows if not r.get("error")]
    assert len(ok) == 2 and oom[0]["prefetch"] not in {r["prefetch"] for r in ok}
    assert all(r["rows"] == "1200" for r in ok)
    assert not os.path.exists(killed[0][1])                          # its ring segment removed
    assert not _cgroups_left() and not list(out.glob(".setting.*"))
    s = json.load(open(out / "summary.json"))
    assert s["recommended"]["prefetch"] == int(ok[0]["prefetch"])
    assert [t["prefetch"] for t in s["sweep"]] == [int(ok[0]["prefetch"])]
    assert any("ran out of memory at the cap" in w for w in s["warnings"])
    assert "1 setting(s) failed" in open(out / "summary.txt").read()


def test_a_paired_harness_killed_at_its_cap_still_lets_novabf_report(tmp_path, monkeypatch):
    """the paired harness pass killed at its cap is an out-of-memory harness_paired row; the
    nova-bf child (stubbed) still runs once the dead setting's ring is gone"""
    _kill_first_setting(monkeypatch, nth=1)
    ran = []

    class Child:
        def __init__(self, cfg, a, files, footers, iface, popen=None, expect=None):
            self.cfg, self.proc = cfg, None
            ran.append(cfg)

        def one_pass(self, p, harness_row=None):
            pass

        def close(self, passes):
            return [{**self.cfg, "system": "novabf", "error": "stub"}]
    monkeypatch.setattr(io_tune, "NovabfChild", Child)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    # the sweep's setting is the first setting process, the paired harness the second (killed)
    assert io_tune.main(_args(data, out, "--prefetch", "1", "--novabf-config",
                              str(_nb_cfg(tmp_path)), "--novabf-points", "all")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    paired = [r for r in rows if r["system"] == "harness_paired"]
    assert [r.get("oom") for r in rows if r["system"] == "harness"] == ["", ""]
    assert len(paired) == 1 and paired[0]["oom"] == "True" and len(ran) == 1


def test_an_uncapped_setting_killed_is_an_error_row_and_cleaned_up(tmp_path, monkeypatch):
    """no cgroup: a setting's process SIGKILLed (the kernel's OOM killer, say) is an error row
    naming that, its ring segments are removed and the next setting runs"""
    import signal
    _uncontained(monkeypatch)
    real_popen = io_tune.subprocess.Popen
    killed = []

    def popen(argv, *a, **kw):
        p = real_popen(argv, *a, **kw)
        if CHILD in argv and not killed:
            seg = f"{io_tune.SHM_DIR}/{sources.SHM_PREFIX}{p.pid}-test-slot"
            open(seg, "w").close()
            killed.append(seg)
            os.kill(p.pid, signal.SIGKILL)
        return p
    monkeypatch.setattr(io_tune.subprocess, "Popen", popen)
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_args(data, out, "--prefetch", "1", "2", "--seed", "1")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    bad = [r for r in rows if r.get("error")]
    assert len(bad) == 1 and "exited -9 without results" in bad[0]["error"]
    assert "out-of-memory killer" in bad[0]["error"]
    assert len([r for r in rows if not r.get("error")]) == 2
    assert not os.path.exists(killed[0])


def test_a_new_tune_cleans_what_a_killed_one_left(tmp_path):
    """a SIGKILLed driver's cgroups and its dead processes' ring segments are removed at the
    next tune's start; a live process's segment is kept"""
    p = subprocess.Popen(["true"])
    p.wait()
    parent = os.environ[io_tune.contain.PARENT_ENV]
    stale = os.path.join(parent, f"{io_tune.contain.STALE_PREFIX}{p.pid}-1-x")
    os.mkdir(stale)
    dead = f"{io_tune.SHM_DIR}/{sources.SHM_PREFIX}{p.pid}-test-slot"
    live = f"{io_tune.SHM_DIR}/{sources.SHM_PREFIX}{os.getpid()}-test-slot"
    for x in (dead, live):
        open(x, "w").close()
    data = _corpus(tmp_path)
    assert io_tune.main(_args(data, tmp_path / "out", "--prefetch", "1", "--passes", "1")) == 0
    assert not os.path.exists(stale) and not os.path.exists(dead) and os.path.exists(live)


def test_an_interrupted_tune_kills_the_setting_it_was_running(tmp_path, monkeypatch):
    """Ctrl-C / SIGTERM / an exception while a setting runs: the driver's cleanup kills it and
    removes its cgroup"""
    started = []

    def run_setting(cfg, a, fs, files, footers, iface, cont, system="harness"):
        cg = cont.cgroup("x")
        started.append(cg.popen(["sleep", "60"]))
        raise KeyboardInterrupt
    monkeypatch.setattr(io_tune, "run_setting", run_setting)
    data = _corpus(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        io_tune.main(_args(data, tmp_path / "out", "--prefetch", "1"))
    assert started[0].wait(timeout=10) == -9
    assert not _cgroups_left()


# ---- read-ahead and the steady window ---------------------------------------------------------
def test_the_steady_window_drops_the_fill_and_the_drain():
    """receipts 1..N (k in flight): the window holds receipts k+1 .. N-k, its rate their
    bytes over the gap between the mean receipt of the first k and of the window's last k;
    fewer than (2 + waves) k files have none"""
    nbytes = {f"f{i}": 10 for i in range(9)}
    # the fill (files 0-1), a steady middle at 1 s / file, a slow drain (files 7-8)
    t = [4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 30.0, 31.0]
    got = [(t[i], f"f{i}") for i in reversed(range(9))]          # any order
    # 9 files at k = 2 hold 5 inside: 2 waves, short of the default 3
    assert io_tune.steady_window(got, 2, nbytes)["steady"] is False
    assert io_tune.steady_window(got, 2, nbytes, 3)["steady_waves"] == 3
    st = io_tune.steady_window(got, 2, nbytes, 2)
    # files 2..6 inside; the fill's mean receipt 5.0 s, the window's last two 10.0 s:
    # 50 bytes over 5 s; the drain never counts
    assert st["steady"] and st["steady_s"] == pytest.approx(5.0) and st["steady_files"] == 5
    assert (st["steady_t_lo"], st["steady_t_hi"]) == (5.0, 10.0)
    assert st["steady_bytes"] == 50
    assert st["steady_GBps"] == pytest.approx(10 / 1e9)
    assert st["steady_GBps_span"] == pytest.approx(50 / 5.0 / 1e9)
    row = io_tune.with_steady({}, got, 2, nbytes, sum(nbytes.values()), 32.0, 2)
    assert row["GBps"] == st["steady_GBps"] and row["files_per_s"] == pytest.approx(1.0)
    assert row["GBps_pass"] == pytest.approx(sum(nbytes.values()) / 32.0 / 1e9)
    assert row["files_per_s_pass"] == pytest.approx(9 / 32.0)
    # every receipt kept for the receipts file, in time order, with its bytes
    assert row["receipts"][0] == [4.5, "f0", 10] and len(row["receipts"]) == 9
    # 5 files at k = 2 and one wave: no steady window; GBps blank (the whole pass never
    # stands in), flagged
    short = io_tune.with_steady({}, got[:5], 2, nbytes, 100, 10.0, 1)
    assert short["steady"] is False and "fewer than 6" in short["steady_why"]
    assert short["GBps"] is None and short["files_per_s"] is None
    assert short["GBps_pass"] == pytest.approx(100 / 10.0 / 1e9)
    assert io_tune.steady_warnings([short]) and not io_tune.steady_warnings([row])


def test_the_steady_rate_is_not_set_by_two_bunched_end_receipts():
    """deliveries in waves of 5 files a second (1 byte each; the true rate 5 bytes a second),
    each wave's receipts spread over 0.4 s, k = 4 in flight: the window's first receipt is a
    wave's 4th and its last a wave's 1st, so bytes over the span between those two reads
    low; the mean receipt of a whole wave at each end does not"""
    m, k, waves = 5, 4, 10
    got, nbytes = [], {}
    for w in range(waves):
        for j in range(m):
            p = f"w{w}f{j}"
            got.append((w + 0.4 * j / m, p))
            nbytes[p] = 1
    st = io_tune.steady_window(got, k, nbytes, 1)
    assert st["steady_GBps"] * 1e9 == pytest.approx(m, rel=0.02)
    assert st["steady_GBps_span"] * 1e9 < 0.97 * m


def _parallel_receipts(k, waves, jitter, rng):
    """(2 + waves) k files of 1 byte through k parallel downloads, each taking the next file
    when its last is received, every file 1 s +- `jitter`: the true rate is k bytes a
    second"""
    import heapq
    free, got = [(0.0, w) for w in range(k)], []
    for i in range((2 + waves) * k):
        t, w = heapq.heappop(free)
        t += 1 + rng.uniform(-jitter, jitter)
        got.append((t, f"f{i}"))
        heapq.heappush(free, (t, w))
    return got


@pytest.mark.parametrize("waves", [1, 2, 3])
@pytest.mark.parametrize("k", [4, 8, 16, 32])
@pytest.mark.parametrize("jitter", [0.0, 0.02, 0.10, 0.30])
def test_the_steady_rate_is_unbiased_over_few_waves(waves, k, jitter):
    """k parallel downloads (lock-step at no jitter): the steady rate averages to the true
    one within 2% at every wave count down to a single wave"""
    import random
    rng = random.Random(1000 * waves + 10 * k + int(100 * jitter))
    trials = 1 if jitter == 0 else 60
    fits = []
    for _ in range(trials):
        got = _parallel_receipts(k, waves, jitter, rng)
        st = io_tune.steady_window(got, k, {p: 1 for _, p in got}, waves)
        assert st["steady"]
        fits.append(st["steady_GBps"] * 1e9 / k)
    assert sum(fits) / len(fits) == pytest.approx(1.0, abs=0.02)


def test_the_steady_k_is_the_files_in_flight():
    assert io_tune.steady_k(8, 16, True) == 16 and io_tune.steady_k(8, 16, False) == 8
    assert io_tune.steady_k(8, 8, None) == 8


def test_the_filtered_split_without_read_ahead_counts_every_reader_process():
    """the filtered split's n + ceil(n / 2) reader processes each hold a file: k is those,
    not the n downloads, read-ahead or not (the split's window of 2n has more slots than
    reader processes); plain read-ahead's 2n reader processes fill its window of 2n"""
    assert io_tune.steady_k(16, 32, False, 24) == 24
    assert io_tune.steady_k(16, 32, True, 24) == 24
    assert io_tune.steady_k(16, 16, False, 16) == 16
    assert io_tune.steady_k(16, 32, True, 32) == 32
    cfg = {"prefetch": 16, "workers": 16}
    assert io_tune.setting_k(cfg, split=True) == 24
    assert io_tune.setting_k(cfg, split=True, read_ahead=True) == 24
    assert io_tune.setting_min_files(cfg, 3, split=True, read_ahead=True) == 120
    assert io_tune.setting_k(cfg) == 16 and io_tune.setting_k(cfg, read_ahead=True) == 32
    assert io_tune.setting_min_files(cfg, 3, split=True) == 120


def test_novabfs_steady_window_is_in_the_file_floor(monkeypatch):
    """nova-bf's reader holds 2 x io_workers files with read-ahead (io_workers without): its
    (2 + W) k is in the files a filtered tune picks, beyond the harness split's 1.5n"""
    monkeypatch.delenv("NOVA_BF_IO_READ_AHEAD")
    assert io_tune.novabf_min_files(16, 3) == 160
    assert io_tune.min_pick(16, 3, 0, split=True) == 120
    assert io_tune.min_pick(16, 3, 0, split=True, novabf=16) == 160
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "0")
    assert io_tune.novabf_min_files(16, 3) == 80
    assert io_tune.min_pick(16, 3, 0, split=True, novabf=16) == 120


def test_too_few_files_for_a_setting_warn_before_the_run_with_the_files_it_needs():
    """a screen (steady_min_files 0) on fewer files than a setting's (2 + W) k: the warning
    names that setting and the --max-files that ranks it; none when every setting fits"""
    needs = {"4/4/1024/16": 40, "16/16/1024/16": 160, "8/8/1024/16": 80}
    (w,) = io_tune.short_pass_warnings(101, 0, 5000, needs, 3)
    assert "16/16/1024/16 (needs 160)" in w and "4/4" not in w and "8/8" not in w
    assert "--max-files 160" in w and "NOT BE RANKED" in w
    assert not io_tune.short_pass_warnings(160, 0, 5000, needs, 3)
    (w,) = io_tune.short_pass_warnings(101, 0, 120, needs, 3)
    assert "only 120 files" in w


def test_min_files_is_a_floor_raised_to_the_steady_window(monkeypatch):
    files = [FileRef(f"f{i}", 1) for i in range(500)]
    got, why = io_tune.pick_files(files, 0, 20, 3.0, 160, 101)
    assert len(got) == 160 and "raised" in why
    assert len(io_tune.pick_files(files, 0, 20, 3.0, 40, 101)[0]) == 101
    assert len(io_tune.pick_files(files, 7, 20, 3.0, 160, 101)[0]) == 7   # --max-files exact
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "0")
    assert io_tune.min_pick(16, 3, 0, split=True) == 120 and io_tune.min_pick(16, 3, 0) == 80


def test_close_calls_count_only_the_settings_recommend_could_pick():
    """a setting over the memory cap, or short of the passes, is no close call"""
    table = [_st(1, 1.00, n=3, GBps_min=0.95, GBps_max=1.05),
             _st(2, 0.99, n=3, GBps_min=0.95, GBps_max=1.05, mem_peak_GB=50.0),
             _st(4, 0.99, n=2, GBps_min=0.95, GBps_max=1.05)]
    assert len(io_tune.close_calls(table, 1.0)) == 3
    got = io_tune.close_calls(table, 1.0, 0.0, mem_cap=10.0, passes=3)
    assert [t["prefetch"] for t in got] == [1]


class _Nic(io_tune.NicTrace):
    """A NicTrace over given samples (monotonic seconds, bytes)."""

    def __init__(self, samples):
        super().__init__("eth-test")
        self.samples = list(samples)


def test_the_nic_check_flags_a_steady_rate_the_nic_contradicts():
    """10 bytes a second on the NIC: a window reading 10 is fine, one reading 12 is above
    both the NIC's rate over the window and its busiest second"""
    nic = _Nic([(100.0 + 0.5 * i, 5 * i) for i in range(41)])     # 20 s at 10 B/s
    assert nic.rate(102.0, 104.0) == pytest.approx(10.0)
    assert nic.peak(100.0, 120.0) == pytest.approx(10.0)
    assert nic.at(100.25) == pytest.approx(2.5)
    ok = {"steady": True, "steady_t_lo": 2.0, "steady_t_hi": 12.0, "steady_GBps": 10e-9}
    r = io_tune.nic_check(ok, nic, 100.0, 20.0)
    assert r["nic_steady_GBps"] == pytest.approx(10e-9) and r["steady_nic_flag"] is None
    bad = dict(ok, steady_GBps=12e-9)
    r = io_tune.nic_check(bad, nic, 100.0, 20.0)
    assert "busiest second" in r["steady_nic_flag"] and "same window" in r["steady_nic_flag"]
    assert r["steady_nic_excluded"]                                 # 20% over: beyond the margin
    assert io_tune.nic_warnings([{"steady_nic_flag": r["steady_nic_flag"]}])
    assert not io_tune.nic_warnings([{"steady_nic_flag": None}])
    # no samples (no iface): no check
    assert io_tune.nic_check(ok, io_tune.NicTrace(None), 100.0, 20.0) == {}
    # a window reading 3x the NIC's rate is still flagged
    assert io_tune.nic_check(dict(ok, steady_GBps=30e-9), nic, 100.0, 20.0)["steady_nic_flag"]
    # a NIC that carried under NIC_MIN_SHARE of the window's bytes is not the transport: no flag
    far = dict(ok, steady_GBps=300e-9)
    assert io_tune.nic_check(far, nic, 100.0, 20.0)["steady_nic_flag"] is None
    # with_steady carries it, and the samples since the pass started
    got = [(0.5 * i, f"f{i}") for i in range(1, 30)]
    row = io_tune.with_steady({}, got, 2, {f"f{i}": 6 for i in range(30)}, 1, 20.0, 1, nic,
                              100.0)
    assert row["steady"] and row["steady_GBps"] * 1e9 == pytest.approx(12.0)
    assert row["steady_nic_flag"] and row["nic_samples"][0] == [0.0, 0]


def test_a_steady_rate_a_little_above_the_nic_is_flagged_but_still_counts():
    """above the NIC by more than NIC_TOLERANCE but within NIC_MARGIN: a warning and
    steady_nic_flag, never an exclusion; the setting stays ranked"""
    nic = _Nic([(100.0 + 0.5 * i, 5 * i) for i in range(41)])     # 20 s at 10 B/s
    ok = {"steady": True, "steady_t_lo": 2.0, "steady_t_hi": 12.0}
    g = 10 * (1 + (io_tune.NIC_TOLERANCE + io_tune.NIC_MARGIN) / 2)
    r = io_tune.nic_check(dict(ok, steady_GBps=g * 1e-9), nic, 100.0, 20.0)
    assert r["steady_nic_flag"] and not r["steady_nic_excluded"]
    r = io_tune.nic_check(dict(ok, steady_GBps=10.1e-9), nic, 100.0, 20.0)
    assert r["steady_nic_flag"] and "busiest second" in r["steady_nic_flag"]
    assert not r["steady_nic_excluded"]                             # above the peak, barely
    keys = ["prefetch", "workers", "conc", "part_mib"]
    rows = _nic_rows(4, 2.0) + _nic_rows(8, 2.5, "steady 2.5 > the NIC's 2.3", excluded=False)
    table = io_tune.summarise(rows, keys)
    assert sorted(t["prefetch"] for t in io_tune.ranked(table)) == [4, 8]
    assert "nic_flag" not in next(t for t in table if t["prefetch"] == 8)
    (w,) = io_tune.nic_warnings(rows)
    assert "still count" in w and "8/8/16/16" in w
    assert io_tune.nic_note(rows[2]).startswith("  NIC FLAG (kept)")
    assert io_tune.nic_note({**rows[2], "steady_nic_excluded": True}).startswith("  NIC EXCLUDED")


def _ring_pass(d, w, sizes, cap):
    """An honest in-order pass: `d` downloads share one unit of bandwidth (at most `cap`
    each), `w` ring slots, an instant in-order consumer. Returns the receipts (time, index)
    and the NIC's samples (time, bytes received) at every change of rate."""
    t, nxt, used, active, done, rec, nic = 0.0, 0, 0, {}, {}, [], [(0.0, 0.0)]
    while used < len(sizes):
        while nxt < len(sizes) and nxt < used + w and len(active) < d:
            active[nxt] = sizes[nxt]
            nxt += 1
        r = min(1.0 / len(active), cap)
        dt = min(v / r for v in active.values())
        t += dt
        nic.append((t, nic[-1][1] + r * len(active) * dt))
        for i in list(active):
            active[i] -= r * dt
            if active[i] <= 1e-9:
                del active[i]
                done[i] = t
        while used in done:
            rec.append((done[used], used))
            used += 1
    return rec, nic


def test_honest_passes_are_almost_never_excluded_by_the_nic_check():
    """simulated honest passes (lognormal file sizes, the NIC carrying exactly the bytes
    received) at the minimum STEADY_MIN_WAVES waves: the window estimator's spread puts many
    of them above the NIC by more than NIC_TOLERANCE, but almost none beyond NIC_MARGIN"""
    import random
    rng = random.Random(11)
    flagged = excluded = n = 0
    for d, ra in ((4, False), (8, False), (8, True), (16, True)):
        w = 2 * d if ra else d
        k = io_tune.steady_k(d, w, ra)
        for _ in range(60):
            sizes = [rng.lognormvariate(0, 0.5)
                     for _ in range((2 + io_tune.STEADY_MIN_WAVES) * k)]
            rec, samples = _ring_pass(d, w, sizes, 1.5 / d)
            st = io_tune.steady_window(rec, k, dict(enumerate(sizes)), io_tune.STEADY_MIN_WAVES)
            nic = _Nic([(100.0 + a, b) for a, b in samples])   # same units as steady_GBps
            r = io_tune.nic_check(st, nic, 100.0, rec[-1][0])
            n += 1
            flagged += bool(r["steady_nic_flag"])
            excluded += r["steady_nic_excluded"]
    assert flagged / n > 0.05          # the tolerance alone would drop honest passes
    assert excluded / n < 0.02


def test_the_receipts_go_beside_the_csv_not_in_it(tmp_path):
    rows = [{"system": "harness", "prefetch": 2, "pass": 0, "GBps": 1.0, "steady": True,
             "receipts": [[0.5, "/a", 3]], "nic_samples": [[0.0, 0]]},
            {"system": "harness", "prefetch": 2, "error": "boom"}]
    io_tune.write_rows(str(tmp_path / "sweep.csv"), rows)
    got = list(csv.DictReader(open(tmp_path / "sweep.csv")))
    assert len(got) == 2 and "receipts" not in got[0] and got[0]["GBps"] == "1.0"
    (line,) = open(tmp_path / "sweep_receipts.jsonl").read().splitlines()
    d = json.loads(line)
    assert d["receipts"] == [[0.5, "/a", 3]] and d["prefetch"] == 2 and d["steady"] is True


def test_a_confirm_tune_picks_enough_files_and_warns_when_told_fewer(monkeypatch):
    assert io_tune.steady_min_files(3) == io_tune.STEADY_MIN_FILES >= 100
    assert io_tune.steady_min_files(1) == io_tune.STEADY_MIN_FILES_SCREEN
    assert io_tune.steady_min_files(3, 7) == 7
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "0")
    assert io_tune.min_pick(8, 3, 0) == 40 and io_tune.min_pick(8, 3, 100) == 100
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "auto")   # read-ahead may double the window
    assert io_tune.min_pick(8, 3, 0) == 80
    assert io_tune.short_pass_warnings(40, 100, 500)
    assert not io_tune.short_pass_warnings(100, 100, 500)
    assert not io_tune.short_pass_warnings(40, 100, 40)    # the corpus has no more
    a = io_tune.build_parser().parse_args(["x", "--out", "o", "--steady-min-files", "50"])
    assert a.steady_min_files == 50


def test_settings_that_run_alike_under_read_ahead_run_once():
    """read-ahead widens the window to max(prefetch, 2 x downloads): 2 and 4 ring slots over 2
    downloads become one setting; without it they differ"""
    st = [{"prefetch": 2, "workers": 2, "conc": 16, "part_mib": 16},
          {"prefetch": 4, "workers": 2, "conc": 16, "part_mib": 16},
          {"prefetch": 4, "workers": 2, "conc": 32, "part_mib": 16}]
    kept, gone = io_tune.collapse_settings(st, 100, read_ahead=True)
    assert kept == [st[0], st[2]] and gone == [(st[1], st[0])]
    assert io_tune.collapse_settings(st, 100, read_ahead=False) == (st, [])


def test_collapse_keeps_the_same_representative_in_any_order():
    """the smallest nominal prefetch (then fewest workers) runs, whatever the shuffled order"""
    import itertools
    st = [{"prefetch": p, "workers": w, "conc": 16, "part_mib": 16}
          for p, w in ((4, 2), (2, 2), (3, 2), (2, 8))]
    for perm in itertools.permutations(st):
        kept, gone = io_tune.collapse_settings(list(perm), 100, read_ahead=True)
        # (2, 2), (3, 2), (4, 2) all run as 2 downloads in a 4-slot window; (2, 8) too
        assert kept == [st[1]] and {id(t) for t, k in gone} == {id(st[0]), id(st[2]), id(st[3])}
        assert all(k is st[1] for _, k in gone)


def test_collapse_prefers_a_member_an_experiment_can_express():
    """12 slots over 8 readers is no whole window_per_reader; 16 over 8 runs the same under
    read-ahead (a 16-slot window over 8 downloads) and is expressible, so it runs and prints
    as io:, whatever the order"""
    import itertools
    st = [{"prefetch": p, "workers": w, "conc": 16, "part_mib": 16}
          for p, w in ((12, 8), (16, 8), (6, 4), (8, 4))]
    for perm in itertools.permutations(st):
        kept, _ = io_tune.collapse_settings(list(perm), 100, read_ahead=True)
        assert sorted((t["prefetch"], t["workers"]) for t in kept) == [(8, 4), (16, 8)]
        for t in kept:
            assert "NOT EXPRESSIBLE" not in io_tune.knob_lines(
                {**t, "conc": 16, "part_mib": 16}, "total")[0]
    # without an expressible member the smallest prefetch still runs
    odd = [{"prefetch": p, "workers": 8, "conc": 16, "part_mib": 16} for p in (12, 14)]
    kept, _ = io_tune.collapse_settings(odd, 100, read_ahead=True)
    assert [t["prefetch"] for t in kept] == [12]


def test_cost_follows_what_a_setting_runs_with():
    """a nominal prefetch of 8 that runs as 4 slots (and 2 downloads) costs less than one
    that runs as 6 slots; the nominal values only break ties"""
    a = {**_t(8, 512, 3.0, readers=2), "workers": 2, "downloads": 2, "window": 4}
    b = {**_t(6, 512, 3.0, readers=3), "workers": 3, "downloads": 3, "window": 6}
    assert io_tune.cost(a) < io_tune.cost(b)
    rec, _, _ = io_tune.recommend([b, a], None, 0.03)
    assert rec is a
    c = {**a, "prefetch": 4}
    assert io_tune.cost(c) < io_tune.cost(a)    # same run, the smaller nominal first


def _nic_rows(prefetch, gbps, flag=None, n=2, excluded=True):
    return [{"prefetch": prefetch, "workers": prefetch, "conc": 16, "part_mib": 16,
             "GBps": gbps, "GBps_pass": gbps, "wall_s": 1.0, "steady": True, "pass": i,
             "readers": prefetch, "ring_GB": 0.1, "reader_cores": 1.0, "mem_peak_GB": 1.0,
             "mem_base_GB": 0.5, "files_per_s": 1.0, "first_block_s": 0.1,
             "steady_nic_flag": flag if i == 0 else None,
             "steady_nic_excluded": bool(flag) and i == 0 and excluded} for i in range(n)]


def test_a_nic_flagged_setting_is_never_ranked_recommended_or_the_ceiling():
    """a pass the NIC contradicts is kept in the rows but its setting is listed only: not
    ranked, recommended, compared or used as the ceiling, and the warning names it"""
    keys = ["prefetch", "workers", "conc", "part_mib"]
    rows = _nic_rows(4, 2.0) + _nic_rows(8, 9.0, "steady 9 GB/s > the NIC's 3")
    table = io_tune.summarise(rows, keys)
    flagged = next(t for t in table if t["prefetch"] == 8)
    assert flagged["steady"] is False and flagged["GBps"] is None
    assert flagged["GBps_nic_flagged"] == 9.0 and "NIC" in flagged["nic_flag"]
    assert [t["prefetch"] for t in io_tune.ranked(table)] == [4]
    rec, bar, _ = io_tune.recommend(table, None, 0.03)
    assert rec["prefetch"] == 4 and bar == pytest.approx(0.97 * 2.0)
    line = next(l for l in io_tune.format_table(table, None, 10) if l.split()[0] == "8")
    assert "NIC FLAG, not ranked" in line
    w = io_tune.nic_warnings(rows)
    assert len(w) == 1 and "8/8/16/16" in w[0] and "not ranked, recommended" in w[0]
    # the floor: a flagged files-in-flight setting is never the ceiling
    floor = [{**r, "files_in_flight": r["prefetch"]} for r in rows]
    ft = io_tune.summarise(floor, ["files_in_flight", "conc", "part_mib"])
    assert io_tune.ceiling_of(ft) == 2.0
    # nova-bf beside the harness: a flagged side is not compared
    nbt = io_tune.novabf_table(
        [{**r, "io_workers": 8, "novabf_window": 16, "process_cores": 1.0, "maxrss_GB": 1.0}
         for r in _nic_rows(8, 5.0)], _nic_rows(8, 9.0, "x"), None, 0.03)
    assert nbt[0]["pct_of_harness"] is None and not nbt[0]["below"]
    assert "not compared: NIC flag" in io_tune.novabf_lines(nbt, 0.03)[1]


def test_a_read_ahead_sweep_records_its_knobs_and_collapses(tmp_path, monkeypatch):
    """with read-ahead on, each row says so (downloads, reader processes, window, both
    knobs) and a setting that collapses into another runs once and is listed"""
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    data = _corpus(tmp_path)                                         # 12 files
    out = tmp_path / "out"
    assert io_tune.main([str(data), "--column", "emb", "--recursive", "--out", str(out),
                         "--prefetch", "2", "4", "--workers", "2", "--conc", "16",
                         "--passes", "1", "--warmup-files", "1", "--no-floor", "--seed", "0",
                         "--steady-min-waves", "1"]) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert len(rows) == 1
    (r,) = rows
    # no filter columns: the overlap cannot run, so it is recorded off (as nova-bf's)
    assert (r["read_ahead"], r["read_ahead_setting"], r["rust_fetch_overlap"]) == (
        "True", "True", "False")
    assert (r["downloads"], r["readers"], r["reader_procs"], r["window"]) == ("2", "2", "4", "4")
    # 12 files with 4 in flight (the read-ahead window, not the 2 downloads): a steady
    # window of files 5..8
    assert r["steady"] == "True" and r["steady_k"] == "4" and r["steady_files"] == "4"
    assert float(r["GBps_pass"]) > 0 and float(r["GBps"]) > 0
    s = json.load(open(out / "summary.json"))
    assert s["read_ahead"] is True and len(s["collapsed"]) == 1
    txt = open(out / "summary.txt").read()
    assert "read-ahead on" in txt and "collapsed (runs as" in txt
    # the table shows the ring's actual slots, and readers = downloads
    line = next(x for x in txt.splitlines() if x.strip().startswith("4 ") and " 16 " in x)
    assert line.split()[:4] == ["4", "16", "16", "2"]


@pytest.mark.slow
def test_a_paired_novabf_comparison_with_read_ahead(tmp_path, monkeypatch):
    """read-ahead on for both: nova-bf reports it resolved on (and the overlap), each row
    records both knobs, and nova-bf's GBps is over its steady window like the harness's"""
    pytest.importorskip("nova_bf.compute")
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    # 12 files: 2 downloads, so 4 in flight under read-ahead (both systems' window), one wave
    # between fill and drain
    data = _corpus(tmp_path)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "2",
                                     "--novabf-points", "all", "--steady-min-waves", "1")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    nb = [r for r in rows if r["system"] == "novabf"]
    paired = [r for r in rows if r["system"] == "harness_paired"]
    assert len(nb) == len(paired) == 2 and not any(r.get("error") for r in nb)
    for r in nb + paired:
        # no columns besides the vectors: the overlap cannot run, recorded off on both sides
        assert (r["read_ahead"], r["rust_fetch_overlap"]) == ("True", "False")
        assert r["steady"] == "True" and float(r["GBps_pass"]) > 0 and r["steady_k"] == "4"
    assert all(r["read_ahead_setting"] == "True" for r in nb)
    # every pass's receipts beside the CSV, nova-bf's included
    lines = [json.loads(x) for x in open(out / "sweep_receipts.jsonl")]
    assert {d["system"] for d in lines} >= {"novabf", "harness_paired"}
    assert all(len(d["receipts"]) == 12 for d in lines)


@pytest.mark.slow
def test_a_novabf_that_resolves_other_read_knobs_is_refused(tmp_path, monkeypatch):
    """the harness reads ahead, nova-bf (its own environment) does not: an error row naming
    the knob, never a comparison"""
    pytest.importorskip("nova_bf.compute")
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    real = io_tune.novabf_env

    def env(*a, **kw):
        e = real(*a, **kw)
        e["NOVA_BF_IO_READ_AHEAD"] = "0"
        return e
    monkeypatch.setattr(io_tune, "novabf_env", env)
    data = _corpus(tmp_path, per=4)
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, _nb_cfg(tmp_path), "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    (bad,) = [r for r in rows if r["system"] == "novabf"]
    assert "read_ahead: harness True, nova-bf False" in bad["error"]
    assert json.load(open(out / "summary.json"))["novabf"]["table"] == []


# ---- steady floor, waves, unsteady settings, knobs -------------------------------------------
def test_the_steady_waves_default_by_passes_and_the_flag_wins():
    assert io_tune.steady_min_waves(1) == io_tune.STEADY_MIN_WAVES_SCREEN == 3
    assert io_tune.steady_min_waves(2) == io_tune.steady_min_waves(3) == 3
    assert io_tune.steady_min_waves(3, 2) == 2 and io_tune.steady_min_waves(1, 4) == 4
    a = io_tune.build_parser().parse_args(["x", "--out", "o", "--steady-min-waves", "2"])
    assert a.steady_min_waves == 2
    with pytest.raises(SystemExit):
        io_tune.main(["x", "--steady-min-waves", "0", "--out", "/nonexistent/o"])


def test_the_floor_is_a_steady_rate_with_the_whole_pass_beside(monkeypatch):
    """the floor's GBps is its steady window over the objects' completions (k = objects in
    flight), its whole pass in GBps_pass; the ceiling compares steady with steady"""
    files = [FileRef(f"/o{i}", 2**20) for i in range(12)]
    url = {r.path: r.path for r in files}
    rows = io_tune.floor_one(files, url, _FakeClient(), 2, 4, 1, 2, None, 0.15, 3)
    assert all(r["steady"] and r["steady_k"] == 2 and r["steady_files"] == 8 for r in rows)
    assert all(r["GBps"] == r["steady_GBps"] and r["GBps_pass"] > 0 for r in rows)
    # one wave more than 12 objects hold at 2 in flight: no steady rate, never a ceiling
    short = io_tune.floor_one(files, url, _FakeClient(), 2, 4, 1, 1, None, 0.15, 5)
    assert short[0]["steady"] is False and short[0]["GBps"] is None
    ft = io_tune.summarise(rows + [dict(short[0], files_in_flight=4)],
                           ["files_in_flight", "conc", "part_mib"])
    by = {t["files_in_flight"]: t for t in ft}
    assert by[4]["GBps"] is None and by[4]["GBps_pass"] > 0 and by[4]["steady"] is False
    assert io_tune.ceiling_of(ft) == by[2]["GBps"]
    assert io_tune.ceiling_pass_of(ft) == max(by[2]["GBps_pass"], by[4]["GBps_pass"])
    assert io_tune.ceiling_of([by[4]]) is None
    assert io_tune.floor_warnings(False, short, None, []) == [io_tune.FLOOR_UNSTEADY]


def _st(prefetch, gbps, steady=True, n=2, **kw):
    return {"prefetch": prefetch, "workers": prefetch, "readers": prefetch, "conc": 16,
            "part_mib": 16, "n": n, "GBps": gbps if steady else None,
            "GBps_min": gbps if steady else None, "GBps_max": gbps if steady else None,
            "GBps_pass": gbps, "steady": steady, "mem_peak_GB": 1.0, "wall_s": 1.0, **kw}


def test_a_setting_without_a_steady_window_is_listed_but_never_ranked():
    """no steady window in a pass: GBps blank, left out of the bar, the pick, the close calls
    and the floor's comparison; listed last in the table, marked"""
    table = [_st(1, 1.0), _st(2, 5.0, steady=False), _st(4, 2.0)]
    assert [t["prefetch"] for t in io_tune.ranked(table)] == [1, 4]
    rec, bar, basis = io_tune.recommend(table, None, 0.03)
    assert rec["prefetch"] == 4 and bar == pytest.approx(0.97 * 2.0) and basis == "best"
    assert all(t["steady"] for t in io_tune.close_calls(table, bar))
    assert io_tune.floor_warnings(False, [{"GBps": 1.5}], 1.5, table)[0].startswith(
        io_tune.FLOOR_BELOW)                     # 1.5 < 2.0 (the steady best), not < 5.0
    lines = io_tune.format_table(table, None, 12)
    assert "NO STEADY WINDOW, not ranked" in lines[-1] and lines[-1].split()[0] == "2"
    assert io_tune.recommend([_st(2, 5.0, steady=False)], None, 0.03) == (None, None, None)


def test_a_single_pass_screen_calls_every_setting_within_the_band_close():
    """one pass: no spread, so the close calls are the settings within close_band x bar of
    it (SCREEN_CLOSE_BAND by default); with more passes their own spread decides"""
    assert io_tune.close_band(1) == io_tune.SCREEN_CLOSE_BAND == 0.10
    assert io_tune.close_band(3) == 0.0 and io_tune.close_band(1, 0.05) == 0.05
    table = [_st(1, 1.00, n=1), _st(2, 0.93, n=1), _st(4, 0.85, n=1)]
    bar = 1.0
    assert io_tune.close_calls(table, bar) == [table[0]]                 # no spread: exact only
    got = io_tune.close_calls(table, bar, io_tune.close_band(1))
    assert [t["prefetch"] for t in got] == [1, 2]
    spread = [dict(table[1], n=3, GBps_min=0.9, GBps_max=1.0)]
    assert io_tune.close_calls(spread, bar, io_tune.close_band(3)) == spread
    assert "within 10%" in io_tune.close_call_head(0.10)
    assert "within" not in io_tune.close_call_head(0.0).split("spread")[1]
    a = io_tune.build_parser().parse_args(["x", "--out", "o", "--close-band", "0.2"])
    assert a.close_band == 0.2


def test_a_pass_without_a_steady_window_makes_its_setting_unsteady():
    rows = [{"prefetch": 1, "conc": 16, "part_mib": 16, "pass": p, "GBps": g, "wall_s": 1.0,
             "GBps_pass": 0.5, "steady": g is not None,
             **({} if g is not None else {"steady_why": "4 files: fewer than 6"})}
            for p, g in enumerate([1.0, None])]
    (t,) = io_tune.summarise(rows, ["prefetch", "conc", "part_mib"])
    assert t["steady"] is False and t["GBps"] is None and t["GBps_pass"] == 0.5
    assert t["steady_why"] == "4 files: fewer than 6"
    assert io_tune.ranked([t]) == []


def test_novabf_knobs_must_match_the_harness():
    """KNOB_KEYS (read-ahead, the overlap): a nova-bf that resolved any of them otherwise is
    refused, naming it; read-ahead may be skipped (no warm-up resolved it)"""
    ch = object.__new__(io_tune.NovabfChild)
    ch.cfg_path = "nb.yaml"
    ch.expect = {"read_ahead": True, "rust_fetch_overlap": True}
    ch._check_knobs(dict(ch.expect))
    with pytest.raises(ValueError, match="rust_fetch_overlap: harness True, nova-bf False"):
        ch._check_knobs(dict(ch.expect, rust_fetch_overlap=False))
    ch._check_knobs(dict(ch.expect, read_ahead=None), skip=("read_ahead",))
    # no filter columns on the harness's side: it expects no overlap value, and nova-bf's
    # (its id column fetched beside the vectors) is not compared
    ch.expect = {"read_ahead": True, "rust_fetch_overlap": None}
    ch._check_knobs({"read_ahead": True, "rust_fetch_overlap": True})
    with pytest.raises(ValueError, match="read_ahead: harness True, nova-bf False"):
        ch._check_knobs({"read_ahead": False, "rust_fetch_overlap": True})
    ch.expect = None
    ch._check_knobs({"rust_fetch_overlap": False})          # nothing to compare with


def test_novabf_read_without_warmup_records_each_passs_own_resolution(tmp_path, capsys,
                                                                    monkeypatch):
    """--warmup-files 0: the settings record has no read-ahead resolution (no file was read);
    every pass record carries the knobs as that pass resolved them. The config fetches its id
    column beside the vectors, so the scan has a column read the overlap applies to."""
    pytest.importorskip("nova_bf.compute")
    from bench.data import novabf_read
    data = _corpus(tmp_path, per=2)
    monkeypatch.setenv("NOVABF_CORPUS", str(data))
    monkeypatch.setenv("NOVABF_IO_WORKERS", "2")
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    files = sorted(str(p) for p in data.rglob("*.parquet"))
    fl = tmp_path / "files.json"
    fl.write_text(json.dumps(files))
    cfg = _nb_cfg(tmp_path)
    cfg.write_text(cfg.read_text().replace("dense_column: emb}",
                                           "dense_column: emb, id_column: id}", 1))
    assert novabf_read.main([str(cfg), "--files-from", str(fl), "--passes", "2",
                             "--warmup-files", "0"]) == 0
    recs = [json.loads(x[len(novabf_read.TAG):]) for x in capsys.readouterr().out.splitlines()
            if x.startswith(novabf_read.TAG)]
    (st,) = [r for r in recs if r["kind"] == "settings"]
    assert st["io_read_ahead"] is None
    passes = [r for r in recs if r["kind"] == "pass"]
    assert len(passes) == 2 and all(r["files"] == len(files) for r in passes)
    assert all(r["io_read_ahead"] is True and r["io_read_ahead_setting"] is True
               for r in passes)
    # the overlap as each pass resolved it (auto follows read-ahead), the pass's start on the
    # monotonic clock (NIC samples line up with it), and the download counters when the
    # build has them
    assert all(r["rust_fetch_overlap"] is True and r["rust_fetch_overlap_setting"] == "auto"
               for r in passes)
    assert all(0 < r["t0_mono"] <= time.monotonic() for r in passes)
    assert all(r["fetch_stats"] is None or "stalls" in r["fetch_stats"] for r in passes)
    # vectors alone: no column read to overlap, so the record says off whatever the setting
    capsys.readouterr()
    assert novabf_read.main([str(_nb_cfg(tmp_path)), "--files-from", str(fl), "--passes", "1",
                             "--warmup-files", "0"]) == 0
    (p,) = [r for r in (json.loads(x[len(novabf_read.TAG):])
                        for x in capsys.readouterr().out.splitlines()
                        if x.startswith(novabf_read.TAG)) if r["kind"] == "pass"]
    assert p["rust_fetch_overlap"] is False and p["rust_fetch_overlap_setting"] == "auto"


@pytest.mark.slow
def test_novabfs_window_counts_its_id_column_and_compares_on_vectors(tmp_path):
    """nova-bf also fetches its id column: its GBps counts those bytes too (what its readers
    download), vector_GBps the vectors alone, and the comparison with the harness (which reads
    only the vectors) is on vector_GBps"""
    pytest.importorskip("nova_bf.compute")
    data = _corpus(tmp_path)
    cfg = tmp_path / "nb.yaml"
    cfg.write_text(NB_CFG.replace("IO_WORKERS", "${NOVABF_IO_WORKERS:-64}").replace(
        "dense_column: emb}", "dense_column: emb, id_column: id}", 1))
    out = tmp_path / "out"
    assert io_tune.main(_novabf_args(data, out, cfg, "--prefetch", "2",
                                     "--novabf-points", "all")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    nb = [r for r in rows if r["system"] == "novabf"]
    paired = [r for r in rows if r["system"] == "harness_paired"]
    assert nb and not any(r.get("error") for r in nb)
    for r, h in zip(nb, paired):
        assert r["side_columns"] == "id" and r["steady"] == "True"
        assert float(r["column_bytes"]) > float(r["vector_bytes"]) == float(h["column_bytes"])
        assert float(r["GBps"]) > float(r["vector_GBps"]) > 0
    (t,) = json.load(open(out / "summary.json"))["novabf"]["table"]
    assert t["pct_of_harness"] == pytest.approx(t["vector_GBps"] / t["harness"]["vector_GBps"])
