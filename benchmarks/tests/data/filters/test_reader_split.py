"""The filtered readers' split (sources.reader_layout): a reader gives its download permit back
once its file is decoded and filters while another process downloads the next file.

Checked here: the layout counts; split blocks byte-identical to unsplit and inline ones
(vectors, masks, compaction); never more than N downloads at once and N reached; downloads
overlapping filters; the window; the per-process read settings; no slot or permit leaks after
errors, aborts and reader deaths (mid-download with the permit held, mid-filter, idle); a
prompt close(); the ring swept when the parent is killed; the ring-memory refusal counting the
extra slots; the records."""
import functools
import gc
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import readhooks
from bench.data import sources
from bench.data.filters import reader as filtered
from bench.timing import now
from bench.data.sources import NOT_READY, ParquetSource, ReaderDied, reader_layout, shm_segments
from test_duckdb_filter import CDATES, QDATES, make_corpus, make_queries
from test_filtered_run import data, run_cli, write_filter  # noqa: F401 - data: a fixture

D = 8
# uneven sizes, one-row and tiny files included
ROWS = [301, 7, 512, 1, 200, 90, 333, 50, 120, 64]
QUERIES = make_queries(30, seed=3)
FILTERS = {
    "static": {"must": [{"field": "i", "range": {"gte": 0}}],
               "should": [{"field": "text", "match_text": "alpha"}, {"field": "s", "match": "a"}]},
    "per_query": {"must": [{"field": "d", "range_from_query": {"gte": "qd_lo", "lt": "qd_hi"}}],
                  "should": [{"field": "text", "match_text_from_query": "qphrase"},
                             {"field": "s", "match_from_query": "qlist"}]},
}
READ_S, FILTER_S = 0.25, 0.6   # the timed tests' download and filter sleeps per file


@pytest.fixture(scope="module")
def scorpus(tmp_path_factory):
    out = tmp_path_factory.mktemp("split_corpus")
    for i, n in enumerate(ROWS):
        p = make_corpus(n, seed=300 + i)
        x = np.random.default_rng(50 + i).standard_normal((n, D)).astype(np.float32)
        t = p.append_column("embedding", pa.FixedSizeListArray.from_arrays(
            pa.array(x.reshape(-1)), D))
        pq.write_table(t, str(out / f"part-{i:05d}.parquet"))
    return str(out)


def job(name):
    return filtered.FilterJob(FILTERS[name], QUERIES, CDATES, QDATES, threads=1,
                              selfcheck=False)


def names(path):
    return [os.path.basename(r.path) for r in sources.list_parquet(path)[1]]


def drain(src, timeout=60.0, consume_s=0.0):
    """One pass over ``src`` by polling (never blocks for long): the blocks' rec and a
    summary of each; TimeoutError (the pass closed, i.e. aborted) when it stalls."""
    it = src.stream(pollable=True)
    deadline = time.monotonic() + timeout
    recs = []
    try:
        while True:
            b = it.poll()
            if b is None:
                return recs
            if b is NOT_READY:
                if time.monotonic() > deadline:
                    raise TimeoutError("the pass made no progress (a download permit lost?)")
                time.sleep(0.005)
                continue
            recs.append(dict(b.info, path=os.path.basename(b.path), got=now()))
            del b
            time.sleep(consume_s)
    except BaseException:
        it.close()
        raise


def max_overlap(spans):
    """The most intervals open at once (an end at t comes before a start at t)."""
    ev = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans],
                key=lambda e: (e[0], e[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def downloads(recs):
    """Each file's download interval: the read (moved back over the hook's sleep) to its
    copy into the slot, all inside the time its reader holds the permit."""
    return [(r["w_start"], r["publish_end"]) for r in recs]


def held(recs):
    """Each file's time in its reader: download start to filter end."""
    return [(r["w_start"], r["filter_end"]) for r in recs]


def slow_src(path, name, n, *, read_s=READ_S, filter_s=FILTER_S, split=True, **hook):
    return ParquetSource(path, column="embedding", prefetch=n, workers=n, filter_job=job(name),
                         reader_split=split,
                         read_fn=functools.partial(readhooks.split_read, default=read_s,
                                                   filter_default=filter_s, **hook))


def all_free(src):
    gc.collect()
    return len(src.ring.free) == len(src.ring)


# ----------------------------------------------------------------------------- layout

@pytest.mark.parametrize("prefetch,workers,files,split,want", [
    (4, 4, 101, True, (4, 6, 8)),
    (8, 8, 101, True, (8, 12, 16)),
    (1, 1, 10, True, (1, 2, 2)),
    (3, 3, 10, True, (3, 5, 6)),
    (2, 2, 3, True, (2, 3, 4)),        # processes capped by the files (3)
    (4, 4, 5, True, (4, 5, 8)),
    (4, 4, 4, True, (4, 4, 4)),        # one reader per file already: unsplit
    (2, 2, 1, True, (1, 1, 2)),
    (8, 2, 10, True, (2, 3, 8)),       # prefetch above 2N is kept
    (4, 4, 101, False, (4, 4, 4)),     # unsplit: today's counts
    (8, 2, 10, False, (2, 2, 8)),
])
def test_reader_layout(prefetch, workers, files, split, want):
    assert reader_layout(prefetch, workers, files, split) == want


def test_split_only_for_filtered_process_readers(scorpus):
    """Unfiltered and inline sources keep today's counts; the knob turns it off."""
    plain = ParquetSource(scorpus, column="embedding", prefetch=2, workers=2)
    assert (plain.downloads, plain.readers, plain.window, plain.reader_split) == (2, 2, 2, False)
    inline = ParquetSource(scorpus, column="embedding", prefetch=0, filter_job=job("static"))
    assert (inline.readers, inline.reader_split) == (1, False)
    off = ParquetSource(scorpus, column="embedding", prefetch=2, workers=2,
                        filter_job=job("static"), reader_split=False)
    assert (off.downloads, off.readers, off.window, off.reader_split) == (2, 2, 2, False)
    on = ParquetSource(scorpus, column="embedding", prefetch=2, workers=2,
                       filter_job=job("static"))
    assert (on.downloads, on.readers, on.window, on.reader_split) == (2, 3, 4, True)


# ------------------------------------------------------------------- same blocks

def _blocks(path, name, compact, **kw):
    out = []
    with ParquetSource(path, column="embedding", filter_job=job(name), filter_compact=compact,
                       **kw).start() as src:
        for _ in range(2):   # two passes: processes, slots and permits are reused
            got = []
            for b in src:
                f, c = b.filter, b.compact
                got.append((b.offset, os.path.basename(b.path), np.asarray(b.vectors).tobytes(),
                            np.asarray(b.vectors).shape, f.kind, f.n_rows,
                            np.asarray(f.masks).tobytes(), np.asarray(f.counts).tobytes(),
                            None if f.mask_of_query is None else f.mask_of_query.tobytes(),
                            None if c is None else (c.mode, c.keep.tobytes(), c.n_rows, c.added)))
                del b, f, c
            out.append(got)
            assert all_free(src) if src.reader == "process" else True
        if src.reader == "process":
            assert src.ring.grown == 0
    assert out[0] == out[1]
    return out[0]


@pytest.mark.slow
@pytest.mark.parametrize("name,compact", [
    ("static", None), ("static", "gather"), ("per_query", None), ("per_query", "union")])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_split_blocks_are_byte_identical(scorpus, name, compact, n):
    """Split, unsplit and inline readers hand over the same blocks: offsets, vectors,
    masks, counts, query -> mask and the compaction's kept rows, in file order."""
    spec = None if compact is None else (filtered.CompactSpec("gather") if compact == "gather"
                                         else filtered.CompactSpec("union", "queries"))
    on = _blocks(scorpus, name, spec, prefetch=n, workers=n)
    off = _blocks(scorpus, name, spec, prefetch=n, workers=n, reader_split=False)
    inline = _blocks(scorpus, name, spec, prefetch=0)
    assert [b[1] for b in on] == names(scorpus)
    assert on == off == inline


# --------------------------------------------------------------- overlap / limits

@pytest.mark.slow
@pytest.mark.parametrize("n", [1, 2])
def test_downloads_overlap_filters_within_the_limits(scorpus, n):
    """At most N downloads at once and N reached; downloads run while other files
    filter (more files in readers than downloads); at most N + ceil(N/2) files in
    readers; the submit window is 2N. Unsplit, files in readers never exceed N."""
    src = slow_src(scorpus, "per_query", n).start()
    inflight = []
    real = src._procs.submit

    def submit(*a):
        real(*a)
        inflight.append(len(src._procs.outstanding))

    src._procs.submit = submit
    try:
        recs = drain(src)
        assert [r["path"] for r in recs] == names(scorpus)
        assert max_overlap(downloads(recs)) == n
        assert n < max_overlap(held(recs)) <= n + (n + 1) // 2
        # the next file's download starts before an earlier file's filter ends
        assert any(b["w_start"] < a["filter_end"] for a, b in zip(recs, recs[1:]))
        assert max(inflight) == 2 * n == src.window
        # a pass after the first: the permits all came back
        recs = drain(src)
        assert max_overlap(downloads(recs)) == n
        assert all_free(src) and src.ring.grown == 0
        assert src.stats.as_dict()["reader_permit_wait"] >= 0
    finally:
        src.close()
    off = slow_src(scorpus, "per_query", n, split=False, filter_s=0.2).start()
    try:
        assert max_overlap(held(drain(off))) == n
    finally:
        off.close()


@pytest.mark.slow
@pytest.mark.parametrize("n", [2, 4])
def test_read_ahead_runs_no_more_filter_builds_than_novabf(scorpus, monkeypatch, n):
    """With read-ahead the split's readers give their permit back as the downloads land, so
    up to N + ceil(N/2) files may be past their download at once; nova-bf builds at most
    io_workers (= N) filters at once, and so do the readers: never more than N filter
    evaluations overlap, N is reached, and a reader that waited for a build slot says so"""
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1")
    src = slow_src(scorpus, "per_query", n, read_s=0.05, filter_s=0.5).start()
    try:
        assert src.read_ahead and src.readers == n + (n + 1) // 2
        recs = drain(src)
        assert [r["path"] for r in recs] == names(scorpus)
        assert max_overlap([(r["filter_start"], r["filter_end"]) for r in recs]) == n
        assert src.stats.as_dict()["filter_eval_wait"] > 0
        assert all_free(src)
    finally:
        src.close()


@pytest.mark.slow
def test_the_window_bounds_files_ahead_of_a_slow_consumer(scorpus):
    """A slow consumer: file j is handed out when block j - window is handed over (the
    window, 2N, counts the head), so with fast reads it starts right then, before the next
    block is handed over, and never earlier."""
    n = 2
    src = slow_src(scorpus, "static", n, read_s=0.0, filter_s=0.0).start()
    try:
        recs = drain(src, consume_s=0.4)
        w = src.window
        assert w == 2 * n
        assert all(r["w_start"] < recs[0]["got"] for r in recs[:w])
        for j in range(w, len(recs)):
            assert recs[j - w]["got"] - 0.05 < recs[j]["w_start"] < recs[j - w + 1]["got"] - 0.1
    finally:
        src.close()


def test_per_process_read_settings_match_unsplit(scorpus):
    """Every split process gets the per-download Arrow pools, IO share and GET budget
    the unsplit readers get, and the IO pool is split over the downloads."""
    def settings(split):
        with ParquetSource(scorpus, column="embedding", prefetch=2, workers=2,
                           filter_job=job("static"), reader_split=split, pa_cpu_threads=6,
                           read_fn=functools.partial(readhooks.slow_read)).start() as src:
            recs = [b.info["args"] for b in src]
            return ({(a["mode"], a["range_concurrency"], a["range_bytes"], a["pa_cpu"])
                     for a in recs}, src.range_concurrency, src.reader_pa_threads_effective)
    on, off = settings(True), settings(False)
    assert on[0] == off[0] == {("native", on[1], sources.NATIVE_PART_BYTES, 3)}
    assert on[1] == off[1]
    assert on[2][0] == [3, 3, 3] and off[2][0] == [3, 3]
    assert set(on[2][1]) == set(off[2][1])


# ------------------------------------------------------------------- failures

@pytest.mark.slow
def test_a_filter_error_surfaces_in_file_order_without_leaks(scorpus):
    bad = names(scorpus)[3]
    src = slow_src(scorpus, "per_query", 2, read_s=0.02, filter_s=0.05, filter_fail=bad).start()
    try:
        got = []
        with pytest.raises(ValueError, match=f"filter failed on {bad}"):
            for b in src:
                got.append(os.path.basename(b.path))
                del b
        assert got == names(scorpus)[:3]
        assert all_free(src)
        prefix = src.shm_prefix
    finally:
        src.close()
    assert shm_segments(prefix) == []


@pytest.mark.slow
@pytest.mark.parametrize("where", ["download", "filter"])
def test_a_reader_dying_is_named_and_leaks_no_permit(scorpus, where):
    """A reader killed mid-download (it holds a download permit) or mid-filter (it
    does not): ReaderDied names the file, every slot comes back, start() respawns
    the readers, and the next pass again runs N downloads at once."""
    n = 2
    bad = names(scorpus)[4]
    hook = {"crash": bad} if where == "download" else {"filter_crash": bad}
    src = slow_src(scorpus, "per_query", n, read_s=0.15, filter_s=0.2, **hook).start()
    try:
        with pytest.raises(ReaderDied, match=bad):
            drain(src)
        assert all_free(src)
        src._procs.read_fn = functools.partial(readhooks.split_read, default=0.15,
                                               filter_default=0.2)
        src.start()
        recs = drain(src)
        assert [r["path"] for r in recs] == names(scorpus)
        assert max_overlap(downloads(recs)) == n
        prefix = src.shm_prefix
    finally:
        src.close()
    assert shm_segments(prefix) == []


@pytest.mark.slow
def test_readers_dying_idle_with_a_permit_leak_nothing(scorpus):
    """Between passes N readers wait on the empty task pipe holding a download permit.
    Killing ceil(N/2) + 1 of the N + ceil(N/2) readers kills at least one of them and
    leaves survivors: the pass refuses (ReaderDied), start() restarts every reader (the
    survivors too) on a fresh semaphore, and the next passes again reach N downloads at
    once and never more."""
    n = 2
    src = slow_src(scorpus, "static", n, read_s=0.15, filter_s=0.1).start()
    try:
        drain(src)
        before = [p for p, _ in src._procs.procs]
        # one more than the readers that can be waiting for a permit: at least one of the
        # killed holds one, and at least one reader survives
        for p in before[:src.readers - n + 1]:
            p.kill()
            p.join(5)
        with pytest.raises(ReaderDied):
            drain(src)
        src.start()
        # the survivors were restarted too: none of them shares the fresh semaphore
        after = [p for p, _ in src._procs.procs]
        assert not set(after) & set(before) and not any(p.is_alive() for p in before)
        for _ in range(2):
            assert max_overlap(downloads(drain(src))) == n
    finally:
        src.close()


@pytest.mark.slow
def test_abort_and_restart_leak_nothing(scorpus):
    """A consumer that stops mid-pass (abort: every reader killed, permits with them)
    gets every slot back, and after start() the pass runs N downloads at once."""
    n = 2
    src = slow_src(scorpus, "per_query", n, read_s=0.15, filter_s=0.2).start()
    try:
        it = iter(src)
        b = next(it)
        del b
        it.close()
        assert all_free(src) and src._procs.busy == {}
        src.start()
        assert max_overlap(downloads(drain(src))) == n
    finally:
        src.close()


@pytest.mark.slow
def test_close_returns_promptly_with_readers_waiting_on_the_permit(scorpus):
    src = slow_src(scorpus, "static", 2, read_s=0.0, filter_s=0.0).start()
    procs = [p for p, _ in src._procs.procs]
    drain(src)
    prefix = src.shm_prefix
    t0 = time.monotonic()
    src.close()
    assert time.monotonic() - t0 < 5
    assert not any(p.is_alive() for p in procs)
    assert all(p.exitcode == 0 for p in procs)   # each read its stop record
    assert shm_segments(prefix) == []


def _alive(pid):
    """A running (not zombie) process ``pid``: the readers are re-parented, so nobody here
    reaps them."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


SPLIT_SCRIPT = """
import os, sys, time
sys.path[:0] = [{harness!r}, {tests!r}, {filters!r}]
from bench.data import sources
from bench.data.filters import reader as filtered
from test_duckdb_filter import CDATES, QDATES, make_queries
if __name__ == "__main__":
    job = filtered.FilterJob({flt!r}, make_queries(30, seed=3), CDATES, QDATES, threads=1,
                             selfcheck=False)
    src = sources.ParquetSource({corpus!r}, column="embedding", prefetch=2, workers=2,
                                filter_job=job).start()
    list(src)
    print(src.shm_prefix, src.readers, *[p.pid for p, _ in src._procs.procs], flush=True)
    time.sleep(60)
"""


@pytest.mark.slow
def test_split_readers_remove_the_ring_when_the_parent_is_killed(scorpus, tmp_path):
    """A SIGKILLed parent: the readers holding a permit see EOF on the task pipe, the
    ones waiting for a permit notice the parent is gone; all exit and the ring is gone."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    script = tmp_path / "split.py"
    script.write_text(SPLIT_SCRIPT.format(
        harness=os.path.dirname(here), tests=here,
        filters=os.path.join(here, "data", "filters"), flt=FILTERS["static"], corpus=scorpus))
    proc = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True,
                            env=dict(os.environ, OMP_NUM_THREADS="2"))
    try:
        prefix, readers, *pids = proc.stdout.readline().split()
        assert readers == "3" and len(pids) == 3 and shm_segments(prefix)
        proc.send_signal(signal.SIGKILL)
        proc.wait(10)

        def gone():
            return not shm_segments(prefix) and not any(_alive(int(p)) for p in pids)
        t = time.monotonic() + 15
        while not gone() and time.monotonic() < t:
            time.sleep(0.05)
        assert shm_segments(prefix) == []
        assert not any(_alive(int(p)) for p in pids)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# --------------------------------------------------------------- memory / records

def test_the_ring_memory_check_counts_the_split_slots(scorpus, monkeypatch):
    """The filtered ring check refuses on the split's slot count (window + 1), which an
    unsplit ring of the same files would pass."""
    kw = dict(column="embedding", prefetch=2, workers=2, filter_job=job("per_query"))
    with ParquetSource(scorpus, reader_split=False, **kw).start() as off:
        slot = off.ring.slot_bytes
        assert len(off.ring) == 3
    with ParquetSource(scorpus, **kw).start() as on:
        assert len(on.ring) == 5 and on.ring.slot_bytes == slot
    # room for 4 slots: the unsplit ring (3) fits, the split one (5) does not
    monkeypatch.setattr(filtered, "mem_available",
                        lambda: int(4 * slot / filtered.MASK_RING_MEM_FRAC))
    with ParquetSource(scorpus, reader_split=False, **kw).start():
        pass
    with pytest.raises(RuntimeError, match="5 slots .*use fewer readers"):
        ParquetSource(scorpus, **kw).start()


# columns that differ between any two runs (timings, memory, clocks, the run's own paths)
VOLATILE = ("_s", "_bytes", "_unix", "_MBps", "net_rx_bytes")


@pytest.mark.slow
@pytest.mark.parametrize("name,mode,extra", [
    ("static", "gather", []), ("static", "bitmap", []),
    ("per_query", "bitmap", []), ("per_query", "bitmap", ["--filter-compact", "union"])])
def test_harness_split_records_and_results(tmp_path, data, name, mode, extra):
    """A harness run with the split (the default) and with --no-reader-split: the same
    top-k (bytes), the same counters; only readers / window / the per-process pool lists
    and the permit wait differ, recorded."""
    root, *_ = data
    fpath = write_filter(root, name)
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    rows_on, res_on = run_cli(tmp_path / "on", data, fpath, "masked", mode, extra)
    rows_off, res_off = run_cli(tmp_path / "off", data, fpath, "masked", mode,
                                [*extra, "--no-reader-split"])
    for k in ("D", "I"):
        assert res_on[k].tobytes() == res_off[k].tobytes()
    on, off = rows_on[-1], rows_off[-1]
    assert on["verified"] == off["verified"] == "ok"
    assert (on["prefetch"], on["downloads"], on["readers"], on["window"]) == ("2", "2", "3", "4")
    assert (off["prefetch"], off["downloads"], off["readers"], off["window"]) == ("2", "2", "2", "2")
    assert float(on["reader_permit_wait_s"]) >= 0 and off["reader_permit_wait_s"] == ""
    assert on["filter_threads"] == off["filter_threads"]
    assert (on["reader_pa_cpu_threads"], off["reader_pa_cpu_threads"]) == \
        tuple(f"{r}x{off['reader_pa_cpu_threads'].split('x')[1]}" for r in (3, 2))
    differ = {c for c in on if on[c] != off[c] and not c.endswith(VOLATILE)}
    # every process decodes on nova-bf's decode threads and has the same tokio threads
    # (a download's share), so only the totals follow the process count
    assert on["reader_rust_fetch_decode_threads"] == "3x" + off[
        "reader_rust_fetch_decode_threads"].split("x")[1]
    assert on["reader_rust_fetch_client_threads"] == "3x" + off[
        "reader_rust_fetch_client_threads"].split("x")[1]
    assert differ <= {"readers", "window", "reader_pa_cpu_threads", "reader_pa_io_threads",
                      "rust_fetch_decode_threads", "reader_rust_fetch_decode_threads",
                      "rust_fetch_client_threads", "reader_rust_fetch_client_threads",
                      "reader_pa_cpu_threads_total", "reader_pa_io_threads_total",
                      "reader_rust_fetch_backlog_mib"}
    assert {"readers", "window", "reader_pa_cpu_threads", "reader_pa_io_threads"} <= differ


@pytest.mark.slow
def test_downloads_start_in_file_order(scorpus):
    """A reader takes its download permit before it takes a file, so the readers that
    hold a permit take the files in order: no file's download starts after a later
    file's has (the head never waits for a permit while a later file downloads). Several
    passes, with more readers than permits at each pass start."""
    n = 3
    src = slow_src(scorpus, "static", n, read_s=0.3, filter_s=0.05).start()
    try:
        for _ in range(4):
            recs = drain(src)
            starts = [r["w_start"] for r in recs]
            late = [(i, j) for i in range(len(starts)) for j in range(i + 1, len(starts))
                    if starts[i] > starts[j] + 0.1]
            assert not late, late
    finally:
        src.close()


@pytest.mark.slow
def test_a_permit_wait_counts_only_inside_the_pass(scorpus):
    """Between passes the readers without a permit keep waiting for one. The pass that
    hands them their next file counts that wait from its own start only: with a long gap
    between fast passes, the summed wait stays within processes x the pass's wall time."""
    src = slow_src(scorpus, "static", 2, read_s=0.0, filter_s=0.0).start()
    try:
        drain(src)
        time.sleep(3.0)
        t0 = now()
        drain(src)
        wall = now() - t0
        waited = src.stats.as_dict()["reader_permit_wait"]
        assert wall < 1.0
        assert 0 <= waited <= src.readers * wall
    finally:
        src.close()


@pytest.mark.parametrize("filtered,no_split,want", [
    (True, False, (5, 3)),    # the split: window + 1 slots, every process keeps its pools
    (True, True, (3, 2)),     # --no-reader-split: prefetch + 1 slots, one reader per download
    (False, False, (3, 2)),   # unfiltered: never split
])
def test_verify_guard_counts_the_split(scorpus, monkeypatch, filtered, no_split, want):
    """The --verify memory guard sizes the ring by the window and the readers' kept
    pools by the reader processes, both from the same layout the source uses."""
    from types import SimpleNamespace
    from bench.systems import guards
    fs, files = sources.list_parquet(scorpus)
    footers = {r.path: sources.read_footer(fs, r.path, "embedding") for r in files}
    got = {}
    monkeypatch.setattr(guards, "mem_available_bytes", lambda *a: 1 << 60)

    def need(*pos, **kw):
        got["pos"] = pos
        return 0
    monkeypatch.setattr(guards, "verify_memory_need", need)
    args = SimpleNamespace(prefetch=2, workers=2, backend="masked", metric="ip", k=10,
                           warmup=1, repeats=1, d2h="pageable", h2d_overlap=False,
                           d2h_overlap=False, filter_config="f.yaml" if filtered else None,
                           no_reader_split=no_split)
    guards.verify_memory_guard(args, files, footers, D, 30, None)
    ring, reader_bytes = got["pos"][6], got["pos"][8]
    values = max(f.num_rows for f in footers.values()) * D
    one_read = guards.native_read_bytes(files, footers, D, 4, slot=True)
    assert (ring, reader_bytes) == (want[0] * values * 4, want[1] * one_read)


def test_no_reader_takes_a_file_before_it_holds_a_permit(scorpus):
    """While the first N files download (slowly), the other readers wait for a permit
    WITHOUT a file: the rest of the window is still in the task pipe, so the next free
    permit goes with the next file in order, never with a file a waiting reader grabbed."""
    import fcntl
    import struct
    import termios
    n = 3
    src = slow_src(scorpus, "static", n, read_s=1.5, filter_s=0.0).start()
    try:
        it = src.stream(pollable=True)
        assert it.poll() is NOT_READY   # the window is handed out, nothing read yet
        time.sleep(0.5)
        buf = fcntl.ioctl(src._procs.chan[0].fileno(), termios.FIONREAD, b"\0" * 4)
        assert struct.unpack("i", buf)[0] == (src.window - n) * sources._TASK.size
        assert src.readers > n and src.window - n > 0
        it.close()
    finally:
        src.close()


# ----------------------------------------------------------------------------- read knobs

def test_no_reader_split_reads_without_read_ahead_and_says_why(scorpus, monkeypatch):
    """--no-reader-split runs one reader process per download, so there is no second reader
    to read ahead with: read_ahead is False (the setting kept beside it, and why), while the
    split with the same setting reads ahead"""
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1")
    off = ParquetSource(scorpus, column="embedding", prefetch=2, workers=2,
                        filter_job=job("static"), reader_split=False)
    assert off.read_ahead is False and off.read_ahead_setting is True
    assert off.read_ahead_why.startswith("off: --no-reader-split")
    assert (off.downloads, off.readers) == (2, 2)
    on = ParquetSource(scorpus, column="embedding", prefetch=2, workers=2,
                       filter_job=job("static"), reader_split=True)
    assert on.read_ahead is True and on.readers > on.downloads


def test_a_read_ahead_with_no_file_for_a_second_reader_is_recorded_off(scorpus, monkeypatch):
    """as many downloads as files: reader_layout gives no second reader, so the source
    records read_ahead False with the reason, never True for a layout that cannot do it"""
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1")
    n = len(names(scorpus))
    src = ParquetSource(scorpus, column="embedding", prefetch=n, workers=n,
                        filter_job=job("static"))
    assert src.readers <= src.downloads
    assert src.read_ahead is False and src.read_ahead_setting is True
    assert "no file left for a second reader" in src.read_ahead_why


@pytest.mark.parametrize("ahead", ["0", "1"])
def test_the_filter_column_overlap_is_recorded_as_it_runs(scorpus, monkeypatch, ahead):
    """the overlap only exists in a native read: an arrow read records it off; under auto
    it follows the readers' read-ahead, and an explicit setting wins"""
    monkeypatch.delenv("NOVA_BF_RUST_FETCH_OVERLAP", raising=False)
    monkeypatch.setenv(sources.READ_AHEAD_ENV, ahead)

    def src(mode):
        return ParquetSource(scorpus, column="embedding", prefetch=2, workers=2,
                             filter_job=job("static"), read_mode=mode)
    nat, arr = src("native"), src("arrow")
    assert nat.read_ahead is (ahead == "1") and nat.rust_fetch_overlap is (ahead == "1")
    assert arr.rust_fetch_overlap is False
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", "0" if ahead == "1" else "1")
    assert src("native").rust_fetch_overlap is (ahead != "1")


def test_no_filter_columns_record_the_overlap_off(scorpus, monkeypatch):
    """an unfiltered native read has nothing to overlap: recorded off even when set on, as
    nova-bf records a scan with no columns besides the vectors"""
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_OVERLAP", "1")
    monkeypatch.setenv(sources.READ_AHEAD_ENV, "1")
    src = ParquetSource(scorpus, column="embedding", prefetch=2, workers=2, read_mode="native")
    assert src.read_ahead and src.rust_fetch_overlap is False


@pytest.mark.parametrize("ahead", ["0", "1"])
def test_split_filtered_readers_cap_filter_builds_with_or_without_read_ahead(
        scorpus, monkeypatch, ahead):
    """the build-slot semaphore (nova-bf's io_workers build threads) is there whenever a
    filtered read is split, read-ahead or not"""
    monkeypatch.setenv(sources.READ_AHEAD_ENV, ahead)
    src = ParquetSource(scorpus, column="embedding", prefetch=2, workers=2,
                        filter_job=job("static")).start()
    try:
        assert src.reader_split and src._procs.evals == src.downloads == 2
    finally:
        src.close()
