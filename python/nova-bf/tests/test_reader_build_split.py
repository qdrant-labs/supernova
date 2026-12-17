"""The scan's two reader stages: download, then filter build.

A reader thread downloads and decodes a file, then hands it to a separate
build thread for filter evaluation and compaction, so the next download can
start while the previous file is still being filtered. These tests inject a
slow download and a slow filter and check, from the order of events, that the
two overlap, that the end-to-end `window` bound on files in flight still
holds, that a filter-stage failure stops the run with the cause, and that the
filtered results stay correct.
"""

from __future__ import annotations

import re
import threading
import time

import numpy as np
import pytest

pytest.importorskip("torch")
import pyarrow as pa
import pyarrow.parquet as pq

import nova_bf.compute as compute_mod
from nova_bf.compute import run_compute
from nova_bf.config import (
    BruteForceConfig,
    CorpusConfig,
    Filter,
    FilterCondition,
    OutputConfig,
    ParamsConfig,
    QueriesConfig,
    SearchSpec,
)
from nova_bf.io import Store

DIM = 8
# Distinct row counts, so a filter call can tell which file it is working on
# from the length of the table it is given.
SIZES = [5, 7, 4, 6, 9, 3, 8, 10, 11, 2]


@pytest.fixture
def ds(tmp_path):
    return _make_ds(tmp_path, SIZES)


def _make_ds(tmp_path, sizes):
    rng = np.random.default_rng(0)
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    vecs, ids, langs, g = [], [], [], 0
    for fi, n in enumerate(sizes):
        v = rng.standard_normal((n, DIM)).astype(np.float32)
        file_ids = [f"c{g + r}" for r in range(n)]
        lang = ["eng" if (g + r) % 2 == 0 else "fra" for r in range(n)]
        pq.write_table(pa.table({
            "emb": pa.array(v.tolist(), type=pa.list_(pa.float32())),
            "id": pa.array(file_ids),
            "language": pa.array(lang),
        }), str(cdir / f"f{fi}.parquet"))
        vecs.append(v)
        ids += file_ids
        langs += lang
        g += n
    q = rng.standard_normal((4, DIM)).astype(np.float32)
    qpath = tmp_path / "queries.parquet"
    pq.write_table(pa.table({
        "emb": pa.array(q.tolist(), type=pa.list_(pa.float32())),
        "qid": pa.array([f"q{i}" for i in range(len(q))]),
    }), str(qpath))
    return {"tmp": tmp_path, "cdir": str(cdir), "qpath": str(qpath),
            "corpus": np.concatenate(vecs), "q": q, "ids": ids, "langs": langs}


def _cfg(ds, io_workers, name="out", filtered=True):
    out = ds["tmp"] / name
    out.mkdir(exist_ok=True)
    filt = (Filter(must=[FilterCondition(field="language", match="eng")])
            if filtered else None)
    return BruteForceConfig(
        corpus=CorpusConfig(path=ds["cdir"], id_column="id", dense_column="emb"),
        queries=QueriesConfig(path=ds["qpath"], id_column="qid", dense_column="emb"),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(io_workers=io_workers),
        searches=[SearchSpec(name="dense_eng", vector_type="dense", metric="dot",
                             k=3, filter=filt)],
    )


class _Events:
    """Timestamped events from the patched stages, in the order they happened."""

    def __init__(self):
        self.lock = threading.Lock()
        self.items: list[tuple[str, int]] = []

    def add(self, kind, rows):
        with self.lock:
            self.items.append((kind, rows))

    def index(self, kind, rows, last=False):
        hits = [i for i, e in enumerate(self.items) if e == (kind, rows)]
        assert hits, (kind, rows, self.items)
        return hits[-1] if last else hits[0]


def _instrument(monkeypatch, read_s=0.0, filter_s=0.0, fail_rows=None, consume_s=0.0,
                compact_s=0.0):
    """Slow down and record the download (`Store.read_columns`), the filter
    build (`evaluate` / `_corpus_leaf_array`, whichever route the filter
    takes), compaction, and the consumer taking each file (`_next_in_order`).
    `read_s` and `filter_s` are seconds per call, or dicts of them by file row
    count."""
    monkeypatch.delenv("NOVA_BF_READ_TIMING", raising=False)
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_DENSE", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_COLUMNS", "0")
    monkeypatch.setenv("NOVA_BF_RUST_FETCH_SPARSE", "0")
    ev = _Events()

    real_read = Store.read_columns

    def read(self, path, cols, *a, **kw):
        t = real_read(self, path, cols, *a, **kw)
        # Only the scan's corpus reads: not the query load or an id-only pass.
        if "/corpus/" not in str(path) or "emb" not in cols:
            return t
        ev.add("read_start", len(t))
        time.sleep(read_s.get(len(t), 0.0) if isinstance(read_s, dict) else read_s)
        ev.add("read_end", len(t))
        return t

    monkeypatch.setattr(Store, "read_columns", read)

    def slow_filter(real):
        def wrapped(*a, **kw):
            table = a[1]
            rows = len(table)
            ev.add("filter_start", rows)
            time.sleep(filter_s.get(rows, 0.0) if isinstance(filter_s, dict) else filter_s)
            if rows == fail_rows:
                raise ValueError(f"injected filter failure on a {rows}-row file")
            out = real(*a, **kw)
            ev.add("filter_end", rows)
            return out
        return wrapped

    monkeypatch.setattr(compute_mod, "evaluate", slow_filter(compute_mod.evaluate))
    monkeypatch.setattr(compute_mod, "_corpus_leaf_array",
                        slow_filter(compute_mod._corpus_leaf_array))

    real_compact = compute_mod.DenseCorpusBatch.compact

    def compact(self, *a, **kw):
        time.sleep(compact_s)
        out = real_compact(self, *a, **kw)
        ev.add("compacted", self.n_rows)
        return out

    monkeypatch.setattr(compute_mod.DenseCorpusBatch, "compact", compact)

    real_next = compute_mod._next_in_order

    def next_in_order(want, pending, fetch):
        item = real_next(want, pending, fetch)
        time.sleep(consume_s)
        ev.add("consumed", -1)
        return item

    monkeypatch.setattr(compute_mod, "_next_in_order", next_in_order)
    return ev


def _run(cfg, timeout=120):
    """`run_compute` on a thread, so a hang fails the test instead of the suite."""
    box: dict = {}

    def go():
        try:
            box["out"] = run_compute(cfg)
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            box["exc"] = exc

    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "run_compute hung"
    if "exc" in box:
        raise box["exc"]
    return box["out"]


def _expected(ds, k=3):
    allowed = [g for g, lang in enumerate(ds["langs"]) if lang == "eng"]
    s = ds["q"] @ ds["corpus"][allowed].T
    return [[ds["ids"][allowed[j]] for j in np.argsort(-row)[:k]] for row in s]


def test_next_download_starts_while_previous_file_is_filtered(ds, monkeypatch, caplog):
    read_s, filter_s = 0.3, 0.3
    ev = _instrument(monkeypatch, read_s=read_s, filter_s=filter_s)
    caplog.set_level("INFO", logger="nova_bf")
    # Build threads left blocked by an earlier failed run (daemons, by design)
    # are not this run's.
    before = {t for t in threading.enumerate() if t.name == "bf-build"}
    paths = _run(_cfg(ds, io_workers=1))

    # One download slot: file 1's download must start before file 0's filter
    # build ends. Before the split the single reader filtered file 0 itself,
    # so file 1's download could only start afterwards.
    assert ev.index("read_start", SIZES[1]) < ev.index("filter_end", SIZES[0], last=True)
    # ...and still only one download at a time.
    active = peak = 0
    for kind, _ in ev.items:
        if kind == "read_start":
            active += 1
            peak = max(peak, active)
        elif kind == "read_end":
            active -= 1
    assert peak == 1

    t = pq.read_table(paths["dense_eng"]).to_pydict()
    assert t["hit_ids"] == _expected(ds)

    # The build threads stop once the readers run out of files.
    def ours():
        return [t for t in threading.enumerate()
                if t.name == "bf-build" and t not in before]

    deadline = time.monotonic() + 10
    while ours() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not ours()

    # The per-file line still reports each stage's own time: the download
    # under `read`, the filter build under `filter`.
    lines = [m for r in caplog.records
             if (m := re.search(r"per-file file=\d+ .* read=([\d.]+) filter=([\d.]+)",
                                r.getMessage()))]
    assert len(lines) == len(SIZES)
    for m in lines:
        assert float(m.group(1)) >= read_s * 0.9
        assert float(m.group(2)) >= filter_s * 0.9


@pytest.mark.parametrize("io_workers", [1, 2])
def test_files_in_flight_stay_within_window(ds, monkeypatch, io_workers):
    # Fast downloads and filters, slow consumer: readers would race ahead of
    # the consumer if the window did not cover every file until it is consumed.
    ev = _instrument(monkeypatch, read_s=0.0, filter_s=0.0, consume_s=0.15)
    _run(_cfg(ds, io_workers=io_workers))
    started = consumed = peak = 0
    for kind, _ in ev.items:
        if kind == "read_start":
            started += 1
            peak = max(peak, started - consumed)
        elif kind == "consumed":
            consumed += 1
    assert consumed == len(SIZES)
    assert peak <= 2 * io_workers
    # The bound is actually reached, so the check above is not vacuous.
    assert peak == 2 * io_workers


def test_filter_stage_failure_stops_the_run(ds, monkeypatch):
    _instrument(monkeypatch, read_s=0.0, filter_s=0.0, fail_rows=SIZES[2])
    with pytest.raises(RuntimeError, match="injected filter failure on a 4-row file") as ei:
        _run(_cfg(ds, io_workers=2), timeout=60)
    assert isinstance(ei.value.__cause__, ValueError)


def test_unfiltered_run_builds_inline(ds, monkeypatch):
    # Without filters there is no build thread: only the reader threads run.
    started: list[str] = []
    real_start = threading.Thread.start

    def start(self):
        started.append(getattr(self._target, "__name__", ""))
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    paths = _run(_cfg(ds, io_workers=2, filtered=False))
    assert "reader" in started and "builder" not in started
    s = ds["q"] @ ds["corpus"].T
    want = [[ds["ids"][j] for j in np.argsort(-row)[:3]] for row in s]
    assert pq.read_table(paths["dense_eng"]).to_pydict()["hit_ids"] == want


def test_builds_of_different_files_overlap(ds, monkeypatch):
    # Fast downloads, slow builds, two build threads: two files' builds must
    # run at the same time at some point.
    ev = _instrument(monkeypatch, read_s=0.0, filter_s=0.3)
    paths = _run(_cfg(ds, io_workers=2))
    active: set[int] = set()
    peak = 0
    for kind, rows in ev.items:
        if kind == "filter_start":
            active.add(rows)
            peak = max(peak, len(active))
        elif kind == "filter_end":
            active.discard(rows)
    assert peak >= 2
    assert pq.read_table(paths["dense_eng"]).to_pydict()["hit_ids"] == _expected(ds)


def test_filter_time_excludes_wait_for_a_build_thread(ds, monkeypatch, caplog):
    # One build thread held up by a slow file 0: file 1 is downloaded at once
    # and waits in the queue, but its own filter is instant, so its reported
    # filter time must not include that wait.
    slow = 0.8
    _instrument(monkeypatch, read_s=0.0, filter_s={SIZES[0]: slow})
    caplog.set_level("INFO", logger="nova_bf")
    _run(_cfg(ds, io_workers=1))
    by_file = {int(m.group(1)): float(m.group(2)) for r in caplog.records
               if (m := re.search(r"per-file file=(\d+) .* filter=([\d.]+)",
                                  r.getMessage()))}
    assert by_file[0] >= slow * 0.9
    assert by_file[1] < slow / 2


@pytest.mark.parametrize("io_workers", [2, 3, 4])
def test_uncompacted_files_stay_within_cap(ds, monkeypatch, io_workers):
    # Fast downloads, slow builds: without the cap readers would keep
    # downloading into the build queue until the window filled. These
    # io_workers values give a cap below the window, so the cap is what binds.
    # A file counts from its download until its compaction ends; both events
    # are recorded inside the permit's span, so the count here never overstates
    # what is held. The slow compaction makes a permit given back before
    # compaction show up as an overshoot.
    cap = io_workers + (io_workers + 1) // 2
    assert cap < 2 * io_workers and len(SIZES) > 2 * io_workers
    ev = _instrument(monkeypatch, read_s=0.0, filter_s=0.1, compact_s=0.1)
    paths = _run(_cfg(ds, io_workers=io_workers))
    live = peak = compacted = 0
    for kind, _ in ev.items:
        if kind == "read_start":
            live += 1
            peak = max(peak, live)
        elif kind == "compacted":
            live -= 1
            compacted += 1
    assert compacted == len(SIZES)
    assert peak <= cap
    assert peak == cap
    assert pq.read_table(paths["dense_eng"]).to_pydict()["hit_ids"] == _expected(ds)


def test_build_threads_stay_until_the_last_file_is_built(tmp_path, monkeypatch):
    # Two readers and two build threads, three files: file 0 builds slowly,
    # file 2 is read and built quickly, and file 1 is read slowly. The first
    # reader runs out of files while file 1 is still downloading; a build
    # thread must still be there to build file 1 while file 0's build runs,
    # rather than every idle build thread having stopped already.
    ds = _make_ds(tmp_path, [5, 7, 4])
    ev = _instrument(monkeypatch, read_s={5: 0.0, 7: 0.5, 4: 0.05},
                     filter_s={5: 1.0, 7: 0.5, 4: 0.05})
    paths = _run(_cfg(ds, io_workers=2))
    assert ev.index("filter_start", 7) < ev.index("filter_end", 5, last=True)
    assert pq.read_table(paths["dense_eng"]).to_pydict()["hit_ids"] == _expected(ds)
