"""io_tune_filtered: the read-only I/O tune of a filtered experiment, on small local parquet
files (no GPU, no S3): the harness pass is the real filtered reader, built as the harness builds
it, swept per reader filter-work variant over files in flight x DuckDB threads."""
import csv
import dataclasses
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from bench.data import io_tune
from bench.data import io_tune_filtered as F
from bench.data.filters import reader as filtered
from bench.data.filters import setup as filter_setup
from bench.data.sources import ParquetSource, list_parquet, read_footer
from test_duckdb_filter import make_corpus, make_queries

pytest.importorskip("rust_fetch")

D = 16
ROWS = [300, 120, 260, 200]
# enough files for a steady window at 2 downloads with one wave: (2 + 1) x 3, the reader
# split's 2 + 1 reader processes each holding a file
ROWS9 = ROWS + [180, 240, 150, 210, 170]
NQ = 30
DATES = {"corpus": {"d": "rfc3339"}, "queries": {"qd_lo": "rfc3339", "qd_hi": "rfc3339"}}
SEARCHES = {
    # per-query: each query its own date range, phrase and string list
    "pq": {"must": [{"field": "d", "range_from_query": {"gte": "qd_lo", "lt": "qd_hi"}}],
           "should": [{"field": "text", "match_text_from_query": "qphrase"},
                      {"field": "s", "match_from_query": "qlist"}]},
    # static: one filter for every query
    "st": {"must": [{"field": "i", "range": {"gte": 0}}],
           "should": [{"field": "text", "match_text": "alpha"}, {"field": "s", "match": "a"}]},
}


@pytest.fixture(autouse=True)
def _hermetic(tmp_path, monkeypatch):
    """No test here touches the machine's real cgroups or the real ring-segment cleanup: the
    cleanup looks in a private directory, and containment finds no cgroup unless a test sets
    up a fake parent (or the opt-in real-cgroup test names one)."""
    shm = tmp_path / "shm"
    shm.mkdir()
    monkeypatch.setattr(F, "SHM_DIR", str(shm))
    monkeypatch.setenv(F.contain.PARENT_ENV, str(tmp_path / "no-cgroup"))
    return shm


@pytest.fixture(autouse=True)
def _no_host_nic(request, monkeypatch):
    """The corpora here are local files, so no NIC carries their reads, yet the tune samples
    the host's default-route NIC and checks each pass's rate against it. At the few MB/s these
    tiny corpora read at, unrelated traffic on that NIC can pass the check's minimum share and
    get an honest pass excluded, failing tests at random. So no NIC is sampled here; a test
    that needs real sampling opts out with ``@pytest.mark.real_nic``."""
    if request.node.get_closest_marker("real_nic") is None:
        monkeypatch.setattr(io_tune, "default_iface", lambda: None)


def _emb(x):
    return pa.FixedSizeListArray.from_arrays(pa.array(x.reshape(-1)), x.shape[1])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A corpus of dense vectors with filter payload columns, a query file with per-query
    filter values and a query_set selector, and a nova-bf config with both searches."""
    return _make_data(tmp_path_factory.mktemp("ftune"), ROWS)


@pytest.fixture(scope="module")
def data9(tmp_path_factory):
    """`data` with ROWS9's files: a steady window at up to 2 downloads."""
    return _make_data(tmp_path_factory.mktemp("ftune9"), ROWS9)


def _make_data(root, rows):
    corpus = root / "corpus"
    corpus.mkdir()
    for i, n in enumerate(rows):
        p = make_corpus(n, seed=300 + i)
        x = np.random.default_rng(i).standard_normal((n, D)).astype(np.float32)
        pq.write_table(p.append_column("emb", _emb(x)), str(corpus / f"part-{i:05d}.parquet"))
    q = make_queries(NQ, seed=7)
    xq = np.random.default_rng(9).standard_normal((NQ, D)).astype(np.float32)
    q = q.append_column("emb", _emb(xq)).append_column(
        "query_set", pa.array(["a" if i % 3 else "b" for i in range(NQ)]))
    qpath = root / "queries.parquet"
    pq.write_table(q, str(qpath))
    cfg = root / "filters.yaml"
    cfg.write_text(yaml.safe_dump({
        "corpus": {"path": str(corpus), "dense_column": "emb", "date_fields": DATES["corpus"]},
        "queries": {"path": str(qpath), "dense_column": "emb", "date_fields": DATES["queries"]},
        "output": {"path": str(root / "out")},
        "params": {"io_workers": "${NOVABF_IO_WORKERS:-2}",
                   "rust_fetch_concurrency": "${NOVABF_RUST_FETCH_CONC:-16}",
                   "rust_fetch_part_mib": "${NOVABF_RUST_FETCH_PART_MIB:-1}"},
        "searches": [{"name": k, "vector_type": "dense", "metric": "cosine", "k": 5,
                      "rows": {"column": "query_set", "isin": ["a"]}, "filter": f}
                     for k, f in SEARCHES.items()]}))
    return root, corpus, qpath, cfg


def _args(data, out, *extra):
    root, corpus, qpath, cfg = data
    return [str(corpus), "--column", "emb", "--out", str(out), "--filter-config", str(cfg),
            "--query-file", str(qpath), "--conc", "16", "--part-mib", "1", "--passes", "1",
            "--warmup-files", "1", "--no-floor", "--steady-min-waves", "1", *extra]


def test_variants_parse_and_print_back():
    v = F.Variant.parse("pq:bitmap:union")
    assert (v.search, v.mode, v.compact, v.skip, v.work) == ("pq", "bitmap", "union", "queries",
                                                             "bitmap+union")
    assert str(v) == "pq:bitmap:union:queries" and F.Variant.parse(str(v)) == v
    assert F.Variant.parse("st:gather").work == "gather"
    assert F.Variant.parse("pq:bitmap:union:files").skip == "files"
    for bad in ("pq", "pq:gather:union", "pq:bitmap:other", "pq:bitmap:union:x", "pq:mask"):
        with pytest.raises(ValueError):
            F.Variant.parse(bad)


def test_auto_threads_are_the_harness_default_and_duplicates_are_dropped(monkeypatch):
    """auto = usable CPUs // concurrent downloads (min(prefetch, workers, files)); a thread
    count `auto` already gives runs once, marked as the default"""
    monkeypatch.setattr(filter_setup, "usable_cpu_count", lambda: 8)
    io = [{"prefetch": 2, "workers": 2, "conc": 16, "part_mib": 1},
          {"prefetch": 8, "workers": 8, "conc": 16, "part_mib": 1}]
    got = F.settings_for(io, ["auto", "1", "4"], n_files=4)
    assert [(s["prefetch"], s["filter_threads"], s["threads_auto"]) for s in got] == [
        (2, 4, True), (2, 1, False),           # 8 // 2 = 4 = the given 4
        (8, 2, True), (8, 1, False), (8, 4, False)]   # 4 files: 4 downloads, 8 // 4 = 2


def test_relative_thread_tokens_parse_and_bad_ones_are_refused(data, tmp_path):
    """auto, auto/N, auto*N (N a positive integer) and positive integers; anything else is a
    usage error"""
    for ok in ("auto", "auto/2", "auto*2", "auto/16", "auto*3", "1", "12"):
        assert F.threads_token(ok) == ok
    for bad in ("auto/0", "auto*0", "auto*x", "auto/", "auto*", "2/auto", "auto/2/2", "auto+1",
                "auto*-1", "auto/02", "0", "-1", "x", "", " auto"):
        with pytest.raises(F.argparse.ArgumentTypeError):
            F.threads_token(bad)
    a = F.parse(_args(data, tmp_path, "--variant", "pq:bitmap"))
    assert a.filter_threads == ["auto/2", "auto", "auto*2"] and a.prefetch == [4, 8, 16]
    with pytest.raises(SystemExit):
        F.parse(_args(data, tmp_path, "--variant", "pq:bitmap", "--filter-threads", "auto/0"))


def test_relative_thread_tokens_resolve_per_setting(monkeypatch):
    """auto/N = max(1, auto // N), auto*N = auto x N, each from that setting's auto; a count two
    tokens share runs once, and only plain `auto` marks the harness default"""
    monkeypatch.setattr(filter_setup, "usable_cpu_count", lambda: 8)
    io = [{"prefetch": p, "workers": p, "conc": 16, "part_mib": 1} for p in (1, 2, 4, 8, 16)]
    got = F.settings_for(io, ["auto/2", "auto", "auto*2"], n_files=16)
    assert [(s["prefetch"], s["filter_threads"], s["threads_auto"]) for s in got] == [
        (1, 4, False), (1, 8, True), (1, 16, False),      # auto = 8 // 1
        (2, 2, False), (2, 4, True), (2, 8, False),
        (4, 1, False), (4, 2, True), (4, 4, False),
        (8, 1, True), (8, 2, False),                      # auto = 1: auto/2 = 1 = auto
        (16, 1, True), (16, 2, False)]                    # auto = max(1, 8 // 16)
    assert all(type(s["filter_threads"]) is int for s in got)
    # without plain `auto`, nothing is marked, even where a relative token equals it
    got = F.settings_for(io[3:4], ["auto/2", "auto*1", "3"], n_files=16)
    assert [(s["filter_threads"], s["threads_auto"]) for s in got] == [(1, False), (3, False)]
    got = F.settings_for(io[:1], ["auto/4", "2", "auto*1", "auto"], n_files=16)
    assert [(s["filter_threads"], s["threads_auto"]) for s in got] == [(2, False), (8, True)]


def test_relative_thread_tokens_record_and_recommend_the_resolved_count(data9, tmp_path,
                                                                        monkeypatch):
    """the sweep, the summary, the recommendation and its knob lines carry the integer a token
    resolved to, never the token"""
    monkeypatch.setattr(filter_setup, "usable_cpu_count", lambda: 4)
    out = tmp_path / "out"
    assert F.main(_args(data9, out, "--prefetch", "1", "--filter-threads", "auto/2", "auto*2",
                        "--variant", "pq:bitmap", "--novabf-points", "none", "--seed", "1")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert not [r for r in rows if r.get("error")]
    assert sorted(int(r["filter_threads"]) for r in rows) == [2, 8]    # auto = 4 // 1
    s = json.load(open(out / "summary.json"))
    (v,) = s["variants"]
    assert sorted(t["filter_threads"] for t in v["sweep"]) == [2, 8]
    assert not any(t["threads_auto"] for t in v["sweep"])
    rec = v["recommended"]["filter_threads"]
    assert type(rec) is int and rec in (2, 8)
    assert sorted(x[-1] for x in s["sweep_order"]) == [2, 8]
    assert s["filter_threads_grid"] == ["auto/2", "auto*2"]
    txt = open(out / "summary.txt").read()
    assert f"--filter-threads {rec}" in txt and f"filter_threads: {rec} (not the" in txt
    assert "threads auto" not in txt and "tauto" not in txt


def test_the_tune_builds_the_filter_job_the_harness_builds(data):
    """same filter, same selected query rows (selection, then --nq), same filter values, same
    DuckDB threads and engine options: bench/data/filters/setup.py is the one builder"""
    from bench.systems import harness_cli as run
    root, corpus, qpath, cfg = data
    for search, mode in (("pq", "bitmap"), ("st", "gather")):
        argv = ["--regime", "stream", "--corpus", str(corpus), "--column", "emb", "--backend",
                "masked", "--query-file", str(qpath), "--query-column", "emb", "--nq", "7",
                "--k", "5", "--filter-config", str(cfg), "--filter-search", search,
                "--filter-mode", mode, "--prefetch", "2", "--workers", "2",
                "--filter-threads", "3", "--csv", str(root / "x.csv")]
        args = run.parse_args(argv)
        hjob, xq, _, _ = run.setup_filter(args, np.float32, None, len(ROWS))
        tjob, spec, n_q = filter_setup.job_for(str(cfg), search, str(qpath), mode, "none", 3, 7)
        assert (tjob.filter, tjob.corpus_date_fields, tjob.query_date_fields, tjob.threads,
                tjob.engine_kw) == (hjob.filter, hjob.corpus_date_fields,
                                    hjob.query_date_fields, hjob.threads, hjob.engine_kw)
        if spec.per_query:
            assert tjob.queries.equals(hjob.queries) and tjob.queries.num_rows == 7 == len(xq)
        else:
            assert tjob.queries is None is hjob.queries
        assert tjob.max_masks() == hjob.max_masks()
    # the harness's refusals hold in the tune too
    with pytest.raises(SystemExit, match="static filters only"):
        filter_setup.job_for(str(cfg), "pq", str(qpath), "gather", "none")
    with pytest.raises(SystemExit, match="per-query filters"):
        filter_setup.job_for(str(cfg), "st", str(qpath), "bitmap", "union")


@pytest.mark.parametrize("variant", ["pq:bitmap", "pq:bitmap:union", "st:gather"])
def test_the_ring_size_is_the_ring_the_source_makes(data, tmp_path, variant):
    """vectors + room for every possible mask (+ the kept rows' ids when compacting), per
    slot, as ParquetSource.start lays it out (filtered.slot_layout): the report's ring_GB"""
    root, corpus, qpath, cfg = data
    a = F.parse(_args(data, tmp_path / "o", "--variant", variant))
    fs, files = list_parquet(str(corpus))
    footers = {r.path: read_footer(fs, r.path, "emb") for r in files}
    vs = F.build_variant(a.variant[0], a, fs, files, footers, {})
    src = ParquetSource(str(corpus), "emb", 2, 2, None, fs=fs, files=files, read_mode="native",
                        range_concurrency=16, range_bytes=1 << 20, extra_slots=1,
                        filter_job=dataclasses.replace(vs.job, threads=1),
                        filter_compact=vs.compact)
    try:
        src.start()
        ring = src._procs.ring
        assert F.ring_bytes(src, vs, len(files)) == len(ring.mms) * ring.slot_bytes
        _, mask, keep = filtered.slot_layout(src.max_block_bytes(), vs.n_masks, vs.max_rows,
                                             vs.compact is not None)
        assert src._mask_layout == mask and src._keep_layout == keep
        assert (keep is None) == (vs.compact is None)
    finally:
        io_tune.release(src)
    # the filter columns' compressed bytes over the files: what the readers download
    want = 0
    for r in files:
        md = pq.ParquetFile(r.path).metadata
        for g in range(md.num_row_groups):
            for j in range(md.num_columns):
                c = md.row_group(g).column(j)
                if c.path_in_schema in vs.job.fields:
                    want += c.total_compressed_size
    assert vs.filter_col_bytes == want > 0


def test_every_variant_is_swept_over_files_in_flight_and_threads(data9, tmp_path, monkeypatch):
    """the real filtered reader per variant, each setting in its own process: every file read
    whole each pass, the filter evaluated (compaction only where the variant compacts), one
    recommendation per variant, its phases and bounding stage in the report, the run's size
    printed up front"""
    monkeypatch.setattr(filter_setup, "usable_cpu_count", lambda: 4)
    out = tmp_path / "out"
    assert F.main(_args(data9, out, "--prefetch", "1", "2", "--filter-threads", "auto", "1",
                        "--variant", "pq:bitmap", "--variant", "pq:bitmap:union",
                        "--variant", "st:gather", "--seed", "5")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert not [r for r in rows if r.get("error")]
    by = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
    assert set(by) == {"pq:bitmap", "pq:bitmap:union:queries", "st:gather"}
    for v, rs in by.items():
        # prefetch 1: auto = 4 // 1 = 4, and 1; prefetch 2: auto 2, and 1
        assert sorted((int(r["prefetch"]), int(r["filter_threads"])) for r in rs) == [
            (1, 1), (1, 4), (2, 1), (2, 2)], v
        assert all(int(r["rows"]) == sum(ROWS9) for r in rs)             # every file, whole
        assert all(float(r["ph_eval"]) > 0 and float(r["ph_fcol_read"]) > 0 for r in rs)
        assert all(int(r["mask_overflows"]) == 0 and int(r["fallbacks"]) == 0 for r in rs)
        compacts = [float(r["ph_compact"]) for r in rs]
        assert all(c > 0 for c in compacts) if v != "pq:bitmap" else all(c == 0 for c in compacts)
        # the reader split: 2 downloads, 3 reader processes
        assert {(r["downloads"], r["readers"]) for r in rs if r["prefetch"] == "2"} == {("2", "3")}
        # MB/s counts the filter columns too
        assert all(float(r["column_bytes"]) == float(r["vector_bytes"])
                   + float(r["filter_col_footer_bytes"]) for r in rs)
        assert all(r["steady"] == "True" for r in rs)          # every setting is ranked
        assert all(float(r["GBps"]) > float(r["vector_GBps"]) for r in rs)
    assert all(int(r["kept_rows"]) < int(r["rows"]) for r in by["st:gather"])  # passing rows only
    s = json.load(open(out / "summary.json"))
    assert [v["variant"] for v in s["variants"]] == ["pq:bitmap", "pq:bitmap:union:queries",
                                                     "st:gather"]
    for v in s["variants"]:
        assert v["recommended"] and len(v["sweep"]) == 4
        assert all(t["bound"] in ("downloads", "filter readers") for t in v["sweep"])
    assert s["variants"][0]["filter_kind"] == "per_query" and s["variants"][0]["n_masks"] > 1
    assert s["variants"][2]["filter_kind"] == "static" and s["variants"][2]["n_masks"] == 1
    assert sorted(map(tuple, s["sweep_order"])) == sorted(
        (v, p, 16, 1, t) for v in by for p, t in ((1, 1), (1, 4), (2, 1), (2, 2)))
    assert s["plan"][0].startswith("PLAN: 12 harness settings")
    txt = open(out / "summary.txt").read()
    for want in ("== variant pq:bitmap:union:queries (bitmap+union", "threads dl/procs",
                 "per-file phase seconds", "bound: ", "eval = prep", "RECOMMENDED (st:gather)",
                 "filter_threads: ", "--filter-mode gather", "--filter-compact union",
                 "vector + filter column bytes", "PLAN: 12 harness settings",
                 "not measured for search pq"):
        assert want in txt, want
    assert not list(out.glob(".setting.*"))                 # the settings' hand-off files


def test_a_variant_that_cannot_run_fails_alone(data9, tmp_path):
    """gather on a per-query filter (the harness refuses it): that variant has no
    recommendation and says why; the others are swept"""
    out = tmp_path / "out"
    assert F.main(_args(data9, out, "--prefetch", "1", "--filter-threads", "1",
                        "--variant", "pq:gather", "--variant", "st:gather")) == 0
    s = json.load(open(out / "summary.json"))
    by = {v["variant"]: v for v in s["variants"]}
    assert by["st:gather"]["recommended"]
    assert by["pq:gather"]["recommended"] is None and "static filters only" in by["pq:gather"]["error"]
    txt = open(out / "summary.txt").read()
    assert "== variant pq:gather: FAILED before its sweep" in txt


def test_a_setting_short_of_files_is_named_before_the_run(data, tmp_path, capsys):
    """4 files and 2 downloads without read-ahead: the split's 3 reader processes each hold a
    file, so a pass needs (2 + 1) x 3 = 9; the warning names the setting before it runs"""
    out = tmp_path / "out"
    assert F.main(_args(data, out, "--prefetch", "2", "--filter-threads", "1",
                        "--variant", "st:gather")) == 0
    err = capsys.readouterr().err
    assert "TOO FEW for 1 setting(s)" in err and "st:gather@2/16/1 (needs 9)" in err
    s = json.load(open(out / "summary.json"))
    assert any("st:gather@2/16/1 (needs 9)" in w for w in s["warnings"])


def test_without_containment_the_tune_says_so_loudly(data, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(F.contain, "detect", lambda cap: (None, "no cgroup v2 at /x"))
    out = tmp_path / "out"
    assert F.main(_args(data, out, "--prefetch", "1", "--filter-threads", "1",
                        "--variant", "st:gather")) == 0
    assert "MEMORY CONTAINMENT UNAVAILABLE (no cgroup v2 at /x)" in capsys.readouterr().err
    s = json.load(open(out / "summary.json"))
    assert s["containment"] == {"kind": None, "why_not": "no cgroup v2 at /x"}
    assert any("MEMORY CONTAINMENT UNAVAILABLE" in w for w in s["warnings"])
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert {r["contained"] for r in rows} == {"False"}


def _fake_cgroup_parent(tmp_path, monkeypatch):
    """A directory that looks like a cgroup v2 parent with the memory controller (plain files:
    nothing is enforced), whose cgroups are plain directories."""
    parent = tmp_path / "cg"
    parent.mkdir()
    (parent / "cgroup.controllers").write_text("cpu memory pids\n")
    (parent / "cgroup.subtree_control").write_text("memory pids\n")
    monkeypatch.setattr(F.contain._Writer, "rmdir", lambda self, p: shutil.rmtree(p))
    monkeypatch.setenv(F.contain.PARENT_ENV, str(parent))
    return parent


def test_a_setting_killed_at_the_memory_cap_is_an_out_of_memory_row(data9, tmp_path,
                                                                     monkeypatch):
    """the kernel's kill inside a setting's cgroup, simulated on a fake cgroup: that setting is
    one out-of-memory row with its peak, its ring segments are removed, the other settings run
    and one of them is recommended"""
    import os
    import signal
    parent = _fake_cgroup_parent(tmp_path, monkeypatch)
    real_popen = F.contain.Cgroup.popen
    killed = []

    def popen(self, argv, **kw):
        p = real_popen(self, argv, **kw)
        if "probe" not in os.path.basename(self.path) and not killed:   # the first setting
            seg = f"{F.SHM_DIR}/{F.sources.SHM_PREFIX}{p.pid}-test-slot"
            open(seg, "w").close()
            killed.append((p.pid, seg))
            with open(os.path.join(self.path, "memory.events"), "w") as f:
                f.write("low 0\nhigh 0\nmax 12\noom 1\noom_kill 1\noom_group_kill 1\n")
            with open(os.path.join(self.path, "memory.peak"), "w") as f:
                f.write(str(3 << 30))
            os.kill(p.pid, signal.SIGKILL)
        return p
    monkeypatch.setattr(F.contain.Cgroup, "popen", popen)
    out = tmp_path / "out"
    assert F.main(_args(data9, out, "--prefetch", "1", "2", "--filter-threads", "1",
                        "--variant", "st:gather", "--seed", "1")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    oom = [r for r in rows if r.get("oom") == "True"]
    assert len(oom) == 1 and oom[0]["error"].startswith("OutOfMemory: killed at the memory cap")
    assert "peak 3.0 GiB" in oom[0]["error"] and float(oom[0]["cg_peak_GiB"]) == 3.0
    assert not os.path.exists(killed[0][1])                          # its ring segment removed
    ok = [r for r in rows if not r.get("error")]
    assert ok and {r["contained"] for r in ok} == {"True"}
    s = json.load(open(out / "summary.json"))
    v, = s["variants"]
    assert v["recommended"] and len(v["oom"]) == 1
    assert s["containment"]["kind"].startswith(f"cgroup v2 under {parent} (direct)")
    txt = open(out / "summary.txt").read()
    assert "OUT OF MEMORY: st:gather prefetch" in txt and "ran out of memory at the cap" in txt
    assert not [p for p in parent.iterdir() if p.is_dir()]            # every cgroup removed


def test_detect_says_why_containment_is_unavailable(tmp_path, monkeypatch):
    from bench.data import contain as C
    assert C.detect(None)[1] == "no /proc/meminfo to size the cap from"
    assert "no cgroup v2" in C.detect(1 << 30, str(tmp_path / "none"))[1]
    p = tmp_path / "cg"
    p.mkdir()
    (p / "cgroup.controllers").write_text("memory\n")
    (p / "cgroup.subtree_control").write_text("pids\n")
    assert "memory controller is not enabled" in C.detect(1 << 30, str(p))[1]
    (p / "cgroup.subtree_control").write_text("memory\n")
    monkeypatch.setattr(C.os, "access", lambda *a: False)

    class R:
        returncode, stderr = 1, "a password is required"
    assert "`sudo -n` is refused" in C.detect(1 << 30, str(p), run=lambda *a, **k: R())[1]


def test_sudo_mode_writes_every_cgroup_file_through_sudo(tmp_path):
    """no direct write when the parent is not ours: mkdir, memory.max / swap / oom.group, the
    pid move and rmdir all go through `sudo -n`"""
    from bench.data import contain as C
    calls = []

    class R:
        returncode, stderr = 0, ""

    def run(argv, input=None, **kw):
        calls.append((argv, input))
        return R()
    c = C.Containment(str(tmp_path), 5 << 30, sudo=True, run=run)
    cg = c.cgroup("x")
    p = cg.popen(["true"])
    p.wait()
    cg.close()
    assert [a[2] for a, _ in calls] == ["mkdir", "tee", "tee", "rmdir"] or \
        [a[2] for a, _ in calls][:3] == ["mkdir", "tee", "tee"]
    assert all(a[:2] == ["sudo", "-n"] for a, _ in calls)
    tees = {a[3].rsplit("/", 1)[1]: i for a, i in calls if a[2] == "tee"}
    assert tees["memory.max"] == str(5 << 30) and tees["cgroup.procs"] == str(p.pid)


def test_the_default_cap_leaves_the_margin_free():
    from bench.data import contain as C
    gib = 1 << 30
    assert C.default_cap(0.15, {"MemAvailable": 100 * gib, "MemTotal": 120 * gib}) == \
        100 * gib - int(0.15 * 120 * gib)
    assert C.default_cap(0.0, {"MemAvailable": 10 * gib, "MemTotal": 16 * gib}) == 6 * gib
    assert C.default_cap(0.15, {}) is None


def _fake_containment(tmp_path, monkeypatch):
    from bench.data import contain as C
    parent = _fake_cgroup_parent(tmp_path, monkeypatch)
    return C, parent, C.Containment(str(parent), 1 << 30, sudo=False)


def test_kill_all_kills_and_removes_the_cgroups_a_driver_leaves(tmp_path, monkeypatch):
    """a driver leaving early: every cgroup it made that is still there has its processes
    killed (cgroup.procs where there is no cgroup.kill) and is removed"""
    C, parent, c = _fake_containment(tmp_path, monkeypatch)
    cg = c.cgroup("x")
    p = cg.popen(["sleep", "60"])
    assert list(c.live) == [cg.path]
    assert c.kill_all() == []
    assert p.wait(timeout=10) == -9
    assert not c.live and not [x for x in parent.iterdir() if x.is_dir()]


def test_close_kills_a_setting_still_running(tmp_path, monkeypatch):
    """the driver interrupted while waiting on a setting: closing its cgroup kills it"""
    C, parent, c = _fake_containment(tmp_path, monkeypatch)
    cg = c.cgroup("x", 3 << 30)
    p = cg.popen(["sleep", "60"])
    r = cg.close()
    assert p.returncode == -9 and r["cap_bytes"] == 3 << 30 and not c.live


def test_an_interrupt_while_moving_the_process_in_leaves_nothing_waiting(tmp_path,
                                                                        monkeypatch):
    """SIGTERM (as SystemExit) or Ctrl-C between the start and the move into the cgroup (in
    sudo mode a whole `sudo -n tee`): the waiting shell is killed, the cgroup removed, and a
    later close() returns at once"""
    import threading
    C, parent, c = _fake_containment(tmp_path, monkeypatch)
    real_write = c.w.write

    def write(path, text):
        if path.endswith("cgroup.procs"):
            raise SystemExit(143)
        real_write(path, text)
    c.w.write = write
    for exc in (SystemExit, KeyboardInterrupt):
        if exc is KeyboardInterrupt:
            def write(path, text, _w=real_write):
                if path.endswith("cgroup.procs"):
                    raise KeyboardInterrupt
                _w(path, text)
            c.w.write = write
        cg = c.cgroup("t")
        with pytest.raises(exc):
            cg.popen(["sleep", "300"])
        assert cg.proc.poll() is not None                   # not left waiting on `read`
        t = threading.Thread(target=cg.close, daemon=True)
        t.start()
        t.join(10)
        assert not t.is_alive()
        assert not c.live and not [x for x in parent.iterdir() if x.is_dir()]


def test_close_kills_what_is_left_in_the_cgroup_after_the_top_process_exits(tmp_path,
                                                                             monkeypatch):
    """a reader outliving its setting's top process is killed before the next setting"""
    import subprocess
    C, parent, c = _fake_containment(tmp_path, monkeypatch)
    cg = c.cgroup("x")
    p = cg.popen(["true"])
    p.wait()
    leftover = subprocess.Popen(["sleep", "60"])
    with open(os.path.join(cg.path, "cgroup.procs"), "w") as f:   # as the kernel lists it
        f.write(f"{leftover.pid}\n")
    cg.close()
    assert leftover.wait(timeout=10) == -9


def _dead_pid():
    import subprocess
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_a_new_tune_kills_and_removes_a_dead_drivers_cgroups(tmp_path, monkeypatch):
    """a SIGKILLed driver's cgroups (its name's pid gone) are killed and removed; ones of a
    live driver, and anything not named by this module, are left alone"""
    import os
    import subprocess
    C, parent, c = _fake_containment(tmp_path, monkeypatch)
    orphan = subprocess.Popen(["sleep", "60"])
    stale = parent / f"{C.STALE_PREFIX}{_dead_pid()}-3-x"
    stale.mkdir()
    (stale / "cgroup.procs").write_text(f"{orphan.pid}\n")
    mine = parent / f"{C.STALE_PREFIX}{os.getpid()}-1-y"
    other = parent / "someone-else"
    mine.mkdir()
    other.mkdir()
    removed, errs = c.sweep_stale()
    assert removed == [str(stale)] and errs == []
    assert orphan.wait(timeout=10) == -9
    assert mine.is_dir() and other.is_dir() and not stale.exists()


def test_dead_processes_ring_segments_are_removed_live_ones_kept():
    import os
    dead = f"{F.SHM_DIR}/{F.sources.SHM_PREFIX}{_dead_pid()}-test-slot"
    live = f"{F.SHM_DIR}/{F.sources.SHM_PREFIX}{os.getpid()}-test-slot"
    for p in (dead, live):
        open(p, "w").close()
    try:
        removed, left = F.sweep_dead_rings()
        assert dead in removed and not left
        assert not os.path.exists(dead) and os.path.exists(live)
    finally:
        for p in (dead, live):
            if os.path.exists(p):
                os.unlink(p)


def test_an_interrupted_tune_kills_the_setting_it_was_running(data, tmp_path, monkeypatch):
    """Ctrl-C / SIGTERM / an exception while a setting runs: the driver's cleanup kills it and
    removes its cgroup"""
    parent = _fake_cgroup_parent(tmp_path, monkeypatch)
    started = []

    def run_setting(cfg, vs, a, fs, files, footers, iface, cont):
        cg = cont.cgroup("x")
        started.append(cg.popen(["sleep", "60"]))
        raise KeyboardInterrupt
    monkeypatch.setattr(F, "run_setting", run_setting)
    with pytest.raises(KeyboardInterrupt):
        F.main(_args(data, tmp_path / "out", "--prefetch", "1", "--filter-threads", "1",
                     "--variant", "st:gather", "--no-floor"))
    assert started[0].wait(timeout=10) == -9
    assert not [p for p in parent.iterdir() if p.is_dir()]


def test_each_setting_is_capped_from_the_memory_available_just_before_it(data, tmp_path,
                                                                          monkeypatch):
    """the cap is recomputed per setting (same formula) and recorded on its rows"""
    _fake_cgroup_parent(tmp_path, monkeypatch)
    caps = iter(range(5, 100))
    monkeypatch.setattr(F, "setting_cap", lambda a: next(caps) << 30)
    out = tmp_path / "out"
    assert F.main(_args(data, out, "--prefetch", "1", "2", "--filter-threads", "1",
                        "--variant", "st:gather", "--no-floor")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    per = {(r["prefetch"], r["mem_cap_GiB"]) for r in rows}
    assert len({c for _, c in per}) == 2 and len(per) == 2     # one cap per setting


def test_a_cgroup_that_could_not_be_removed_is_on_the_rows():
    """run_setting and run_novabf both record it (and print a WARNING)"""
    res = {"peak_bytes": 1 << 30, "cap_bytes": 2 << 30, "remove_error": "x not removed: busy"}
    e = F.contained_extra(object(), res, None)
    assert e["cg_remove_error"] == "x not removed: busy" and e["mem_cap_GiB"] == 2.0
    import inspect
    assert "remove_error" in inspect.getsource(F.run_novabf)


def _delegated_parent():
    """This user's systemd app.slice when it is a writable cgroup v2 with the memory
    controller (a real cap, no sudo), else None."""
    import os
    p = f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice"
    try:
        ok = "memory" in open(os.path.join(p, "cgroup.subtree_control")).read().split()
    except OSError:
        return None
    return p if ok and os.access(p, os.W_OK) else None


@pytest.mark.skipif(_delegated_parent() is None, reason="no writable cgroup v2 with memory here")
def test_a_real_cgroup_kills_only_the_process_over_its_cap():
    """on a delegated cgroup: a process that touches more than the cap is killed (recorded as
    out of memory, peak at the cap), one under it runs; this process lives on"""
    from bench.data import contain as C
    c, why = C.detect(256 << 20, _delegated_parent())
    assert c is not None, why
    touch = "x = bytearray({n}); x[::4096] = b'x' * len(x[::4096])"
    cg = c.cgroup("big")
    p = cg.popen(["python3", "-c", touch.format(n=1 << 30)])
    p.wait()
    r = cg.close()
    assert p.returncode == -9 and r["oom_killed"] and r["peak_bytes"] >= 200 << 20
    cg = c.cgroup("small")
    p = cg.popen(["python3", "-c", touch.format(n=32 << 20)])
    p.wait()
    r = cg.close()
    assert p.returncode == 0 and not r["oom_killed"] and "remove_error" not in r


def test_novabf_is_swept_once_per_distinct_io_point():
    io = [{"prefetch": 2, "workers": 2, "conc": 16, "part_mib": 1},
          {"prefetch": 4, "workers": 2, "conc": 16, "part_mib": 1},    # same readers: same point
          {"prefetch": 4, "workers": 4, "conc": 16, "part_mib": 1}]
    assert F.novabf_points(io) == [io[0], io[2]]


@pytest.mark.slow
def test_novabf_reads_the_vectors_and_the_searchs_filter_fields(data9, tmp_path):
    """nova-bf's own read per search over the io settings, with its own pick: the search's
    filter fields read too, no filter evaluated; a config for another search (other fields) is
    an error row for that search, never a silent measurement"""
    pytest.importorskip("nova_bf.compute")
    root, corpus, qpath, cfg = data9
    full = yaml.safe_load(cfg.read_text())
    per = {}
    for k in ("pq", "st"):
        c = dict(full, searches=[s for s in full["searches"] if s["name"] == k])
        per[k] = tmp_path / f"nb_{k}.yaml"
        per[k].write_text(yaml.safe_dump(c))
    out = tmp_path / "out"
    assert F.main(_args(data9, out, "--prefetch", "1", "2", "--filter-threads", "1",
                        "--passes", "2", "--steady-min-waves", "1", "--variant", "pq:bitmap",
                        "--novabf-search-config", f"pq={per['pq']}",
                        "--novabf-search-config", f"st={per['pq']}")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    nb = [r for r in rows if r["system"] == "novabf"]
    ok = [r for r in nb if r["search"] == "pq"]
    assert len(ok) == 4 and all(r["rows"] == str(sum(ROWS9)) and r["fallbacks"] == "0"
                                and not r.get("error") for r in ok)
    assert sorted({r["io_workers"] for r in ok}) == ["1", "2"]
    assert all(float(r["GBps"]) > float(r["vector_GBps"]) for r in ok)   # filter columns count
    bad = [r for r in nb if r["search"] == "st"]
    assert len(bad) == 2 and all("not search st's" in r["error"] for r in bad)
    s = json.load(open(out / "summary.json"))
    by = {n["search"]: n for n in s["novabf_searches"]}
    assert by["pq"]["recommended"] and len(by["pq"]["table"]) == 2
    assert by["pq"]["fields"] == sorted(SEARCHES_FIELDS["pq"])
    assert by["st"]["recommended"] is None
    assert isinstance(by["pq"]["close_calls"], list) and by["st"]["close_calls"] == []
    txt = open(out / "summary.txt").read()
    assert "READ ONLY, NO FILTER EVALUATION" in txt and "RECOMMENDED (nova-bf, pq)" in txt
    assert "vs harness pq:bitmap at its own pick" in txt
    assert "no recommendation for nova-bf, search st" in txt
    assert list(out.glob("novabf_pq/novabf_*.log")) and not list(out.glob("**/novabf_files*"))


SEARCHES_FIELDS = {"pq": ["d", "s", "text"], "st": ["i", "s", "text"]}


def test_the_bound_counts_the_permit_as_read_ahead_holds_it():
    """without read-ahead a download holds its permit through the publish; with it only
    until its downloads land, and the filter-build slots (downloads of them) are a stage.
    Read-ahead shortens only the permit: a reader process still publishes what it read, so
    its occupancy (read + filter) keeps the publish either way"""
    t = {"downloads": 2, "readers": 3, "ph_vec_plan": 0.0, "ph_vec_read": 1.0,
         "ph_fcol_read": 0.0, "ph_vec_publish": 1.0, "ph_eval": 3.0, "ph_dedup": 0.0,
         "ph_compact": 0.0, "ph_mask_publish": 0.0}
    off = F.bound(t)
    assert off["read_s_per_file"] == off["permit_s_per_file"] == 2.0
    assert off["download_cap_files_per_s"] == 1.0
    assert off["reader_cap_files_per_s"] == pytest.approx(3 / 5)
    assert off["bound"] == "filter readers"                       # 3 / 5 < 2 / 2
    on = F.bound(dict(t, read_ahead=True))
    assert on["permit_s_per_file"] == 1.0 and on["download_cap_files_per_s"] == 2.0
    assert on["read_s_per_file"] == 2.0                           # the publish still counted
    assert on["reader_cap_files_per_s"] == pytest.approx(3 / 5)   # not 3 / 4
    assert on["bound"] == "filter readers"                        # 3 / 5 < 2 / 3 < 2 / 1
    # filter builds bind once the readers have room: 6 readers -> 6 / 5 > 2 / 3
    assert F.bound(dict(t, read_ahead=True, readers=6))["bound"] == "filter builds"


@pytest.mark.slow
def test_a_read_ahead_tune_records_its_knobs_and_compares_novabf_at_them(data9, tmp_path,
                                                                        monkeypatch):
    """read-ahead on for both systems: the harness rows record it (and the overlap, the
    reader layout, the filter-build wait, the steady window beside the whole pass), nova-bf
    resolves the same and is compared"""
    pytest.importorskip("nova_bf.compute")
    monkeypatch.setenv("NOVA_BF_IO_READ_AHEAD", "1")
    root, corpus, qpath, cfg = data9
    full = yaml.safe_load(cfg.read_text())
    nbc = tmp_path / "nb_pq.yaml"
    nbc.write_text(yaml.safe_dump(dict(full, searches=[s for s in full["searches"]
                                                       if s["name"] == "pq"])))
    out = tmp_path / "out"
    # a GPU-rate bar: no close calls for either system
    assert F.main(_args(data9, out, "--prefetch", "1", "--filter-threads", "1",
                        "--variant", "pq:bitmap", "--novabf-search-config", f"pq={nbc}",
                        "--gpu-rate", "1e-6")) == 0
    rows = list(csv.DictReader(open(out / "sweep.csv")))
    assert not [r for r in rows if r.get("error")]
    h = [r for r in rows if r["system"] != "novabf"]
    nb = [r for r in rows if r["system"] == "novabf"]
    assert h and nb
    for r in h + nb:
        assert (r["read_ahead"], r["rust_fetch_overlap"]) == ("True", "True")
        # 9 files with 2 in flight (the read-ahead window, not the 1 download): a steady
        # window of files 3..7
        assert r["steady"] == "True" and r["steady_k"] == "2" and r["steady_files"] == "5"
        assert float(r["GBps_pass"]) > 0 and float(r["GBps"]) > float(r["vector_GBps"])
    for r in h:
        assert (r["downloads"], r["reader_procs"], r["window"]) == ("1", "2", "2")
        assert float(r["ph_eval_wait"]) >= 0
    s = json.load(open(out / "summary.json"))
    assert s["variants"][0]["sweep"][0]["bound"] in ("downloads", "filter readers",
                                                     "filter builds")
    (nbs,) = s["novabf_searches"]
    assert nbs["basis"] == s["variants"][0]["basis"] == "gpu"
    assert nbs["close_calls"] == s["variants"][0]["close_calls"] == []
    assert "NOVA_BF_IO_READ_AHEAD=1" in open(out / "summary.txt").read()
