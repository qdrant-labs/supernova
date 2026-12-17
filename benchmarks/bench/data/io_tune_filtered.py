#!/usr/bin/env python3
"""Measure and tune filtered reader throughput without running GPU search.

The harness uses its actual filtered reader pipeline: vector and filter-column
reads, decoding, DuckDB filter evaluation, mask deduplication, compaction,
and mask publication.

Harness tuning:
- One sweep per search and filter mode (bitmap, bitmap + union, or gather).
- Varies files in flight and DuckDB threads per reader. A thread count is an
  integer or relative to the harness default at that setting: `auto`,
  `auto/N` (at least 1) or `auto*N`; reports and recommendations give the
  resolved integer.
- Keeps concurrent GETs and part size fixed.

nova-bf tuning:
- One I/O sweep per search using nova-bf's own reader.
- Reads vectors and filter columns without evaluating filters.

Each setting performs a warmup followed by timed passes in seeded random
order. Reports throughput, per-file phase timings, and pipeline bottlenecks.
Throughput is calculated using compressed vector and filter-column sizes,
over each pass's steady window as in io_tune (no window: blank, never
ranked; the floor's ceiling is a steady rate too).

Recommends the lowest-cost setting that meets the io_tune throughput target
for each harness variant and nova-bf search.

Settings run in memory-capped cgroups to isolate out-of-memory failures.
If containment is unavailable, a warning is issued and the reader's
memory checks are used instead.

Outputs: floor.csv, sweep.csv (each with its *_receipts.jsonl: every pass's
receipts and NIC samples), summary.json, summary.txt, and nova-bf logs.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import itertools
import json
import os
import random
import re
import signal
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

if not __package__:  # run as a plain script: put the repo root on sys.path so `bench` imports
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from bench.data import contain
from bench.data import io_tune
from bench.data import sources
from bench.data.filters import reader as filtered
from bench.data.filters import setup as filter_setup
from bench.data.sources import ParquetSource, list_parquet, native_import, native_url, read_footer

FILTER_THREADS_GRID = ("auto/2", "auto", "auto*2")
# files in flight swept by default (an unfiltered tune keeps io_tune's grid)
PREFETCH_GRID = [4, 8, 16]
# a relative --filter-threads token: `auto`, `auto/N` or `auto*N`, N a positive integer
THREADS_REL = re.compile(r"auto(?:([/*])([1-9][0-9]*))?")
# the settings of one variant, and the key of a summarised setting
KEYS = io_tune.SETTING_KEYS + ["filter_threads"]
# the first argument of a setting's child process (main runs one setting, see run_setting)
CHILD_FLAG = io_tune.CHILD_FLAG
# where the ring-segment cleanup looks (a killed setting's, dead processes'): the readers'
# shared-memory directory; tests point it at a temporary directory (the variable, or
# $BENCH_TUNE_SHM_DIR for a tune started as a separate process)
SHM_DIR = io_tune.SHM_DIR
# the rough fixed cost of one setting (process start, imports, readers, ring), for the
# up-front duration estimate only
SETTING_OVERHEAD_S = 10
# Per-file phases the readers' stats keep, in pipeline order: (row key, stats key, label).
# The native vector read does its GETs and decode inside rust_fetch, so they are one phase.
PHASES = [
    ("ph_vec_plan", "fetch", "vectors: HEAD + footer"),
    ("ph_vec_read", "decode", "vectors: GETs + decode"),
    ("ph_vec_publish", "publish", "vectors: into the slot"),
    ("ph_fcol_fetch", "payload_fetch", "filter cols: fetch"),
    ("ph_fcol_decode", "payload_read_table", "filter cols: decode"),
    # the filter columns' time after the vector read ended (all of it when they are read
    # after it; with NOVA_BF_RUST_FETCH_OVERLAP on, what the overlap left exposed)
    ("ph_fcol_read", "payload_read", "filter cols: read after vec"),
    ("ph_fcol_hidden", "payload_overlap", "filter cols: under vec read"),
    ("ph_eval", "filter_eval", "filter eval"),
    ("ph_eval_prep", "filter_prep", "eval: prep"),
    ("ph_eval_sql", "filter_sql", "eval: sql"),
    ("ph_eval_text", "filter_text", "eval: text"),
    ("ph_eval_combine", "filter_combine", "eval: combine"),
    ("ph_dedup", "filter_dedup", "dedup"),
    ("ph_compact", "filter_compact", "compaction"),
    ("ph_mask_publish", "filter_publish", "mask publish"),
    ("ph_permit_wait", "reader_permit_wait", "download-permit wait"),
    # read-ahead only: a reader's wait for one of the filter-build slots (nova-bf's
    # io_workers build threads)
    ("ph_eval_wait", "filter_eval_wait", "filter-build wait"),
]
# the phases a download holds its permit for (the read), and the filter work after it.
# Without read-ahead the permit is held until the block is in its slot; with it, only until
# the file's downloads have landed (the read's tail decode is inside ph_vec_read, so this
# over-counts the hold by that tail)
DOWNLOAD_PHASES = ("ph_vec_plan", "ph_vec_read", "ph_fcol_read", "ph_vec_publish")
DOWNLOAD_PHASES_READ_AHEAD = ("ph_vec_plan", "ph_vec_read", "ph_fcol_read")
FILTER_PHASES = ("ph_eval", "ph_dedup", "ph_compact", "ph_mask_publish")
# the phases named in the report line, with the label shown
REPORT_PHASES = [("ph_vec_plan", "vec HEAD/footer"), ("ph_vec_read", "vec GETs+decode"),
                 ("ph_fcol_fetch", "fcol fetch"), ("ph_fcol_decode", "fcol decode"),
                 ("ph_eval", "eval"), ("ph_dedup", "dedup"), ("ph_compact", "compact"),
                 ("ph_mask_publish", "mask publish"), ("ph_permit_wait", "permit wait")]
EVAL_PARTS = [("ph_eval_prep", "prep"), ("ph_eval_sql", "sql"), ("ph_eval_text", "text"),
              ("ph_eval_combine", "combine")]


# ---------------------------------------------------------------- variants
@dataclasses.dataclass(frozen=True)
class Variant:
    """One reader filter-work variant: a search's filter and what the readers do with it."""
    search: str
    mode: str                 # bitmap | gather
    compact: str = "none"     # none | union (bitmap only)
    skip: str = "queries"     # union's --filter-skip

    @classmethod
    def parse(cls, s: str) -> "Variant":
        """SEARCH:MODE[:union[:SKIP]]"""
        p = s.split(":")
        if len(p) < 2 or len(p) > 4 or not p[0] or p[1] not in ("bitmap", "gather") \
                or (len(p) > 2 and (p[1] != "bitmap" or p[2] != "union")) \
                or (len(p) > 3 and p[3] not in ("queries", "files", "none")):
            raise ValueError(f"--variant {s!r}: SEARCH:bitmap, SEARCH:bitmap:union[:SKIP] "
                             "(SKIP queries | files | none) or SEARCH:gather")
        return cls(p[0], p[1], "union" if len(p) > 2 else "none",
                   p[3] if len(p) > 3 else "queries")

    def __str__(self):
        if self.compact == "union":
            return f"{self.search}:{self.mode}:union:{self.skip}"
        return f"{self.search}:{self.mode}"

    @property
    def work(self):
        """What the readers do: bitmap, bitmap+union, or gather."""
        return "bitmap+union" if self.compact == "union" else self.mode


@dataclasses.dataclass
class VariantSetup:
    """A variant's filter work, built once before its settings run (untimed)."""
    variant: Variant
    job: filtered.FilterJob
    compact: filtered.CompactSpec | None
    per_query: bool
    n_queries: int | None
    n_masks: int
    max_rows: int
    filter_col_bytes: int     # the filter columns over the tuned files, compressed (downloaded)


def build_variant(v: Variant, a, fs, files, footers, fcol_bytes) -> VariantSetup:
    """The variant's FilterJob as the harness builds it, its corpus fields checked against the
    first file, and its mask count (DuckDB threads are set per setting). Raises SystemExit
    when the variant cannot run (the harness's refusals)."""
    job, spec, n_q = filter_setup.job_for(a.filter_config, v.search, a.query_file, v.mode,
                                          v.compact, None, a.nq or None)
    filter_setup.check_corpus_fields(fs, files, job)
    return VariantSetup(v, job, filter_setup.compact_spec(v.mode, v.compact, v.skip),
                        spec.per_query, n_q, job.max_masks(),
                        max(footers[r.path].num_rows for r in files),
                        field_bytes(fs, files, job.fields, fcol_bytes))


def field_bytes(fs, files, fields, cache) -> int:
    """filter_column_bytes, once per field set."""
    key = tuple(sorted(fields))
    if key not in cache:
        cache[key] = filter_column_bytes(fs, files, key)
    return cache[key]


def filter_column_bytes(fs, files, fields, threads=32) -> int:
    """The filter columns' compressed bytes over `files` (what the readers download besides
    the vectors), from the footers."""
    import pyarrow.parquet as pq
    if not fields:
        return 0

    def one(ref):
        with fs.open_input_file(ref.path) as fh:
            md = pq.ParquetFile(fh).metadata
        tot = 0
        for rg in range(md.num_row_groups):
            g = md.row_group(rg)
            for j in range(g.num_columns):
                c = g.column(j)
                if c.path_in_schema.split(".")[0] in fields:
                    tot += c.total_compressed_size
        return tot
    with ThreadPoolExecutor(threads) as ex:
        return sum(ex.map(one, files))


def search_fields(filter_config, search) -> list[str]:
    """The corpus fields a search's filter reads (what nova-bf's readers fetch for it)."""
    from bench.data.filters import duckdb_filter as dfm
    fdict, cdates, _, _, _ = filter_setup.load(filter_config, search)
    return sorted(dfm.parse_filter(fdict, cdates).fields())


def ring_bytes(src, vs: VariantSetup, n_files: int) -> int:
    """The filtered ring: its slots (files in flight, the consumer's block, the overlap
    slots), each with the vectors, room for every possible mask and, when the readers compact,
    the kept rows' ids (filtered.slot_layout, as ParquetSource.start sizes it)."""
    slot, _, _ = filtered.slot_layout(src.max_block_bytes(), vs.n_masks, vs.max_rows,
                                      vs.compact is not None)
    return (min(src.window, n_files) + 1 + src.extra_slots) * slot


def threads_for(token: str, cfg: dict, n_files: int) -> int:
    """A --filter-threads value at an io setting: an integer, or relative to `auto` = the harness
    default for its downloads (`auto/N` = auto // N but at least 1, `auto*N` = auto x N)."""
    m = THREADS_REL.fullmatch(token)
    if not m:
        return int(token)
    auto = filter_setup.reader_threads(None, cfg["prefetch"], cfg["workers"], n_files)
    op, n = m.group(1), int(m.group(2) or 1)
    return max(1, auto // n) if op == "/" else auto * n


def settings_for(io_settings, tokens, n_files):
    """Each io setting x each DuckDB thread count, `auto` tokens resolved and duplicates dropped
    (`threads_auto` marks the harness default, and only when plain `auto` was given)."""
    out = []
    for cfg in io_settings:
        seen = {}
        for tok in tokens:
            t = threads_for(tok, cfg, n_files)
            seen[t] = seen.get(t, False) or tok == "auto"
        out += [{**cfg, "filter_threads": t, "threads_auto": auto} for t, auto in seen.items()]
    return out


def novabf_points(io_settings):
    """The io settings nova-bf is swept over: one per distinct nova-bf point (io_workers, GETs,
    part size; its window is always 2 x io_workers, so ring slots beyond the readers do not
    change it), the first io setting giving each."""
    seen = {}
    for cfg in io_settings:
        pt = io_tune.novabf_point(cfg)
        seen.setdefault((pt["readers"], pt["conc"], pt["part_mib"]), cfg)
    return list(seen.values())


# ---------------------------------------------------------------- one setting
def phase_means(stats, n_files: int) -> dict:
    """Per-file seconds of each phase in PHASES, from a pass's reader stats (summed over its
    files)."""
    return {k: stats.get(src) / n_files for k, src, _ in PHASES}


def bound(t: dict) -> dict:
    """Which stage bounds a setting's rate, from its per-file phases: the downloads (each holds
    its permit through the file's read) give at most downloads / read files/s; the reader
    processes (each also filters the file it read) at most readers / (read + filter); with
    read-ahead also the filter-build slots (downloads of them, as nova-bf's io_workers build
    threads) at most downloads / filter. Read-ahead shortens only the permit's hold (it goes
    back before the vectors are published into the slot), so only the download cap leaves
    ph_vec_publish out: a reader process is busy through the publish either way."""
    ahead = bool(t.get("read_ahead"))
    held = sum(t.get(k) or 0 for k in (DOWNLOAD_PHASES_READ_AHEAD if ahead else DOWNLOAD_PHASES))
    read = sum(t.get(k) or 0 for k in DOWNLOAD_PHASES)   # a reader's whole read, publish included
    flt = sum(t.get(k) or 0 for k in FILTER_PHASES)
    dl = t["downloads"] / held if held > 0 else None
    rd = t["readers"] / (read + flt) if read + flt > 0 else None
    caps = {"downloads": dl, "filter readers": rd}
    if ahead:
        caps["filter builds"] = t["downloads"] / flt if flt > 0 else None
    known = {k: v for k, v in caps.items() if v is not None}
    stage = min(known, key=known.get) if len(known) == len(caps) else None
    named = [(k, t.get(k) or 0) for k, _ in REPORT_PHASES if k != "ph_permit_wait"]
    return {"bound": stage, "download_cap_files_per_s": dl, "reader_cap_files_per_s": rd,
            "read_s_per_file": read, "permit_s_per_file": held, "filter_s_per_file": flt,
            "largest_phase": max(named, key=lambda kv: kv[1])[0] if named else None}


def variant_tag(vs: VariantSetup) -> dict:
    return {"variant": str(vs.variant), "filter_search": vs.variant.search,
            "filter_work": vs.variant.work, "filter_kind": "per_query" if vs.per_query else "static",
            "n_masks": vs.n_masks}


def sweep_one(cfg, vs: VariantSetup, a, fs, files, footers, iface, system="harness"):
    """Time one setting of one variant (in the setting's own process, see run_setting): the
    filtered reader pipeline as a filtered GPU leg builds it (stored dtype, the experiment's
    GET scope and overlap slots, the reader split), a warm-up, then `a.passes` passes. A
    failure becomes an error row; a reader or ring segment left after close becomes an error
    row marked `unreleased` (as io_tune.sweep_one)."""
    tag = variant_tag(vs)
    job = dataclasses.replace(vs.job, threads=cfg["filter_threads"])
    src = ParquetSource(a.corpus, a.column, cfg["prefetch"], cfg["workers"], None,
                        fs=fs, files=files, read_mode="native",
                        range_concurrency=cfg["conc"], range_scope=a.range_scope,
                        range_bytes=cfg["part_mib"] << 20,
                        pa_cpu_threads=a.cpu_thread_count, pa_io_threads=a.io_thread_count,
                        reader_pool=a.reader_pool, extra_slots=a.extra_slots,
                        filter_job=job, filter_compact=vs.compact)
    src.footers.update(footers)
    out = []
    base_gb, _ = io_tune.mem_used_gb()
    mp = io_tune.MemPeak().__enter__()
    label = (f"{vs.variant} prefetch {cfg['prefetch']} workers {cfg['workers']} conc "
             f"{cfg['conc']} part {cfg['part_mib']} threads {cfg['filter_threads']}")
    vec_bytes = sum(footers[r.path].column_bytes for r in files)
    # per file: the vectors, and with them the filter columns downloaded (compressed)
    fields = set(job.fields)
    vbytes = {r.path: footers[r.path].column_bytes for r in files}
    nbytes = {r.path: vbytes[r.path]
              + sum((footers[r.path].other_columns or {}).get(c, (0, 0))[0] for c in fields)
              for r in files}
    try:
        ring = ring_bytes(src, vs, len(files))   # information: the shared memory it maps
        t0 = time.perf_counter()
        src.start()  # readers, ring, each reader's DuckFilter (untimed)
        start_s = time.perf_counter() - t0
        if a.warmup_files:
            io_tune.drain(src, files, min(a.warmup_files, len(files)))  # untimed
        knobs = io_tune.reader_knobs(src)
        # the files the pipeline holds in flight: the steady window's k
        k = io_tune.steady_k(src.downloads, src.window, src.read_ahead, src.readers)
        for p in range(a.passes):
            started = time.time()
            with io_tune.NicTrace(iface) as nic:
                rx0, c0 = io_tune.nic_rx(iface), os.times()
                t0, m0 = time.perf_counter(), time.monotonic()
                first, got = [], []
                kept = io_tune.drain(src, files, None, first, got)
                wall = time.perf_counter() - t0
                c1, rx = os.times(), io_tune.nic_rx(iface) - rx0
            st = src.stats
            col_bytes = st.get("bytes") or vec_bytes
            wcpu = st.get("worker_cpu_user") + st.get("worker_cpu_sys")
            waves = getattr(a, "steady_min_waves", None)
            vec = io_tune.steady_window(got, k, vbytes, waves)
            row = {**cfg, **tag, "system": system, "started": started,
                   "downloads": src.downloads, "readers": src.readers,
                   "reader_procs": src.readers, "window": src.window, **knobs,
                   "per_reader_conc": src.range_concurrency, "pass": p, "wall_s": wall,
                   "rows": int(st.get("rows")), "kept_rows": kept,
                   # the bytes a pass downloads: vectors + filter columns (compressed)
                   "column_bytes": col_bytes + vs.filter_col_bytes,
                   "vector_bytes": col_bytes, "filter_col_footer_bytes": vs.filter_col_bytes,
                   "filter_col_bytes": int(st.get("payload_fetched_bytes")),
                   "GBps": (col_bytes + vs.filter_col_bytes) / wall / 1e9,
                   "vector_GBps": vec["steady_GBps"] if vec["steady"] else None,
                   "nic_rx_GBps": rx / wall / 1e9,
                   "files_per_s": len(files) / wall,
                   "reader_cores": wcpu / wall if wcpu else None,
                   "parent_cores": ((c1.user - c0.user) + (c1.system - c0.system)) / wall,
                   "fallbacks": int(st.get("native_fallbacks")),
                   "mask_overflows": int(st.get("filter_mask_overflows")),
                   "ring_GB": ring / 1e9,
                   "start_s": start_s, "filter_setup_s": src.filter_setup_s,
                   "first_block_s": first[0] if first else None,
                   "mem_base_GB": base_gb, "mem_peak_GB": mp.peak,
                   # the readers' rust_fetch download counters over the pass (blank with a
                   # build without them)
                   **{k_: (int(v) if (v := st.as_dict().get(k_)) is not None else None)
                      for k_ in io_tune.FETCH_STAT_KEYS},
                   **phase_means(st, len(files))}
            out.append(io_tune.with_steady(row, got, k, nbytes,
                                           col_bytes + vs.filter_col_bytes, wall, waves, nic, m0))
            print(f"  {label}  pass {p}: {io_tune._rate(row['GBps'])} GB/s"
                  + ("" if row["steady"] else
                     f" (NO STEADY WINDOW; whole pass {row['GBps_pass']:.3f})")
                  + f"  {io_tune._rate(row['files_per_s'])} "
                  f"files/s  eval {row['ph_eval']:.3f} s/file  reader cores "
                  f"{row['reader_cores'] or 0:4.1f}  mem peak {mp.peak or 0:5.1f} GB"
                  + io_tune.nic_note(row)
                  + (f"  STALLS {row['fetch_stalls']}" if row.get("fetch_stalls") else ""),
                  flush=True)
    except Exception as e:  # one bad setting must not end the sweep
        print(f"  {label}: FAILED {type(e).__name__}: {e}", flush=True)
        out.append({**cfg, **tag, "system": system, "error": f"{type(e).__name__}: {e}"})
    finally:
        mp.__exit__(None, None, None)
        left = io_tune.release(src)
    if left:
        out.append({**cfg, **tag, "system": system, "unreleased": True,
                    "error": f"RuntimeError: still held after close: {', '.join(left)}"})
    return out


# the containment helpers are io_tune's (shared by both tunes); the shared-memory directory is
# this module's SHM_DIR, so a test pointing it elsewhere reaches every cleanup here
_gb = io_tune._gb
contained_extra = io_tune.contained_extra
setting_cap = io_tune.setting_cap
oom_error = io_tune.oom_error


def child_main(spec_path, rows_path) -> int:
    """A setting's own process: sweep_one over the pickled setting, its rows to `rows_path`."""
    return io_tune.child_main(spec_path, rows_path, sweep_one)


def sweep_dead_rings() -> tuple[list[str], list[str]]:
    """io_tune.sweep_dead_rings in SHM_DIR."""
    return io_tune.sweep_dead_rings(SHM_DIR)


def sweep_leftover_shm(pid) -> list[str]:
    """io_tune.sweep_leftover_shm in SHM_DIR."""
    return io_tune.sweep_leftover_shm(pid, SHM_DIR)


def run_setting(cfg, vs: VariantSetup, a, fs, files, footers, iface, cont):
    """One setting in its own process (CHILD_FLAG), inside a memory-capped cgroup when `cont`
    is given (io_tune.run_child). Returns its rows; a setting killed at the cap is one
    out-of-memory row (`oom`) with its measured peak, a process that died otherwise one error
    row."""
    cap = setting_cap(a) if cont is not None else None
    return io_tune.run_child(
        "bench.data.io_tune_filtered",
        {"cfg": cfg, "vs": vs, "a": a, "fs": fs, "files": files, "footers": footers,
         "iface": iface},
        {**cfg, **variant_tag(vs), "system": "harness"},
        f"{vs.variant.search}-{cfg['prefetch']}-t{cfg['filter_threads']}",
        f"{vs.variant} prefetch {cfg['prefetch']} threads {cfg['filter_threads']}",
        a.out, cont, cap, SHM_DIR)


def run_novabf(search, cfg_path, fields, fbytes, points, a, files, footers, iface, cont,
               log_dir):
    """nova-bf's own read pass over one search's config at each io point (its own process
    per point, memory-capped like the harness settings): vectors plus the search's filter
    fields, no filter evaluation. Returns its rows; GB/s counts the filter columns too."""
    rows = []
    os.makedirs(log_dir, exist_ok=True)
    for cfg in points:
        na = copy.copy(a)
        na.modality, na.novabf_config, na.out = "dense", cfg_path, log_dir
        cap = setting_cap(a) if cont is not None else None
        cg = (cont.cgroup(f"novabf-{search}-{io_tune.novabf_point(cfg)['readers']}", cap)
              if cont is not None else None)
        tag = {"search": search, "filter_search": search}
        # the harness's read knobs for this search's fields: nova-bf must resolve the same
        # (the columns' overlap, effective: auto follows read-ahead). A search without filter
        # fields gives the harness nothing to overlap (it records the overlap off), while
        # nova-bf may still overlap its id column: the overlap is then not compared
        ahead = sources.resolve_read_ahead(footers[files[0].path], fields)["on"]
        expect = {"read_ahead": ahead,
                  "rust_fetch_overlap": sources.native_overlap_for(ahead) if fields else None}
        # its steady window counts what its readers fetch: vectors, the search's fields and
        # its id column (NovabfChild, from what nova-bf reports it reads)
        nb = io_tune.NovabfChild({**cfg, **tag}, na, files, footers, iface,
                                 popen=cg.popen if cg is not None else None, expect=expect)
        res = None
        try:
            if not nb.error:
                got = nb.got
                if sorted(got.get("filter_fields") or []) != fields:
                    nb._fail(ValueError(f"nova-bf reads filter fields {got.get('filter_fields')}"
                                        f", not search {search}'s {fields}: its config "
                                        f"({cfg_path}) is not the search's"))
                elif fields and (got.get("rust_fetch") or {}).get("columns") is not True:
                    nb._fail(ValueError("nova-bf reads the filter fields without the native "
                                        "column download (rust_fetch_columns off), unlike the "
                                        "harness"))
            for p in range(a.passes):
                nb.one_pass(p)
        finally:
            got_rows = nb.close(a.passes)
            if cg is not None and cg.proc is not None:
                res = cg.close()
        extra = contained_extra(cont, res, cap)
        if res and res.get("remove_error"):
            print(f"  WARNING: {res['remove_error']}", flush=True)
        if res and res["oom_killed"]:
            msg = oom_error(res)
            print(f"  nova-bf {search} io_workers {nb.pt['readers']}: {msg}", flush=True)
            sweep_leftover_shm(cg.proc.pid)
            rows.append({**nb.base, **extra, "oom": True, "error": msg})
            continue
        # GBps counts what nova-bf's readers fetch (vectors, the search's fields, its id
        # column), vector_GBps the vectors alone
        for r in got_rows:
            r.update(extra)
        rows += got_rows
    return rows


# ---------------------------------------------------------------- summary and report
def summarise(rows):
    """io_tune.summarise per setting (KEYS), plus each phase's median over the passes and the
    bounding stage; the reader layout of the setting."""
    out = io_tune.summarise(rows, KEYS)
    for t in out:
        rs = [r for r in rows if "error" not in r and all(r[k] == t[k] for k in KEYS)]
        t.update({k: statistics.median(r[k] for r in rs) for k, _, _ in PHASES})
        t.update(downloads=rs[0]["downloads"], window=rs[0]["window"],
                 read_ahead=rs[0].get("read_ahead"),
                 rust_fetch_overlap=rs[0].get("rust_fetch_overlap"),
                 threads_auto=rs[0]["threads_auto"],
                 vector_GBps=io_tune._median_all(r.get("vector_GBps") for r in rs),
                 cg_peak_GiB=max((r.get("cg_peak_GiB") or 0) for r in rs) or None,
                 mask_overflows=sum(r["mask_overflows"] for r in rs),
                 fallbacks=sum(r["fallbacks"] for r in rs))
        t.update(bound(t))
    return out


def cost(t):
    """How costly a setting is, from what it runs with: files in flight (its ring's slots,
    `window`), then GETs, DuckDB threads per reader, concurrent downloads, part size; the
    nominal prefetch only breaks ties."""
    return (t.get("window") or t["prefetch"], t["conc"], t["filter_threads"],
            t.get("downloads") or t["readers"], t["part_mib"], t["prefetch"])


def recommend(table, need, within, ceiling, mem_cap, passes):
    """io_tune.recommend's bar and basis; among the settings that reach it, the cheapest by
    this module's cost (DuckDB threads after GETs). Settings without a steady window in every
    pass are skipped, as there (io_tune.ranked)."""
    rec, bar, basis = io_tune.recommend(table, need, within, ceiling, mem_cap, passes)
    if rec is None:
        return None, None, None
    ok = [t for t in io_tune.ranked(table) if (not passes or t["n"] == passes)
          and (not mem_cap or (t.get("mem_peak_GB") or 0) <= mem_cap) and t["GBps"] >= bar]
    return (min(ok, key=cost) if ok else rec), bar, basis


def novabf_table(rows, ceiling, within):
    """nova-bf's settings of one search (failed ones left out), with `readers` = io_workers
    so io_tune.recommend's cost applies."""
    table = io_tune.novabf_table(rows, [], ceiling, within)
    for t in table:
        t["readers"] = t["io_workers"]
        rs = [r for r in rows if "error" not in r
              and all(r[k] == t[k] for k in io_tune.SETTING_KEYS)]
        t["vector_GBps"] = io_tune._median_all(r.get("vector_GBps") for r in rs)
        t["cg_peak_GiB"] = max((r.get("cg_peak_GiB") or 0) for r in rs) or None
    return table


def format_table(table, ceiling, n_files, mem_cap, bar, band=0.0, passes=None):
    """io_tune's sweep table, each line led by the setting's DuckDB threads per reader (`a`:
    the harness default) and its download / reader-process counts."""
    lines = io_tune.format_table(table, ceiling, n_files, mem_cap, bar, band, passes)
    # io_tune's order (a stable sort): steady settings fastest first, then the rest
    order = sorted(table, key=lambda t: (t.get("GBps") is None, -(t.get("GBps") or 0)))
    out = [f"{'threads':>8} {'dl/procs':>8} " + lines[0]]
    for t, line in zip(order, lines[1:]):
        th = f"{t['filter_threads']}{'a' if t['threads_auto'] else ''}"
        out.append(f"{th:>8} {str(t['downloads']) + '/' + str(t['readers']):>8} " + line)
    return out


def _s(x):
    return f"{x:.3f}" if x is not None else "-"


def phase_lines(table):
    """Per setting (fastest first): its per-file phase seconds, the bounding stage and the
    largest phase."""
    out = []
    for t in sorted(table, key=lambda t: (t.get("GBps") is None, -(t.get("GBps") or 0))):
        ph = ", ".join(f"{lab} {_s(t.get(k))}" for k, lab in REPORT_PHASES)
        parts = " / ".join(f"{lab} {_s(t.get(k))}" for k, lab in EVAL_PARTS)
        lab = dict(REPORT_PHASES).get(t["largest_phase"], t["largest_phase"])
        out.append(f"  {t['prefetch']}/{t['conc']}/{t['part_mib']} threads {t['filter_threads']}: "
                   f"{ph} (eval = {parts})")
        out.append(f"    bound: {t['bound'] or '-'} (downloads {t['downloads']}: "
                   f"{_s(t['download_cap_files_per_s'])} files/s; reader processes "
                   f"{t['readers']}: {_s(t['reader_cap_files_per_s'])} files/s; measured "
                   f"{_s(t['files_per_s'])}); largest phase: {lab}"
                   + (f"; MASK OVERFLOWS {t['mask_overflows']}" if t["mask_overflows"] else ""))
    return out


def failed_lines(rows, what="setting"):
    """The failed settings: out-of-memory ones each named with its peak, the rest grouped."""
    out = []
    oom = [r for r in rows if r.get("oom")]
    for r in oom:
        out.append(f"OUT OF MEMORY: {r.get('variant') or 'nova-bf ' + str(r.get('search'))} "
                   f"prefetch {r['prefetch']} / {r['conc']} GETs / {r['part_mib']} MiB"
                   + (f" / threads {r['filter_threads']}" if "filter_threads" in r else "")
                   + f": {r['error']}")
    other = [r for r in rows if "error" in r and not r.get("oom")]
    if other:
        out.append(f"{len(other)} {what}(s) failed, see sweep.csv: "
                   + "; ".join(sorted({r["error"] for r in other}))[:500])
    return out


def knob_lines(t, vs: VariantSetup, range_scope):
    """The recommendation in each system's own knobs: io_tune's, plus the readers' DuckDB
    threads (the harness's --filter-threads; the experiment's per-search filter_threads)."""
    lines = io_tune.knob_lines(t, range_scope, "dense")[:2]
    lines[1] += (f" --filter-mode {vs.variant.mode}"
                 + (f" --filter-compact union --filter-skip {vs.variant.skip}"
                    if vs.variant.compact == "union" else "")
                 + f" --filter-threads {t['filter_threads']}")
    lines.insert(1, f"  filter_threads: {t['filter_threads']} ("
                    + ("the harness default at this setting" if t["threads_auto"] else
                       "not the harness default") + ")")
    lines[0] += (f" (filtered: {t['downloads']} downloads, {t['readers']} reader processes)")
    return lines


def novabf_report(nb, ceiling, within, mem_cap, results):
    """The report lines of one nova-bf search: its table, failures, pick, and the harness
    variants' picks of the same search beside it (each measured at its own setting)."""
    lines = [f"== nova-bf, search {nb['search']} (its own reader: vectors + the filter fields "
             f"{', '.join(nb['fields']) or '(none)'}, READ ONLY, NO FILTER EVALUATION: nova-bf "
             "filters in its scan; one process per io setting):"]
    lines.append(f"  {'io_workers':>10} {'gets':>5} {'part_mib':>8} {'MB/s':>7} {'min':>7} "
                 f"{'max':>7} {'% ceiling':>9} {'files/s':>8} {'cores':>6} {'max RSS GB':>10}")
    close = {id(t) for t in nb.get("close") or []}
    def mb(x):
        return f"{1000 * x:7.0f}" if x is not None else f"{'-':>7}"
    for t in sorted(nb["table"], key=lambda t: (t.get("GBps") is None, -(t.get("GBps") or 0))):
        steady = t.get("GBps") is not None
        pct = f"{100 * t['GBps'] / ceiling:.0f} %" if ceiling and steady else "-"
        fps = f"{t['files_per_s']:8.2f}" if t.get("files_per_s") is not None else f"{'-':>8}"
        lines.append(f"  {t['io_workers']:>10} {t['conc']:>5} {t['part_mib']:>8} "
                     f"{mb(t['GBps'])} {mb(t['GBps_min'])} "
                     f"{mb(t['GBps_max'])} {pct:>9} {fps} "
                     f"{t['process_cores']:6.1f} {t['maxrss_GB']:10.1f}"
                     + ("  OVER MEMORY CAP" if mem_cap and (t.get("mem_peak_GB") or 0) > mem_cap
                        else "") + ("  close call" if id(t) in close else "")
                     + ("" if steady else "  NO STEADY WINDOW, not ranked"))
    lines += ["  " + x for x in failed_lines(nb["rows"], "nova-bf setting")]
    rec = nb["rec"]
    if rec:
        lines.append(f"RECOMMENDED (nova-bf, {nb['search']}): io_workers {rec['io_workers']}, "
                     f"{rec['conc']} GETs, {rec['part_mib']} MiB parts -> "
                     f"{1000 * rec['GBps']:.0f} MB/s ({rec['files_per_s']:.2f} files/s)")
        lines.append(f"  nova-bf params: io_workers: {rec['io_workers']}, "
                     f"rust_fetch_concurrency: {rec['conc']}, rust_fetch_part_mib: "
                     f"{rec['part_mib']} (window 2 x io_workers = {2 * rec['io_workers']} files)")
        for res in results:
            hr = res["rec"]
            if res["vs"] is not None and res["vs"].variant.search == nb["search"] and hr:
                # vectors' steady rates: nova-bf also fetches its id column, which the harness
                # does not, so the whole-column rates count different bytes
                mine, theirs = rec.get("vector_GBps"), hr.get("vector_GBps")
                lines.append(f"  vs harness {res['vs'].variant} at its own pick: "
                             f"{1000 * hr['GBps']:.0f} MB/s"
                             + (f" (vectors: nova-bf {mine / theirs:.0%} of it"
                                if mine and theirs else " (vectors not comparable")
                             + "; separate settings, measured at different times)")
    else:
        lines.append(f"no recommendation for nova-bf, search {nb['search']}")
    return lines


def threads_token(tok: str) -> str:
    """A --filter-threads value: `auto`, `auto/N`, `auto*N` or a positive integer, N a positive
    integer (argparse type)."""
    if not THREADS_REL.fullmatch(tok) and not (tok.isdigit() and int(tok) >= 1):
        raise argparse.ArgumentTypeError(
            f"{tok!r}: `auto`, `auto/N`, `auto*N` (N a positive integer) or a positive integer")
    return tok


def build_parser():
    ap = io_tune.build_parser()
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "novabf_points":   # filtered: nova-bf is swept on its own, or not at all
            act.choices, act.default = ["sweep", "none"], "sweep"
            act.help = ("sweep = nova-bf's own read over the io settings, per search with a "
                        "--novabf-search-config, with its own recommendation; none = skip it")
        if act.dest == "prefetch":
            act.default = list(PREFETCH_GRID)
            act.help = ((act.help or "") + " (filtered default: "
                        + " ".join(map(str, PREFETCH_GRID)) + ")")
        if act.dest == "mem_margin":
            act.help = ("the fraction of RAM a setting's memory cap keeps free (cap = "
                        "MemAvailable at the start less this, at least 4 GiB); also: never "
                        "recommend a setting whose measured system-wide peak leaves less free")
    fl = ap.add_argument_group("filtered (this module)")
    fl.add_argument("--filter-config", default=None,
                    help="the nova-bf config holding the searches' filters (the harness's "
                         "--filter-config)")
    fl.add_argument("--query-file", default=None,
                    help="the query file: per-query filter values and the query row selection")
    fl.add_argument("--nq", type=int, default=0,
                    help="the first N selected queries only, as the harness's --nq (0 = all)")
    fl.add_argument("--variant", action="append", default=[], metavar="SEARCH:MODE[:union[:SKIP]]",
                    help="a reader filter-work variant to tune (repeatable)")
    fl.add_argument("--filter-threads", nargs="+", default=list(FILTER_THREADS_GRID),
                    type=threads_token,
                    help="DuckDB threads per reader to sweep: integers, or relative to `auto` = "
                         "the harness default at each setting (usable CPUs // concurrent "
                         "downloads): `auto`, `auto/N` (at least 1), `auto*N` (default: "
                         + " ".join(FILTER_THREADS_GRID) + ")")
    fl.add_argument("--novabf-search-config", action="append", default=[],
                    metavar="SEARCH=PATH",
                    help="the nova-bf config its leg runs for SEARCH (repeatable): nova-bf's "
                         "own read is swept for that search")
    return ap


def parse(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if not a.filter_config:
        ap.error("--filter-config is required")
    if not a.variant and not a.novabf_search_config:
        ap.error("give at least one --variant or --novabf-search-config")
    try:
        a.variant = list(dict.fromkeys(Variant.parse(v) for v in a.variant))
    except ValueError as e:
        ap.error(str(e))
    cfgs = {}
    for x in a.novabf_search_config:
        k, sep, v = x.partition("=")
        if not sep or not k or not v:
            ap.error(f"--novabf-search-config {x!r}: SEARCH=PATH")
        cfgs[k] = v
    a.novabf_search_config = cfgs
    for pt in a.point:
        if len(pt) not in (3, 4) or min(pt) < 1:
            ap.error(f"--point {' '.join(map(str, pt))}: FILES_IN_FLIGHT GETS PART_MIB "
                     "[WINDOW_PER_READER], positive integers")
    if a.config:
        ap.error("--config: give the filtered tune its corpus, column and --filter-config")
    if a.modality not in (None, "dense"):
        ap.error("--modality: a filtered corpus is dense")
    if not a.corpus:
        ap.error("give a corpus")
    if a.steady_min_waves is not None and a.steady_min_waves < 1:
        ap.error("--steady-min-waves must be at least 1")
    a.steady_min_waves = io_tune.steady_min_waves(a.passes, a.steady_min_waves)
    a.steady_min_files = io_tune.steady_min_files(a.passes, a.steady_min_files)
    if a.close_band is not None and not 0 <= a.close_band < 1:
        ap.error(f"--close-band {a.close_band}: a fraction in [0, 1)")
    a.close_band = io_tune.close_band(a.passes, a.close_band)
    a.column = a.column or "embedding"
    a.modality = "filtered"
    return a


def plan_lines(settings, nb_settings, files, total, fbytes_max, a, line_rate):
    """The up-front size of the run: setting counts and a lower bound of its duration (every
    pass at the network line rate plus a fixed cost per setting; filter evaluation can make the
    harness passes much slower: the first finished setting gives a projection)."""
    n_files = len(files)
    per = (min(a.warmup_files, n_files) / n_files + a.passes) * (total + fbytes_max)
    n_all = len(settings) + len(nb_settings)
    low_s = n_all * (per / (line_rate * 1e9) + SETTING_OVERHEAD_S)
    by_v = {}
    for vs, _ in settings:
        by_v[str(vs.variant)] = by_v.get(str(vs.variant), 0) + 1
    by_s = {}
    for s, _ in nb_settings:
        by_s[s] = by_s.get(s, 0) + 1
    return [f"PLAN: {len(settings)} harness settings ("
            + ", ".join(f"{v} {n}" for v, n in by_v.items()) + f") + {len(nb_settings)} nova-bf "
            "settings (" + (", ".join(f"{s} {n}" for s, n in by_s.items()) or "none") + "), each "
            f"a warm-up of {min(a.warmup_files, n_files)} files and {a.passes} pass(es) over "
            f"{n_files} files: at least ~{low_s / 60:.0f} min at the line rate "
            f"({line_rate:g} GB/s); filter evaluation makes it longer, see the projection after "
            "the first setting"]


_exit_on_sigterm = io_tune.exit_on_sigterm


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == CHILD_FLAG:
        return child_main(*argv[1:3])
    a = parse(argv)
    os.makedirs(a.out, exist_ok=True)
    iface = a.iface or io_tune.default_iface()

    io_settings = []
    for p, wk, c, m in itertools.product(a.prefetch, a.workers, a.conc, a.part_mib):
        io_settings.append({"prefetch": p, "workers": wk or p, "conc": c, "part_mib": m})
    for p, c, m, *w in a.point:
        cfg = {"prefetch": p * (w[0] if w else 1), "workers": p, "conc": c, "part_mib": m}
        if cfg not in io_settings:
            io_settings.append(cfg)
    floor_files = sorted(set(a.floor_files or [t["prefetch"] for t in io_settings]))
    if a.seed is None:
        a.seed = random.SystemRandom().randrange(2**31)
    rng = random.Random(a.seed)

    native_import()
    fs, files = list_parquet(a.corpus, recursive=a.recursive)
    n_listed = len(files)
    files = io_tune.filter_files(files, a.include, a.exclude)
    if not files:
        raise SystemExit(f"no files left after include={a.include!r} exclude={a.exclude!r}")
    itype = io_tune.instance_type()
    line = io_tune.LINE_RATE_GBPS.get(itype or "")
    line_rate = a.line_gbps or line or io_tune.LINE_RATE_GBPS[io_tune.DEFAULT_NODE]
    most = max([t["prefetch"] for t in io_settings] + floor_files)
    # nova-bf's io_workers at each point it is swept at
    nb_workers = (sorted({io_tune.novabf_point(t)["readers"] for t in io_settings})
                  if a.novabf_points != "none" and a.novabf_search_config else [])
    n_avail = len(files)   # after include / exclude
    files, files_rule = io_tune.pick_files(
        files, a.max_files, a.min_pass_s, line_rate,
        io_tune.min_pick(most, a.steady_min_waves, a.steady_min_files, split=True,
                         novabf=max(nb_workers, default=None)),
        a.min_files)
    native_url(fs, files[0].path)  # local or plain s3:// only (refused otherwise)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(32) as ex:
        footers = dict(zip((r.path for r in files),
                           ex.map(lambda r: read_footer(fs, r.path, a.column), files)))
    f0 = footers[files[0].path]
    if not f0.dim:
        raise SystemExit(f"{files[0].path}: column {a.column!r} is not a dense vector column "
                         f"({f0.value_type})")
    total = sum(footers[r.path].column_bytes for r in files)
    obj_total = sum(r.size for r in files)

    # the variants' filter work, untimed: filters, query rows, mask counts, filter-column
    # sizes. A variant that cannot run fails alone.
    t_setup = time.perf_counter()
    fcol_bytes, setups, failed_variants = {}, [], []
    for v in a.variant:
        try:
            setups.append(build_variant(v, a, fs, files, footers, fcol_bytes))
        except (SystemExit, Exception) as e:  # noqa: BLE001  e.g. gather on a per-query filter
            msg = str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
            failed_variants.append({"variant": v, "error": msg})
            print(f"variant {v}: FAILED before its sweep: {msg}", flush=True)
    nb_searches = []
    if a.novabf_points != "none":
        for search, cfg_path in a.novabf_search_config.items():
            try:
                flds = search_fields(a.filter_config, search)
                nb_searches.append({"search": search, "config": cfg_path, "fields": flds,
                                    "fbytes": field_bytes(fs, files, flds, fcol_bytes)})
            except (SystemExit, Exception) as e:  # noqa: BLE001
                msg = str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
                nb_searches.append({"search": search, "config": cfg_path, "fields": [],
                                    "fbytes": 0, "error": msg})
                print(f"nova-bf search {search}: FAILED before its sweep: {msg}", flush=True)
    setup_s = time.perf_counter() - t_setup

    settings = [(vs, cfg) for vs in setups
                for cfg in settings_for(io_settings, a.filter_threads, len(files))]
    rng.shuffle(settings)
    rng.shuffle(floor_files)
    nb_points = novabf_points(io_settings)
    nb_settings = [(nb["search"], cfg) for nb in nb_searches if "error" not in nb
                   for cfg in nb_points]
    rng.shuffle(nb_settings)

    # memory containment: one capped cgroup per setting, or a loud fallback
    cap = contain.default_cap(a.mem_margin)
    cont, why_not = contain.detect(cap)
    # each harness setting's (and floor setting's) files for a steady window, as it will run:
    # the reader split, read-ahead resolved from the variant's filter columns
    needs = {}
    for vs, t in settings:
        ahead = sources.resolve_read_ahead(f0, list(vs.job.fields))["on"]
        needs[f"{vs.variant}@{t['prefetch']}/{t['conc']}/{t['part_mib']}"] = (
            io_tune.setting_min_files(t, a.steady_min_waves, split=True, read_ahead=ahead))
    needs.update({f"floor {nf} in flight": (2 + a.steady_min_waves) * nf
                  for nf in ([] if a.no_floor else sorted(floor_files))})
    needs.update({f"nova-bf {w} io_workers": io_tune.novabf_min_files(w, a.steady_min_waves)
                  for w in sorted({io_tune.novabf_point(t)["readers"]
                                   for _, t in nb_settings})})
    warnings = io_tune.short_pass_warnings(len(files), a.steady_min_files, n_avail, needs,
                                           a.steady_min_waves)
    for w in warnings:
        print("WARNING: " + w, file=sys.stderr, flush=True)
    if cont is None:
        warnings.append(f"MEMORY CONTAINMENT UNAVAILABLE ({why_not}): settings run UNCAPPED, "
                        "guarded only by the filtered ring's coarse check (ring <= half of "
                        "MemAvailable); a setting that runs out of memory can take this tune or "
                        "the node's agents with it")
        print("WARNING: " + warnings[-1], file=sys.stderr, flush=True)
    # what an earlier tune whose driver died (e.g. SIGKILLed) left: its capped cgroups (with
    # any setting still running in them) and its ring segments
    cleaned = []
    if cont is not None:
        gone, errs = cont.sweep_stale()
        cleaned += [f"killed and removed a stale tune cgroup {p}" for p in gone]
        warnings += [f"stale tune cgroup: {e}" for e in errs]
    gone, left = sweep_dead_rings()
    cleaned += [f"removed a dead process's ring segment {p}" for p in gone]
    warnings += [f"a dead process's ring segment could not be removed: {p}" for p in left]
    for x in cleaned:
        print(x, flush=True)

    head = (f"filtered corpus {a.corpus}: {len(files)} files, {obj_total / 1e9:.2f} GB, column "
            f"{a.column!r} d={f0.dim}, {f0.num_rows} rows / {f0.num_row_groups} row group(s) in "
            f"the first file; footers {time.perf_counter() - t0:.1f} s; host {itype or '?'} "
            f"({os.cpu_count()} CPUs{f', NIC {line} GB/s' if line else ''}; "
            f"OMP_NUM_THREADS {os.environ.get('OMP_NUM_THREADS', 'unset')})")
    head += (f"\n  selected {len(files)} of {n_listed} listed files (include={a.include!r} "
             f"exclude={a.exclude!r}; {files_rule})"
             f"\n  filter config {a.filter_config}; query file {a.query_file}"
             + (f"; first {a.nq} selected queries" if a.nq else "")
             + f"; variant setup {setup_s:.1f} s (untimed)")
    for vs in setups:
        head += (f"\n  variant {vs.variant} ({vs.variant.work}): "
                 f"{'per-query' if vs.per_query else 'static'} filter on "
                 f"{', '.join(sorted(vs.job.fields))}"
                 + (f", {vs.n_queries} queries" if vs.n_queries is not None else "")
                 + f", at most {vs.n_masks} mask(s) a file; filter columns "
                 f"{vs.filter_col_bytes / 1e9:.3f} GB compressed over the files")
    for f in failed_variants:
        head += f"\n  variant {f['variant']}: FAILED: {f['error']}"
    for nb in nb_searches:
        head += (f"\n  nova-bf search {nb['search']}: config {nb['config']}"
                 + (f"; FAILED: {nb['error']}" if "error" in nb else
                    f"; filter fields {', '.join(nb['fields']) or '(none)'}"))
    head += ("\n  memory: " + (cont.describe() if cont is not None else
                               f"NOT CONTAINED ({why_not})"))
    head += (f"\n  read knobs: {sources.READ_AHEAD_ENV}="
             f"{os.environ.get(sources.READ_AHEAD_ENV, '') or 'auto'} (resolved per variant from "
             f"its filter columns; each row's read_ahead), filter-column overlap "
             f"{sources.native_overlap_setting()} (auto follows read-ahead; each row's "
             f"rust_fetch_overlap); steady window: at least "
             f"{a.steady_min_waves} wave(s)")
    head += (f"\n  order: seed {a.seed}; floor files in flight {floor_files}; settings "
             + ", ".join(f"{vs.variant}@{t['prefetch']}/{t['conc']}/{t['part_mib']}/"
                         f"t{t['filter_threads']}" for vs, t in settings)
             + ("; nova-bf " + ", ".join(f"{s}@{io_tune.novabf_point(t)['readers']}/{t['conc']}/"
                                         f"{t['part_mib']}" for s, t in nb_settings)
                if nb_settings else ""))
    fmax = max([vs.filter_col_bytes for vs in setups]
               + [nb["fbytes"] for nb in nb_searches], default=0)
    plan = plan_lines(settings, nb_settings, files, total, fmax, a, line_rate)
    head += "\n  " + "\n  ".join(plan)
    print(head, flush=True)

    # a driver leaving early (an exception, Ctrl-C, SIGTERM) kills and removes the setting
    # cgroups it made; a SIGKILLed one is cleaned by the next tune's sweep above
    old_term = signal.signal(signal.SIGTERM, _exit_on_sigterm)
    try:
        floor_rows = []
        if not a.no_floor:
            print("network ceiling (whole-object downloads, no decode):", flush=True)
            floor_rows = io_tune.floor(files, fs, floor_files, max(t["conc"] for t in io_settings),
                                       max(t["part_mib"] for t in io_settings), a.passes, iface,
                                       a.region, a.mem_margin, a.steady_min_waves)
            _write_csv(os.path.join(a.out, "floor.csv"), floor_rows)

        print("filtered reader pipeline (fetch + decode + filter columns + filter evaluation + "
              "masks into the ring, consumer does nothing; one process per setting):", flush=True)
        sweep_rows = []
        t_sweep = time.perf_counter()
        for i, (vs, cfg) in enumerate(settings):
            sweep_rows += run_setting(cfg, vs, a, fs, files, footers, iface, cont)
            _write_csv(os.path.join(a.out, "sweep.csv"), sweep_rows)   # rewritten each step
            if i == 0 and len(settings) + len(nb_settings) > 1:
                el = time.perf_counter() - t_sweep
                print(f"PROJECTION: the first setting took {el:.0f} s; the remaining "
                      f"{len(settings) - 1} harness + {len(nb_settings)} nova-bf settings at that "
                      f"pace: ~{el * (len(settings) - 1 + len(nb_settings)) / 60:.0f} min more "
                      "(rough: settings differ)", flush=True)

        nb_rows = []
        if nb_settings:
            print("nova-bf's own reader per search (read_corpus over the search's config: vectors "
                  "and filter fields, no filter evaluation; one process per io setting):", flush=True)
            by_search = {nb["search"]: nb for nb in nb_searches}
            for search, cfg in nb_settings:
                nb = by_search[search]
                nb_rows += run_novabf(search, nb["config"], nb["fields"], nb["fbytes"], [cfg], a,
                                      files, footers, iface, cont,
                                      os.path.join(a.out, f"novabf_{search}"))
                _write_csv(os.path.join(a.out, "sweep.csv"), sweep_rows + nb_rows)

    finally:
        signal.signal(signal.SIGTERM, old_term)
        if cont is not None:
            for e in cont.kill_all():
                print(f"WARNING: {e}", file=sys.stderr, flush=True)

    need_src = None
    gpu_rate = a.gpu_rate
    if a.gpu_rate_from:
        gpu_rate, need_src = io_tune.gpu_rate_from(a.gpu_rate_from), a.gpu_rate_from
    need = gpu_rate * (1 + a.headroom) if gpu_rate else None
    ftable = io_tune.summarise(floor_rows, ["files_in_flight", "conc", "part_mib"])
    ceiling, ceiling_pass = io_tune.ceiling_of(ftable), io_tune.ceiling_pass_of(ftable)
    _, mem_total = io_tune.mem_used_gb()
    mem_cap = mem_total * (1 - a.mem_margin) if mem_total else None
    results, all_tables = [], []
    for vs in setups:
        rows = [r for r in sweep_rows if r["variant"] == str(vs.variant)]
        table = summarise(rows)
        all_tables += table
        rec, target, basis = recommend(table, need, a.within, ceiling, mem_cap, a.passes)
        close = (io_tune.close_calls(table, target, a.close_band, mem_cap, a.passes)
                 if rec and basis != "gpu" else [])
        results.append({"vs": vs, "rows": rows, "table": table, "rec": rec, "target": target,
                        "basis": basis, "close": close})
        if any(t["mask_overflows"] for t in table):
            warnings.append(f"{vs.variant}: masks overflowed the ring slot (sent in the reply): "
                            "the slot's mask room is short, see sweep.csv mask_overflows")
        if any(r.get("oom") for r in rows):
            warnings.append(f"{vs.variant}: {sum(1 for r in rows if r.get('oom'))} setting(s) "
                            "ran out of memory at the cap (recorded, not recommended)")
    for nb in nb_searches:
        rows = [r for r in nb_rows if r.get("search") == nb["search"]]
        table = novabf_table(rows, ceiling, a.within)
        all_tables += table
        rec, target, basis = io_tune.recommend(table, need, a.within, ceiling, mem_cap, a.passes)
        # as the harness variants: no close calls against a GPU-rate bar
        close = (io_tune.close_calls(table, target, a.close_band, mem_cap, a.passes)
                 if rec and basis != "gpu" else [])
        nb.update(rows=rows, table=table, rec=rec, target=target, basis=basis, close=close)
    warnings += io_tune.floor_warnings(a.no_floor, floor_rows, ceiling, all_tables)
    warnings += (io_tune.steady_warnings(floor_rows, "floor pass(es)")
                 + io_tune.steady_warnings(sweep_rows + nb_rows)
                 + io_tune.nic_warnings(floor_rows, "floor pass(es)")
                 + io_tune.nic_warnings(sweep_rows + nb_rows))

    lines = [head, ""] + [f"WARNING: {w}" for w in warnings] + ([""] if warnings else [])
    if ftable:
        lines.append("network ceiling (whole objects, no decode; MB/s by files in flight, "
                     "steady-window median [min, max] over the passes; whole pass beside):")
        lines += [f"  {t['files_in_flight']:>4} files: {io_tune._mbs(t)}"
                  + (f"; whole pass {1000 * t['GBps_pass']:.0f}"
                     if t.get("GBps") is not None and t.get("GBps_pass") is not None else "")
                  for t in sorted(ftable, key=lambda t: t["files_in_flight"])]
        lines.append("  ceiling = the best steady median: "
                     + (f"{1000 * ceiling:.0f} MB/s" if ceiling is not None else "none")
                     + (f" (whole-pass ceiling {1000 * ceiling_pass:.0f} MB/s)"
                        if ceiling_pass is not None else ""))
        lines.append("")
    for res in results:
        vs, table, rec, target, basis = (res["vs"], res["table"], res["rec"], res["target"],
                                         res["basis"])
        lines.append(f"== variant {vs.variant} ({vs.variant.work}; MB/s = vector + filter column "
                     "bytes downloaded per second; threads = DuckDB threads per reader, a = the "
                     "harness default; dl/procs = concurrent downloads / reader processes):")
        lines += format_table(table, ceiling, len(files), mem_cap,
                              target if rec and basis != "gpu" else None, a.close_band, a.passes)
        lines.append("per-file phase seconds (median over the passes; vec = vector column, "
                     "fcol = filter columns):")
        lines += phase_lines(table)
        lines += failed_lines(res["rows"])
        if rec:
            if basis == "gpu":
                lines.append(f"GPU consumes {gpu_rate:.3f} GB/s"
                             f"{f' (from {need_src})' if need_src else ''}; target with "
                             f"{a.headroom:.0%} headroom {need:.3f} GB/s; verdict: "
                             + ("SUSTAINED" if rec["GBps"] >= need else "NOT SUSTAINED"))
            else:
                of = ("the network ceiling (it reads below the best setting)" if basis == "ceiling"
                      else "the best median" + ("" if ceiling else " (no network ceiling measured)"))
                lines.append(f"rule: the cheapest setting whose median is within {a.within:.0%} of "
                             f"{of}: bar {1000 * target:.0f} MB/s")
                if res["close"]:
                    lines.append(io_tune.close_call_head(a.close_band)
                                 + "; ".join(f"{t['prefetch']}/{t['conc']}/{t['part_mib']}/"
                                             f"t{t['filter_threads']} {1000 * t['GBps']:.0f}"
                                             for t in sorted(res["close"], key=cost)))
            lines += [f"RECOMMENDED ({vs.variant}): {rec['downloads']} downloads / "
                      f"{rec['readers']} reader processes, {rec['prefetch']} ring slots, "
                      f"{rec['conc']} GETs, {rec['part_mib']} MiB parts, {rec['filter_threads']} "
                      f"DuckDB threads per reader -> {1000 * rec['GBps']:.0f} MB/s "
                      f"({1000 * rec['vector_GBps']:.0f} of it vectors), "
                      f"{rec['files_per_s']:.2f} files/s, bound by {rec['bound']} "
                      f"({rec['ring_GB']:.1f} GB ring, peak {rec['mem_peak_GB']:.1f} GB used"
                      + (f", {rec['cg_peak_GiB']:.1f} GiB in its cgroup" if rec.get("cg_peak_GiB")
                         else "") + ")",
                      *knob_lines(rec, vs, a.range_scope)]
        else:
            lines.append(f"no recommendation for {vs.variant}")
        lines.append("")
    for f in failed_variants:
        lines += [f"== variant {f['variant']}: FAILED before its sweep: {f['error']}",
                  f"no recommendation for {f['variant']}", ""]
    for nb in nb_searches:
        if "error" in nb:
            lines += [f"== nova-bf, search {nb['search']}: FAILED before its sweep: "
                      f"{nb['error']}", f"no recommendation for nova-bf, search {nb['search']}",
                      ""]
            continue
        lines += novabf_report(nb, ceiling, a.within, mem_cap, results) + [""]
    if a.novabf_points != "none":
        for s in sorted({vs.variant.search for vs in setups} - set(a.novabf_search_config)):
            lines.append(f"nova-bf's own reader: not measured for search {s} (no "
                         "--novabf-search-config for it)")
    if mem_total:
        lines.append(f"memory: {mem_total:.0f} GB total; cap for a recommendation "
                     f"{mem_cap:.0f} GB ({a.mem_margin:.0%} kept free); 'mem peak' = system-wide "
                     "MemTotal-MemAvailable during the setting (readers, ring, this process); "
                     + (f"each setting capped at MemAvailable just before it less the margin "
                        f"({_gb(cont.cap):.1f} GiB at the start; each row's mem_cap_GiB; "
                        f"{cont.kind})"
                        if cont is not None else "settings NOT capped"))
    ffailed = [r for r in floor_rows if "error" in r]
    if ffailed:
        lines.append(f"{len(ffailed)} floor setting(s) failed, see floor.csv")
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    open(os.path.join(a.out, "summary.txt"), "w").write(txt + "\n")
    variants = []
    for res in results:
        vs = res["vs"]
        variants.append({
            "variant": str(vs.variant), "search": vs.variant.search, "mode": vs.variant.mode,
            "compact": vs.variant.compact, "skip": vs.variant.skip, "work": vs.variant.work,
            "filter_kind": "per_query" if vs.per_query else "static",
            "filter_fields": sorted(vs.job.fields), "n_queries": vs.n_queries,
            "n_masks": vs.n_masks, "filter_col_bytes": vs.filter_col_bytes,
            "sweep": res["table"], "recommended": res["rec"], "target_GBps": res["target"],
            "basis": res["basis"], "close_calls": res["close"],
            "oom": [r for r in res["rows"] if r.get("oom")]})
    for f in failed_variants:
        v = f["variant"]
        variants.append({"variant": str(v), "search": v.search, "mode": v.mode,
                         "compact": v.compact, "skip": v.skip, "work": v.work,
                         "recommended": None, "error": f["error"]})
    novabf = [{"search": nb["search"], "config": nb["config"], "fields": nb["fields"],
               "filter_col_bytes": nb["fbytes"], "error": nb.get("error"),
               "table": nb.get("table") or [], "recommended": nb.get("rec"),
               "target_GBps": nb.get("target"), "basis": nb.get("basis"),
               "close_calls": nb.get("close") or [],
               "failed": [r for r in nb.get("rows") or [] if "error" in r]}
              for nb in nb_searches]
    json.dump({"corpus": a.corpus, "modality": "filtered", "column": a.column,
               "filter_config": a.filter_config, "query_file": a.query_file, "nq": a.nq,
               "files": len(files), "bytes": obj_total, "vector_bytes": total,
               "instance": itype,
               "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "nic_GBps": line,
               "floor": ftable, "ceiling_GBps": ceiling, "ceiling_pass_GBps": ceiling_pass,
               "steady_min_waves": a.steady_min_waves,
               "steady_min_files": a.steady_min_files,
               "gpu_rate_GBps": gpu_rate,
               "within": a.within, "close_band": a.close_band, "variants": variants, "novabf_searches": novabf,
               "warnings": warnings, "plan": plan,
               "containment": ({"kind": cont.kind, "cap_bytes_at_start": cont.cap} if cont is not None
                               else {"kind": None, "why_not": why_not}),
               "seed": a.seed, "floor_order": floor_files,
               "sweep_order": [[str(vs.variant), t["prefetch"], t["conc"], t["part_mib"],
                                t["filter_threads"]] for vs, t in settings],
               "novabf_order": [[s, io_tune.novabf_point(t)["readers"], t["conc"],
                                 t["part_mib"]] for s, t in nb_settings],
               "files_rule": files_rule, "line_rate_GBps": line_rate, "passes": a.passes,
               "filter_threads_grid": a.filter_threads,
               "args": {k: (str(v) if k == "variant" else v) for k, v in vars(a).items()}},
              open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    return 0


def _write_csv(path, rows):
    """io_tune.write_rows: the CSV, and the passes' receipts beside it."""
    io_tune.write_rows(path, rows)


if __name__ == "__main__":
    sys.exit(main())
