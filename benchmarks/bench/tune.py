"""Measure and recommend experiment I/O settings without modifying configs.

bench tune EXPERIMENT.yaml [--max-files N] [--rounds N] [--within F] [--seed N]
                           [--out DIR] [--dry-run] [--set KEY=VALUE ...]
                           [-- IO_TUNE_ARGS]

Dense, sparse, and multivector experiments:
- Measure the network ceiling without decoding.
- Sweep the harness's download, decode, and shared-memory pipeline.
- Measure nova-bf's reader separately to avoid resource contention.

The default sweep varies files in flight (4/8/16/32, 2/4 for multivector)
and concurrent GETs (512/1024), using 16 MiB parts. Existing experiment
settings are included. Arguments after `--` override the sweep grid.

Filtered experiments:
- Sweep files in flight (4/8/16) and DuckDB threads per reader
  (auto/2, auto, auto*2) for each filter-work variant.
- Measure downloads, decoding, filter evaluation, compaction, and
  mask publication.
- Tune nova-bf's reader separately for each search, excluding filter
  evaluation.
- Report per-stage timings, bottlenecks, and memory failures.

Settings run in seeded random order with three timed passes by default.
The automatic file count accommodates at least (2 + W) waves at the
largest pipeline concurrency, including fill and drain (W = 3 by default;
override with `-- --steady-min-waves W`). Explicit --max-files values
are honored, but settings without a valid steady window are excluded
from rankings and flagged before execution.

Recommend the lowest-concurrency setting within `--within` (default 3%)
of achievable median throughput, bounded by the network ceiling for
unfiltered reads. Flag close calls using measured pass variability or
`-- --close-band` (default 10%) for single-pass screens. Refine these
settings with three passes.

Measure nova-bf at the recommended setting by default.
`-- --novabf-points all` tests every setting; `none` disables it.

Apply the experiment's io.read_ahead setting (default auto) and automatic
column overlap to all readers, matching `bench run` and overriding
environment variables and nova-bf's config. io.rust_fetch_multivector
(default on) reaches all readers the same way, as
NOVA_BF_RUST_FETCH_MULTIVECTOR.

Outputs are saved to results/tune/<exp>/<UTC>_<sha>/.
Recommendations are printed as `io:` overrides for unfiltered experiments
and `per_search:` overrides for filtered experiments.
Confirm recommendations with a short benchmark run.

Remote execution:
    bench launch EXPERIMENT --job tune --tune-args="..."
"""

from __future__ import annotations

import datetime
import json
import os
import shlex
import subprocess
import sys

from bench import experiment as experiment_mod

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # benchmarks
RESULTS = os.path.join(CB, "results")
# the default grid; the experiment's own io point is added to it
IOTUNE_PREFETCH = (4, 8, 16, 32)
# Files in flight per modality where the default grid does not fit. A decoded PubMed multivector
# file is several GB, and each file in flight holds its ring slot plus, in its reader, the
# fetched chunks and pyarrow's decoded table: 16 or 32 in flight would not fit in a g5.8xlarge's
# 128 GB, and 8 is marginal (two ring slots plus a reader's transient memory per file), so the
# grid stops at 4 (the experiment's own point, and any `-- --prefetch` given, still run). io_tune
# also refuses, as an error row, a setting whose ring plus reader memory exceeds what is free.
# Filtered: each file in flight also runs a DuckDB filter in its reader, and the threads grid
# multiplies the settings, so the grid stops at 16.
IOTUNE_PREFETCH_BY_MODALITY = {"multivector": (2, 4), "filtered": (4, 8, 16)}
IOTUNE_CONC = (512, 1024)
IOTUNE_PART_MIB = (16,)
TUNE_PASSES_DEFAULT = 3       # timed passes per setting, floor included; the median counts
MIN_PASS_S = 20               # default file count: a pass lasts at least this long at line rate
WITHIN_DEFAULT = 0.03         # "within a few percent" of the ceiling (or of the best)
# the modalities the I/O tune refuses, why, and the io sweep to run instead (none today)
IO_TUNE_REFUSED: dict[str, str] = {}
IO_TUNE_WHY: dict[str, str] = {}
# filtered: DuckDB threads per reader swept at each files in flight, relative to `auto` = the
# harness default (the usable CPUs split across the concurrent downloads), resolved per setting
# by io_tune_filtered; and the GETs / part size used.
FILTER_THREADS_GRID = ("auto/2", "auto", "auto*2")
FILTERED_CONC = max(IOTUNE_CONC)
FILTERED_PART_MIB = IOTUNE_PART_MIB[0]


def _utc():
    return datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")


def refusal(exp: dict) -> str | None:
    """Why `bench tune` will not tune this experiment, or None."""
    m = exp["modality"]
    if m in IO_TUNE_REFUSED:
        return (f"{m} I/O is not tuned here ({IO_TUNE_WHY[m]}): sweep the `io:` keys on the leg "
                f"runner instead ({IO_TUNE_REFUSED[m]}), then set `io:` by hand")
    ph = [p for p in experiment_mod.placeholders(exp) if not p.startswith("io.")]
    if ph:
        return "placeholder value(s) (TODO) other than io: " + "; ".join(ph)
    return None


def corpus_url(exp: dict) -> str:
    """The corpus as the harness legs read it (leg.harness_args' --corpus)."""
    from bench import leg
    return leg.corpus_url(exp["corpus"])


def _own_point(exp: dict) -> tuple | None:
    """The experiment's own (files_in_flight, gets, part_mib[, window_per_reader]), the window
    only when it is not 1; None while any is a TODO."""
    io = exp.get("io") or {}
    w = io.get("window_per_reader", 1)
    v = (io.get("files_in_flight"), io.get("gets"), io.get("part_mib"), w)
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        return None
    return v if w != 1 else v[:3]


def grid_args(exp: dict) -> list[str]:
    """io_tune's default grid flags for the experiment's modality. Filtered: files in flight x
    DuckDB threads, GETs and part size fixed (filtered_io)."""
    pf = IOTUNE_PREFETCH_BY_MODALITY.get(exp["modality"], IOTUNE_PREFETCH)
    if exp["modality"] == "filtered":
        conc, part = filtered_io(exp)
        return (["--prefetch", *map(str, pf), "--conc", str(conc), "--part-mib", str(part),
                 "--filter-threads", *map(str, FILTER_THREADS_GRID)])
    return (["--prefetch", *map(str, pf), "--conc", *map(str, IOTUNE_CONC),
             "--part-mib", *map(str, IOTUNE_PART_MIB)])


def filtered_io(exp: dict) -> tuple[int, int]:
    """The GETs and part size a filtered tune holds fixed: the experiment's io values, each
    FILTERED_CONC / FILTERED_PART_MIB while it is a TODO."""
    io = exp.get("io") or {}

    def num(x, default):
        return x if isinstance(x, int) and not isinstance(x, bool) else default
    return num(io.get("gets"), FILTERED_CONC), num(io.get("part_mib"), FILTERED_PART_MIB)


def filter_variants(exp: dict) -> dict[str, list[str]]:
    """The reader filter-work variants of a filtered experiment's harness systems, as
    io_tune_filtered's `--variant` (SEARCH:MODE[:union:SKIP]), each with the systems that run it
    (system@search). The search is the leg's --filter-search; the work is the system's
    filter_mode, its union compaction and, for union only, its filter_skip (which decides the
    queries whose masks the union keeps). nova-bf is left out: it evaluates filters in its
    scan, not in its readers."""
    out: dict[str, list[str]] = {}
    for s in exp["searches"]:
        for name in s["systems"]:
            sysr = exp["systems"][name]
            if sysr.get("kind") == "novabf":
                continue
            kn = sysr.get("knobs") or {}
            mode = kn.get("filter_mode")
            if mode is None:
                continue
            v = f"{s['filter_search']}:{mode}"
            if mode == "bitmap" and kn.get("filter_compact", "none") == "union":
                v += f":union:{kn.get('filter_skip', 'queries')}"
            out.setdefault(v, []).append(f"{name}@{s['name']}")
    return out


def point_args(exp: dict) -> list[str]:
    """The experiment's own io point as an io_tune `--point` (kept whatever grid is given)."""
    own = _own_point(exp)
    return ["--point", *map(str, own)] if own else []


def extra_slots(exp: dict) -> int:
    """The ring slots a GPU leg holds beyond files in flight + 1: one per overlapped copy
    direction of the experiment's `copies:`."""
    c = exp.get("copies") or {}
    return int(bool(c.get("h2d_overlap"))) + int(bool(c.get("d2h_overlap")))


def novabf_system(exp: dict) -> str | None:
    """The experiment's first nova-bf system, or None."""
    return next((n for n, s in exp["systems"].items() if s.get("kind") == "novabf"), None)


def novabf_search_configs(exp: dict, out: str, write: bool = True) -> tuple[str, dict, dict] | None:
    """Filtered: (system, {filter_search: config path}, environment) for nova-bf's own read
    pass: per search, the config its leg runs (that one search, the experiment's corpus;
    <out>/configs/novabf_tune_<search>.yaml, written unless `write` is False) and the
    ${NOVABF_*} its leg sets but for the io ones, which io_tune sets per setting. None without
    a nova-bf system."""
    from bench import leg
    name = novabf_system(exp)
    if name is None:
        return None
    sysr = exp["systems"][name]
    cfgs = {}
    for s in exp["searches"]:
        if name not in s["systems"] or s["filter_search"] in cfgs:
            continue
        tg = f"novabf_tune_{s['filter_search']}"
        cfgs[s["filter_search"]] = (
            leg.novabf_config(exp, s, sysr, out, tg, os.path.join(out, "novabf_out")) if write
            else os.path.join(out, "configs", f"{tg}.yaml"))
    text = open(sysr["knobs"]["config"]).read()
    env = leg.novabf_config_env(exp, sysr["knobs"], None, text)
    if "${NOVABF_OUT" in text:
        env["NOVABF_OUT"] = os.path.join(out, "novabf_out")
    return name, cfgs, env


def filtered_args(exp: dict, out: str, write: bool, nb: tuple | None,
                  only_given: bool = False) -> list[str]:
    """io_tune_filtered's filter flags: the filter config the harness legs get (written to
    <out>/configs/filter.yaml unless `write` is False), the query file and --nq, one --variant per
    reader filter-work variant (none with `only_given`: the `--variant`s after `--` choose),
    nova-bf's config per search."""
    from bench import leg
    fpath = (leg.filter_config_path(exp, out) if write
             else os.path.join(out, "configs", "filter.yaml"))
    q = exp["queries"]
    a = ["--filter-config", fpath, "--query-file", leg._x(q["path"])]
    if q.get("nq") is not None:
        a += ["--nq", str(q["nq"])]
    if not only_given:
        for v in filter_variants(exp):
            a += ["--variant", v]
    for search, cfg in (nb[1] if nb else {}).items():
        a += ["--novabf-search-config", f"{search}={cfg}"]
    return a


def io_tune_module(exp: dict) -> str:
    """The io_tune module the experiment's modality runs."""
    return "bench.data.io_tune_filtered" if exp["modality"] == "filtered" else "bench.data.io_tune"


def novabf_tune_config(exp: dict, out: str, write: bool = True) -> tuple[str, str, dict] | None:
    """(system, config path, environment) io_tune times nova-bf's own reader with: the config
    the system's leg runs (a `params` knob merged into <out>/configs/novabf_tune.yaml, as
    leg.novabf_config writes it; with `write` False the config file the leg starts from) and the
    ${NOVABF_*} values its leg sets, but for the io ones (no io given here), which io_tune sets
    per setting. None without a nova-bf system."""
    from bench import leg
    name = novabf_system(exp)
    if name is None:
        return None
    sysr = exp["systems"][name]
    cfg = (leg.novabf_config(exp, None, sysr, out, "novabf_tune", os.path.join(out, "novabf_out"))
           if write else sysr["knobs"]["config"])
    text = open(cfg).read()
    env = leg.novabf_config_env(exp, sysr["knobs"], None, text)
    if "${NOVABF_OUT" in text:
        env["NOVABF_OUT"] = os.path.join(out, "novabf_out")   # read_corpus writes nothing
    return name, cfg, env


def io_tune_argv(exp: dict, out: str, max_files: int | None, passes: int, within: float,
                 extra: list[str], seed: int | None = None,
                 novabf_config: str | None = None, filtered: list[str] | None = None,
                 min_files: int | None = None) -> list[str]:
    """The io_tune argv. `extra` (after `--`) comes last, so its flags override the defaults
    here (a `--prefetch` there replaces the grid's); the experiment's own point stays.
    `filtered`: io_tune_filtered's filter flags (filtered_args), in place of --modality.
    Files: `max_files` exactly; else at least `min_files` (io_tune raises it to what the
    largest setting's steady window needs); else a pass of MIN_PASS_S."""
    c, io = exp["corpus"], exp.get("io") or {}
    a = [corpus_url(exp), "--column", c["column"]]
    a += filtered if filtered is not None else ["--modality", exp["modality"]]
    if c.get("recursive"):
        a.append("--recursive")
    a += (["--max-files", str(max_files)] if max_files else
          ["--min-files", str(min_files)] if min_files else ["--min-pass-s", str(MIN_PASS_S)])
    a += ["--out", out, "--passes", str(passes),
          "--within", str(within), "--range-scope", io.get("range_scope") or "total",
          "--extra-slots", str(extra_slots(exp))]
    if seed is not None:
        a += ["--seed", str(seed)]
    if novabf_config:
        a += ["--novabf-config", novabf_config]
    return a + grid_args(exp) + point_args(exp) + list(extra)


def own_io_systems(exp: dict) -> list[str]:
    """The systems with an `io:` of their own, which overrides the shared one."""
    return [n for n, s in exp["systems"].items() if s.get("io")]


def exp_file(exp: dict) -> str:
    """The experiment file as recorded: relative to the benchmarks dir when inside it, else its
    absolute path (masked like every recorded path)."""
    f = os.path.abspath(exp["_file"])
    if os.path.commonpath([f, CB]) == CB:
        return os.path.relpath(f, CB)
    return _scrub(f)


def yaml_change(exp: dict, rec: dict, chosen_from: str) -> str:
    """The `io:` change to apply by hand for the recommendation: its readers as
    files_in_flight (nova-bf's io_workers), its ring slots as window_per_reader x readers (the
    harness systems' --prefetch; nova-bf's own window is always 2 x io_workers). A setting whose
    slots are not a whole multiple of its readers has no `io:` form: said so, no change given.
    The block replaces the whole `io:`, so every other key the experiment's `io:` sets (such as
    read_ahead, which the tune ran with) is carried over unchanged."""
    from bench.data import io_tune
    io = exp.get("io") or {}
    kn = io_tune.experiment_knobs(rec)
    if kn["window_per_reader"] is None:
        return (f"YAML change ({exp_file(exp)}): none. The recommended setting ({kn['slots']} ring "
                f"slots over {kn['files_in_flight']} readers) is NOT EXPRESSIBLE as `io:`: "
                "io.window_per_reader must be a whole number of slots per reader. Pick an "
                "expressible setting from the table, or set the harness systems' own "
                f"`prefetch: {kn['slots']}` / `workers: {kn['files_in_flight']}` knobs by hand "
                "(these shadow io sweeps of files_in_flight).")
    v = {"files_in_flight": kn["files_in_flight"], "gets": rec["conc"], "part_mib": rec["part_mib"],
         "read_mode": io.get("read_mode") or "native", "range_scope": io.get("range_scope") or "total",
         "window_per_reader": kn["window_per_reader"]}
    v.update({k: x for k, x in io.items() if k not in v and k != "chosen_from" and x is not None})
    v["chosen_from"] = chosen_from
    flow = ", ".join(f"{k}: {_yaml_scalar(x)}" for k, x in v.items())
    lines = [f"YAML change ({exp_file(exp)}, apply by hand and record why):",
             f"  io: {{{flow}}}",
             "  (the shared I/O of every system; confirm with a short `bench run --set io....` "
             "per system)",
             f"  (files_in_flight = concurrent downloads = nova-bf io_workers, one reader process "
             f"each, two with read-ahead; the harness systems' ring holds window_per_reader x "
             f"files_in_flight = {kn['slots']} files (--prefetch), at least 2 x files_in_flight "
             "with read-ahead; nova-bf's own window is always 2 x io_workers)"]
    own = own_io_systems(exp)
    if own:
        lines.append(f"  NOTE: {', '.join(own)} set their own `io:`, which overrides this one")
    return "\n".join(lines)


def _yaml_scalar(x) -> str:
    """A value as a YAML flow mapping writes it: the strings YAML would read as a boolean
    (a bare on / off) quoted."""
    if isinstance(x, str) and x.lower() in ("on", "off", "yes", "no", "true", "false", "y", "n"):
        return f'"{x}"'
    return str(x)


def _scrub(x):
    """A value as a recorded file keeps it: private paths in placeholder form, this machine's
    home directory as ~."""
    from bench import paths
    return paths.home_masked(paths.mask(x))


def _run_dir(root: str) -> str:
    from bench import runner
    d = base = os.path.join(root, f"{_utc()}_{runner.short_sha()}")
    n = 1
    while os.path.exists(d):
        n += 1
        d = f"{base}-{n}"
    return d


def read_ahead_env(exp: dict) -> dict:
    """The read knobs as `bench run` sets them in every leg (leg.read_ahead_env: the
    experiment's io.read_ahead, auto when unset, the filter columns' overlap auto, and
    io.rust_fetch_multivector, on when unset). The
    io_tune child, its harness readers and the nova-bf reader it starts all inherit them, so
    every reader resolves them alike. A different value already in the environment is
    overridden, with a note (an equivalent spelling, such as `true` for 1, is not)."""
    from bench import leg
    env = leg.read_ahead_env(exp, {})
    for k, v in env.items():
        now = os.environ.get(k, "").strip()
        if now and _knob_value(now) != _knob_value(v):
            print(f"bench tune: note: {k}={now} in the environment is overridden by the "
                  f"experiment ({k}={v})")
    return env


def _knob_value(v: str):
    """A read knob's value as the readers resolve it: True, False or "auto"."""
    v = v.strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v in ("1", "true", "yes", "on"):
        return True
    return False if v in ("0", "false", "no", "off") else v


def cmd_io(a, exp) -> int:
    """Run io_tune, record it, print the YAML change."""
    from bench import runner
    root = os.path.join(a.results, "tune", exp["name"])
    out = os.path.abspath(a.out) if a.out else _run_dir(root)
    rel = (f"tune/{exp['name']}/{os.path.basename(out)}" if not a.out
           else _scrub(out))
    passes = tune_passes(a, exp)
    # subset.files is a floor, not a cap: io_tune raises it to the files the largest
    # setting's steady window needs (an explicit --max-files is taken as given)
    max_files = a.max_files
    min_files = None if max_files else (exp.get("subset") or {}).get("files")
    is_filtered = exp["modality"] == "filtered"
    if is_filtered:
        why = filtered_args_problem(exp, a.io_tune_args)
        if why:
            print(f"bench tune: {why}", file=sys.stderr)
            return 2
        nbc = novabf_search_configs(exp, out, write=not a.dry_run)
        argv = io_tune_argv(exp, out, max_files, passes, a.within, a.io_tune_args, a.seed,
                            filtered=filtered_args(exp, out, not a.dry_run, nbc,
                                                   bool(given_variants(a.io_tune_args))),
                            min_files=min_files)
    else:
        nbc = novabf_tune_config(exp, out, write=not a.dry_run)
        argv = io_tune_argv(exp, out, max_files, passes, a.within, a.io_tune_args, a.seed,
                            nbc[1] if nbc else None, min_files=min_files)
    cmd = [sys.executable, "-m", io_tune_module(exp), *argv]
    if os.path.exists("/usr/bin/time"):
        cmd = ["/usr/bin/time", "-v", *cmd]   # peak memory and wall time in the log
    ra_env = read_ahead_env(exp)
    if a.dry_run:
        print("bench tune --dry-run: would run (cwd " + CB + "):\n  "
              + "".join(f"{k}={v} " for k, v in ra_env.items()) + shlex.join(cmd))
        if is_filtered:
            print("  " + filtered_size_line(argv))
        return 0
    os.makedirs(out, exist_ok=True)
    # what the tune ran on, like a run's manifest (commit, dirty, code / stack sha, node, data
    # listing), and the resolved experiment, before io_tune starts
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(_scrub(runner.manifest(
            exp, out, ["bench", "tune", *a.argv], a.set, False,
            {"mode": "none (bench tune runs no env check; paper_run.sh's check_env.json covers "
                     "a launched job)"}, a.launch_id)), f, indent=1, sort_keys=True)
    with open(os.path.join(out, "experiment.json"), "w") as f:
        f.write(experiment_mod.dumps(_scrub(exp)))
    log = os.path.join(out, "tune.log")
    with open(log, "w") as f:
        # the legs' thread settings (OMP_NUM_THREADS = the experiment's threads)
        from bench import timing
        p = subprocess.Popen(cmd, cwd=CB, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, env={**os.environ, **timing.leg_env(exp),
                                             **(nbc[2] if nbc else {}), **ra_env})
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(_scrub(line))
        rc = p.wait()
    summ = os.path.join(out, "summary.json")
    s = json.load(open(summ)) if os.path.exists(summ) else {}
    rec = s.get("recommended")
    # io_tune's summaries name the corpus: kept in placeholder form, like every recorded file
    if s:
        with open(summ, "w") as f:
            json.dump(_scrub(s), f, indent=1, default=str)
    import glob
    # nova-bf's own output names files (filtered: one folder of logs per variant)
    for lg in glob.glob(os.path.join(out, "**", "novabf_*.log"), recursive=True):
        text = open(lg, errors="replace").read()
        open(lg, "w").write(_scrub(text))
    txt_path = os.path.join(out, "summary.txt")
    txt = _scrub(open(txt_path).read()) if os.path.exists(txt_path) else ""
    if txt:
        open(txt_path, "w").write(txt)
    if is_filtered:
        return _filtered_record(exp, out, rel, cmd, rc, s, txt, nbc, log, ra_env)
    change = yaml_change(exp, rec, rel) if rec else None
    with open(os.path.join(out, "tune.json"), "w") as f:
        json.dump(_scrub({"experiment": exp["name"], "modality": exp["modality"],
                          "experiment_file": exp_file(exp),
                          "cmd": cmd, "exit": rc, "recommended": rec, "basis": s.get("basis"),
                          "ceiling_GBps": s.get("ceiling_GBps"), "target_GBps": s.get("target_GBps"),
                          "within": s.get("within"), "table": s.get("sweep"),
                          "floor": s.get("floor"), "close_calls": s.get("close_calls"),
                          "seed": s.get("seed"), "sweep_order": s.get("sweep_order"),
                          "floor_order": s.get("floor_order"), "files_rule": s.get("files_rule"),
                          "passes": s.get("passes"), "warnings": s.get("warnings") or [],
                          "novabf_system": nbc[0] if nbc else None, "novabf": s.get("novabf"),
                          "yaml_change": change, "chosen_from": rel,
                          "read_ahead": (exp.get("io") or {}).get("read_ahead"),
                          "rust_fetch_multivector": (exp.get("io") or {}).get("rust_fetch_multivector") or "on",
                          "env_added": ra_env}),
                  f, indent=1, sort_keys=True)
    if rc != 0 or not rec:
        print(f"bench tune: io_tune exit {rc}, no recommendation ({log})", file=sys.stderr)
        return rc or 1
    with open(os.path.join(out, "tune.md"), "w") as f:
        f.write(f"# bench tune {exp['name']} ({exp['modality']}: read-only I/O tune, no GPU)\n\n"
                f"```\n{txt}```\n\n"
                f"```\n{change}\n```\n")
    print("\n" + change)
    def mbs(gbps):
        return "no steady window" if gbps is None else f"{1000 * gbps:.0f} MB/s"

    for t in ((s.get("novabf") or {}).get("table") or []):
        h = t.get("harness")
        pct = t.get("pct_of_harness")
        print(f"nova-bf ({nbc[0]}) own reader at io_workers {t['io_workers']} (window "
              f"{t['novabf_window']}), {t['conc']} GETs, {t['part_mib']} MiB: "
              f"{mbs(t.get('vector_GBps', t['GBps']))} (vectors)"
              + ((f" = {pct:.0%} of the harness's {mbs(h.get('vector_GBps', h['GBps']))} (vectors) "
                  if pct is not None else
                  f", harness {mbs(h.get('vector_GBps', h['GBps']))} (vectors, not compared) ")
                 + f"({t['prefetch']} ring slots, run just before it)" if h else "")
              + ("  BELOW THE HARNESS" if t.get("below") else "")
              + " (read alone: an upper bound of its read speed inside a search)")
    print(f"bench tune: results in {out} (no experiment file was edited)")
    return 0


def filtered_missing(t: dict) -> list[str]:
    """What a filtered tune left without a recommendation: each harness variant and each
    nova-bf search (in tune.json or io_tune_filtered's summary.json). One rule for bench tune's
    exit code and bench launch's verdict: a tune is complete only when every one has a pick."""
    out = [f"no recommendation for {v.get('variant')}" for v in t.get("variants") or []
           if not v.get("recommended")]
    out += [f"no recommendation for nova-bf, search {n.get('search')}"
            for n in t.get("novabf_searches") or [] if not n.get("recommended")]
    if not (t.get("variants") or t.get("novabf_searches")):
        out.append("no recommendation")
    return out


def _flow(d: dict) -> str:
    """A mapping as one YAML flow line."""
    return "{" + ", ".join(f"{k}: {_flow(v) if isinstance(v, dict) else v}"
                           for k, v in d.items()) + "}"


def filtered_io_override(exp: dict, rec: dict, kind: str) -> tuple[dict | None, str | None]:
    """A filtered pick as a per-search `io:` override, or (None, why it has none). Harness:
    io.files_in_flight = the concurrent downloads (min(prefetch, workers)); its reader split
    then runs files_in_flight + ceil(files_in_flight / 2) reader processes; window_per_reader x
    files_in_flight = the ring slots (--prefetch). nova-bf: io_workers, GETs, part size."""
    from bench.data import io_tune
    if kind == "novabf":
        return {"files_in_flight": rec["io_workers"], "gets": rec["conc"],
                "part_mib": rec["part_mib"]}, None
    kn = io_tune.experiment_knobs(rec)
    if kn["window_per_reader"] is None:
        return None, (f"NOT EXPRESSIBLE: {kn['slots']} ring slots over {kn['files_in_flight']} "
                      "downloads is not a whole io.window_per_reader")
    return {"files_in_flight": kn["files_in_flight"], "window_per_reader": kn["window_per_reader"],
            "gets": rec["conc"], "part_mib": rec["part_mib"]}, None


def filtered_yaml_change(exp: dict, variants: list[dict], novabf: list[dict],
                         chosen_from: str) -> str:
    """The changes to apply by hand for a filtered tune: each harness variant's pick on every
    system@search that runs that variant (filter_variants), and nova-bf's own pick per search,
    as each system's `per_search:` overrides (io + filter_threads; nova-bf: io only). The
    experiment's shared `io:` stays the default for anything not overridden."""
    sysmap = filter_variants(exp)
    nb_name = novabf_system(exp)
    lines = ["(filtered harness legs: io.files_in_flight is their concurrent downloads; their "
             "readers split each file's download from its filter, so they run files_in_flight + "
             "ceil(files_in_flight / 2) reader processes; window_per_reader x files_in_flight = "
             "the ring slots. nova-bf: io.files_in_flight = io_workers, its window always 2 x "
             "that)"]
    per: dict[str, dict[str, dict]] = {}
    notes = []
    for v in variants:
        rec = v.get("recommended")
        who = sysmap.get(v["variant"], [])
        if not rec:
            lines.append(f"variant {v['variant']}: no recommendation"
                         + (f" ({v['error']})" if v.get("error") else "")
                         + (f"; {', '.join(who)} keep their current settings" if who else ""))
            continue
        io, why = filtered_io_override(exp, rec, "harness")
        lines.append(f"variant {v['variant']} ({v['work']}): {rec['downloads']} downloads / "
                     f"{rec['readers']} reader processes, {rec['prefetch']} ring slots, "
                     f"{rec['conc']} GETs, {rec['part_mib']} MiB, filter_threads "
                     f"{rec['filter_threads']} -> " + (", ".join(who) if who else
                                                       "no system of the experiment runs it"))
        if why:
            lines.append(f"  {why}: pick an expressible setting from the table")
            continue
        for w in who:
            name, search = w.split("@", 1)
            per.setdefault(name, {})[search] = {"io": io, "filter_threads": rec["filter_threads"],
                                                "chosen_from": chosen_from}
            now = (exp["systems"][name].get("knobs") or {}).get("filter_threads")
            if now is not None:
                notes.append(f"systems.{name} sets filter_threads: {now} for every search; it "
                             f"was swept anyway, and the per-search value overrides it in {search}")
            pinned = [k for k in ("prefetch", "workers")
                      if k in (exp["systems"][name].get("knobs") or {})]
            if pinned:
                notes.append(f"systems.{name} sets {pinned}: drop them, or the per-search "
                             "io.files_in_flight is refused (they would override it)")
    for n in novabf:
        rec = n.get("recommended")
        if not rec:
            lines.append(f"nova-bf, filter search {n['search']}: no recommendation"
                         + (f" ({n['error']})" if n.get("error") else ""))
            continue
        # nova-bf is tuned per filter search; per_search is keyed by the experiment's search
        # names, so the pick goes to every search that uses this filter search
        names = [s["name"] for s in exp["searches"]
                 if nb_name in s["systems"] and s["filter_search"] == n["search"]]
        lines.append(f"nova-bf, filter search {n['search']}: io_workers {rec['io_workers']}, "
                     f"{rec['conc']} GETs, {rec['part_mib']} MiB -> "
                     + (", ".join(f"{nb_name}@{x}" for x in names) if names
                        else "no search of the experiment runs it"))
        if nb_name is not None:
            io, _ = filtered_io_override(exp, rec, "novabf")
            for x in names:
                per.setdefault(nb_name, {})[x] = {"io": io, "chosen_from": chosen_from}
    if per:
        lines.append(f"YAML change ({exp_file(exp)}, apply by hand and record why; merge into each "
                     "system's entry):")
        lines.append("  systems:")
        for name, by in per.items():
            lines.append(f"    {name}:")
            lines.append("      per_search:")
            for search, o in by.items():
                lines.append(f"        {search}: {_flow(o)}")
        lines.append("  (then confirm with a short sweep or `bench run` per system before the "
                     "paper run)")
    for x in notes:
        lines.append(f"NOTE: {x}")
    return "\n".join(lines)


def _filtered_record(exp, out, rel, cmd, rc, s, txt, nbc, log, ra_env=None) -> int:
    """tune.json / tune.md and the printed changes of a filtered tune (one pick per harness
    variant and per nova-bf search). Exit 0 only when io_tune_filtered exited 0 and every one
    has a pick (filtered_missing, the same rule as bench launch's verdict)."""
    variants = s.get("variants") or []
    novabf = s.get("novabf_searches") or []
    have = [v for v in variants if v.get("recommended")] + \
        [n for n in novabf if n.get("recommended")]
    change = filtered_yaml_change(exp, variants, novabf, rel) if have else None
    missing = filtered_missing(s) if s else ["no summary.json"]
    with open(os.path.join(out, "tune.json"), "w") as f:
        json.dump(_scrub({"experiment": exp["name"], "modality": exp["modality"],
                          "experiment_file": exp_file(exp), "cmd": cmd, "exit": rc,
                          "variants": variants, "novabf_searches": novabf,
                          "variant_systems": filter_variants(exp),
                          "ceiling_GBps": s.get("ceiling_GBps"), "within": s.get("within"),
                          "floor": s.get("floor"), "seed": s.get("seed"),
                          "sweep_order": s.get("sweep_order"), "floor_order": s.get("floor_order"),
                          "novabf_order": s.get("novabf_order"),
                          "files_rule": s.get("files_rule"), "passes": s.get("passes"),
                          "warnings": s.get("warnings") or [], "plan": s.get("plan"),
                          "containment": s.get("containment"),
                          "novabf_system": nbc[0] if nbc else None, "missing": missing,
                          "yaml_change": change, "chosen_from": rel,
                          "read_ahead": (exp.get("io") or {}).get("read_ahead"),
                          "rust_fetch_multivector": (exp.get("io") or {}).get("rust_fetch_multivector") or "on",
                          "env_added": ra_env or {}}),
                  f, indent=1, sort_keys=True)
    if change:
        with open(os.path.join(out, "tune.md"), "w") as f:
            f.write(f"# bench tune {exp['name']} ({exp['modality']}: read-only I/O tune with the "
                    "filtered readers' filter work, no GPU)\n\n"
                    f"```\n{txt}```\n\n```\n{change}\n```\n")
        print("\n" + change)
    if rc != 0 or missing:
        print(f"bench tune: io_tune exit {rc}; " + "; ".join(missing or ["complete"])
              + f" ({log})", file=sys.stderr)
        return rc or 1
    print(f"bench tune: results in {out} (no experiment file was edited)")
    return 0


def given_variants(extra: list[str]) -> list[str]:
    """The `--variant`s given after `--` (any spelling argparse takes: `--variant X`,
    `--variant=X`, an abbreviation)."""
    import contextlib
    import io as _io
    from bench.data import io_tune_filtered as F
    try:
        with contextlib.redirect_stderr(_io.StringIO()):
            ns, _ = F.build_parser().parse_known_args(["CORPUS", "--out", "OUT", *extra])
    except SystemExit:
        return []
    return list(ns.variant)


def filtered_args_problem(exp: dict, extra: list[str]) -> str | None:
    """Why a filtered tune's arguments after `--` cannot run, or None, checked before any node
    starts: io_tune_filtered's own parsing (with the variants and flags bench tune adds), a
    `--nq` other than queries.nq (the legs' --nq), a --variant whose search is not in the filter
    config or whose mode its filter refuses, a --novabf-search-config for another search or a
    missing file."""
    import contextlib
    import io as _io
    import tempfile
    from bench import leg
    from bench.data import io_tune_filtered as F
    from bench.data.filters import setup as filter_setup
    # nova-bf's per-search configs as bench tune adds them (not written here): an experiment
    # whose searches only nova-bf runs has no --variant and is still a tune
    try:
        nb = novabf_search_configs(exp, "OUT", write=False)
    except OSError:
        nb = None
    own = dict(nb[1]) if nb else {}
    argv = ["CORPUS", "--out", "OUT",
            *filtered_args(exp, "OUT", False, nb, bool(given_variants(extra))), *extra]
    err = _io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            t = F.parse(argv)
    except SystemExit:
        msg = err.getvalue().strip().splitlines()
        return "not valid io_tune_filtered flags: " + (msg[-1] if msg else "see --help")
    want = exp["queries"].get("nq") or 0
    if (t.nq or 0) != want:
        return (f"--nq {t.nq}: the tune takes --nq from queries.nq ({want or 'unset'}), as the "
                "legs do; set queries.nq instead")
    searches = {s["filter_search"] for s in exp["searches"]}
    for k, p in t.novabf_search_config.items():
        if k not in searches:
            return f"--novabf-search-config {k}=...: no search of the experiment filters by {k!r}"
        if p != own.get(k) and not os.path.isfile(p if os.path.isabs(p) else os.path.join(CB, p)):
            return f"--novabf-search-config {k}={p}: no such file (relative to {CB})"
    # a variant times a harness system's reader work, so its search must be one a harness
    # system of this experiment runs
    harness_runs = {s["filter_search"] for s in exp["searches"]
                    if any(exp["systems"][x].get("kind") != "novabf" for x in s["systems"])}
    for v in t.variant:
        if v.search not in harness_runs:
            return (f"--variant {v}: no harness system of this experiment runs filter search "
                    f"{v.search!r} (theirs: {sorted(harness_runs)})")
    try:
        text = leg.filter_config_text(exp)
    except Exception:  # noqa: BLE001  the filter config itself: the node's own error says it
        return None
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "filter.yaml")
        with open(path, "w") as f:
            f.write(text)
        for v in t.variant:
            try:
                fdict, cdates, _, _, _ = filter_setup.load(path, v.search)
                filter_setup.check_modes(fdict, cdates, v.mode, v.compact)
            except SystemExit as e:
                return f"--variant {v}: {e}"
    return None


def filtered_size_line(argv: list[str]) -> str:
    """The size of a filtered tune's grid from its argv (bench tune --dry-run): the settings
    per variant (an upper bound: thread tokens that resolve to the same count run once) and the
    nova-bf settings per search."""
    from bench.data import io_tune_filtered as F
    t = F.parse(argv)
    io_n = len(t.prefetch) * len(t.workers) * len(t.conc) * len(t.part_mib) + len(t.point)
    per_v = io_n * len(t.filter_threads)
    nb = io_n * len(t.novabf_search_config) if t.novabf_points != "none" else 0
    return (f"size: {len(t.variant)} variant(s) x up to {per_v} settings = up to "
            f"{len(t.variant) * per_v} harness settings, + up to {nb} nova-bf settings; each a "
            f"warm-up and {t.passes} pass(es) (the run prints a duration estimate at its start)")


def tune_passes(a, exp: dict) -> int:
    """Timed passes per setting: --rounds, else a `--set protocol.rounds=N` (what `bench launch
    --job tune --set` reaches), else the default."""
    if a.rounds:
        return a.rounds
    if any(x.split("=", 1)[0].strip() == "protocol.rounds" for x in a.set or []):
        return int(exp["protocol"]["rounds"])
    return TUNE_PASSES_DEFAULT


def build_parser():
    import argparse
    from bench import runner
    ap = argparse.ArgumentParser(prog="bench tune", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("--rounds", type=runner.positive_int, default=None,
                    help=f"timed passes per setting, floor included (default {TUNE_PASSES_DEFAULT}, "
                         "or --set protocol.rounds=N; the median counts)")
    ap.add_argument("--max-files", type=runner.positive_int, default=None,
                    help="tune on the first N corpus files, exactly (default: subset.files, "
                         "raised to the files the largest setting's steady window needs, else "
                         f"the fewest files whose pass lasts {MIN_PASS_S} s at the line rate, "
                         "at least that many too)")
    ap.add_argument("--within", type=float, default=WITHIN_DEFAULT,
                    help="bar = (1 - within) x min(network ceiling, best median) (default 0.03)")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed of the random setting order (default: a fresh one, recorded)")
    ap.add_argument("--out", default=None, help="output dir (default results/tune/<exp>/<run>)")
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true", help="print the io_tune command only")
    runner.add_launch_id(ap)
    return ap


def parse(argv: list[str]):
    """The parsed arguments; those after `--` (io_tune's) in `io_tune_args`. Exits 2 on a
    bad argument (argparse)."""
    argv = list(argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = build_parser()
    a = ap.parse_args(argv)
    if not 0 <= a.within < 1:
        ap.error(f"--within {a.within}: a fraction in [0, 1)")
    a.io_tune_args = extra
    a.argv = argv + (["--", *extra] if extra else [])
    return a


# flags `--tune-args` may not carry: the launch sets them itself (results, run id) or has its
# own checked form (--set); a dry run would launch a node that does nothing
LAUNCH_OWNED = {"--results": "the launch sets it", "--out": "the launch sets it",
                "--launch-id": "the launch sets it", "--dry-run": "use `bench launch --dry-run`",
                "--set": "use bench launch's own --set (checked against the experiment)"}
IO_TUNE_OWNED = {"--out": "bench tune sets it"}


def launch_args_refusal(exp_rel: str, args: list[str], exp: dict | None = None) -> str | None:
    """Why `bench launch --tune-args ARGS` is refused before any node starts, or None: a flag
    the launch owns, or flags that bench tune's parser, or io_tune's for the part after `--`
    rejects. A filtered experiment's part after `--` is checked as io_tune_filtered's, against
    the experiment (filtered_args_problem)."""
    import contextlib
    import io as _io
    extra = args[args.index("--") + 1:] if "--" in args else []
    filtered = exp is not None and exp["modality"] == "filtered"
    err = _io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            t = parse([exp_rel, *args])
            io = None
            if extra:
                if filtered:
                    from bench.data import io_tune_filtered as io_tune
                else:
                    from bench.data import io_tune
                io = io_tune.build_parser().parse_args(["CORPUS", "--out", "OUT", *extra])
    except SystemExit:
        msg = err.getvalue().strip().splitlines()
        return "not valid flags: " + (msg[-1] if msg else "see `bench tune --help`")
    # judged on the parsed values, so an abbreviation (argparse takes `--res` for --results)
    # is caught as well
    d = build_parser().parse_args([exp_rel])
    for f, owned in LAUNCH_OWNED.items():
        k = f[2:].replace("-", "_")
        if getattr(t, k) != getattr(d, k):
            return f"bench tune flag {f} is not allowed here: {owned}"
    if io is not None and io.out != "OUT":
        return f"io_tune flag --out is not allowed here: {IO_TUNE_OWNED['--out']}"
    if filtered:
        return filtered_args_problem(exp, extra)
    return None


# ---------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    """`bench tune` argument parsing; arguments after `--` go to io_tune."""
    from bench import runner
    a = parse(sys.argv[1:] if argv is None else argv)
    try:
        exp, _, _ = runner._prepare(a.experiment, a)
    except experiment_mod.ExperimentError as exc:
        print(f"bench tune: {exc}", file=sys.stderr)
        return 2
    why = refusal(exp)
    if why:
        print(f"bench tune: {why}", file=sys.stderr)
        return 2
    return cmd_io(a, exp)


if __name__ == "__main__":
    sys.exit(main())
