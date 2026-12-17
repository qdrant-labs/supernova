#!/usr/bin/env python3
"""Compare three separate nova-bf corpus passes against one shared pass.

Runs four configurations on FineWeb-100M: dense_100k, sparse_10k,
filtered_10k, and shared_all.

Run on the benchmark node with the paper environment active:
    python experiments/ablation/shared_search/run_ablation.py [--dry-run]

Each config runs in a fresh process with an untimed one-file warmup,
followed by a timed scan using LegClock (excluding output writes).
Before the first round, untimed runs compile and cache kernels.
Config order rotates each round.

Each run is checked for valid timing, successful execution, and native
text scanner usage where required. End-to-end timing and pruning counters
are read from the compute manifest. Failed or timed-out runs are recorded
and excluded from the summary.

Output: <res-root>/novabf_shared_ablation_<UTC>/
    run.json              experiment settings and environment
    configs/              exact configurations used
    logs/<tag>.log        per-run logs and resource usage
    legs/<tag>.clock.json timing records and result paths
    runs.jsonl            timings, validation results, and manifest counters

Run summarize.py on the output directory to compare results.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(HERE, "configs")   # the four configs
sys.path.insert(0, os.path.dirname(HERE))      # experiments/ablation: the shared helpers
from ablation_common import (ADAPTER, CB, PAPER_THP_DEFRAG, PATHS_FILE,  # noqa: E402
                             READ_AHEAD, WARMUP_FILES, check_parquet, foreign_env, judge_run,
                             load_configs, parse_timing, preflight, rotated, spawn, stray_runs,
                             thp_settings, timev_prefix, utc_stamp, with_region)
from ablation_common import read_paths as _read_paths  # noqa: E402

SECTION = "novabf_shared_ablation"

# round-1 order; each later round rotates it left by one more, as bench does
CONFIGS = ["dense_100k", "sparse_10k", "filtered_10k", "shared_all"]
SHARED = "shared_all"
SEPARATE = [c for c in CONFIGS if c != SHARED]
# the configs that run the per-query text filter, which needs nova-bf's native text scanner
TEXT_CONFIGS = ("filtered_10k", "shared_all")

# Per-run time limits (seconds): about 3x each config's expected process time on the node
# (README.md, "Expected duration"), so only a hung or badly degraded run reaches one. A run
# past its limit is killed and recorded as failed. The pre-round warmup runs read 2 files but
# compile every kernel first. `--timeout` overrides them all.
TIMEOUT_S = {"dense_100k": 3000, "sparse_10k": 900, "filtered_10k": 1200, "shared_all": 4200}
WARMUP_TIMEOUT_S = 1800

# where a sparse_fineweb stage ships the shared queries file (sparse column kept)
DEFAULT_QUERIES = os.path.join(CB, "data", "ms_marco_shared_queries_fp32.parquet")
QUERY_SETS = {"dense_sparse": 10000, "dense_only": 90000, "filtered_text": 5000,
              "structured": 5000}
QUERY_COLUMNS = ("query_id", "query_set", "dense_embedding", "sparse_embedding",
                 "keyword_phrase", "domain_slot_1", "ls_gte", "date_gte", "date_lt", "dump_set")


def read_paths() -> dict:
    """READ / WRITE for this ablation (see ablation_common.read_paths)."""
    return _read_paths(SECTION, PATHS_FILE)


def config_env(a, corpus: str, queries: str) -> dict:
    """The ${NOVABF_*} values every config reads (NOVABF_OUT is per run)."""
    return {"NOVABF_CORPUS": corpus, "NOVABF_QUERIES": queries,
            "NOVABF_IO_WORKERS": str(a.io_workers),
            "NOVABF_RUST_FETCH_CONC": str(a.gets),
            "NOVABF_RUST_FETCH_PART_MIB": str(a.part_mib)}


def run_env(a, cenv: dict, out: str, max_files: int) -> dict:
    """What a run's process gets on top of the job env: the same variables bench sets for a
    nova-bf leg (bench/leg.py plan, bench/timing.py leg_env, read_ahead_env)."""
    env = {"PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": str(a.threads),        # SkyPilot jobs default to 1
           "NOVA_BF_DEVICE": a.device,
           "NOVA_BF_IO_READ_AHEAD": READ_AHEAD[a.read_ahead],
           "NOVA_BF_RUST_FETCH_OVERLAP": "auto",
           "NOVA_BF_RUST_FETCH_MULTIVECTOR": "1",
           "NOVABF_WARMUP_FILES": str(a.warmup_files),
           **cenv, "NOVABF_OUT": out}
    if max_files > 0:
        env["NOVABF_MAX_FILES"] = str(max_files)
    return env


def validate_configs(cfg_dir: str, cenv: dict) -> list[str]:
    """Load every config with nova-bf's own loader and check the ablation's invariants: the
    corpus, queries and params blocks are identical, and every search of a separate config is
    the same spec as the same-named search in shared_all. Returns the problems found."""
    cfgs = load_configs({c: os.path.join(cfg_dir, f"{c}.yaml") for c in CONFIGS}, cenv)
    problems = []
    ref = cfgs[SHARED]
    for c in SEPARATE:
        for block in ("corpus", "queries", "params"):
            if getattr(cfgs[c], block) != getattr(ref, block):
                problems.append(f"{c}: `{block}` differs from {SHARED}'s")
    shared = {s.name: s for s in ref.searches}
    seen = []
    for c in SEPARATE:
        for s in cfgs[c].searches:
            seen.append(s.name)
            if s.name not in shared:
                problems.append(f"{c}: search {s.name!r} is not in {SHARED}")
            elif s != shared[s.name]:
                problems.append(f"{c}: search {s.name!r} differs from {SHARED}'s")
    if sorted(seen) != sorted(shared):
        problems.append(f"the separate configs' searches {sorted(seen)} are not exactly "
                        f"{SHARED}'s {sorted(shared)}")
    for c, cfg in cfgs.items():
        for s in cfg.searches:
            if s.rows is None:
                problems.append(f"{c}: search {s.name!r} has no `rows` selector")
    return problems


def check_queries(path: str, want_counts: bool = True) -> list[str]:
    """The queries file must be the shared MS MARCO file with BOTH vector columns (and, unless
    `counts` is off for a small local check, the full query sets)."""
    return check_parquet(path, QUERY_COLUMNS, "query_set", QUERY_SETS if want_counts else None,
                         "the filtered stage's copy drops sparse_embedding; this ablation "
                         "needs the full file")


def plan(a, cfg_dir: str, run_dir: str, cenv: dict, write: str) -> list[dict]:
    """Every run in order: the untimed warmup run, then rounds x rotated configs."""
    run_id = os.path.basename(run_dir).removeprefix("novabf_shared_ablation_")
    py = a.python
    runs = []

    def one(tag, cfg, kind, rnd, max_files):
        out = with_region(f"{write}/{run_id}/{tag}", a.region)
        argv = [py, ADAPTER, "compute", os.path.join(cfg_dir, f"{cfg}.yaml"), "--hooks", "clock",
                "--clock-json", os.path.join(run_dir, "legs", f"{tag}.clock.json"), "--boundary"]
        limit = a.timeout if a.timeout is not None else (
            WARMUP_TIMEOUT_S if kind == "warmup" else TIMEOUT_S[cfg])
        runs.append({"tag": tag, "config": cfg, "kind": kind, "round": rnd, "argv": argv,
                     "env_add": run_env(a, cenv, out, max_files), "out": out,
                     "log": os.path.join(run_dir, "logs", f"{tag}.log"),
                     "timeout_s": limit,
                     # what the timed bf-bench line must cover (None: what nova-bf logged)
                     "want_files": max_files if max_files > 0 else None,
                     "need_textscan": cfg in TEXT_CONFIGS and not a.allow_no_textscan})

    if a.warmup_round_files > 0:
        for c in a.configs:
            one(f"warmup__{c}", c, "warmup", 0, a.warmup_round_files)
    for r in range(1, a.rounds + 1):
        for c in rotated([c for c in CONFIGS if c in a.configs], r):
            one(f"{c}__r{r}", c, "timed", r, a.max_files)
    return runs


def print_run(rec: dict) -> None:
    """One run's outcome for run.log: times, peak RSS, and every reason it was rejected."""
    def s(v, unit=" s"):
        return "-" if v is None else f"{v:.1f}{unit}"
    tp = ((rec.get("manifest") or {}).get("twopass")) or {}
    print(f"    exit {rec['exit_code']}  wall {s(rec['wall_s'])}  LegClock {s(rec['legclock_s'])}"
          f"  e2e {s(rec.get('e2e_s'))}  max RSS {s(rec.get('max_rss_gb'), ' GB')}  "
          f"two-pass slices {tp.get('slices_twopass')}", flush=True)
    for p in rec["problems"]:
        print(f"    REJECTED: {p}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the configs and print every run's command and env; run nothing")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--configs", nargs="+", default=CONFIGS, choices=CONFIGS,
                    help="run only these configs (default: all four)")
    ap.add_argument("--max-files", type=int, default=101,
                    help="corpus files per timed pass (FineWeb-100M = the first 101 in path order)")
    ap.add_argument("--warmup-files", type=int, default=1,
                    help="each run's own untimed in-process warmup, in files (bench: 1)")
    ap.add_argument("--warmup-round-files", type=int, default=2,
                    help="files of the untimed run of each config before round 1 (0: skip them)")
    ap.add_argument("--io-workers", type=int, default=4, help="files in flight")
    ap.add_argument("--gets", type=int, default=512, help="ranged GETs in flight")
    ap.add_argument("--part-mib", type=int, default=16, help="ranged GET size")
    ap.add_argument("--read-ahead", choices=list(READ_AHEAD), default="on")
    ap.add_argument("--threads", type=int, default=32, help="OMP_NUM_THREADS")
    ap.add_argument("--device", default="cuda", help="NOVA_BF_DEVICE (cpu for a local check)")
    ap.add_argument("--queries", default=DEFAULT_QUERIES)
    ap.add_argument("--corpus", default=None, help="corpus URL (default: ${READ}/)")
    ap.add_argument("--write", default=None, help="output base (default: ${WRITE})")
    ap.add_argument("--region", default="us-east-1", help="added to s3:// corpus/output URLs")
    ap.add_argument("--res-root", default="~/res")
    ap.add_argument("--python", default=sys.executable, help="python for the runs")
    ap.add_argument("--any-query-counts", action="store_true",
                    help="accept a queries file with other query_set sizes (local checks only)")
    ap.add_argument("--allow-no-textscan", action="store_true",
                    help="run even if nova-bf's native text scanner is unavailable")
    ap.add_argument("--allow-env", nargs="*", default=[], metavar="NAME",
                    help="NOVA_BF_* variables allowed in the environment (local checks only)")
    ap.add_argument("--timeout", type=float, default=None, metavar="S",
                    help="time limit of every run in seconds, overriding the per-config "
                         "defaults (0: none)")
    ap.add_argument("--smoke", action="store_true",
                    help="the first check on a node: one shared_all run over 8 files (or "
                         "--max-files), no pre-round warmup; its peak RSS is printed")
    a = ap.parse_args(argv)
    if a.smoke:
        a.rounds, a.configs, a.warmup_round_files = 1, [SHARED], 0
        given = argv if argv is not None else sys.argv[1:]
        if not any(x == "--max-files" or x.startswith("--max-files=") for x in given):
            a.max_files = 8
    a.configs = [c for c in CONFIGS if c in a.configs]

    paths = read_paths()
    corpus = a.corpus or (paths["READ"] + "/" if "READ" in paths else None)
    write = (a.write or paths.get("WRITE") or "").rstrip("/") or None
    if not corpus or not write:
        print(f"run_ablation: no corpus/output location: set BENCH_READ and BENCH_WRITE, add a "
              f"[{SECTION}] section to {PATHS_FILE}, or pass --corpus/--write", file=sys.stderr)
        return 2
    corpus = with_region(corpus, a.region)
    queries = os.path.abspath(os.path.expanduser(a.queries)) if "://" not in a.queries else a.queries
    cenv = config_env(a, corpus, queries)

    problems = validate_configs(CONFIGS_DIR, cenv) + check_queries(queries, not a.any_query_counts)
    if not os.path.isfile(ADAPTER):
        problems.append(f"bench's nova-bf runner {ADAPTER} not found")
    stamp = utc_stamp()
    run_dir = os.path.join(os.path.expanduser(a.res_root), f"novabf_shared_ablation_{stamp}")
    cfg_dir = os.path.join(run_dir, "configs")
    runs = plan(a, cfg_dir, run_dir, cenv, write)
    foreign, bad_env = foreign_env(runs, a.allow_env)
    if bad_env:
        problems.append(f"NOVA_BF_* set in this environment: {bad_env}; they would reach every "
                        f"run and may change how nova-bf scores. Unset them")
    thp = thp_settings()
    if a.warmup_files != WARMUP_FILES:
        problems.append(f"--warmup-files {a.warmup_files}: bench's checks (and the paper's legs) "
                        f"use {WARMUP_FILES}")

    print(f"run_ablation: {len(runs)} run(s) -> {run_dir}")
    print(f"  corpus  {corpus} (first {a.max_files} files)")
    print(f"  queries {queries}")
    print(f"  output  {write}/{stamp}/<tag>")
    if foreign:
        print(f"  NOVA_BF_* set in this environment and passed to every run: {foreign}")
    print(f"  transparent huge pages: {thp}"
          + ("" if thp.get("defrag") == PAPER_THP_DEFRAG else
             f"  (NOTE: the paper's finals used defrag {PAPER_THP_DEFRAG})"))
    for p in problems:
        print(f"  PROBLEM: {p}")
    if a.dry_run:
        common = None
        for r in runs:
            if common is None:
                common = {k: v for k, v in r["env_add"].items()
                          if k not in ("NOVABF_OUT", "NOVABF_MAX_FILES")}
                print("  env (every run): " + " ".join(f"{k}={shlex.quote(v)}"
                                                       for k, v in sorted(common.items())))
            extra = {k: r["env_add"][k] for k in ("NOVABF_MAX_FILES", "NOVABF_OUT")
                     if k in r["env_add"]}
            print(f"\n[{r['kind']} r{r['round']}] {r['tag']}  (log {r['log']}, "
                  f"limit {r['timeout_s'] or 'none'} s)")
            print("  " + " ".join(f"{k}={shlex.quote(v)}" for k, v in extra.items()) + " \\")
            print("  " + " ".join(shlex.quote(x) for x in timev_prefix() + r["argv"]))
        print("\nrun_ablation: dry run, nothing run" + (" (with problems)" if problems else ""))
        return 1 if problems else 0
    if problems:
        return 2

    pre = preflight(a.python, a.device)
    print(f"  preflight: {pre}")
    if "error" in pre:
        print("run_ablation: preflight failed", file=sys.stderr)
        return 2
    if a.device.startswith("cuda") and not pre.get("cuda"):
        print("run_ablation: NOVA_BF_DEVICE=cuda but torch sees no GPU (sky exec without "
              "--gpus?)", file=sys.stderr)
        return 2
    if pre.get("textscan_unavailable") and not a.allow_no_textscan and \
            any(c in a.configs for c in ("filtered_10k", "shared_all")):
        print(f"run_ablation: nova-bf's native text scanner is unavailable "
              f"({pre['textscan_unavailable']}); filtered_text would run on the slow fallback. "
              f"Install it (README.md) or pass --allow-no-textscan", file=sys.stderr)
        return 2
    stray = stray_runs()
    if stray:
        print("run_ablation: other benchmark processes are running:\n  " + "\n  ".join(stray),
              file=sys.stderr)
        return 2

    for d in ("configs", "logs", "legs"):
        os.makedirs(os.path.join(run_dir, d), exist_ok=True)
    for c in CONFIGS:
        shutil.copy2(os.path.join(CONFIGS_DIR, f"{c}.yaml"), os.path.join(cfg_dir, f"{c}.yaml"))
    with open(os.path.join(run_dir, "run.json"), "w") as f:
        json.dump({"stamp": stamp, "argv": sys.argv, "settings": vars(a), "corpus": corpus,
                   "queries": queries, "write": write, "configs_order": a.configs,
                   "preflight": pre, "foreign_nova_bf_env": {k: os.environ[k] for k in foreign},
                   "host": os.uname().nodename, "thp": thp,
                   "runs": [{k: r[k] for k in ("tag", "config", "kind", "round", "argv",
                                               "env_add", "out", "log", "timeout_s",
                                               "want_files", "need_textscan")}
                            for r in runs]},
                  f, indent=1)

    failed = 0
    with open(os.path.join(run_dir, "runs.jsonl"), "a") as jl:
        for i, r in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] {r['tag']} ...", flush=True)
            res = spawn(r)
            clock_path = os.path.join(run_dir, "legs", f"{r['tag']}.clock.json")
            judged, _ = judge_run(r, res, clock_path, r["want_files"], r["need_textscan"])
            rec = {k: r[k] for k in ("tag", "config", "kind", "round", "out", "log")}
            rec.update(res, timing=parse_timing(r["log"]), clock_json=clock_path, **judged)
            jl.write(json.dumps(rec) + "\n")
            jl.flush()
            failed += not rec["ok"]
            print_run(rec)
    print(f"run_ablation: done, {failed} failed run(s); summarize with\n"
          f"  python {os.path.join(HERE, 'summarize.py')} {run_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
