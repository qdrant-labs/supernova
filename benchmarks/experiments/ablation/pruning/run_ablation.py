#!/usr/bin/env python3
"""Measure the impact of nova-bf's scoring-work pruning.

Runs an ON/OFF pair for each modality:
    dense   FineWeb-100M, 100k queries (two_pass)
    sparse  FineWeb-100M, 10k queries (sparse_block_skip)
    mv      PubMed-MV, 10k queries (multivector_prune)

Run on the benchmark node with the paper environment active:
    python experiments/ablation/pruning/run_ablation.py [--dry-run]

Each config runs in a fresh process with an untimed one-file warmup,
followed by a timed scan using LegClock. Before the first round,
untimed runs compile and cache kernels. Config order rotates each round.

Each run is checked for valid timing, successful execution, and the
expected pruning state. Failed or timed-out runs are recorded and
excluded from the summary.

Output: <res-root>/novabf_pruning_ablation_<UTC>/
    run.json              experiment settings and environment
    configs/              resolved configurations
    logs/<tag>.log        per-run logs and resource usage
    legs/<tag>.clock.json timing records and result paths
    runs.jsonl            timings, validation results, and pruning counters

Run summarize.py on the output directory to compare results.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(HERE, "configs")   # the six on/off configs
sys.path.insert(0, os.path.dirname(HERE))      # experiments/ablation: the shared helpers
from ablation_common import (ADAPTER, CB, PAPER_THP_DEFRAG, PATHS_FILE,  # noqa: E402
                             READ_AHEAD, WARMUP_FILES, check_parquet, foreign_env, judge_run,
                             load_configs, parse_timing, preflight, print_dry_run,
                             read_manifest_retry, read_paths, rotated, spawn, stray_runs,
                             thp_settings, utc_stamp, with_region)

SECTION = "novabf_pruning_ablation"
PREFIX = "novabf_pruning_ablation_"

# The FineWeb queries file as a sparse_fineweb stage ships it (sparse column kept), and the
# PubMed MaxSim queries file where the multivector_pubmed experiment's prep copies it.
FW_QUERIES = os.path.join(CB, "data", "ms_marco_shared_queries_fp32.parquet")
FW_QUERY_SETS = {"dense_sparse": 10000, "dense_only": 90000, "filtered_text": 5000,
                 "structured": 5000}
FW_QUERY_COLUMNS = ("query_id", "query_set", "dense_embedding", "sparse_embedding")
# --sparse-100k: the 10,000 sparse queries repeated 10 times (new ids), as
# bench/prep/prep_queries_fineweb_sparse_100k.py writes them. Sparse only.
FW_SPARSE_100K_QUERIES = os.path.join(CB, "data", "ms_marco_sparse_100k_queries.parquet")
FW_SPARSE_100K_SETS = {"dense_sparse": 100000}
MV_QUERIES = "~/data/queries_pubmed_mv.parquet"
MV_COLUMN = "bge_m3_multivector_embedding"
MV_QUERY_ROWS = {None: 10000}
MV_FILES = 100          # the PubMed-MV corpus: a timed pass without --mv-max-files covers all of it

REF_DENSE = os.path.join(HERE, "..", "shared_search", "configs", "dense_100k.yaml")
REF_SPARSE = os.path.join(HERE, "..", "shared_search", "configs", "sparse_10k.yaml")
REF_MV = os.path.join(CB, "experiments", "novabf", "pubmed_mv_multivector_k1000.yaml")

# Per modality: its two configs, the ONE params field the pair may differ in (on value, off
# value), the search it runs, the config it must equal when pruning is on, and its corpus
# family. The read-ahead setting is each paper experiment's: on for FineWeb (as in the
# shared-search ablation), off for PubMed multivector (experiments/multivector/pubmed.yaml).
# Files in flight (`io_workers`) is each modality's paper setting too: 4 for dense (as the
# large-file dense experiment, experiments/dense/pes2o.yaml), 8 for sparse
# (experiments/sparse/fineweb.yaml) and 4 for multivector (experiments/multivector/pubmed.yaml).
MODALITIES = {
    "dense": {"on": "dense_on", "off": "dense_off", "knob": ("two_pass", "auto", "off"),
              "search": "dense_cosine", "metric": "cosine", "ref": REF_DENSE,
              "family": "fineweb", "read_ahead": "on", "io_workers": 4},
    "sparse": {"on": "sparse_on", "off": "sparse_off",
               "knob": ("sparse_block_skip", "on", "off"),
               "search": "sparse_dot", "metric": "dot", "ref": REF_SPARSE,
               "family": "fineweb", "read_ahead": "on", "io_workers": 8},
    "mv": {"on": "mv_on", "off": "mv_off", "knob": ("multivector_prune", "fp16", "off"),
           "search": "multivector_maxsim", "metric": "dot", "ref": REF_MV,
           "family": "pubmed", "read_ahead": "off", "io_workers": 4},
}
# round-1 order; each later round rotates it left by one more, as bench does
CONFIGS = [MODALITIES[m][v] for m in MODALITIES for v in ("on", "off")]
CONFIG_INFO = {MODALITIES[m][v]: (m, v) for m in MODALITIES for v in ("on", "off")}

# Per-run time limits (seconds): about 3x each config's expected process time on the node
# (README.md, "Expected duration"), so only a hung or badly degraded run reaches one. A run
# past its limit is killed and recorded as failed. The pre-round warmup runs read 2 files but
# compile every kernel first. `--timeout` overrides them all.
TIMEOUT_S = {"dense_on": 3000, "dense_off": 4800, "sparse_on": 900, "sparse_off": 1000,
             "mv_on": 4500, "mv_off": 11400}
WARMUP_TIMEOUT_S = 1800
# --sparse-100k: ten times the queries, so more scoring and a much larger result write after
# each pass (the in-process warmup writes its results too)
SPARSE_100K_TIMEOUT_SCALE = 3

# Environment variables that would change a mechanism's state behind the configs' back (or
# turn off the selection kernel's threshold skip, which stays on in every variant). The driver
# refuses to start while any NOVA_BF_* variable it does not set itself is in the environment;
# these are named in the message because they are the ones that matter most here.
PRUNING_ENV = ("NOVA_BF_NO_PRUNE", "NOVA_BF_NO_TWOPASS", "NOVA_BF_TWOPASS",
               "NOVA_BF_SPARSE_BLOCK_SKIP", "NOVA_BF_NO_SPARSE_POSTING", "NOVA_BF_NO_TOPK_KERNEL",
               "NOVA_BF_NO_TOPK_SELECT", "NOVA_BF_MV_PRUNE_AUDIT", "NOVA_BF_TWOPASS_AUDIT")


def config_env(a, corpus: str, queries: str, family: str, io_workers: int) -> dict:
    """The ${NOVABF_*} values a config reads (NOVABF_OUT is per run)."""
    env = {"NOVABF_CORPUS": corpus, "NOVABF_QUERIES": queries,
           "NOVABF_IO_WORKERS": str(io_workers),
           "NOVABF_RUST_FETCH_CONC": str(a.gets),
           "NOVABF_RUST_FETCH_PART_MIB": str(a.part_mib)}
    if family == "pubmed":
        # as bench sets them for the multivector_pubmed leg (the experiment's corpus/queries column)
        env.update(NOVABF_VCOL=MV_COLUMN, NOVABF_QCOL=MV_COLUMN)
    return env


def run_env(a, cenv: dict, out: str, max_files: int, read_ahead: str) -> dict:
    """What a run's process gets on top of the job env: the same variables bench sets for a
    nova-bf leg (bench/leg.py plan, bench/timing.py leg_env, read_ahead_env)."""
    env = {"PYTHONUNBUFFERED": "1",
           "OMP_NUM_THREADS": str(a.threads),        # SkyPilot jobs default to 1
           "NOVA_BF_DEVICE": a.device,
           "NOVA_BF_IO_READ_AHEAD": READ_AHEAD[read_ahead],
           "NOVA_BF_RUST_FETCH_OVERLAP": "auto",
           "NOVA_BF_RUST_FETCH_MULTIVECTOR": "1",
           "NOVABF_WARMUP_FILES": str(a.warmup_files),
           **cenv, "NOVABF_OUT": out}
    if max_files > 0:
        env["NOVABF_MAX_FILES"] = str(max_files)
    return env


def validate_configs(cfg_dir: str, cenvs: dict, modalities: list[str]) -> list[str]:
    """Load every config with nova-bf's own loader and check the ablation's invariants: within a
    modality, the on and off configs are identical except for the one pruning knob, which holds
    the expected on/off values; the on config equals the paper config it was copied from; and the
    search is the expected one. Returns the problems found."""
    problems = []
    for mod in modalities:
        spec = MODALITIES[mod]
        cenv = cenvs[mod]
        knob, v_on, v_off = spec["knob"]
        cfgs = load_configs({"on": os.path.join(cfg_dir, f"{spec['on']}.yaml"),
                             "off": os.path.join(cfg_dir, f"{spec['off']}.yaml"),
                             "ref": spec["ref"]}, cenv)
        on, off, ref = cfgs["on"], cfgs["off"], cfgs["ref"]
        for block in ("corpus", "queries", "output", "searches"):
            if getattr(on, block) != getattr(off, block):
                problems.append(f"{mod}: `{block}` differs between {spec['on']} and {spec['off']}")
            if getattr(on, block) != getattr(ref, block):
                problems.append(f"{mod}: {spec['on']}'s `{block}` differs from "
                                f"{os.path.relpath(spec['ref'], CB)}'s")
        p_on, p_off, p_ref = (c.params.model_dump() for c in (on, off, ref))
        diff = sorted(k for k in p_on if p_on[k] != p_off.get(k))
        if diff != [knob]:
            problems.append(f"{mod}: params of {spec['on']} and {spec['off']} differ in {diff}, "
                            f"expected exactly [{knob!r}]")
        if (p_on.get(knob), p_off.get(knob)) != (v_on, v_off):
            problems.append(f"{mod}: {knob} is {p_on.get(knob)!r} / {p_off.get(knob)!r}, "
                            f"expected {v_on!r} (on) / {v_off!r} (off)")
        if p_on != p_ref:
            problems.append(f"{mod}: {spec['on']}'s params differ from "
                            f"{os.path.relpath(spec['ref'], CB)}'s in "
                            f"{sorted(k for k in p_on if p_on[k] != p_ref.get(k))}")
        if [(s.name, s.metric, s.k) for s in on.searches] != [(spec["search"], spec["metric"], 1000)]:
            problems.append(f"{mod}: expected one search {spec['search']!r} ({spec['metric']}, "
                            f"k=1000), got {[(s.name, s.metric, s.k) for s in on.searches]}")
    return problems


def check_queries(mods: list[str], fw_queries: str, mv_queries: str, want_counts: bool,
                  fw_sets: dict = FW_QUERY_SETS) -> list[str]:
    problems = []
    if any(MODALITIES[m]["family"] == "fineweb" for m in mods):
        problems += check_parquet(fw_queries, FW_QUERY_COLUMNS, "query_set",
                                  fw_sets if want_counts else None,
                                  "the filtered stage's copy drops sparse_embedding; the sparse "
                                  "runs need the full file")
    if "mv" in mods:
        problems += check_parquet(mv_queries, ("query_id", MV_COLUMN), None,
                                  MV_QUERY_ROWS if want_counts else None)
    return problems


# ---------------------------------------------------------------------------------------------
# the pruning state of a finished run, from its manifest
# ---------------------------------------------------------------------------------------------
def pruning_state(manifest: dict) -> dict:
    """The parts of a compute manifest that say what pruning did: the configured knobs, and the
    kernels' own counters (params.kernels, see nova_bf/manifest.py kernel_usage)."""
    p = manifest.get("params") or {}
    k = p.get("kernels") or {}
    tp = k.get("twopass") or {}
    sp = k.get("sparse_posting_kernel") or {}
    bs = sp.get("block_skip") or {}
    mv = k.get("multivector_prune") or {}
    pr = k.get("prune") or {}
    tk = k.get("topk_kernel") or {}
    return {
        "device": (manifest.get("compute") or {}).get("device"),
        "params": {f: p.get(f) for f in ("two_pass", "two_pass_rescore", "pipeline_pass_one",
                                         "sparse_block_skip", "multivector_prune",
                                         "multivector_min_prune_rate", "threshold_exchange")},
        # the selection kernel's running-threshold row skip: on in every variant
        "selection_threshold": {"permitted": pr.get("permitted"),
                                "applied": pr.get("launches"),
                                "live_fraction": pr.get("live_fraction")},
        "topk_kernel": {"permitted": tk.get("permitted"), "launches": tk.get("launches"),
                        "unavailable": tk.get("unavailable")},
        "twopass": {**{f: tp.get(f) for f in ("policy", "permitted", "slices_twopass",
                                              "slices_plain", "launches", "live_fraction",
                                              "tile_live_fraction", "slices_tiles",
                                              "last_refusal_reason", "groups_refused",
                                              "unavailable", "row_max", "rescore")},
                    "tile_rescore_unavailable": (tp.get("tile_rescore_kernel") or {})
                    .get("unavailable")},
        "sparse_posting": {"launches": sp.get("launches"), "unavailable": sp.get("unavailable"),
                           "policy": sp.get("policy")},
        "block_skip": {f: bs.get(f) for f in ("mode", "configured", "env_override", "disabled",
                                              "slices", "subblocks", "dead", "dead_fraction",
                                              "dead_program_fraction", "gates", "declines")},
        "mv_prune": {f: mv.get(f) for f in ("policy", "permitted", "launches", "calls",
                                            "declined", "pruned_fraction", "uncertified",
                                            "disabled_by_audit")} if mv else None,
        "threshold_exchange": (p.get("threshold_exchange_stats") or {}).get("enabled"),
        "file_skip_pairs_skipped": (p.get("file_skip") or {}).get("pairs_skipped"),
    }


def check_state(mod: str, variant: str, st: dict, require_engaged: bool) -> tuple[list, list]:
    """(problems, notes) for one run's pruning state. Problems reject the run: the knob is not
    in the variant's state, a mechanism of the OFF variant did any pruning, the selection
    threshold skip is off, (with `require_engaged`, the node default) the ON variant's
    mechanism never engaged, or, on the GPU, a kernel or mechanism switched itself off partway
    (see `turned_off`). Notes are information only."""
    problems, notes = [], []
    on = variant == "on"
    gpu = str(st.get("device") or "").startswith("cuda")
    # off the GPU these kernels cannot run at all, so their "unavailable" is expected: a note
    (problems if gpu else notes).extend(turned_off(mod, on, st, gpu))
    knob, v_on, v_off = MODALITIES[mod]["knob"]
    want = v_on if on else v_off
    if st["params"].get(knob) != want:
        problems.append(f"params.{knob} is {st['params'].get(knob)!r}, expected {want!r}")
    if st["selection_threshold"]["permitted"] is not True:
        problems.append("the selection kernel's threshold skip is off (NOVA_BF_NO_PRUNE?)")
    if st["threshold_exchange"]:
        problems.append("threshold exchange ran (this ablation is single-worker)")
    if st["file_skip_pairs_skipped"]:
        problems.append(f"file skip skipped {st['file_skip_pairs_skipped']} pairs (no filters here)")
    # every variant: the pruning mechanisms of the OTHER modalities stay inert, and the off
    # variant's own mechanism does no pruning at all
    tp, bs, mv = st["twopass"], st["block_skip"], st["mv_prune"]
    if mod == "dense":
        if tp.get("permitted") is not on:
            problems.append(f"two-pass permitted={tp.get('permitted')}, expected {on}")
        if not on and (tp.get("slices_twopass") or tp.get("launches")):
            problems.append(f"two-pass ran on {tp.get('slices_twopass')} slices in the off variant")
        if on and not tp.get("slices_twopass"):
            (problems if require_engaged else notes).append(
                f"two-pass never engaged (refusal: {tp.get('last_refusal_reason')})")
    elif mod == "sparse":
        if bs.get("env_override"):
            problems.append("NOVA_BF_SPARSE_BLOCK_SKIP overrode the config")
        if bs.get("mode") != ("on" if on else "off"):
            problems.append(f"block skip mode {bs.get('mode')!r}, expected {'on' if on else 'off'!r}")
        if not on and (bs.get("slices") or bs.get("dead")):
            problems.append(f"block skip ran on {bs.get('slices')} slices in the off variant")
        if on and not bs.get("dead"):
            (problems if require_engaged else notes).append(
                f"block skip never skipped a sub-block (posting kernel launches "
                f"{st['sparse_posting'].get('launches')}, unavailable: "
                f"{st['sparse_posting'].get('unavailable')}; gates {bs.get('gates')}, "
                f"declines {bs.get('declines')})")
        if require_engaged and not st["sparse_posting"].get("launches"):
            problems.append("the sparse posting kernel never ran (cuSPARSE fallback?)")
    elif mod == "mv":
        if mv is None:
            problems.append("the manifest has no multivector_prune record")
        else:
            if mv.get("policy") != want:
                problems.append(f"multivector prune policy {mv.get('policy')!r}, expected {want!r}")
            if mv.get("permitted") is not on:
                problems.append(f"multivector prune permitted={mv.get('permitted')}, expected {on}")
            if not on and (mv.get("calls") or mv.get("launches")):
                problems.append(f"multivector prune ran {mv.get('calls')} calls in the off variant")
            if on and not mv.get("launches"):
                (problems if require_engaged else notes).append(
                    f"multivector prune never pruned (calls {mv.get('calls')}, declined "
                    f"{mv.get('declined')}, uncertified: {mv.get('uncertified')})")
            if mv.get("disabled_by_audit"):
                problems.append(f"multivector prune disabled by its audit: {mv['disabled_by_audit']}")
    if mod != "dense" and (tp.get("slices_twopass") or 0) > 0:
        problems.append("two-pass ran in a non-dense run")
    if mod != "sparse" and bs.get("dead"):
        problems.append("block skip ran in a non-sparse run")
    return problems, notes


def turned_off(mod: str, on: bool, st: dict, gpu: bool) -> list[str]:
    """Reasons a run's mechanism or a kernel it relies on stopped partway (or never started),
    from the `unavailable` / `disabled` / `uncertified` fields nova-bf records. Such a run
    times a mix of pruned and unpruned (or kernel and fallback) work, so it measures neither
    variant. The ON variant's own mechanism is checked in ON runs only; the selection kernel
    (every run) and the sparse posting kernel (both sparse variants) must stay in use in both."""
    out = []
    tp, bs, mv = st["twopass"], st["block_skip"], st.get("mv_prune") or {}
    if on and mod == "dense":
        if tp.get("unavailable"):
            out.append(f"two-pass switched off for the run: {tp['unavailable']}")
        if gpu and tp.get("row_max") == "portable":
            out.append("two-pass pass one fell back to the portable row max (no fused kernel)")
        if tp.get("rescore") == "tiles" and tp.get("tile_rescore_unavailable"):
            out.append(f"the tile rescoring kernel was unavailable: "
                       f"{tp['tile_rescore_unavailable']}")
    if on and mod == "sparse" and bs.get("disabled"):
        out.append(f"block skip switched off for the run: {bs['disabled']}")
    if on and mod == "mv" and mv.get("uncertified"):
        out.append(f"multivector prune refused certification: {mv['uncertified']}")
    if st["topk_kernel"].get("unavailable"):
        out.append(f"the selection (top-k) kernel stopped: {st['topk_kernel']['unavailable']}")
    if mod == "sparse" and st["sparse_posting"].get("unavailable"):
        out.append(f"the sparse posting kernel stopped (cuSPARSE for the rest): "
                   f"{st['sparse_posting']['unavailable']}")
    return out


def mechanism(run: dict, manifest: dict | None, require_engaged: bool) -> dict:
    """Check a run's pruning state from its manifest. {state, problems, notes}."""
    if manifest is None:
        return {"state": None, "problems": ["no manifest"], "notes": []}
    mod, variant = CONFIG_INFO[run["config"]]
    st = pruning_state(manifest)
    problems, notes = check_state(mod, variant, st, require_engaged)
    return {"state": st, "problems": problems, "notes": notes}


def verify_run(run: dict, require_engaged: bool) -> dict:
    """Read the run's manifest and check its pruning state. {state, problems, notes}."""
    man, why = read_manifest_retry(run["out"])
    if man is None:
        return {"state": None, "problems": [why], "notes": []}
    return mechanism(run, man, require_engaged)


def want_files(a, cfg: str, kind: str) -> int | None:
    """The files a run's timed bf-bench line must cover."""
    if kind == "warmup":
        return a.warmup_round_files
    if CONFIG_INFO[cfg][0] == "mv":
        return a.mv_max_files if a.mv_max_files > 0 else MV_FILES
    return a.max_files if a.max_files > 0 else None


# ---------------------------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------------------------
def plan(a, cfg_dir: str, run_dir: str, cenvs: dict, write: str) -> list[dict]:
    """Every run in order: one untimed warmup run per config, then rounds x rotated configs."""
    run_id = os.path.basename(run_dir).removeprefix(PREFIX)
    runs = []

    def one(tag, cfg, kind, rnd, max_files):
        mod, variant = CONFIG_INFO[cfg]
        spec = MODALITIES[mod]
        out = with_region(f"{write}/{run_id}/{tag}", a.region)
        argv = [a.python, ADAPTER, "compute", os.path.join(cfg_dir, f"{cfg}.yaml"), "--hooks",
                "clock", "--clock-json", os.path.join(run_dir, "legs", f"{tag}.clock.json"),
                "--boundary"]
        limit = a.timeout if a.timeout is not None else (
            WARMUP_TIMEOUT_S if kind == "warmup"
            else TIMEOUT_S[cfg] * (SPARSE_100K_TIMEOUT_SCALE if a.sparse_100k else 1))
        runs.append({"tag": tag, "config": cfg, "modality": mod, "variant": variant,
                     "kind": kind, "round": rnd, "argv": argv, "out": out,
                     "env_add": run_env(a, cenvs[mod], out, max_files,
                                        spec["read_ahead"]),
                     "log": os.path.join(run_dir, "logs", f"{tag}.log"),
                     "timeout_s": limit, "want_files": want_files(a, cfg, kind)})

    def files_for(cfg):
        return a.mv_max_files if CONFIG_INFO[cfg][0] == "mv" else a.max_files

    if a.warmup_round_files > 0:
        for c in a.configs:
            one(f"warmup__{c}", c, "warmup", 0, a.warmup_round_files)
    for r in range(1, a.rounds + 1):
        for c in rotated(a.configs, r):
            one(f"{c}__r{r}", c, "timed", r, files_for(c))
    return runs


def add_mechanism(rec: dict, manifest: dict | None, require_engaged: bool) -> None:
    """Add the pruning-state check to a judged run record (ablation_common.judge_run): its
    `pruning` block, its problems appended to `problems`, `ok` recomputed. `ran_ok` keeps
    whether the run itself passed bench's checks. A warmup run is checked too (a wrong state
    there means a wrong environment), but its mechanism need not engage over 2 files."""
    rec["ran_ok"] = not rec["problems"]
    mech = mechanism(rec, manifest, require_engaged and rec["kind"] == "timed") \
        if manifest is not None else {"state": None, "problems": [], "notes": []}
    rec["pruning"] = mech
    rec["problems"] = rec["problems"] + mech["problems"]
    rec["ok"] = not rec["problems"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true",
                    help="validate the configs and print every run's command and env; run nothing")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--modalities", nargs="+", default=list(MODALITIES), choices=list(MODALITIES),
                    help="run only these modalities (default: all three)")
    ap.add_argument("--max-files", type=int, default=101,
                    help="FineWeb files per timed pass (FineWeb-100M = the first 101 in path order)")
    ap.add_argument("--mv-max-files", type=int, default=0,
                    help="PubMed files per timed pass (0: all 100, the paper's corpus)")
    ap.add_argument("--warmup-files", type=int, default=1,
                    help="each run's own untimed in-process warmup, in files (bench: 1)")
    ap.add_argument("--warmup-round-files", type=int, default=2,
                    help="files of the untimed run of each config before round 1 (0: skip them)")
    ap.add_argument("--io-workers", type=int, default=None,
                    help="files in flight for every modality (default: each modality's paper "
                         "setting, MODALITIES io_workers)")
    ap.add_argument("--gets", type=int, default=512, help="ranged GETs in flight")
    ap.add_argument("--part-mib", type=int, default=16, help="ranged GET size")
    ap.add_argument("--threads", type=int, default=32, help="OMP_NUM_THREADS")
    ap.add_argument("--device", default="cuda", help="NOVA_BF_DEVICE (cpu for a local check)")
    ap.add_argument("--queries", default=None,
                    help="the FineWeb (MS MARCO) queries file (default: the shared file, or the "
                         "100k file with --sparse-100k)")
    ap.add_argument("--sparse-100k", action="store_true",
                    help="sparse only: run the sparse pair on the 10,000 sparse queries repeated "
                         "10 times (bench/prep/prep_queries_fineweb_sparse_100k.py)")
    ap.add_argument("--mv-queries", default=MV_QUERIES, help="the PubMed MaxSim queries file")
    ap.add_argument("--corpus", default=None, help="FineWeb corpus URL (default: ${READ}/)")
    ap.add_argument("--mv-corpus", default=None,
                    help="PubMed corpus URL (default: ${READ_MV}/data/)")
    ap.add_argument("--write", default=None, help="output base (default: ${WRITE})")
    ap.add_argument("--region", default="us-east-1",
                    help="added to the s3:// FineWeb corpus and output URLs")
    ap.add_argument("--res-root", default="~/res")
    ap.add_argument("--python", default=sys.executable, help="python for the runs")
    ap.add_argument("--any-query-counts", action="store_true",
                    help="accept query files with other row counts (local checks only)")
    ap.add_argument("--allow-env", nargs="*", default=[], metavar="NAME",
                    help="NOVA_BF_* variables allowed in the environment (local checks only, "
                         "e.g. NOVA_BF_TWOPASS_ON_CPU)")
    ap.add_argument("--no-require-engaged", action="store_true",
                    help="do not reject an ON run whose mechanism never engaged (default on "
                         "CPU, where the GPU-only mechanisms cannot run)")
    ap.add_argument("--timeout", type=float, default=None, metavar="S",
                    help="time limit of every run in seconds, overriding the per-config "
                         "defaults (0: none)")
    a = ap.parse_args(argv)
    if a.sparse_100k and a.modalities != ["sparse"]:
        ap.error("--sparse-100k runs the sparse modality only: pass --modalities sparse")
    if a.queries is None:
        a.queries = FW_SPARSE_100K_QUERIES if a.sparse_100k else FW_QUERIES
    a.configs = [c for c in CONFIGS if CONFIG_INFO[c][0] in a.modalities]
    require_engaged = not a.no_require_engaged and a.device.startswith("cuda")

    # READ = the FineWeb `resharded` prefix, READ_MV = the PubMed-MV prefix
    paths = read_paths(SECTION, PATHS_FILE, ("READ", "READ_MV", "WRITE"))
    corpus = a.corpus or (paths["READ"] + "/" if "READ" in paths else None)
    mv_corpus = a.mv_corpus or (paths["READ_MV"] + "/data/" if "READ_MV" in paths else None)
    write = (a.write or paths.get("WRITE") or "").rstrip("/") or None
    need_fw = any(MODALITIES[m]["family"] == "fineweb" for m in a.modalities)
    if (need_fw and not corpus) or ("mv" in a.modalities and not mv_corpus) or not write:
        print(f"run_ablation: no corpus/output location: set BENCH_READ, BENCH_READ_MV and "
              f"BENCH_WRITE, fill the [{SECTION}] section of {PATHS_FILE}, "
              f"or pass --corpus/--mv-corpus/--write", file=sys.stderr)
        return 2
    # FineWeb: `?region=` as in the shared-search ablation. PubMed: as the paper's leg ran it.
    corpus = with_region(corpus, a.region) if corpus else ""
    mv_corpus = mv_corpus or ""

    def local(p):
        return os.path.abspath(os.path.expanduser(p)) if "://" not in p else p
    queries, mv_queries = local(a.queries), local(a.mv_queries)
    def io_workers(mod):
        return a.io_workers if a.io_workers is not None else MODALITIES[mod]["io_workers"]
    fam_inputs = {"fineweb": (corpus, queries), "pubmed": (mv_corpus, mv_queries)}
    cenvs = {m: config_env(a, *fam_inputs[MODALITIES[m]["family"]], MODALITIES[m]["family"],
                           io_workers(m)) for m in MODALITIES}

    problems = validate_configs(CONFIGS_DIR, cenvs, a.modalities)
    problems += check_queries(a.modalities, queries, mv_queries, not a.any_query_counts,
                              FW_SPARSE_100K_SETS if a.sparse_100k else FW_QUERY_SETS)
    if not os.path.isfile(ADAPTER):
        problems.append(f"bench's nova-bf runner {ADAPTER} not found")
    stamp = utc_stamp()
    run_dir = os.path.join(os.path.expanduser(a.res_root),
                           f"{PREFIX}{'sparse100k_' if a.sparse_100k else ''}{stamp}")
    cfg_dir = os.path.join(run_dir, "configs")
    runs = plan(a, cfg_dir, run_dir, cenvs, write)
    foreign, bad_env = foreign_env(runs, a.allow_env)
    if bad_env:
        problems.append(f"NOVA_BF_* set in this environment: {bad_env}; they would reach every "
                        f"run and may change what is pruned (e.g. {', '.join(PRUNING_ENV[:3])}). "
                        f"Unset them")
    if a.warmup_files != WARMUP_FILES:
        problems.append(f"--warmup-files {a.warmup_files}: bench's checks (and the paper's legs) "
                        f"use {WARMUP_FILES}")
    thp = thp_settings()
    if "mv" in a.modalities and "NOVABF_MV_BUDGET_MIB" in os.environ:
        problems.append("NOVABF_MV_BUDGET_MIB is set: the paper's multivector budget is the "
                        "config's fallback (648.5 MiB). Unset it")

    print(f"run_ablation: {len(runs)} run(s) -> {run_dir}")
    if need_fw:
        print(f"  FineWeb corpus  {corpus} (first {a.max_files} files)")
        print(f"  FineWeb queries {queries}")
    if "mv" in a.modalities:
        print(f"  PubMed corpus   {mv_corpus} "
              f"({'all files' if a.mv_max_files <= 0 else f'first {a.mv_max_files} files'})")
        print(f"  PubMed queries  {mv_queries}")
    print(f"  output  {write}/{stamp}/<tag>")
    print(f"  mechanism state check: {'rejects' if require_engaged else 'notes'} an ON run whose "
          f"mechanism never engaged")
    if foreign:
        print(f"  NOVA_BF_* set in this environment and passed to every run: {foreign}")
    print(f"  transparent huge pages: {thp}"
          + ("" if thp.get("defrag") == PAPER_THP_DEFRAG else
             f"  (NOTE: the paper's finals used defrag {PAPER_THP_DEFRAG})"))
    for p in problems:
        print(f"  PROBLEM: {p}")
    if a.dry_run:
        print_dry_run(runs)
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
                   "mv_corpus": mv_corpus, "queries": queries, "mv_queries": mv_queries,
                   "write": write, "configs_order": a.configs, "preflight": pre,
                   "require_engaged": require_engaged,
                   "foreign_nova_bf_env": {k: os.environ[k] for k in foreign},
                   "host": os.uname().nodename, "thp": thp,
                   "runs": [{k: r[k] for k in ("tag", "config", "modality", "variant", "kind",
                                               "round", "argv", "env_add", "out", "log",
                                               "timeout_s", "want_files")}
                            for r in runs]},
                  f, indent=1)

    failed = 0
    with open(os.path.join(run_dir, "runs.jsonl"), "a") as jl:
        for i, r in enumerate(runs, 1):
            print(f"[{i}/{len(runs)}] {r['tag']} ...", flush=True)
            res = spawn(r)
            clock_path = os.path.join(run_dir, "legs", f"{r['tag']}.clock.json")
            judged, man = judge_run(r, res, clock_path, r["want_files"])
            rec = {k: r[k] for k in ("tag", "config", "modality", "variant", "kind", "round",
                                     "out", "log")}
            rec.update(res, timing=parse_timing(r["log"]), clock_json=clock_path, **judged)
            add_mechanism(rec, man, require_engaged)
            jl.write(json.dumps(rec) + "\n")
            jl.flush()
            failed += not rec["ok"]
            ls, e2e = rec["legclock_s"], rec.get("e2e_s")
            rss = rec.get("max_rss_gb")
            print(f"    exit {res['exit_code']}  wall {res['wall_s']:.1f} s  LegClock "
                  f"{'-' if ls is None else f'{ls:.1f} s'}  e2e "
                  f"{'-' if e2e is None else f'{e2e:.1f} s'}  max RSS "
                  f"{'-' if rss is None else f'{rss:.1f} GB'}", flush=True)
            for p in rec["problems"]:
                print(f"    REJECTED: {p}", flush=True)
            for n in rec["pruning"]["notes"]:
                print(f"    note: {n}", flush=True)
    print(f"run_ablation: done, {failed} failed or rejected run(s); summarize with\n"
          f"  python {os.path.join(HERE, 'summarize.py')} {run_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
