#!/usr/bin/env python3
"""Summarize shared-search ablation results from run_ablation.py.

Usage:
    python experiments/ablation/shared_search/summarize.py RUN_DIR
        [--no-compare] [--round N] [--reverify]

Reports per-round and median runtimes using four clocks:
    LegClock   timed search pass, excluding output writes (primary metric)
    e2e        query loading, setup, scan, sorting, and output writes
    search_s   nova-bf's internal search timer
    wall       full process time, including startup, warmup, and exit

Also reports:
- Shared-search speedup: three separate passes versus one shared pass,
  using both median runtimes and per-round comparisons.
- Two-pass pruning and file-skip counters for each run.
- Shared/separate top-k comparisons, including differences in IDs,
  order, and scores.

Shared execution allows filtered searches to use two-pass pruning.
Differences in scoring paths and matrix sizes may cause small
floating-point differences. These are reported but do not invalidate runs.

--reverify repeats the acceptance checks before summarizing.

Results are also saved to RUN_DIR/summary.json.
Reading S3 outputs requires AWS credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ablation_common import (METRICS_E2E, compare, load_runs, reverify,  # noqa: E402
                             round_values, verdict)
from ablation_common import timing_table as _timing_table  # noqa: E402

SHARED = "shared_all"
SEPARATE = ["dense_100k", "sparse_10k", "filtered_10k"]
CONFIGS = SEPARATE + [SHARED]


def timing_table(runs: list[dict]) -> dict:
    """{config: {metric: {"rounds": {r: v}, "median": m}}} over the successful timed runs."""
    return _timing_table(runs, CONFIGS, metrics=METRICS_E2E)


def speedup(table: dict) -> dict:
    print("SHARED vs SEPARATE: sum of the three separate medians (dense + sparse + filtered) "
          "vs shared_all's median\n")
    out = {}
    for key, label in METRICS_E2E:
        seps = [table[c][key]["median"] for c in SEPARATE]
        sh = table[SHARED][key]["median"]
        if any(v is None for v in seps) or sh is None:
            print(f"  {label:<9} incomplete: separate {seps}, shared {sh}")
            out[key] = None
            continue
        tot = sum(seps)
        out[key] = {"separate_sum": tot, "shared": sh, "speedup": tot / sh,
                    "saved_s": tot - sh}
        parts = " + ".join(f"{v:.1f}" for v in seps)
        print(f"  {label:<9} separate {parts} = {tot:.1f}   shared {sh:.1f}   "
              f"speedup {tot / sh:.2f}x   saved {tot - sh:.1f} s")
    print()
    return out


def round_sums(runs: list[dict]) -> dict:
    """Per round with all three separate runs and shared_all successful: the separate sum and
    the shared time; then the median of the sums and the median per-round speedup."""
    print("SHARED vs SEPARATE per round: each round's separate sum vs that round's shared_all\n")
    out = {}
    for key, label in (("legclock_s", "LegClock"), ("e2e_s", "e2e")):
        sep = {c: round_values(runs, c, key) for c in SEPARATE}
        sh = round_values(runs, SHARED, key)
        rounds = sorted(set(sh).intersection(*(set(v) for v in sep.values())))
        per = {r: {"separate_sum": sum(sep[c][r] for c in SEPARATE), "shared": sh[r]}
               for r in rounds}
        for v in per.values():
            v["speedup"] = v["separate_sum"] / v["shared"] if v["shared"] else None
        if not per:
            print(f"  {label:<9} no round with all four runs successful")
            out[key] = None
            continue
        med_sum = statistics.median(v["separate_sum"] for v in per.values())
        med_sh = statistics.median(v["shared"] for v in per.values())
        sps = [v["speedup"] for v in per.values() if v["speedup"]]
        med_sp = statistics.median(sps) if sps else None
        out[key] = {"rounds": per, "median_separate_sum": med_sum, "median_shared": med_sh,
                    "median_speedup": med_sp}
        cells = "   ".join(f"r{r} {v['separate_sum']:.1f}/{v['shared']:.1f}"
                           for r, v in per.items())
        print(f"  {label:<9} {cells}")
        print(f"  {'':<9} median separate sum {med_sum:.1f}   median shared {med_sh:.1f}   "
              f"median per-round speedup "
              + ("-" if med_sp is None else f"{med_sp:.2f}x") + f"   ({len(per)} round(s))")
    print()
    return out


def scoring_path(runs: list[dict]) -> dict:
    """The two-pass and file-skip state of every successful timed run, separate and shared
    side by side (manifest facts the driver recorded; run-wide, not per score group)."""
    print("SCORING PATH per run (from each manifest; the two-pass counters are run-wide)\n")
    print(f"  {'run':<18} {'two-pass':<9} {'filt.ok':<7} {'groups':>7} {'refused':>7} "
          f"{'slices 2p':>9} {'plain':>7} {'live rows':>9} | {'fskip live':>10} "
          f"{'skipped':>9} {'kept whole':>10}")
    out = {}
    order = {c: i for i, c in enumerate(CONFIGS)}
    for r in sorted((r for r in runs if r["kind"] == "timed" and r.get("manifest")),
                    key=lambda r: (r["round"], order.get(r["config"], 99))):
        tp, fs = r["manifest"].get("twopass") or {}, r["manifest"].get("file_skip") or {}
        out[r["tag"]] = {"twopass": tp, "file_skip": fs, "ok": r.get("ok")}

        def c(v):
            return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
        print(f"  {r['tag']:<18} {c(tp.get('policy')):<9} {c(tp.get('filtered')):<7} "
              f"{c(tp.get('groups_seen')):>7} {c(tp.get('groups_refused')):>7} "
              f"{c(tp.get('slices_twopass')):>9} {c(tp.get('slices_plain')):>7} "
              f"{c(tp.get('live_fraction')):>9} | {c(fs.get('pairs_live')):>10} "
              f"{c(fs.get('pairs_skipped')):>9} {c(fs.get('groups_two_pass_kept')):>10}"
              + ("" if r.get("ok") else "  (rejected)"))
    print("  filt.ok: whether score groups made only of filtered searches may take the two-pass "
          "(off by default:\n  alone, filtered_10k's searches score one-pass; in shared_all "
          "they share dense_cosine's group).\n")
    return out


def correctness(runs: list[dict], want_round: int | None) -> dict:
    ok = [r for r in runs if r["kind"] == "timed" and r.get("ok") and r.get("results")]
    shared = {r["round"]: r for r in ok if r["config"] == SHARED}
    sep = {}
    for r in ok:
        if r["config"] != SHARED:
            for name in r["results"]:
                sep.setdefault(name, {})[r["round"]] = r
    rounds = [want_round] if want_round else sorted(shared)
    print("CORRECTNESS: shared_all's output vs the separate run's, per search\n")
    out = {}
    for name in sorted(set().union(*(set(r["results"]) for r in shared.values())) if shared else []):
        rnd = next((n for n in rounds if n in shared and n in sep.get(name, {})), None)
        if rnd is None:
            print(f"  {name}: no round with both a shared and a separate output")
            out[name] = None
            continue
        s_run, p_run = sep[name][rnd], shared[rnd]
        try:
            c = compare(s_run["results"][name], p_run["results"][name])
        except Exception as exc:  # noqa: BLE001  report and go on to the next search
            c = {"error": f"{type(exc).__name__}: {exc}"}
        c.update(round=rnd, separate_config=s_run["config"],
                 separate=s_run["results"][name], shared=p_run["results"][name])
        out[name] = c
        print(f"  {name} (r{rnd}, vs {s_run['config']}, {c.get('queries_a', '?')} queries): "
              f"{verdict(c)}")
    print()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--no-compare", action="store_true", help="timing only (no output reads)")
    ap.add_argument("--round", type=int, default=None,
                    help="compare this round's outputs (default: the first with both)")
    ap.add_argument("--reverify", action="store_true",
                    help="run every run's checks again (saved logs, fresh manifest reads) and "
                         "summarize with that verdict")
    a = ap.parse_args(argv)
    runs = load_runs(a.run_dir)
    print(f"{a.run_dir}: {sum(r['kind'] == 'timed' for r in runs)} timed run(s)\n")
    if a.reverify:
        runs = reverify(a.run_dir, runs)
    bad = [r for r in runs if not r.get("ok")]
    for r in bad:
        print(f"  REJECTED {r['tag']}: {'; '.join(r.get('problems') or ['(no reason recorded)'])}")
    if bad:
        print()
    table = timing_table(runs)
    sp = speedup(table)
    per_round = round_sums(runs)
    path = scoring_path(runs)
    corr = None if a.no_compare else correctness(runs, a.round)
    with open(os.path.join(a.run_dir, "summary.json"), "w") as f:
        json.dump({"timing": table, "speedup": sp, "per_round": per_round, "scoring_path": path,
                   "correctness": corr, "reverified": a.reverify}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
