#!/usr/bin/env python3
"""Summarize pruning ablation results from run_ablation.py.

Usage:
    python experiments/ablation/pruning/summarize.py RUN_DIR
        [--no-compare] [--round N] [--reverify]

Reports per-round and median runtimes using four clocks:
    LegClock   timed search pass, excluding output writes (primary metric)
    e2e        query loading, setup, scan, sorting, and output writes
    search_s   nova-bf's internal search timer
    wall       full process time, including startup, warmup, and exit

Also reports:
- Pruning speedup (OFF / ON) and seconds saved per modality.
- Pruning state and effectiveness counters for each run.
- ON/OFF top-k comparisons, including differences in IDs, order, and scores.

Failed or rejected runs are excluded from timing results. Correctness
differences are reported but do not invalidate runs.

--reverify repeats the timing and pruning-state checks before summarizing.

Results are also saved to RUN_DIR/summary.json.
Reading S3 outputs requires AWS credentials.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from ablation_common import (METRICS_E2E, compare, load_runs, reverify,  # noqa: E402
                             round_values, timing_table, verdict)

# kept in step with run_ablation.MODALITIES (not imported: summarize must run anywhere the run
# directory is, without the driver's checks)
MODALITIES = {
    "dense": ("dense_on", "dense_off", "dense_cosine",
              "two-pass fp16 screen: `tiles` rescoring sums in a different order, so scores may "
              "move by a few float32 ULPs and near-tied hits may swap"),
    "sparse": ("sparse_on", "sparse_off", "sparse_dot",
               "block skip: live cells are scored exactly as without it, so the output should be "
               "identical (a rare 1-ULP sparse nondeterminism has been seen between repeats)"),
    "mv": ("mv_on", "mv_off", "multivector_maxsim",
           "fp16 prune: surviving pairs are rescored in fp32 with a different GEMM shape, so "
           "scores may move by about one ULP and exact ties may reorder"),
}
CONFIGS = [c for m in MODALITIES.values() for c in m[:2]]


def speedup(table: dict) -> dict:
    print("PRUNING SPEEDUP per modality (OFF median / ON median)\n")
    out = {}
    for mod, (on, off, _, _) in MODALITIES.items():
        out[mod] = {}
        for key, label in METRICS_E2E:
            a, b = table[on][key]["median"], table[off][key]["median"]
            if a is None or b is None:
                out[mod][key] = None
                if key == "legclock_s":
                    print(f"  {mod:<7} {label:<9} incomplete: on {a}, off {b}")
                continue
            out[mod][key] = {"on": a, "off": b, "speedup": b / a, "saved_s": b - a}
            print(f"  {mod:<7} {label:<9} on {a:9.1f}   off {b:9.1f}   speedup {b / a:5.2f}x   "
                  f"saved {b - a:8.1f} s")
    print()
    return out


def round_ratios(runs: list[dict]) -> dict:
    """Per modality and clock (LegClock, e2e): each round's OFF / ON ratio where both runs of
    the round succeeded, and the median of those ratios."""
    print("PRUNING SPEEDUP per round (OFF / ON of the same round)\n")
    out = {}
    for mod, (on, off, _, _) in MODALITIES.items():
        out[mod] = {}
        for key, label in (("legclock_s", "LegClock"), ("e2e_s", "e2e")):
            a, b = round_values(runs, on, key), round_values(runs, off, key)
            per = {r: {"on": a[r], "off": b[r], "speedup": b[r] / a[r]}
                   for r in sorted(set(a) & set(b)) if a[r]}
            if not per:
                out[mod][key] = None
                continue
            med = statistics.median(v["speedup"] for v in per.values())
            out[mod][key] = {"rounds": per, "median_speedup": med}
            cells = "  ".join(f"r{r} {v['speedup']:.2f}x" for r, v in per.items())
            print(f"  {mod:<7} {label:<9} {cells}   median {med:.2f}x")
    print()
    return out


def mechanism_states(runs: list[dict]) -> dict:
    """Per timed run: the variant's knob, whether its mechanism was permitted, and every field
    nova-bf uses to say a mechanism or kernel was switched off (None everywhere = intact)."""
    print("MECHANISM STATE per timed run (from each manifest)\n")
    out = {}
    for r in sorted((r for r in runs if r["kind"] == "timed"),
                    key=lambda r: (CONFIGS.index(r["config"]) if r["config"] in CONFIGS else 99,
                                   r["round"])):
        st = (r.get("pruning") or {}).get("state")
        if not st:
            continue
        tp, bs, sp = st["twopass"], st["block_skip"], st["sparse_posting"]
        mv = st.get("mv_prune") or {}
        mod = r.get("modality")
        if mod == "dense":
            own = (f"two_pass={st['params'].get('two_pass')} permitted={tp.get('permitted')} "
                   f"unavailable={tp.get('unavailable')} row_max={tp.get('row_max')} "
                   f"tile_kernel_unavailable={tp.get('tile_rescore_unavailable')}")
        elif mod == "sparse":
            own = (f"block_skip={bs.get('mode')} disabled={bs.get('disabled')} "
                   f"posting_kernel_unavailable={sp.get('unavailable')}")
        else:
            own = (f"multivector_prune={mv.get('policy')} permitted={mv.get('permitted')} "
                   f"uncertified={mv.get('uncertified')} "
                   f"disabled_by_audit={mv.get('disabled_by_audit')}")
        topk = (st.get("topk_kernel") or {}).get("unavailable")
        out[r["tag"]] = {"device": st.get("device"), "mechanism": own, "topk_unavailable": topk}
        print(f"  {r['tag']:<16} [{st.get('device')}] {own} | topk_unavailable={topk}"
              + ("" if r.get("ok") else "  (rejected)"))
    print()
    return out


def _f(v, spec=".3f"):
    return "-" if v is None else format(v, spec)


def counters(runs: list[dict]) -> dict:
    """What the pruning did, per timed run, from the manifest state the driver recorded."""
    print("PRUNING COUNTERS (timed runs, from each run's manifest)\n")
    out = {}
    for r in sorted((r for r in runs if r["kind"] == "timed"),
                    key=lambda r: (CONFIGS.index(r["config"]) if r["config"] in CONFIGS else 99,
                                   r["round"])):
        st = (r.get("pruning") or {}).get("state")
        if not st:
            print(f"  {r['tag']:<16} no state ({'; '.join(r.get('problems') or [])})")
            continue
        sel = st["selection_threshold"]
        line = f"  {r['tag']:<16} selection live {_f(sel.get('live_fraction'))}"
        mod = r.get("modality")
        if mod == "dense":
            tp = st["twopass"]
            line += (f" | two-pass {tp.get('policy')}: slices {tp.get('slices_twopass')} two-pass / "
                     f"{tp.get('slices_plain')} plain, live rows {_f(tp.get('live_fraction'))}, "
                     f"live tile pairs {_f(tp.get('tile_live_fraction'))}")
        elif mod == "sparse":
            bs = st["block_skip"]
            line += (f" | block skip {bs.get('mode')}: slices {bs.get('slices')}, dead sub-blocks "
                     f"{_f(bs.get('dead_fraction'))}, dead programs "
                     f"{_f(bs.get('dead_program_fraction'))}")
        elif mod == "mv":
            mv = st.get("mv_prune") or {}
            line += (f" | mv prune {mv.get('policy')}: launches {mv.get('launches')} of "
                     f"{mv.get('calls')} calls, pruned pairs {_f(mv.get('pruned_fraction'))}")
        print(line)
        for n in (r.get("pruning") or {}).get("notes", []):
            print(f"  {'':<16} note: {n}")
        out[r["tag"]] = st
    print()
    return out


def correctness(runs: list[dict], want_round: int | None) -> dict:
    ok = [r for r in runs if r["kind"] == "timed" and r.get("ok") and r.get("results")]
    by = {(r["config"], r["round"]): r for r in ok}
    print("CORRECTNESS: per modality, the ON output against the OFF output of the same round\n")
    out = {}
    for mod, (on, off, search, expect) in MODALITIES.items():
        rounds = sorted({r for (c, r) in by if c == on} & {r for (c, r) in by if c == off})
        if want_round is not None:
            rounds = [r for r in rounds if r == want_round]
        if not rounds:
            print(f"  {mod}: no round with both an ON and an OFF output")
            out[mod] = None
            continue
        rnd = rounds[0]
        a_run, b_run = by[(off, rnd)], by[(on, rnd)]
        try:
            c = compare(a_run["results"][search], b_run["results"][search])
        except Exception as exc:  # noqa: BLE001  report and go on to the next modality
            c = {"error": f"{type(exc).__name__}: {exc}"}
        c.update(round=rnd, off=a_run["results"].get(search), on=b_run["results"].get(search),
                 expected=expect)
        out[mod] = c
        print(f"  {mod} ({search}, r{rnd}, {c.get('queries_a', '?')} queries): {verdict(c)}")
        print(f"      expected: {expect}")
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
        runs = reverify_pruning(a.run_dir, runs)
    bad = [r for r in runs if not r.get("ok")]
    for r in bad:
        print(f"  REJECTED {r['tag']}: {'; '.join(r.get('problems') or ['(no reason recorded)'])}")
    if bad:
        print()
    table = timing_table(runs, CONFIGS, width=12, metrics=METRICS_E2E)
    sp = speedup(table)
    per_round = round_ratios(runs)
    states = mechanism_states(runs)
    cnt = counters(runs)
    corr = None if a.no_compare else correctness(runs, a.round)
    with open(os.path.join(a.run_dir, "summary.json"), "w") as f:
        json.dump({"timing": table, "speedup": sp, "per_round": per_round,
                   "mechanism_states": states, "counters": cnt, "correctness": corr,
                   "reverified": a.reverify}, f, indent=1, default=str)
    return 0


def reverify_pruning(run_dir: str, runs: list[dict]) -> list[dict]:
    """ablation_common.reverify plus the driver's pruning-state check (imported from the
    driver here only, so the plain summary never needs it)."""
    sys.path.insert(0, HERE)
    import run_ablation as drv
    try:
        need = json.load(open(os.path.join(run_dir, "run.json"))).get("require_engaged", True)
    except (OSError, ValueError):
        need = True

    def extra(run, rec, man):
        rec["kind"] = run["kind"]
        rec["config"] = run["config"]
        drv.add_mechanism(rec, man, need)
    return reverify(run_dir, runs, extra)


if __name__ == "__main__":
    sys.exit(main())
