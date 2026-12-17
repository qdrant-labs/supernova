#!/usr/bin/env python3
"""Summarize the strong-scaling study: one or more fetched launch directories, one per N.

    python experiments/scaling/summarize.py RESULTS_DIR... [--out summary.json] [--no-compare]
                                            [--reference-round K]

Each RESULTS_DIR is what `launch_scaling.py fetch` writes (results/scaling/<launch id>/,
holding records/rank<r>/... and launch.json). A parent directory holding several of them
works too.

Prints:
  1. per N and round: each rank's search_s / scan_s / setup_s / files / rows / peak RSS, when
     its outputs were written (from the shared start), and the round's
       search      = the slowest rank's search_s (nova-bf's `bf-bench-search`: reads + filters +
                     scoring + top-K; query load, setup phase and output writes excluded)
       imbalance   = slowest rank / median rank
       merge       = `nova-bf merge` on rank 0, whole process (N > 1)
       merge_nw    = the merge without its output writes or process startup: for each
                     search, the reduce's own time minus its final write (from the merge
                     manifests: elapsed_seconds - write_seconds); the searches are merged
                     concurrently, so the slowest search's value (N > 1; 0 for N = 1)
       search+merge = search + merge_nw: the slowest rank's scan, then combining the ranks'
                     partials into the final top-K in memory; no writes, no startup, and not
                     the wait between the last rank finishing and the merge starting
       time to result = from the shared start of the scan (the barrier's start_at) until the
                     final outputs exist: the merge process's end for N > 1 (so every rank's
                     partial write and the merge are in it), the end of the single run's own
                     output write for N = 1 (a plain run, no merge);
  2. per N, the median over rounds, speedup T(1)/T(N) and efficiency speedup/N, for search
     and time to result;
  3. peak RSS per rank, the threshold exchange's health and the S3 fetch counters per rank;
  4. checks: failed / missing / timed-out ranks and their exit codes (from the records: the
     job itself always exits 0), each N's per-file lines cover every corpus file exactly
     once, one code hash and one git commit everywhere, the stack check passed, THP defrag as
     the launch intended, every rank started the scan at the shared instant, the exchange
     ran with every peer and without errors, correctness mismatches;
  5. correctness: each N's final output per search against N=1's (same round, or
     --reference-round): top-K ids identical or not, and the largest score difference.
     Scores may differ by about one float32 ULP when the GEMM shape changes; that is
     reported, not treated as a failure. Reading S3 outputs needs AWS credentials; the
     dense comparison needs about 10 GB of RAM.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaling_common as sc  # noqa: E402

ac = sc.ac

LATE_START_S = 0.5           # a rank starting its scan this long after the shared instant
RSS_WARN_GIB = 100           # a g5.8xlarge has 128 GiB, about 115 usable
EXCHANGE_ERRORS = ("publish_errors", "poll_errors", "poll_rounds_timed_out", "apply_failures",
                   "publish_failures")
FETCH_ERRORS = ("errors", "failed_parts", "head_failures")


def _jsonl(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    return [json.loads(x) for x in open(path) if x.strip()]


def _json(path: str):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def load_launch(d: str) -> dict | None:
    """One fetched launch. A rank directory without node.json (rank_run.py never started, e.g.
    the stack check failed) is kept as a failed rank; ranks with no directory at all are found
    against N."""
    rank_dirs = sorted(glob.glob(os.path.join(d, "records", "rank*")))
    launch = _json(os.path.join(d, "launch.json")) or {}
    if not rank_dirs and not launch:
        return None
    out = {"dir": d, "ranks": {}, "launch": launch}
    for rd in rank_dirs:
        m = re.fullmatch(r"rank(\d+)", os.path.basename(rd))
        if not m:
            continue
        node = _json(os.path.join(rd, "node.json"))
        r = node["rank"] if node else int(m.group(1))
        chk = os.path.join(rd, "paper_run", "check_env.txt")
        stack_ok = None
        if os.path.isfile(chk):
            stack_ok = "PINNED STACK OK" in open(chk, errors="replace").read()
        out["ranks"][r] = {"dir": rd, "node": node,
                           "runs": _jsonl(os.path.join(rd, "runs.jsonl")),
                           "merges": _jsonl(os.path.join(rd, "merge.jsonl")),
                           "stack_ok": stack_ok,
                           "job_exit": _json(os.path.join(rd, "paper_run", "job_exit.json")),
                           "aborted": _json(os.path.join(rd, "aborted.json")),
                           "finished": _json(os.path.join(rd, "finished.json"))}
    src = [v["node"] for v in out["ranks"].values() if v["node"]] + \
          [v["aborted"] for v in out["ranks"].values() if v["aborted"]] + [launch]
    n = next((x.get("n") for x in src if x.get("n")), None)
    if n is None:
        print(f"summarize: {d}: cannot tell N (no node.json, aborted.json or launch.json)",
              file=sys.stderr)
        return None
    node0 = next((v["node"] for _, v in sorted(out["ranks"].items()) if v["node"]), None) or {}
    out.update(n=n, launch_id=node0.get("launch_id") or launch.get("launch_id")
               or os.path.basename(d.rstrip("/")),
               files=node0.get("files") or launch.get("files"),
               rows=node0.get("rows") or launch.get("rows"),
               rounds=max([node0.get("rounds") or 0, launch.get("rounds") or 0]
                          + [r["round"] for v in out["ranks"].values() for r in v["runs"]]))
    return out


def find_launches(paths: list[str]) -> list[dict]:
    found = []
    for p in paths:
        cands = [p] if os.path.isdir(os.path.join(p, "records")) else \
            sorted(os.path.dirname(x) for x in glob.glob(os.path.join(p, "*", "records")))
        for c in cands:
            ld = load_launch(c)
            if ld:
                found.append(ld)
    return found


def _bfs(run: dict) -> dict:
    return (run.get("timing") or {}).get("bf_bench_search") or {}


def _rss_gib(run: dict) -> float | None:
    """The process's peak resident memory in GiB, from /usr/bin/time -v (the warmup included)."""
    for ln in (run.get("timing") or {}).get("lines") or []:
        if "Maximum resident set size" in ln:
            try:
                return int(ln.rsplit(":", 1)[1]) / 1024 ** 2
            except ValueError:
                return None
    return None


def round_rows(ld: dict) -> dict:
    """{round: {...}} for one launch."""
    out = {}
    n = ld["n"]
    for rnd in range(1, (ld["rounds"] or 0) + 1):
        per_rank = {}
        for rank in range(n):
            rk = ld["ranks"].get(rank)
            run = next((x for x in (rk or {}).get("runs", []) if x["round"] == rnd), None)
            if run is None:
                per_rank[rank] = {"ok": False, "missing": True}
                continue
            b = _bfs(run)
            pf = run.get("per_file") or []
            bar = run.get("barrier") or {}
            man = run.get("manifest") or {}
            per_rank[rank] = {
                "ok": bool(run.get("ok")), "exit_code": run.get("exit_code"),
                "timed_out": bool(run.get("timed_out")),
                "search_s": b.get("search_s"), "scan_s": b.get("scan_s"),
                "setup_s": b.get("setup_s"), "legclock_s": run.get("legclock_s"),
                "wall_s": run.get("wall_s"), "files": len(pf),
                "rows": sum(x["rows"] for x in pf), "file_ids": [x["file"] for x in pf],
                "boundary_violations": len(((run.get("boundary") or {})
                                            .get("violations")) or []),
                "clock_ok": (run.get("clock_agreement") or {}).get("ok"),
                "max_rss_gib": _rss_gib(run),
                "start_at_unix": bar.get("start_at_unix"),
                "started_unix": bar.get("started_unix"),
                "result_written_unix": (run.get("result_written") or {})
                .get("compute_returned_unix"),
                "manifest_copied": run.get("manifest_copied"),
                "exchange": man.get("threshold_exchange_stats"),
                "fetch": man.get("fetch_stats"),
                "final_results": run.get("final_results")}
        all_ok = all(v.get("ok") for v in per_rank.values())
        s = [v["search_s"] for v in per_rank.values() if v.get("search_s") is not None]
        starts = [v["start_at_unix"] for v in per_rank.values() if v.get("start_at_unix")]
        start = min(starts) if starts else None
        merge = None
        if n > 1:
            merge = next((m for m in (ld["ranks"].get(0) or {}).get("merges", [])
                          if m["round"] == rnd), None)
            mrg_ok = bool(merge and merge.get("ok"))
            mrg = merge.get("wall_s") if mrg_ok else None
            end = merge.get("ended_unix") if mrg_ok else None
            results = (merge or {}).get("results") if mrg_ok else None
            mrg_nw = (merge_no_write(ld, rnd)
                      if mrg_ok and merge.get("manifest_copied") else None)
        else:
            mrg_ok, mrg, mrg_nw = True, None, 0.0
            end = per_rank[0].get("result_written_unix") if per_rank[0].get("ok") else None
            results = per_rank[0].get("final_results")
        search = max(s) if all_ok and s else None
        med = statistics.median(s) if s else None
        ttr = (end - start) if (all_ok and mrg_ok and end and start) else None
        for v in per_rank.values():
            if v.get("result_written_unix") and start:
                v["written_after_s"] = v["result_written_unix"] - start
        out[rnd] = {"ranks": per_rank, "ok": all_ok and mrg_ok and ttr is not None,
                    "search_s": search, "median_rank_s": med,
                    "imbalance": (search / med) if search and med else None,
                    "merge_s": mrg, "merge_nw_s": mrg_nw,
                    "search_merge_s": (search + mrg_nw) if search is not None
                    and mrg_nw is not None else None,
                    "ttr_s": ttr, "start_at_unix": start,
                    "start_spread_s": (max(starts) - min(starts)) if starts else None,
                    "merge": {k: (merge or {}).get(k) for k in
                              ("ok", "exit_code", "timed_out", "error", "manifest_copied")}
                    if n > 1 else None,
                    "results": results}
    return out


def merge_no_write(ld: dict, rnd: int) -> float | None:
    """The round's merge without its output writes or process startup, from the per-search
    merge manifests rank 0 copied (manifests/r<k>.merge.<search>.json): each search's
    elapsed_seconds minus its write_seconds, the slowest search (they run concurrently).
    None when a manifest or its timing is missing (the caller also requires rank 0 to have
    copied every search's manifest)."""
    rk = ld["ranks"].get(0) or {}
    paths = sorted(glob.glob(os.path.join(rk.get("dir") or "", "manifests",
                                          f"r{rnd}.merge.*.json")))
    vals = []
    for p in paths:
        t = (_json(p) or {}).get("timing") or {}
        if t.get("elapsed_seconds") is None or t.get("write_seconds") is None:
            return None
        vals.append(t["elapsed_seconds"] - t["write_seconds"])
    return max(vals) if vals else None


def coverage(ld: dict, rows: dict) -> list[str]:
    """Every corpus file exactly once per round, from the ranks' per-file lines."""
    problems = []
    for rnd, rr in rows.items():
        if not all(v.get("ok") for v in rr["ranks"].values()):
            continue      # a failed round is reported as such, not as a coverage gap
        seen: dict[int, int] = {}
        for v in rr["ranks"].values():
            for i in v.get("file_ids", []):
                seen[i] = seen.get(i, 0) + 1
        miss = [i for i in range(ld["files"] or 0) if i not in seen]
        dup = [i for i, c in seen.items() if c > 1]
        if miss or dup:
            problems.append(f"N={ld['n']} r{rnd}: files missing {miss[:8]}, repeated {dup[:8]}")
        tot = sum(v.get("rows", 0) for v in rr["ranks"].values())
        if ld.get("rows") and tot != ld["rows"]:
            problems.append(f"N={ld['n']} r{rnd}: {tot:,} rows scanned, corpus_files.json "
                            f"says {ld['rows']:,}")
    return problems


def _text(path: str) -> str | None:
    try:
        return open(path, errors="replace").read().strip()
    except OSError:
        return None


def node_uniformity(ld: dict) -> list[str]:
    """One-node-per-rank runs: every rank should have run the same stage (stage_sha.txt) with
    the same toolchain (toolchain.txt); a node reused from an earlier run may keep an older
    one. Only ranks that recorded the file are compared."""
    out = []
    for name, what in (("stage_sha.txt", "stage hash"), ("toolchain.txt", "toolchain")):
        got = {r: _text(os.path.join(rk["dir"], "paper_run", name))
               for r, rk in sorted(ld["ranks"].items())}
        got = {r: v for r, v in got.items() if v is not None}
        if name == "toolchain.txt":
            # bash prefixes "command not found" with the script's name and line, which carries
            # the rank (job_r00.sh, job_r01.sh): drop that prefix so only the tools compare
            got = {r: re.sub(r"(?m)^\S+: line \d+: ", "", v) for r, v in got.items()}
        if len(set(got.values())) > 1:
            groups: dict = {}
            for r, v in got.items():
                groups.setdefault(v, []).append(r)
            detail = "; ".join(f"ranks {rs}: {' | '.join(v.splitlines())[:160]}"
                               for v, rs in groups.items())
            out.append(f"N={ld['n']}: ranks differ in {what} ({name}): {detail}")
    return out


def rank_checks(ld: dict, rows: dict) -> list[str]:
    """Failed, missing, aborted and timed-out ranks, exit codes, stack check, THP, late starts,
    the exchange's health, the fetch error counters."""
    out = []
    n, tag = ld["n"], f"N={ld['n']}"
    intended_thp = (ld["launch"] or {}).get("thp_defrag")
    for rank in range(n):
        rk = ld["ranks"].get(rank)
        if rk is None:
            out.append(f"{tag} rank {rank}: no records at all (the node never uploaded: killed, "
                       f"or the job never reached the upload)")
            continue
        nd, ab, je = rk["node"], rk["aborted"], rk["job_exit"]
        on_node = nd is None or bool(nd.get("instance_id"))
        if nd is None:
            why = (ab or {}).get("why") or "no aborted.json either"
            out.append(f"{tag} rank {rank}: FAILED, no node.json: rank_run.py never started "
                       f"({why})")
        elif ab:
            out.append(f"{tag} rank {rank}: FAILED, rank_run.py did not finish: {ab.get('why')}")
        rc = (je or {}).get("rc")
        if rc is None and (ab or {}).get("rc") is not None:
            rc = ab["rc"]
        if rc not in (None, 0):
            out.append(f"{tag} rank {rank}: job exit code {rc} (paper_run.sh around "
                       f"rank_run.py; the SkyPilot job itself exits 0)")
        if on_node and je is None and ab is None:
            out.append(f"{tag} rank {rank}: no job_exit.json (the paper_run records were not "
                       f"uploaded)")
        if rk["stack_ok"] is False:
            out.append(f"{tag} rank {rank}: check_env.txt has no PINNED STACK OK")
        elif rk["stack_ok"] is None and on_node:
            out.append(f"{tag} rank {rank}: no stack check record (paper_run/check_env.txt "
                       f"missing)")
        if nd and nd.get("instance_id"):
            want = nd.get("thp_defrag_intended") or intended_thp
            have = nd.get("thp_defrag") or ""
            if not want:
                out.append(f"{tag} rank {rank}: no intended THP defrag mode recorded "
                           f"(actual: {have})")
            elif want == "auto":
                pass    # the launch left the OS default; node.json records what it was
            elif f"[{want}]" not in have:
                out.append(f"{tag} rank {rank}: THP defrag {have!r}, the launch set {want!r}")
        for p in (nd or {}).get("problems") or []:
            out.append(f"{tag} rank {rank}: {p}")
    for rnd, rr in rows.items():
        for rank, v in sorted(rr["ranks"].items()):
            where = f"{tag} rank {rank} r{rnd}"
            if v.get("missing"):
                if ld["ranks"].get(rank) and ld["ranks"][rank]["node"]:
                    out.append(f"{where}: no run record (the rank stopped before this round)")
                continue
            if v.get("timed_out"):
                out.append(f"{where}: TIMED OUT and killed (exit {v.get('exit_code')})")
            elif not v.get("ok"):
                out.append(f"{where}: the rank's run FAILED (exit {v.get('exit_code')}; see its "
                           f"log); the round is left out")
            if v.get("boundary_violations"):
                out.append(f"{where}: {v['boundary_violations']} clock boundary violation(s)")
            if v.get("ok") and v.get("clock_ok") is False:
                out.append(f"{where}: LegClock and nova-bf's search_s disagree "
                           f"(clock_agreement)")
            if v.get("ok") and v.get("started_unix") and v.get("start_at_unix"):
                late = v["started_unix"] - v["start_at_unix"]
                if late > LATE_START_S:
                    out.append(f"{where}: started the scan {late:.2f} s after the shared "
                               f"start (limit {LATE_START_S} s)")
            if v.get("ok") and not v.get("start_at_unix"):
                out.append(f"{where}: no start barrier record")
            if v.get("ok") and not v.get("manifest_copied"):
                out.append(f"{where}: the compute manifest was not copied (no exchange or "
                           f"fetch counters)")
            ex = v.get("exchange")
            if n > 1 and v.get("ok") and ex is not None:
                if not ex.get("enabled"):
                    out.append(f"{where}: threshold exchange NOT enabled "
                               f"({ex.get('reason') or 'no reason recorded'})")
                else:
                    seen = ex.get("peer_ranks_seen") or 0
                    if seen < n - 1:
                        out.append(f"{where}: threshold exchange saw {seen} of {n - 1} peers")
                    errs = {k: ex.get(k) for k in EXCHANGE_ERRORS if ex.get(k)}
                    if errs:
                        out.append(f"{where}: threshold exchange errors {errs}")
            fe = {k: (v.get("fetch") or {}).get(k) for k in FETCH_ERRORS
                  if (v.get("fetch") or {}).get(k)}
            if fe:
                out.append(f"{where}: S3 fetch errors {fe}")
            if (v.get("max_rss_gib") or 0) > RSS_WARN_GIB:
                out.append(f"{where}: peak RSS {v['max_rss_gib']:.1f} GiB, near the node's "
                           f"128 GiB")
        if rr["start_spread_s"] and rr["start_spread_s"] > 0.01:
            out.append(f"{tag} r{rnd}: ranks recorded different shared start instants "
                       f"(spread {rr['start_spread_s']:.3f} s)")
        m = rr.get("merge")
        if n > 1 and m is not None and not m.get("ok"):
            if m.get("timed_out"):
                out.append(f"{tag} r{rnd}: the merge TIMED OUT and was killed")
            elif m.get("ok") is None:
                out.append(f"{tag} r{rnd}: no merge record")
            else:
                out.append(f"{tag} r{rnd}: the merge FAILED "
                           f"({m.get('error') or 'exit ' + str(m.get('exit_code'))})")
        if n > 1 and m and m.get("ok") and not m.get("manifest_copied"):
            out.append(f"{tag} r{rnd}: the merge manifest was not copied")
    return out


def fmt(v, p=1) -> str:
    return "-" if v is None else f"{v:.{p}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default=None, help="summary.json (default: beside the first dir)")
    ap.add_argument("--no-compare", action="store_true", help="timing only (no output reads)")
    ap.add_argument("--reference-round", type=int, default=None,
                    help="compare every N against this N=1 round (default: the same round)")
    a = ap.parse_args(argv)

    launches = find_launches(a.dirs)
    if not launches:
        print("summarize: no records found", file=sys.stderr)
        return 2
    by_n: dict[int, list[dict]] = {}
    for ld in launches:
        by_n.setdefault(ld["n"], []).append(ld)
    dup = {n: [x["launch_id"] for x in v] for n, v in by_n.items() if len(v) > 1}
    if dup:
        print(f"NOTE: several launches for one N (rounds pooled across them): {dup}\n")

    # per N: rounds numbered across launches (a second launch's round 1 follows the first's)
    table, checks = {}, []
    for n in sorted(by_n):
        rows, k = {}, 0
        for ld in sorted(by_n[n], key=lambda x: x["launch_id"]):
            rr = round_rows(ld)
            ld["round_rows"] = rr
            checks += coverage(ld, rr)
            checks += rank_checks(ld, rr) + node_uniformity(ld)
            for rnd in sorted(rr):
                k += 1
                rows[k] = dict(rr[rnd], launch_id=ld["launch_id"], launch_round=rnd)
        table[n] = rows

    print("PER RANK (seconds; search_s = nova-bf's bf-bench-search, setup excluded; written = "
          "the rank's outputs written, from the shared start; RSS = peak, GiB)\n")
    for n, rows in table.items():
        for k, rr in rows.items():
            print(f"N={n} round {k} ({rr['launch_id']} r{rr['launch_round']}):")
            for rank, v in sorted(rr["ranks"].items()):
                state = ("" if v.get("ok") else "  MISSING" if v.get("missing")
                         else "  TIMED OUT" if v.get("timed_out") else "  FAILED")
                print(f"   rank {rank:>2}: search {fmt(v.get('search_s')):>8} scan "
                      f"{fmt(v.get('scan_s')):>8} setup {fmt(v.get('setup_s')):>6} "
                      f"written {fmt(v.get('written_after_s')):>8} "
                      f"files {v.get('files', 0):>4} rows {v.get('rows', 0):>12,} "
                      f"RSS {fmt(v.get('max_rss_gib')):>6}" + state)
    print("\nPER N AND ROUND (ttr = time to result: shared start to the final outputs written)\n")
    print(f"{'N':>3} {'rnd':>4} {'search':>9} {'median':>9} {'imbal':>6} {'merge':>8} "
          f"{'merge_nw':>8} {'srch+mrg':>9} {'ttr':>9}")
    for n, rows in table.items():
        for k, rr in rows.items():
            print(f"{n:>3} {k:>4} {fmt(rr['search_s']):>9} {fmt(rr['median_rank_s']):>9} "
                  f"{fmt(rr['imbalance'], 3):>6} {fmt(rr['merge_s']):>8} "
                  f"{fmt(rr['merge_nw_s']):>8} {fmt(rr['search_merge_s']):>9} "
                  f"{fmt(rr['ttr_s']):>9}"
                  + ("" if rr["ok"] else "  (incomplete)"))

    def med(n, key):
        vals = [rr[key] for rr in table[n].values() if rr["ok"] and rr[key] is not None]
        return statistics.median(vals) if vals else None

    summary = {}
    print("\nSCALING (medians over rounds; speedup = T(1)/T(N), efficiency = speedup / N)\n")
    print(f"{'':>3} {'--------- search ---------':>26} {'':>6} {'':>8} "
          f"{'----- time to result -----':>26}")
    print(f"{'N':>3} {'search':>9} {'speedup':>8} {'eff':>6} {'imbal':>6} {'merge':>8} "
          f"{'ttr':>9} {'speedup':>8} {'eff':>6} {'srch+mrg':>9} {'speedup':>8} {'eff':>6}")
    t1s = med(1, "search_s") if 1 in table else None
    t1e = med(1, "ttr_s") if 1 in table else None
    t1m = med(1, "search_merge_s") if 1 in table else None
    for n in table:
        s, e = med(n, "search_s"), med(n, "ttr_s")
        sm = med(n, "search_merge_s")
        sp_s = t1s / s if t1s and s else None
        sp_e = t1e / e if t1e and e else None
        sp_m = t1m / sm if t1m and sm else None
        summary[n] = {"search_s": s, "ttr_s": e, "merge_s": med(n, "merge_s"),
                      "merge_nw_s": med(n, "merge_nw_s"), "search_merge_s": sm,
                      "speedup_search_merge": sp_m,
                      "efficiency_search_merge": sp_m / n if sp_m else None,
                      "imbalance": med(n, "imbalance"), "speedup_search": sp_s,
                      "efficiency_search": sp_s / n if sp_s else None, "speedup_ttr": sp_e,
                      "efficiency_ttr": sp_e / n if sp_e else None,
                      "rounds_ok": sum(rr["ok"] for rr in table[n].values()),
                      "rounds": len(table[n])}
        x = summary[n]
        print(f"{n:>3} {fmt(s):>9} {fmt(sp_s, 2):>8} {fmt(x['efficiency_search'], 2):>6} "
              f"{fmt(x['imbalance'], 3):>6} {fmt(x['merge_s']):>8} {fmt(e):>9} "
              f"{fmt(sp_e, 2):>8} {fmt(x['efficiency_ttr'], 2):>6} {fmt(sm):>9} "
              f"{fmt(sp_m, 2):>8} {fmt(x['efficiency_search_merge'], 2):>6}"
              + ("" if x["rounds_ok"] == x["rounds"]
                 else f"  ({x['rounds_ok']} of {x['rounds']} rounds ok)"))

    print("\nPEAK RSS per rank (GiB, /usr/bin/time -v, warmup included; node: 128 GiB)\n")
    for n, rows in table.items():
        vals = [(k, rank, v.get("max_rss_gib")) for k, rr in rows.items()
                for rank, v in sorted(rr["ranks"].items())]
        got = [x for x in vals if x[2] is not None]
        if not got:
            print(f"  N={n:>2}: no RSS recorded")
            continue
        top = max(got, key=lambda x: x[2])
        print(f"  N={n:>2}: max {top[2]:.1f} (round {top[0]} rank {top[1]}); per rank: "
              + ", ".join(f"r{k}/{rank}={g:.1f}" for k, rank, g in got[:16])
              + (" ..." if len(got) > 16 else ""))

    print("\nEXCHANGE AND S3 FETCH per rank (exchange: enabled, peers seen, errors; fetch: "
          "rust_fetch counters of the whole process, warmup included)\n")
    for n, rows in table.items():
        for k, rr in rows.items():
            for rank, v in sorted(rr["ranks"].items()):
                if v.get("missing"):
                    continue
                ex = v.get("exchange") or {}
                fe = v.get("fetch") or {}
                exs = ("-" if not ex else
                       f"{'on' if ex.get('enabled') else 'off'} peers "
                       f"{ex.get('peer_ranks_seen', '-')}/{n - 1} errors "
                       f"{sum(ex.get(x) or 0 for x in EXCHANGE_ERRORS)}"
                       + ("" if ex.get("enabled") else f" ({ex.get('reason')})"))
                fes = " ".join(f"{x}={fe.get(x)}" for x in
                               ("gets", "retries", "stalls", "slow_retries", "part_timeouts",
                                "errors", "failed_parts") if x in fe) or "-"
                print(f"  N={n:>2} round {k} rank {rank:>2}: exchange {exs}; fetch {fes}")

    shas, commits, dirty = {}, {}, []
    nodes = []
    for ld in sorted(launches, key=lambda x: (x["n"], x["launch_id"])):
        lc = (ld["launch"] or {}).get("commit")
        if lc:
            commits.setdefault(lc, []).append(f"N={ld['n']} launch")
        if (ld["launch"] or {}).get("dirty"):
            dirty.append(f"N={ld['n']} {ld['launch_id']} (launch.json)")
        for rank, rk in sorted(ld["ranks"].items()):
            nd = rk["node"]
            if nd is None:
                continue
            shas.setdefault(nd.get("paper_code_sha"), []).append(f"N={ld['n']}/r{rank}")
            if nd.get("git_commit"):
                commits.setdefault(nd["git_commit"], []).append(f"N={ld['n']}/r{rank}")
            if nd.get("git_dirty"):
                dirty.append(f"N={ld['n']}/r{rank}")
            nodes.append({"n": ld["n"], "rank": rank, "instance_id": nd.get("instance_id"),
                          "az": nd.get("availability_zone"),
                          "gpu_uuid": [g.get("uuid") for g in nd.get("gpus") or []],
                          "code_sha": nd.get("paper_code_sha"),
                          "git_commit": nd.get("git_commit"), "stack_ok": rk["stack_ok"]})
    if len(shas) > 1:
        checks.append(f"ranks ran different code: { {k: v[:4] for k, v in shas.items()} }")
    if len(commits) > 1:
        checks.append(f"launches staged different git commits: "
                      f"{ {k[:12]: v[:4] for k, v in commits.items()} }")
    if dirty:
        checks.append(f"staged from a dirty working tree (--allow-dirty): {dirty[:6]}")

    corr = {}
    if not a.no_compare and 1 in table:
        print("\nCORRECTNESS: each N's final (merged) output vs N=1's plain run, per search\n")
        for n in table:
            if n == 1:
                continue
            for k, rr in table[n].items():
                ref = table[1].get(a.reference_round or k) or table[1].get(min(table[1]))
                if not (rr.get("results") and ref and ref.get("results")):
                    print(f"  N={n} round {k}: no final outputs to compare")
                    continue
                for name in sc.SEARCHES:
                    try:
                        c = ac.compare(ref["results"][name], rr["results"][name])
                    except Exception as exc:  # noqa: BLE001  report and go on
                        c = {"error": f"{type(exc).__name__}: {exc}"}
                    corr.setdefault(n, {}).setdefault(k, {})[name] = c
                    print(f"  N={n} r{k} {name}: {ac.verdict(c)}")
                    if "error" in c:
                        checks.append(f"N={n} r{k} {name}: comparison failed: {c['error']}")
                    elif not c.get("ids_identical"):
                        checks.append(f"N={n} r{k} {name}: top-k ids differ from N=1 "
                                      f"({c['queries_order_differ']} queries by order, "
                                      f"{c['queries_members_differ']} by membership, "
                                      f"{c['queries_len_differ']} by length)")

    print("\nCHECKS\n")
    for c in checks or ["all clear: every rank ok, coverage exact, one code hash and commit, "
                        "stack checks passed, exchange healthy, outputs identical"]:
        print(f"  {c}")
    print("\nNODES")
    for x in nodes:
        print(f"  N={x['n']:>2} rank {x['rank']:>2}: {x['instance_id']} {x['az']} "
              f"GPU {','.join(u or '-' for u in x['gpu_uuid'])} code {str(x['code_sha'])[:12]} "
              f"commit {str(x['git_commit'])[:12]}")

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.dirs[0].rstrip("/"))),
                                "scaling_summary.json")
    for rows in table.values():
        for rr in rows.values():
            for v in rr["ranks"].values():
                v.pop("file_ids", None)
    with open(out, "w") as f:
        json.dump({"per_round": table, "scaling": summary, "checks": checks, "nodes": nodes,
                   "correctness": corr}, f, indent=1, default=str)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
