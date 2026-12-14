#!/usr/bin/env python3
"""Launch and manage strong-scaling experiments using SkyPilot.

Run from benchmarks/ with bench and nova_bf installed.

Commands:
    list-corpus [--files 1008]
        Generate corpus_files.json, fixing the files and row count
        across all GPU counts.

    estimate [--n ...] [--rounds R]
        Estimate runtime, resource usage, and cost.

    launch --dry-run [--n 1 2 4 8 16]
        Preview SkyPilot tasks and commands without launching.

    launch --n N --creds-expire EXPIRATION
        Launch an N-node cluster. Validate resource quotas, credential
        lifetime, and repository state before staging the code.

    fetch --launch-id ID [--out DIR]
        Download run records for summarize.py.

Each node builds the staged code, prewarms the environment, sets THP
defrag, and runs rank_run.py through paper_run.sh.

Real launches accept one GPU count at a time. Job outcomes are recorded
rather than returned as exit codes, preventing SkyPilot from cancelling
other ranks before they upload their records.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaling_common as sc  # noqa: E402

ac = sc.ac
REPO = os.path.dirname(sc.CB)
RESULTS = os.path.join(sc.CB, "results", "scaling")
LOCAL_QUERIES = os.path.join(REPO, "fineweb_redo_files", sc.QUERIES_NAME)
EXP = {"name": "filtered_novabf_scaling", "modality": "filtered"}
# bench launch ships and builds nova-bf's native text scanner only for experiment names that
# start with `filtered` (bench/launch.py _family); filtered_text needs it

# ---------------------------------------------------------------------------------------------
# the time / cost model (minutes unless noted); see README.md "Time and cost"
# ---------------------------------------------------------------------------------------------
S_PER_FILE = (7.0, 13.0)    # shared_all seconds per FineWeb file on one A10G, low / high
STARTUP_MIN = {"provision": 6, "build": 3, "prewarm": 8, "stack_check": 2}
# per round, low / high: process start and imports, the 1-file warmup (all four searches over
# every query, its output on local disk), query load, setup phase (kernel compiles), the
# output writes (the 100k x 1000 dense top-K dominates), manifest copy and record upload
ROUND_OVERHEAD_MIN = (10, 15)
MERGE_MIN = 4               # nova-bf merge on rank 0, all four searches (N > 1 only)
IMBALANCE = 1.05            # slowest rank vs an even split
IDLE_DOWN_MIN = 5           # autostop after the job (sky launch -i 5 --down)
# time limits on the node, as multiples of the high estimate (see timeouts())
TIMEOUT_FACTOR = 2.5
MIN_ROUND_TIMEOUT_MIN = 30
MIN_MERGE_TIMEOUT_MIN = 30
THP_MODES = ("always", "defer", "defer+madvise", "madvise", "never")


def estimate(n: int, rounds: int, files: int, s_file: float, overhead_min: float) -> dict:
    search_h = files / n * s_file * IMBALANCE / 3600
    startup_h = sum(STARTUP_MIN.values()) / 60
    round_h = search_h + (overhead_min + (MERGE_MIN if n > 1 else 0)) / 60
    job_h = startup_h + rounds * round_h
    node_h = n * (job_h + IDLE_DOWN_MIN / 60)
    return {"n": n, "search_h": search_h, "round_h": round_h, "job_h": job_h, "node_h": node_h,
            "cost": node_h * sc.PRICE_PER_HOUR}


def estimate_table(ns: list[int], rounds: int, files: int) -> list[dict]:
    rows = []
    for n in ns:
        lo = estimate(n, rounds, files, S_PER_FILE[0], ROUND_OVERHEAD_MIN[0])
        hi = estimate(n, rounds, files, S_PER_FILE[1], ROUND_OVERHEAD_MIN[1])
        rows.append({"n": n, "vcpus": n * sc.VCPUS_PER_NODE, "lo": lo, "hi": hi})
    return rows


def high_estimate(n: int, rounds: int, files: int) -> dict:
    return estimate(n, rounds, files, S_PER_FILE[1], ROUND_OVERHEAD_MIN[1])


def timeouts(n: int, files: int, a) -> dict:
    """The node's time limits in seconds, from the high estimate of one round (explicit
    --round-timeout-s / --merge-timeout-s override). round: one rank process (warmup, barrier
    wait, scan, writes); rank 0 also waits this long for its peers' done markers. merge: the
    merge process. merge_wait: how long the other ranks wait for the merge. barrier: the start
    barrier's wait, kept within half a round so a missing peer fails the round early."""
    hi = high_estimate(n, 1, files)
    overhead_h = ROUND_OVERHEAD_MIN[1] / 60
    rnd = a.round_timeout_s or max(MIN_ROUND_TIMEOUT_MIN * 60,
                                   a.timeout_factor * (hi["search_h"] + overhead_h) * 3600)
    mrg = a.merge_timeout_s or max(MIN_MERGE_TIMEOUT_MIN * 60,
                                   a.timeout_factor * MERGE_MIN * 60)
    return {"round_s": rnd, "merge_s": mrg, "merge_wait_s": rnd + mrg,
            "barrier_s": min(a.barrier_timeout_s, rnd / 2)}


def git_state() -> dict:
    """The commit HEAD names and the uncommitted paths a stage would ship (bench launch's own
    rule: the benchmarks tree, nova-bf, the text scanner)."""
    from bench import launch as bl
    dirty = bl.dirty_paths(bl.shipped_paths(EXP))
    return {"commit": bl._git("rev-parse", "HEAD").strip(), "dirty": bool(dirty),
            "dirty_paths": dirty}


def print_estimate(ns: list[int], rounds: int, files: int, quota: int) -> None:
    rows = estimate_table(ns, rounds, files)
    print(f"time / cost model: {files} files, {rounds} round(s), {S_PER_FILE[0]:g}-"
          f"{S_PER_FILE[1]:g} s/file, startup {sum(STARTUP_MIN.values())} min/node, "
          f"{ROUND_OVERHEAD_MIN[0]}-{ROUND_OVERHEAD_MIN[1]} min/round overhead + {MERGE_MIN} min "
          f"merge (N > 1), ${sc.PRICE_PER_HOUR}/h g5.8xlarge\n")
    print(f"{'N':>3} {'vCPU':>5} {'search/round':>14} {'job wall':>12} {'node-hours':>12} "
          f"{'cost':>14}  quota")
    tot = [0.0, 0.0]
    for r in rows:
        lo, hi = r["lo"], r["hi"]
        ok = "ok" if r["vcpus"] <= quota else f"BLOCKED (> {quota})"
        print(f"{r['n']:>3} {r['vcpus']:>5} {lo['search_h'] * 60:>6.0f}-{hi['search_h'] * 60:<4.0f}min "
              f"{lo['job_h']:>5.2f}-{hi['job_h']:<5.2f}h {lo['node_h']:>5.1f}-{hi['node_h']:<5.1f}h "
              f"${lo['cost']:>5.0f}-{hi['cost']:<5.0f}   {ok}")
        if r["vcpus"] <= quota:
            tot[0] += lo["cost"]
            tot[1] += hi["cost"]
    print(f"\ntotal for the N that fit the quota: ${tot[0]:.0f}-{tot[1]:.0f}")


# ---------------------------------------------------------------------------------------------
# list-corpus
# ---------------------------------------------------------------------------------------------
def cmd_list_corpus(a) -> int:
    from concurrent.futures import ThreadPoolExecutor

    from nova_bf.compute import filter_corpus_files
    from nova_bf.io import Store

    paths = ac.read_paths(sc.SECTION)
    corpus = a.corpus or (paths.get("READ", "") + "/")
    if corpus == "/":
        print("list-corpus: no corpus: set BENCH_READ or the [novabf_scaling] READ", file=sys.stderr)
        return 2
    st = Store(ac.with_region(corpus, a.region) if "://" in corpus else corpus)
    listed = filter_corpus_files(st.list_parquets(), None, None)
    keep = listed[:a.files]
    if len(keep) < a.files:
        print(f"list-corpus: only {len(keep)} files listed", file=sys.stderr)
        return 2

    def rows(f):
        return st.read_metadata(f.read_path).num_rows
    with ThreadPoolExecutor(32) as ex:
        counts = list(ex.map(rows, keep))
    files = [{"key": f.key, "size": f.size, "rows": n} for f, n in zip(keep, counts)]
    total = sum(counts)
    first101 = sum(counts[:101])
    doc = {"corpus": corpus, "listed_utc": ac.utc_stamp(), "corpus_files_listed": len(listed),
           "selection": f"the first {a.files} files in nova-bf's listing order (Store.list_parquets)",
           "files_total": len(files), "rows_total": total, "rows_first_101": first101,
           "files": files}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"list-corpus: {len(listed)} files listed; kept the first {len(files)}: {total:,} rows "
          f"(first 101: {first101:,}; FineWeb-100M is 100,032,238) -> {a.out}")
    if first101 != 100_032_238 and a.files >= 101:
        print("  WARNING: the first 101 files are not FineWeb-100M's row count: the corpus "
              "listing changed since the paper's runs", file=sys.stderr)
    for n in sc.ALL_N:
        per = [sum(counts[i] for i in sc.stride(len(counts), n, r)) for r in range(n)]
        print(f"  N={n:>2}: rows per rank {min(per):,}-{max(per):,} (max/mean "
              f"{max(per) / (total / n):.3f})")
    return 0


# ---------------------------------------------------------------------------------------------
# launch
# ---------------------------------------------------------------------------------------------
def run_block(n: int, a, launch_id: str, queries_arg: str, git: dict, files: int) -> str:
    from bench import launch as bl
    w = bl.remote_stage(launch_id)
    rdir = f"{bl.RES}/novabf_scaling_{launch_id}"
    pr = f"{rdir}/paper_run_rank$SKYPILOT_NODE_RANK"
    runlog = f"{w}/run_rank$SKYPILOT_NODE_RANK.log"
    to = timeouts(n, files, a)
    rank_args = (f"--n {n} --rounds {a.rounds} --launch-id {launch_id} "
                 f"--write \"$WRITE\" --corpus \"$READ/\" --queries {queries_arg} "
                 f"--merge-jobs {a.merge_jobs} --barrier-timeout-s {to['barrier_s']:.0f} "
                 f"--round-timeout-s {to['round_s']:.0f} --merge-timeout-s {to['merge_s']:.0f} "
                 f"--merge-wait-timeout-s {to['merge_wait_s']:.0f} "
                 f"--thp-defrag {a.thp_defrag} --git-commit {git['commit']} "
                 f"--git-dirty {int(git['dirty'])}")
    thp = "/sys/kernel/mm/transparent_hugepage/defrag"
    L = ["set -uo pipefail",
         f"W={w}; mkdir -p {bl.RES} ~/data {rdir}; cd $W",
         f'log() {{ echo "[$(date -u +%FT%TZ)] rank $SKYPILOT_NODE_RANK $*" | tee -a {bl.RES}/progress.log; }}',
         bl.PATHS_LINE,
         *bl.build_lines(EXP),
         *bl.prewarm_lines(),
         f'log "STEP thp (transparent huge page defrag = {a.thp_defrag}, before any timed run)"',
         f"sudo sh -c 'echo {a.thp_defrag} > {thp}' "
         '|| log "WARN could not set THP defrag"',
         f'log "thp defrag: $(cat {thp})"',
         "export OMP_NUM_THREADS=32",
         bl.RUN_BEGIN,
         f"mkdir -p {pr}",
         f"bash env/paper_run.sh --run-dir {pr} -- "
         f"python experiments/scaling/rank_run.py run {rank_args} 2>&1 | tee {runlog}",
         "rc=${PIPESTATUS[0]}",
         bl.RUN_END,
         # the real exit code goes into the records; summarize.py reads it from there
         f'echo "{{\\"rc\\": $rc, \\"unix\\": $(date +%s)}}" > {pr}/job_exit.json',
         # if rank_run.py never finished (the stack check failed first, or it crashed), tell
         # the peers now so they stop waiting, and upload what records exist
         f'( . $W/env/activate.sh && python experiments/scaling/rank_run.py abort --n {n} '
         f'--rounds {a.rounds} --launch-id {launch_id} --write "$WRITE" --rc $rc ) '
         '|| log "WARN rank_run.py abort failed"',
         f"cp {runlog} {bl.RES}/progress.log {bl.RES}/install.log {pr}/ 2>/dev/null",
         f'( . $W/env/activate.sh && python experiments/scaling/rank_run.py upload '
         f'--launch-id {launch_id} --write "$WRITE" --dir {pr} --as paper_run ) '
         '|| log "WARN upload of the paper_run records failed"',
         'log "done, rank_run exit $rc (recorded in job_exit.json)"',
         # A non-zero exit on any node makes SkyPilot cancel the job on every other node at
         # once, before they upload their records; the outcome is in the records instead.
         "exit 0"]
    return "\n".join(L) + "\n"


def task(n: int, a, launch_id: str, stage: str, queries_arg: str, git: dict,
         files: int) -> dict:
    import copy

    from bench import launch as bl
    node = bl.load_node()
    t = {"name": f"novabf-scaling-n{n}", "num_nodes": n,
         "resources": copy.deepcopy(node["resources"])}
    if node.get("secrets"):
        t["secrets"] = copy.deepcopy(node["secrets"])
    for k in ("file_mounts", "envs", "setup"):
        if node.get(k) is not None:
            t[k] = copy.deepcopy(node[k])
    t.setdefault("file_mounts", {})[bl.remote_stage(launch_id)] = stage
    t["run"] = run_block(n, a, launch_id, queries_arg, git, files)
    return t


def dump_task(t: dict) -> str:
    """The task as YAML (bench's dumper), under this driver's own header."""
    from bench import launch as bl
    body = bl.dump_task(t).split("\n", 2)[2]       # drop bench launch's two header lines
    return ("# generated by experiments/scaling/launch_scaling.py from env/node.yaml;\n"
            "# do not edit: re-run `launch_scaling.py launch --dry-run`\n" + body)


def sky_command(task_path: str, cluster: str, a) -> list[str]:
    from bench import launch as bl
    cmd = bl.sky_command(task_path, cluster, bl.load_node())
    cmd += ["-i", str(a.idle_minutes), "--down"]
    if a.retry_until_up:
        cmd.append("--retry-until-up")
    return cmd


def parse_expiry(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    s = s.strip().replace("Z", "+00:00")
    t = dt.datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def creds_left_h(a) -> float | None:
    """Hours until the credentials expire (--creds-expire, else $AWS_CREDENTIAL_EXPIRATION)."""
    exp = parse_expiry(a.creds_expire or os.environ.get("AWS_CREDENTIAL_EXPIRATION"))
    if exp is None:
        return None
    return (exp - dt.datetime.now(dt.timezone.utc)).total_seconds() / 3600


def launch_problems(n: int, a, files: int) -> list[str]:
    out = []
    vcpus = n * sc.VCPUS_PER_NODE
    if vcpus > a.vcpu_quota:
        out.append(f"N={n} needs {vcpus} on-demand G vCPUs ({n} x g5.8xlarge; the merge runs on "
                   f"rank 0, no extra node), over --vcpu-quota {a.vcpu_quota}. Other running G "
                   f"instances in the account count against the same quota.")
    hi = high_estimate(n, a.rounds, files)
    need_h = hi["job_h"] * a.creds_margin
    if not a.dry_run:
        left = creds_left_h(a)
        if left is None:
            out.append("--creds-expire (the credentials' Expiration, UTC) is required for a real "
                       "launch: the job reads and writes S3 with them for its whole run")
        else:
            if left < need_h:
                out.append(f"the credentials expire in {left:.2f} h; N={n} x {a.rounds} round(s) "
                           f"may take {hi['job_h']:.2f} h (x{a.creds_margin:g} margin = "
                           f"{need_h:.2f} h). Refresh them, or run fewer rounds")
        for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
            if not os.environ.get(v):
                out.append(f"{v} is not set (sky launch passes it as a secret)")
    return out


def cmd_launch(a) -> int:
    from bench import launch as bl
    from bench import paths as private_paths

    ns = sorted(set(a.n))
    if not a.dry_run and len(ns) != 1:
        print("launch: a real launch takes exactly one --n (each N with fresh credentials)",
              file=sys.stderr)
        return 2
    private_paths.use({"name": sc.SECTION})
    vals = private_paths.values()
    if not vals.get("READ") or not vals.get("WRITE"):
        print(f"launch: READ / WRITE not set: add [{sc.SECTION}] to {private_paths.FILE}",
              file=sys.stderr)
        return 2
    if not sc.write_is_safe(vals["WRITE"]):
        print(f"launch: WRITE={vals['WRITE']} is not under AGENT-SAFE", file=sys.stderr)
        return 2
    have_files = os.path.isfile(a.files)
    files = sc.load_files(a.files) if have_files else None
    n_files = files["files_total"] if files else sc.DEFAULT_FILES
    if not have_files and not a.dry_run:
        print(f"launch: {a.files} not found: run `list-corpus` first", file=sys.stderr)
        return 2
    queries_arg = a.queries or f"data/{sc.QUERIES_NAME}"
    keys = [f["key"] for f in files["files"]] if files else [f"f{i:05d}.parquet" for i in range(n_files)]
    cenv = sc.config_env(vals["READ"] + "/", "/tmp/queries.parquet", sc.include_regex(keys))
    cprobs = sc.config_problems(cenv)
    print(f"config {os.path.relpath(sc.CONFIG, sc.CB)}: loaded with nova-bf's loader; "
          + ("same queries/params/searches as the ablation's shared_all, corpus differs only "
             "in `include`" if not cprobs else "PROBLEMS: " + "; ".join(cprobs)))
    if cprobs and not a.dry_run:
        return 2
    git = git_state()
    print(f"code: commit {git['commit'][:12]}, "
          + (f"{len(git['dirty_paths'])} uncommitted path(s) in what a stage ships"
             if git["dirty"] else "clean"))
    if git["dirty"]:
        for d in git["dirty_paths"][:12]:
            print(f"    {d}")
        if a.allow_dirty:
            print("  WARNING: --allow-dirty: this launch stages the working tree, not the "
                  "commit. Every N of the study must run the same code: commit first and launch "
                  "all N from that one commit.")
        else:
            print("  a real launch refuses this (commit first, or pass --allow-dirty)")
    if not a.dry_run and git["dirty"] and not a.allow_dirty:
        return 2
    sha = git["commit"][:7]
    rc = 0
    for n in ns:
        probs = launch_problems(n, a, n_files) + sc.partition_problems(n_files, n)
        launch_id = bl.new_launch_id(sha)
        cluster = f"bench-novabf-scaling-n{n}"
        to = timeouts(n, n_files, a)
        print(f"\n===== N={n}: {n} x g5.8xlarge, {n * sc.VCPUS_PER_NODE} vCPUs, launch {launch_id}, "
              f"cluster {cluster}")
        per = [len(sc.stride(n_files, n, r)) for r in range(n)]
        print(f"  files per rank: {min(per)}-{max(per)} of {n_files}"
              + ("" if have_files else f" (corpus_files.json not generated yet: {n_files} assumed)"))
        print(f"  time limits: round {to['round_s'] / 60:.0f} min, merge {to['merge_s'] / 60:.0f} "
              f"min, merge wait {to['merge_wait_s'] / 60:.0f} min, start barrier "
              f"{to['barrier_s'] / 60:.0f} min; THP defrag {a.thp_defrag}")
        for p in probs:
            print(f"  PROBLEM: {p}")
        if a.dry_run:
            stage = os.path.join(RESULTS, "launch", launch_id, "stage")
            t = task(n, a, launch_id, stage, queries_arg, git, n_files)
            print(f"  (dry run: nothing staged; the stage would be {stage})\n")
            print(dump_task(t))
            cmd = sky_command(os.path.join(RESULTS, "launch", launch_id, "task.yaml"), cluster, a)
            print("  " + shlex.join(cmd))
            print(f"  then: sky queue {cluster}; sky logs {cluster}; after it ends: "
                  f"launch_scaling.py fetch --launch-id {launch_id}; sky down {cluster}")
            rc |= 1 if probs else 0
            continue
        if probs:
            return 2
        ldir = os.path.join(RESULTS, "launch", launch_id)
        stage = os.path.join(ldir, "stage")
        os.makedirs(ldir)
        st = bl.stage_code(EXP, stage, "HEAD", a.allow_dirty)
        for rel in ("experiments/scaling/novabf_rank.py", "experiments/scaling/rank_run.py",
                    "experiments/scaling/shared_all_scaling.yaml"):
            if not os.path.isfile(os.path.join(stage, rel)):
                print(f"launch: {rel} not staged (untracked: commit it)", file=sys.stderr)
                return 2
        shutil.copy2(a.files, os.path.join(stage, "experiments", "scaling", "corpus_files.json"))
        if not a.queries:
            os.makedirs(os.path.join(stage, "data"), exist_ok=True)
            shutil.copy2(a.local_queries, os.path.join(stage, "data", sc.QUERIES_NAME))
        csha = bl.code_sha(stage)
        git_rec = {"commit": st["commit"], "dirty": bool(st["dirty"])}
        t = task(n, a, launch_id, stage, queries_arg, git_rec, n_files)
        tpath = os.path.join(ldir, "task.yaml")
        with open(tpath, "w") as f:
            f.write(dump_task(t))
        cmd = sky_command(tpath, cluster, a)
        rec = {"launch_id": launch_id, "n": n, "rounds": a.rounds, "cluster": cluster,
               "commit": st["commit"], "dirty": st["dirty"],
               "dirty_paths": st.get("dirty_paths"), "stage_source": st.get("source"),
               "code_sha": csha,
               "stack_sha": bl.stack_sha(os.path.join(stage, "env", "versions.env")),
               "files": n_files, "rows": files.get("rows_total"), "sky_command": cmd,
               "estimate": estimate_table([n], a.rounds, n_files)[0], "timeouts": to,
               "thp_defrag": a.thp_defrag,
               "creds_expire": a.creds_expire, "settings": vars(a)}
        with open(os.path.join(ldir, "launch.json"), "w") as f:
            json.dump(bl._home_masked(private_paths.mask(rec)), f, indent=1, default=str)
        print(f"  task {tpath}\n  {shlex.join(cmd)}")
        rc = subprocess.call(cmd)
        print(f"launch: sky launch exit {rc}; follow with `sky logs {cluster}`; records later "
              f"with `launch_scaling.py fetch --launch-id {launch_id}`")
        if rc == 0:
            rc = check_creds_after_launch(n, a, n_files, cluster)
    return rc


def check_creds_after_launch(n: int, a, files: int, cluster: str) -> int:
    """`sky launch -d` returns once the nodes are up and the job is submitted, which can be long
    after the pre-launch check when capacity was short (--retry-until-up). The job still needs
    the rest of the high estimate (everything but provisioning) x the margin; warn loudly when
    the credentials no longer cover it, or take the cluster down with --on-short-creds down."""
    left = creds_left_h(a)
    hi = high_estimate(n, a.rounds, files)
    need_h = (hi["job_h"] - STARTUP_MIN["provision"] / 60) * a.creds_margin
    if left is None or left >= need_h:
        print(f"launch: credentials still cover the job ({left:.2f} h left, {need_h:.2f} h "
              f"needed)" if left is not None else "launch: credential expiry unknown")
        return 0
    bar = "!" * 78
    print(f"\n{bar}\nlaunch: WARNING: the credentials expire in {left:.2f} h, but N={n} may still "
          f"need {need_h:.2f} h\n(the wait for capacity used the margin). The job will fail when "
          f"they expire.\n{bar}", file=sys.stderr)
    if a.on_short_creds == "down":
        print(f"launch: --on-short-creds down: taking {cluster} down", file=sys.stderr)
        return subprocess.call(["sky", "down", "-y", cluster]) or 3
    print(f"launch: decide now: `sky down -y {cluster}`, refresh the credentials "
          f"(then `sky api stop`) and relaunch", file=sys.stderr)
    return 3


# ---------------------------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------------------------
def cmd_fetch(a) -> int:
    write = a.write or ac.read_paths(sc.SECTION).get("WRITE")
    if not write:
        print("fetch: no WRITE", file=sys.stderr)
        return 2
    out = a.out or os.path.join(RESULTS, a.launch_id)
    n = sc.download_dir(sc.records_uri(write, a.launch_id), os.path.join(out, "records"))
    ldir = os.path.join(RESULTS, "launch", a.launch_id, "launch.json")
    if os.path.isfile(ldir):
        shutil.copy2(ldir, os.path.join(out, "launch.json"))
    print(f"fetch: {n} file(s) -> {out}")
    return 0 if n else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    lc = sub.add_parser("list-corpus")
    lc.add_argument("--files", type=int, default=sc.DEFAULT_FILES)
    lc.add_argument("--corpus", default=None, help="default: [novabf_scaling] READ")
    lc.add_argument("--region", default="us-east-1")
    lc.add_argument("--out", default=sc.FILES_JSON)

    es = sub.add_parser("estimate")
    es.add_argument("--n", type=int, nargs="+", default=sc.ALL_N)
    es.add_argument("--rounds", type=int, default=1)
    es.add_argument("--files", type=int, default=sc.DEFAULT_FILES)
    es.add_argument("--vcpu-quota", type=int, default=768)

    la = sub.add_parser("launch")
    la.add_argument("--n", type=int, nargs="+", default=sc.DEFAULT_N,
                    help=f"rank counts (default {sc.DEFAULT_N}; 32 is supported but needs "
                         "--vcpu-quota >= 1024)")
    la.add_argument("--rounds", type=int, default=1)
    la.add_argument("--dry-run", action="store_true")
    la.add_argument("--vcpu-quota", type=int, default=768,
                    help="the account's us-east-1 on-demand G/VT vCPU quota")
    la.add_argument("--creds-expire", default=None,
                    help="UTC expiry of the AWS credentials in this shell (ISO 8601)")
    la.add_argument("--creds-margin", type=float, default=1.5,
                    help="required credential lifetime = high job estimate x this")
    la.add_argument("--files", default=sc.FILES_JSON, help="corpus_files.json")
    la.add_argument("--queries", default=None,
                    help="queries path as the node sees it (default: the staged copy of "
                         "--local-queries; an s3:// URL is copied to the node's disk first)")
    la.add_argument("--local-queries", default=LOCAL_QUERIES)
    la.add_argument("--merge-jobs", type=int, default=4)
    la.add_argument("--barrier-timeout-s", type=float, default=2700,
                    help="start barrier wait (capped at half the round limit)")
    la.add_argument("--timeout-factor", type=float, default=TIMEOUT_FACTOR,
                    help="node time limits = this x the high estimate (round, merge)")
    la.add_argument("--round-timeout-s", type=float, default=None,
                    help="override the per-round limit (one rank process)")
    la.add_argument("--merge-timeout-s", type=float, default=None,
                    help="override the merge process's limit")
    la.add_argument("--thp-defrag", choices=THP_MODES, default="defer+madvise",
                    help="transparent huge page defrag mode set on every node before the run "
                         "(default: the paper finals' defer+madvise)")
    la.add_argument("--on-short-creds", choices=("warn", "down"), default="warn",
                    help="after `sky launch` returns, if the credentials no longer cover the "
                         "job: warn loudly (default) or take the cluster down")
    la.add_argument("--idle-minutes", type=int, default=5,
                    help="autostop after the job; the cluster is torn down (--down)")
    la.add_argument("--retry-until-up", action="store_true",
                    help="keep trying when us-east-1 has no g5.8xlarge capacity")
    la.add_argument("--allow-dirty", action="store_true",
                    help="stage the working tree instead of the commit (refused by default: "
                         "every N must run one commit)")

    fe = sub.add_parser("fetch")
    fe.add_argument("--launch-id", required=True)
    fe.add_argument("--write", default=None)
    fe.add_argument("--out", default=None)

    a = ap.parse_args(argv)
    if a.cmd == "list-corpus":
        return cmd_list_corpus(a)
    if a.cmd == "estimate":
        print_estimate(a.n, a.rounds, a.files, a.vcpu_quota)
        return 0
    if a.cmd == "launch":
        return cmd_launch(a)
    return cmd_fetch(a)


if __name__ == "__main__":
    sys.exit(main())
