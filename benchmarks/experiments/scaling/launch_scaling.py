#!/usr/bin/env python3
"""Launch and manage strong-scaling experiments using SkyPilot.

Run from benchmarks/ with bench and nova_bf installed.

Commands:
    list-corpus    Generate the fixed corpus manifest (default: 1008 files).
    estimate       Estimate runtime, resource usage, and cost.
    launch         Launch an N-node cluster.
    status         Show incremental launch status.
    teardown       Cancel provisioning and terminate clusters.
    watch          Reattach to an incremental launch.
    release        Terminate retained clusters.
    fetch          Download run records for summarize.py.

Launch options:
    --n N              Number of GPUs (one per node).
    --creds-expire     AWS credential expiration.
    --dry-run          Preview tasks and commands without launching.
    --incremental     Provision independent single-node clusters.
    --retry-until-up   Retry failed provisioning attempts.

Each node builds the staged code, prewarms the environment, configures
THP defrag, and executes rank_run.py through paper_run.sh.

Incremental launches manage clusters in the foreground through teardown.
Job outcomes are recorded separately from exit codes so failed ranks
do not prevent other ranks from uploading their records.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import shlex
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import incremental as inc  # noqa: E402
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


def incremental_timeouts(n: int, files: int, a) -> dict:
    """Extend barrier and round timeouts for incremental launches.

    Early ranks must wait for the last node to provision, build, prewarm,
    and warm up. Both timeouts account for this delay and a safety margin.
    The launcher itself enforces the assembly deadline and handles teardown.
    """
    base = timeouts(n, files, a)
    startup_min = sum(v for k, v in STARTUP_MIN.items() if k != "provision")
    slack_s = a.timeout_factor * (startup_min + ROUND_OVERHEAD_MIN[1]) * 60
    barrier = assembly_deadline_s(n, a) + slack_s
    rnd = base["round_s"] + barrier
    return {"round_s": rnd, "merge_s": base["merge_s"], "merge_wait_s": rnd + base["merge_s"],
            "barrier_s": barrier}


def assembly_deadline_s(n: int, a) -> float:
    """--assembly-deadline-min, widened by the launch waves N needs at the attempt cap (each
    wave allowed the high provisioning time with the timeout factor's margin)."""
    return inc.effective_deadline_s(n, a.assembly_deadline_min * 60, a.max_concurrent_launches,
                                    a.stagger_s, a.timeout_factor * STARTUP_MIN["provision"] * 60)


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
    # the file is committed: the corpus location is recorded in placeholder form (`${READ}/`),
    # the keys as nova-bf lists them (what include_regex matches)
    from bench import paths as private_paths
    private_paths.use({"name": sc.SECTION})
    doc = {"corpus": private_paths.home_masked(private_paths.mask(corpus)), "listed_utc": ac.utc_stamp(), "corpus_files_listed": len(listed),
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
def run_block(n: int, a, launch_id: str, queries_arg: str, git: dict, files: int,
              rank: int | None = None, stage_sha: str | None = None) -> str:
    """The job's run script. rank None: a gang cluster, every node reads its rank from
    $SKYPILOT_NODE_RANK. rank r: one node of an incremental launch (its own 1-node cluster,
    where SkyPilot's rank is always 0), so the rank is written into the script and passed to
    every rank_run.py call explicitly."""
    from bench import launch as bl
    w = bl.remote_stage(launch_id)
    rdir = f"{bl.RES}/novabf_scaling_{launch_id}"
    rv = "$SKYPILOT_NODE_RANK" if rank is None else "$SCALING_RANK"
    rank_flag = "" if rank is None else " --rank $SCALING_RANK"
    pr = f"{rdir}/paper_run_rank{rv}"
    runlog = f"{w}/run_rank{rv}.log"
    to = timeouts(n, files, a) if rank is None else incremental_timeouts(n, files, a)
    rank_args = (f"--n {n} --rounds {a.rounds} --launch-id {launch_id} "
                 f"--write \"$WRITE\" --corpus \"$READ/\" --queries {queries_arg} "
                 f"--merge-jobs {a.merge_jobs} --barrier-timeout-s {to['barrier_s']:.0f} "
                 f"--round-timeout-s {to['round_s']:.0f} --merge-timeout-s {to['merge_s']:.0f} "
                 f"--merge-wait-timeout-s {to['merge_wait_s']:.0f} "
                 f"--thp-defrag {a.thp_defrag} --git-commit {git['commit']} "
                 f"--git-dirty {int(git['dirty'])}{rank_flag}")
    thp = "/sys/kernel/mm/transparent_hugepage/defrag"
    L = ["set -uo pipefail",
         *([] if rank is None else [f"SCALING_RANK={rank}"]),   # not exported
         f"W={w}; mkdir -p {bl.RES} ~/data {rdir}; cd $W",
         f'log() {{ echo "[$(date -u +%FT%TZ)] rank {rv} $*" | tee -a {bl.RES}/progress.log; }}',
         *([] if rank is None else incremental_trap_lines(n, a, launch_id, pr)),
         bl.PATHS_LINE,
         *([] if rank is None or stage_sha is None else stage_check_lines(pr, stage_sha)),
         *bl.build_lines(EXP),
         *bl.prewarm_lines(),
         f'log "STEP thp (transparent huge page defrag = {a.thp_defrag}, before any timed run)"',
         f"sudo sh -c 'echo {a.thp_defrag} > {thp}' "
         '|| log "WARN could not set THP defrag"',
         f'log "thp defrag: $(cat {thp})"',
         *([] if rank is None else node_state_lines(pr)),
         "export OMP_NUM_THREADS=32",
         bl.RUN_BEGIN,
         f"mkdir -p {pr}",
         f"bash env/paper_run.sh --run-dir {pr} -- "
         f"python experiments/scaling/rank_run.py run {rank_args} 2>&1 | tee {runlog}",
         "rc=${PIPESTATUS[0]}",
         bl.RUN_END,
         *([] if rank is None else [mem_snapshot_line(f"{pr}/mem_after_scan.txt")]),
         # the real exit code goes into the records; summarize.py reads it from there
         f'echo "{{\\"rc\\": $rc, \\"unix\\": $(date +%s)}}" > {pr}/job_exit.json',
         # if rank_run.py never finished (the stack check failed first, or it crashed), tell
         # the peers now so they stop waiting, and upload what records exist
         f'( . $W/env/activate.sh && python experiments/scaling/rank_run.py abort --n {n} '
         f'--rounds {a.rounds} --launch-id {launch_id} --write "$WRITE" --rc $rc{rank_flag} ) '
         '|| log "WARN rank_run.py abort failed"',
         f"cp {runlog} {bl.RES}/progress.log {bl.RES}/install.log {pr}/ 2>/dev/null",
         # incremental: the done marker tells the launcher this node's job is over, so it takes
         # the cluster down itself instead of relying on autostop
         f'( . $W/env/activate.sh && python experiments/scaling/rank_run.py upload '
         f'--launch-id {launch_id} --write "$WRITE" --dir {pr} --as paper_run'
         f'{rank_flag}{"" if rank is None else " --done-marker --job-rc $rc"} ) '
         '|| log "WARN upload of the paper_run records failed"',
         'log "done, rank_run exit $rc (recorded in job_exit.json)"',
         *([] if rank is None else ["SCALING_FINISHED=1"]),
         # A non-zero exit on any node makes SkyPilot cancel the job on every other node at
         # once, before they upload their records; the outcome is in the records instead.
         "exit 0"]
    return "\n".join(L) + "\n"


def stage_check_lines(pr: str, stage_sha: str) -> list[str]:
    """Before anything builds or writes into the stage: hash it and compare with the hash the
    launcher computed locally. Every rank, fresh or adopted (pushed by rsync, not SkyPilot),
    must run byte-identical code; a mismatch exits, and the EXIT trap fails the launch."""
    return ['log "STEP stage check (the node\'s stage against the launch\'s)"',
            f"mkdir -p {pr}; got=$( {inc.STAGE_SHA_SH} ); echo \"$got\" > {pr}/stage_sha.txt",
            f'[ "$got" = "{stage_sha}" ] || {{ log "FAIL stage hash $got, expected {stage_sha}"; '
            "exit 3; }",
            'log "stage hash $got"']


def mem_snapshot_line(path: str) -> str:
    """Memory fragmentation state: /proc/buddyinfo and the compaction counters."""
    return (f"{{ date -u +%FT%TZ; cat /proc/buddyinfo; grep -E '^compact_(stall|fail)' "
            f"/proc/vmstat; }} > {path} 2>&1 || true")


def node_state_lines(pr: str) -> list[str]:
    """Every incremental rank, fresh or adopted, starts its warmup from the same state: the
    toolchain it built with is recorded (an adopted node keeps whatever rustc it had), the page
    cache is dropped and memory compacted (an adopted node's memory is fragmented by its
    previous run), and the fragmentation state is recorded before warmup and after the scan."""
    return ['log "STEP node state (toolchain, drop caches + compact memory)"',
            f"mkdir -p {pr}; {{ rustc -V; cargo -V; ( . $W/env/activate.sh && "
            f"python -c 'import sys; print(\"python\", sys.version.split()[0])' && "
            f"( maturin --version || echo 'maturin: none' ) ); }} > {pr}/toolchain.txt 2>&1 "
            "|| true",
            "sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > "
            "/proc/sys/vm/compact_memory' || log \"WARN could not drop caches / compact\"",
            mem_snapshot_line(f"{pr}/mem_before_warmup.txt")]


def incremental_trap_lines(n: int, a, launch_id: str, pr: str) -> list[str]:
    """An incremental node has no gang peers that SkyPilot would cancel when it dies, so any
    exit before the normal end (the private paths, the install or the build failing, a signal)
    still marks every round failed for the peers and writes the done marker, with the exit code,
    for the launcher. Without WRITE (the private paths did not load) nothing can be written;
    the launcher then sees the ended SkyPilot job."""
    rr = "--rank $SCALING_RANK"
    return [
        "SCALING_FINISHED=0",
        "scaling_on_exit() { rc=$?; [ \"$SCALING_FINISHED\" = 1 ] && return; "
        "[ -n \"${WRITE:-}\" ] || return; "
        f'log "job ending early (exit $rc): marking the run failed"; mkdir -p {pr}; '
        f"( . $W/env/activate.sh && python experiments/scaling/rank_run.py abort --n {n} "
        f'--rounds {a.rounds} --launch-id {launch_id} --write "$WRITE" --rc $rc {rr}; '
        f"python experiments/scaling/rank_run.py upload --launch-id {launch_id} "
        f'--write "$WRITE" --dir {pr} --as paper_run {rr} --done-marker --job-rc $rc ) '
        "|| true; }",
        # a signal's own exit status (128 + n), so the trap records it instead of 0
        "trap 'exit 129' HUP; trap 'exit 130' INT; trap 'exit 143' TERM",
        "trap scaling_on_exit EXIT"]


def task(n: int, a, launch_id: str, stage: str, queries_arg: str, git: dict,
         files: int, rank: int | None = None, stage_sha: str | None = None) -> dict:
    """The SkyPilot task: the whole N-node gang (rank None), or rank `rank`'s 1-node task of an
    incremental launch (same stage, config and launch id as its peers; only the rank differs)."""
    import copy

    from bench import launch as bl
    node = bl.load_node()
    if rank is None:
        t = {"name": f"novabf-scaling-n{n}", "num_nodes": n}
    else:
        t = {"name": f"novabf-scaling-n{n}-r{rank:02d}", "num_nodes": 1}
    t["resources"] = copy.deepcopy(node["resources"])
    if node.get("secrets"):
        t["secrets"] = copy.deepcopy(node["secrets"])
    for k in ("file_mounts", "envs", "setup"):
        if node.get(k) is not None:
            t[k] = copy.deepcopy(node[k])
    t.setdefault("file_mounts", {})[bl.remote_stage(launch_id)] = stage
    t["run"] = run_block(n, a, launch_id, queries_arg, git, files, rank, stage_sha)
    return t


def exec_task(t: dict) -> dict:
    """An adopted rank's task for `sky exec` on its existing cluster: the same run block,
    envs and secrets, but no file mounts (the launcher pushes the stage itself; `sky exec`
    does not sync them) and only the GPU as the resource request, so the job gets the GPU
    without asking the existing cluster for launch-only settings (image, disk)."""
    e = {k: v for k, v in t.items() if k not in ("file_mounts", "resources", "num_nodes")}
    e["resources"] = {"accelerators": "A10G:1"}
    return e


def dump_task(t: dict) -> str:
    """The task as YAML (bench's dumper), under this driver's own header."""
    from bench import launch as bl
    body = bl.dump_task(t).split("\n", 2)[2]       # drop bench launch's two header lines
    return ("# generated by experiments/scaling/launch_scaling.py from env/node.yaml;\n"
            "# do not edit: re-run `launch_scaling.py launch --dry-run`\n" + body)


def sky_command(task_path: str, cluster: str, a, incremental: bool = False) -> list[str]:
    """`sky launch` of one task. An incremental launch never passes --retry-until-up: one
    attempt per call, and the launcher's own loop retries, so it can enforce the assembly
    deadline and confirm a failed rank's cluster is gone before trying again (incremental.py)."""
    from bench import launch as bl
    cmd = bl.sky_command(task_path, cluster, bl.load_node())
    cmd += ["-i", str(a.idle_minutes), "--down"]
    if a.retry_until_up and not incremental:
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


def launch_problems(n: int, a, files: int, extra_h: float = 0.0) -> list[str]:
    """extra_h: time the job may wait before it can start (an incremental launch's assembly
    window), on top of the high estimate."""
    out = []
    vcpus = n * sc.VCPUS_PER_NODE
    if vcpus > a.vcpu_quota:
        out.append(f"N={n} needs {vcpus} on-demand G vCPUs ({n} x g5.8xlarge; the merge runs on "
                   f"rank 0, no extra node), over --vcpu-quota {a.vcpu_quota}. Other running G "
                   f"instances in the account count against the same quota.")
    hi = high_estimate(n, a.rounds, files)
    need_h = hi["job_h"] * a.creds_margin + extra_h
    if not a.dry_run:
        left = creds_left_h(a)
        if left is None:
            out.append("--creds-expire (the credentials' Expiration, UTC) is required for a real "
                       "launch: the job reads and writes S3 with them for its whole run")
        else:
            if left < need_h:
                out.append(f"the credentials expire in {left:.2f} h; N={n} x {a.rounds} round(s) "
                           f"may take {hi['job_h']:.2f} h (x{a.creds_margin:g} margin"
                           + (f", + {extra_h:.2f} h assembly window" if extra_h else "")
                           + f" = {need_h:.2f} h). Refresh them, or run fewer rounds")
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
        print(f"launch: WRITE={vals['WRITE']} is not under the agent-writable prefix", file=sys.stderr)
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
        if a.incremental:
            r = launch_incremental(n, a, sha, git, n_files, files, have_files, queries_arg)
            if not a.dry_run:
                return r
            rc |= r
            continue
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
        st = make_stage(a, stage)
        if st is None:
            return 2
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


def make_stage(a, stage: str) -> dict | None:
    """Stage the code, the fixed corpus list and the queries for one launch (all ranks of an
    incremental launch ship this one stage). None when a needed file was not staged."""
    from bench import launch as bl
    st = bl.stage_code(EXP, stage, "HEAD", a.allow_dirty)
    for rel in ("experiments/scaling/novabf_rank.py", "experiments/scaling/rank_run.py",
                "experiments/scaling/shared_all_scaling.yaml"):
        if not os.path.isfile(os.path.join(stage, rel)):
            print(f"launch: {rel} not staged (untracked: commit it)", file=sys.stderr)
            return None
    shutil.copy2(a.files, os.path.join(stage, "experiments", "scaling", "corpus_files.json"))
    if not a.queries:
        os.makedirs(os.path.join(stage, "data"), exist_ok=True)
        shutil.copy2(a.local_queries, os.path.join(stage, "data", sc.QUERIES_NAME))
    return st


def finish_stage(stage: str) -> dict:
    """The stage's hashes. code_sha writes STAGED_code.json into the stage (the node's
    paper_run.sh reads it), so the whole-tree hash every incremental rank checks is taken
    last, over exactly what ships."""
    from bench import launch as bl
    out = {"code_sha": bl.code_sha(stage),
           "stack_sha": bl.stack_sha(os.path.join(stage, "env", "versions.env"))}
    out["stage_tree_sha"] = inc.stage_tree_sha(stage)
    return out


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
    if short_creds_mode(a) == "down":
        print(f"launch: --on-short-creds down: taking {cluster} down", file=sys.stderr)
        return subprocess.call(["sky", "down", "-y", cluster]) or 3
    print(f"launch: decide now: `sky down -y {cluster}`, refresh the credentials "
          f"(then `sky api stop`) and relaunch", file=sys.stderr)
    return 3


# ---------------------------------------------------------------------------------------------
# incremental launches (see incremental.py)
# ---------------------------------------------------------------------------------------------
# after assembly, the launcher tears everything down if the run is still going this much later
# than the high estimate's limits allow
RUN_CAP_SLACK_MIN = 30


def short_creds_mode(a) -> str:
    """--on-short-creds: given, or `down` for an incremental launch (a launcher that waits for
    capacity can outlive its credentials) and `warn` for a gang launch."""
    return a.on_short_creds or ("down" if getattr(a, "incremental", False) else "warn")


def incremental_settings(n: int, a, files: int):
    """The launcher's settings. The run cap after assembly holds no barrier allowance: every
    node is up by then, so the barrier only waits for the last node's start-up. The launcher
    also tears down before the credentials expire (creds_floor_s), whichever comes first."""
    hi = high_estimate(n, a.rounds, files)
    base = timeouts(n, files, a)
    startup_min = sum(v for k, v in STARTUP_MIN.items() if k != "provision")
    return inc.Settings(
        n=n, deadline_s=assembly_deadline_s(n, a), retry=a.retry_until_up,
        retry_wait_s=a.retry_wait_s, max_concurrent=a.max_concurrent_launches,
        stagger_s=a.stagger_s, attempt_timeout_s=a.attempt_timeout_min * 60,
        max_deep_failures=a.max_deep_failures,
        max_wait_s=a.max_wait_h * 3600 if a.max_wait_h else None,
        job_after_up_h=hi["job_h"] - STARTUP_MIN["provision"] / 60,
        creds_margin=a.creds_margin, on_short_creds=short_creds_mode(a),
        creds_floor_s=a.creds_floor_min * 60,
        run_cap_s=(a.timeout_factor * startup_min * 60
                   + a.rounds * (base["round_s"] + base["merge_s"]) + RUN_CAP_SLACK_MIN * 60),
        sweeps=a.teardown_sweeps, sweep_grace_s=a.sweep_grace_s,
        terminate_orphans=a.terminate_orphans,
        keep=bool(getattr(a, "keep", False) or getattr(a, "keep_on_failure", False)),
        keep_on_failure=bool(getattr(a, "keep_on_failure", False)),
        keep_idle_min=int(getattr(a, "keep_idle_min", 180)), node_idle_min=int(a.idle_minutes))


def s3_hooks(write: str, launch_id: str, n: int, rounds: int) -> dict:
    """The launcher's S3 reads (done and failure markers) and its one write (a failure marker
    that stops any node still alive after a teardown at its barrier or merge wait)."""
    rec = sc.records_uri(write, launch_id)

    def done_ranks() -> set[str]:
        return {str(r) for r in range(n)
                if inc.DONE_MARKER in sc.list_names(f"{rec}/rank{r:05d}")}

    def run_failed() -> str | None:
        bad = [x for x in sc.list_names(sc.sync_uri(write, launch_id, 1)) if x.startswith("failed_")]
        done = done_ranks()
        if done:
            bad.append(f"job(s) of rank(s) {sorted(done, key=int)} already ended")
        return ", ".join(bad) or None

    def mark_failed(why: str) -> None:
        doc = json.dumps({"by": "launcher", "why": why, "unix": dt.datetime.now().timestamp()})
        for rnd in range(1, rounds + 1):
            sc.put_text(f"{sc.sync_uri(write, launch_id, rnd)}/{sc.LAUNCHER_FAILED}", doc)

    def failure_markers() -> list[str]:
        """Every failure marker of any round (decides whether --keep keeps the clusters)."""
        return [f"round {rnd}: {x}" for rnd in range(1, rounds + 1)
                for x in sc.list_names(sc.sync_uri(write, launch_id, rnd))
                if x.startswith("failed_")]

    return {"done_ranks": done_ranks, "run_failed": run_failed, "mark_failed": mark_failed,
            "failure_markers": failure_markers}


def check_quota(n: int, a, sky, ec2) -> str | None:
    """Best effort: G/VT vCPUs in use (EC2) + launches still waiting (the API server's
    requests) + this launch's n NEW nodes must fit --vcpu-quota (adopted nodes are running
    already, so EC2 counts them; the caller passes only the fresh ones). Returns a refusal, or
    None. A failed lookup is printed, not fatal."""
    try:
        in_use = ec2.g_vcpus_in_use()
    except Exception as exc:  # noqa: BLE001
        print(f"  quota: EC2 lookup failed ({type(exc).__name__}: {exc}); not checked")
        return None
    reqs = sky.requests() or []
    recs = sky.clusters() or {}
    up = {k for k, v in recs.items() if v.get("status") == "UP"}
    pending = inc.pending_launch_vcpus(reqs, up, sc.VCPUS_PER_NODE)
    print(f"  quota: {in_use} G/VT vCPUs in use, {pending} for launches still waiting, "
          f"{n * sc.VCPUS_PER_NODE} for this one; quota {a.vcpu_quota}")
    return inc.quota_problem(n, a.vcpu_quota, in_use, pending, sc.VCPUS_PER_NODE)


def other_live_launches(exclude: str, root: str | None = None) -> list[str]:
    """Incremental launches on this machine whose launcher is mid-flight (assembling or
    tearing down) by their state files."""
    import glob
    out = []
    for p in glob.glob(os.path.join(root or os.path.join(RESULTS, "launch"), "*", inc.STATE)):
        lid = os.path.basename(os.path.dirname(p))
        try:
            ph = json.load(open(p)).get("phase")
        except (OSError, ValueError):
            continue
        if lid != exclude and ph in ("assembling", "tearing_down"):
            out.append(f"{lid} ({ph})")
    return out


def check_api_server(a, sky, launch_id: str, envs=None, others=None) -> str | None:
    """The API server provisions and takes clusters down with the credentials it was started
    with, not this shell's. Refuse a launch unless they are the same credentials (or no server
    runs yet: the next sky command starts one from this shell). With --restart-api-server, stop
    a server holding other credentials first, but never while requests are in flight or another
    incremental launch is assembling or tearing down."""
    envs = inc.api_server_envs() if envs is None else envs
    v = inc.server_creds_verdict(envs, os.environ)
    if v == "ok":
        print("  API server: no server yet, or it holds this shell's credentials")
        return None
    why = ("holds other AWS credentials than this shell" if v == "stale" else
           "takes its AWS credentials from somewhere this cannot compare")
    if not a.restart_api_server:
        return (f"the local SkyPilot API server {why}: it would provision and take clusters "
                f"down with them. Rerun with --restart-api-server, or `sky api stop` yourself "
                f"when nothing else is in flight")
    reqs = sky.requests()
    if reqs is None:
        return "cannot list the API server's requests to check it is safe to restart"
    busy = inc.busy_requests(reqs)
    live = other_live_launches(launch_id) if others is None else others
    if busy or live:
        return (f"the API server {why}, but it is busy ({len(busy)} launch/exec/down request(s) "
                f"in flight; launches mid-flight: {live or 'none'}): not restarting it")
    print(f"  API server {why}: `sky api stop` (the next sky command starts it from this shell)")
    sky.api_stop()
    return None


def launch_states(root: str | None = None) -> dict[str, dict]:
    """Every incremental launch's state file on this machine: {launch id: state}."""
    import glob
    out = {}
    for p in glob.glob(os.path.join(root or os.path.join(RESULTS, "launch"), "*", inc.STATE)):
        try:
            with open(p) as f:
                out[os.path.basename(os.path.dirname(p))] = json.load(f)
        except (OSError, ValueError):
            continue
    return out


def kept_clusters(states: dict[str, dict], releasing: bool = False) -> list[dict]:
    """Clusters kept by a launch (--keep) and neither released nor adopted since; with
    releasing, also those a release or teardown is taking down right now."""
    return [{"launch_id": lid, **k} for lid, st in sorted(states.items())
            for k in st.get("kept") or []
            if not k.get("released") and not k.get("adopted_by")
            and (releasing or not k.get("releasing"))]


@contextlib.contextmanager
def adoption_lock(root: str | None = None):
    """One process at a time decides who owns a kept cluster: adoption (check + mark) and the
    old launch's release / teardown take this lock, so two launches never adopt the same
    cluster and a release never takes down one a launch just adopted."""
    import fcntl
    root = root or os.path.join(RESULTS, "launch")
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, ".adoption.lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


LIVE_PHASES = ("assembling", "running", "tearing_down")


def held_clusters(states: dict[str, dict], exclude: str = "") -> dict[str, str]:
    """{cluster: launch id} for clusters someone else owns now: a rank of a live launch
    (assembling, running, tearing down), a kept cluster adopted by a launch that has not
    finished, or one a release is taking down. A kept cluster no one adopted is free."""
    out = {}
    for lid, st in states.items():
        if lid != exclude and st.get("phase") in LIVE_PHASES:
            for x in st.get("ranks", {}).values():
                if x.get("status") not in ("down", "kept"):
                    out[x["cluster"]] = lid
        for k in st.get("kept") or []:
            by = k.get("adopted_by")
            if by and by != exclude and (by not in states
                                         or states[by].get("phase") in LIVE_PHASES):
                out.setdefault(k["cluster"], by)
            elif k.get("releasing") and not k.get("released"):
                out.setdefault(k["cluster"], f"{lid} (release)")
    return out


def resolve_adoption(a, n: int, states: dict[str, dict]) -> tuple[list[str], dict, list[str]]:
    """The clusters to adopt (ranks 0..k-1 in this order: --adopt-from's kept clusters by
    their old rank, then --adopt's), {cluster: the launch that kept it}, and problems."""
    adopt, origin, probs = [], {}, []
    kept = kept_clusters(states)
    if getattr(a, "adopt_from", None):
        mine = sorted((k for k in kept if k["launch_id"] == a.adopt_from),
                      key=lambda k: k["rank"])
        if not mine:
            probs.append(f"--adopt-from {a.adopt_from}: that launch has no kept clusters left "
                         f"to adopt")
        for k in mine:
            adopt.append(k["cluster"])
            origin[k["cluster"]] = a.adopt_from
    for c in [x for x in (getattr(a, "adopt", None) or "").split(",") if x]:
        if c in origin:
            continue
        adopt.append(c)
        origin[c] = next((k["launch_id"] for k in kept if k["cluster"] == c), "no kept record")
    if len(adopt) > n:
        probs.append(f"{len(adopt)} clusters to adopt, but N={n}")
    return adopt, origin, probs


def mark_adopted(states_root: str, origin: dict, launch_id: str | None) -> None:
    """Note in each kept cluster's old launch that this launch adopted it, so it is no longer
    offered for adoption or released from there (launch_id None: undo, for a launch that
    stopped before it started). Call with adoption_lock held."""
    for lid in sorted(set(origin.values())):
        p = os.path.join(states_root, lid, inc.STATE)
        try:
            with open(p) as f:
                st = json.load(f)
        except (OSError, ValueError):
            continue
        for k in st.get("kept") or []:
            if origin.get(k["cluster"]) == lid:
                k["adopted_by"] = launch_id
        tmp = p + ".part"
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, p)


def launch_incremental(n: int, a, sha: str, git: dict, n_files: int, files: dict | None,
                       have_files: bool, queries_arg: str) -> int:
    from bench import launch as bl
    from bench import paths as private_paths
    cfg = incremental_settings(n, a, n_files)
    launch_id = bl.new_launch_id(sha)
    states_root = os.path.join(RESULTS, "launch")
    states = launch_states(states_root)
    adopt, origin, aprobs = resolve_adoption(a, n, states)
    names = inc.assign_names(n, launch_id, adopt)
    to = incremental_timeouts(n, n_files, a)
    probs = (launch_problems(n, a, n_files, extra_h=cfg.deadline_s / 3600)
             + sc.partition_problems(n_files, n) + inc.name_problems(names) + aprobs)
    if n < 2:
        probs.append("--incremental needs N >= 2 (N=1 is one cluster already: launch it "
                     "without --incremental)")
    print(f"\n===== N={n} INCREMENTAL: {n} x 1-node g5.8xlarge clusters, "
          f"{n * sc.VCPUS_PER_NODE} vCPUs, launch {launch_id}")
    print(f"  clusters: {names[0]} .. {names[-1]}")
    if adopt:
        print(f"  adopting {len(adopt)} existing cluster(s) as ranks 0-{len(adopt) - 1}: "
              + ", ".join(f"{c} (from {origin[c]})" for c in adopt)
              + f"; {n - len(adopt)} fresh. Adopted nodes skip provisioning and start with a warm "
              f"Triton cache; both happen before the start barrier, so the timed scan (read from "
              f"S3) does not see them")
    if cfg.keep:
        print("  --keep: clusters stay up after a clean run" +
              (", and after a failed one (--keep-on-failure)" if cfg.keep_on_failure else
               "; a failed run still takes them down"))
    per = [len(sc.stride(n_files, n, r)) for r in range(n)]
    print(f"  files per rank: {min(per)}-{max(per)} of {n_files}"
          + ("" if have_files else f" (corpus_files.json not generated yet: {n_files} assumed)"))
    print(f"  time limits: round {to['round_s'] / 60:.0f} min, merge {to['merge_s'] / 60:.0f} "
          f"min, merge wait {to['merge_wait_s'] / 60:.0f} min, start barrier "
          f"{to['barrier_s'] / 60:.0f} min (assembly deadline {cfg.deadline_s / 60:.0f} min + "
          f"start-up); THP defrag {a.thp_defrag}")
    print(f"  launcher: <= {cfg.max_concurrent} sky launch attempt(s) at once, {cfg.stagger_s:g} "
          f"s apart; " + (f"a failed rank retries after {cfg.retry_wait_s:g} s"
                          if cfg.retry else "no retries (--retry-until-up not given)")
          + f"; attempt limit {cfg.attempt_timeout_s / 60:.0f} min; assembly deadline "
          f"{cfg.deadline_s / 60:.0f} min after the first node is up"
          + (f"; give up after {a.max_wait_h:g} h with no node up" if a.max_wait_h else "")
          + f"; run cap {cfg.run_cap_s / 3600:.1f} h after assembly; credentials "
          f"--on-short-creds {cfg.on_short_creds}")
    for p in probs:
        print(f"  PROBLEM: {p}")
    ldir = os.path.join(RESULTS, "launch", launch_id)
    if a.dry_run:
        import difflib
        stage = os.path.join(ldir, "stage")
        print(f"  (dry run: nothing staged, quota and cluster names not checked against "
              f"SkyPilot/EC2; the stage would be {stage})\n")
        dry_sha = "<sha256 of the stage, computed when staged>"
        texts = [dump_task(task(n, a, launch_id, stage, queries_arg, git, n_files, r, dry_sha))
                 for r in range(n)]
        print(f"--- task_r00.yaml (rank 0)\n{texts[0]}")
        for r in range(1, n):
            d = [ln for ln in difflib.unified_diff(texts[0].splitlines(), texts[r].splitlines(),
                                                   "task_r00.yaml", f"task_r{r:02d}.yaml",
                                                   n=0, lineterm="")
                 if not ln.startswith("@@")]
            print("\n".join(d))
        print()
        for r in range(n):
            print("  " + shlex.join(rank_command(r, names, adopt, ldir, stage, launch_id, a)))
        print(f"  then: launch_scaling.py status --launch-id {launch_id}; teardown --launch-id "
              f"{launch_id}; after it ends: fetch --launch-id {launch_id}")
        return 1 if probs else 0
    if probs:
        return 2
    sky, ec2 = inc.Sky(), inc.Ec2(a.region)
    sp = check_api_server(a, sky, launch_id)
    if sp:
        print(f"launch: refused: {sp}", file=sys.stderr)
        return 2
    recs = sky.clusters()
    if recs is None:
        print("launch: `sky status` failed: cannot check the cluster names are free",
              file=sys.stderr)
        return 2
    taken = [nm for nm in names[len(adopt):] if nm in recs]
    if taken:
        print(f"launch: cluster(s) already exist: {taken}", file=sys.stderr)
        return 2
    with adoption_lock(states_root):
        # decide and record ownership in one step: a placeholder state makes this launch's
        # clusters held for any other launch from now on
        states = launch_states(states_root)
        if resolve_adoption(a, n, states)[0] != adopt:
            print("launch: the kept clusters changed while this launch was starting; rerun",
                  file=sys.stderr)
            return 2
        if adopt:
            node_res = bl.load_node()["resources"]
            bad = inc.adoption_problems(adopt, recs, {c: sky.job_states(c) for c in adopt},
                                        node_res["instance_type"], node_res["region"],
                                        held_clusters(states, launch_id))
            if bad:
                for b in bad:
                    print(f"launch: cannot adopt: {b}", file=sys.stderr)
                return 2
        os.makedirs(ldir, exist_ok=True)
        _save_state(ldir, inc.new_state(launch_id, names, dt.datetime.now().timestamp(),
                                        origin))
        mark_adopted(states_root, origin, launch_id)
    started = False
    try:
        started, rc = _launch_owned(n, a, launch_id, names, adopt, origin, ldir, sky, ec2, git,
                                    n_files, files, queries_arg, cfg, to)
        return rc
    finally:
        if not started:
            with adoption_lock(states_root):
                mark_adopted(states_root, origin, None)
                p = os.path.join(ldir, inc.STATE)
                if os.path.exists(p):
                    doc = json.load(open(p))
                    if doc.get("phase") == "assembling" and not doc.get("first_up_unix"):
                        doc["phase"] = "not_started"
                        _save_state(ldir, doc)


def _launch_owned(n, a, launch_id, names, adopt, origin, ldir, sky, ec2, git, n_files, files,
                  queries_arg, cfg, to):
    """The rest of a real incremental launch, once its clusters are its own: (whether the
    launcher started, so it owns every cluster from then on; the exit code)."""
    from bench import launch as bl
    from bench import paths as private_paths
    qp = check_quota(n - len(adopt), a, sky, ec2)
    if qp:
        print(f"launch: refused: {qp}", file=sys.stderr)
        return False, 2
    vals = private_paths.values()
    stage = os.path.join(ldir, "stage")
    st = make_stage(a, stage)
    if st is None:
        return False, 2
    staged = open(os.path.join(stage, "experiments", "scaling", "rank_run.py")).read()
    if "--done-marker" not in staged or "def resolve_rank" not in staged:
        # an older rank_run.py rejects `upload --done-marker`: no node would upload its
        # paper_run records or tell the launcher it is done
        print("launch: the staged rank_run.py predates incremental launches (commit it, or "
              "--allow-dirty)", file=sys.stderr)
        shutil.rmtree(stage, ignore_errors=True)
        return False, 2
    git_rec = {"commit": st["commit"], "dirty": bool(st["dirty"])}
    shas = finish_stage(stage)
    stage_sha = shas["stage_tree_sha"]
    cmds = {}
    for r in range(n):
        t = task(n, a, launch_id, stage, queries_arg, git_rec, n_files, r, stage_sha)
        with open(os.path.join(ldir, f"task_r{r:02d}.yaml"), "w") as f:
            f.write(dump_task(t))
        if r < len(adopt):
            with open(os.path.join(ldir, f"task_r{r:02d}_exec.yaml"), "w") as f:
                f.write(dump_task(exec_task(t)))
        cmds[str(r)] = rank_command(r, names, adopt, ldir, stage, launch_id, a)
    rec = {"launch_id": launch_id, "n": n, "rounds": a.rounds, "mode": "incremental",
           "cluster": None, "clusters": names,
           "commit": st["commit"], "dirty": st["dirty"],
           "dirty_paths": st.get("dirty_paths"), "stage_source": st.get("source"),
           "code_sha": shas["code_sha"], "stack_sha": shas["stack_sha"],
           "files": n_files, "rows": (files or {}).get("rows_total"),
           "sky_commands": cmds, "estimate": estimate_table([n], a.rounds, n_files)[0],
           "timeouts": to, "incremental": vars(cfg), "thp_defrag": a.thp_defrag,
           "stage_tree_sha": stage_sha, "adopted": origin,
           "creds_expire": a.creds_expire, "settings": vars(a)}
    with open(os.path.join(ldir, "launch.json"), "w") as f:
        json.dump(bl._home_masked(private_paths.mask(rec)), f, indent=1, default=str)
    print(f"  stage {stage}; {n} task file(s) in {ldir}; launcher state {inc.STATE} there")
    print(f"  the launcher runs until every rank's cluster is down: keep this process alive "
          f"(tmux / nohup). From another shell: `launch_scaling.py status --launch-id "
          f"{launch_id}`, `teardown --launch-id {launch_id}`")
    ctl = inc.Controller(ldir, launch_id, names, cmds, cfg, sky, ec2,
                         creds_left_h=lambda: creds_left_h(a), price_per_hour=sc.PRICE_PER_HOUR,
                         adopted=origin, **s3_hooks(vals["WRITE"], launch_id, n, a.rounds))
    return True, ctl.run(watch=not a.no_watch)


def rank_command(r: int, names: list[str], adopt: list[str], ldir: str, stage: str,
                 launch_id: str, a) -> list[str]:
    """A fresh rank: `sky launch` of its task. An adopted rank: push the stage, `sky exec` its
    exec task, and put the autodown backstop back (inc.adopt_command)."""
    from bench import launch as bl
    if r >= len(adopt):
        return sky_command(os.path.join(ldir, f"task_r{r:02d}.yaml"), names[r], a, True)
    secrets = list(bl.load_node().get("secrets") or {})
    return inc.adopt_command("sky", names[r], stage, bl.remote_stage(launch_id),
                             os.path.join(ldir, f"task_r{r:02d}_exec.yaml"), secrets,
                             a.idle_minutes)


def _load_launch(launch_id: str) -> tuple[str, dict | None, dict | None]:
    ldir = os.path.join(RESULTS, "launch", launch_id)
    rec = st = None
    for name in ("launch.json", inc.STATE):
        p = os.path.join(ldir, name)
        if os.path.isfile(p):
            with open(p) as f:
                doc = json.load(f)
            if name == inc.STATE:
                st = doc
            else:
                rec = doc
    return ldir, rec, st


def _names_of(launch_id: str, rec: dict | None, st: dict | None) -> list[str] | None:
    if st:
        return [x["cluster"] for _, x in sorted(st["ranks"].items(), key=lambda kv: int(kv[0]))]
    if rec and rec.get("mode") == "incremental":
        return rec.get("clusters") or inc.cluster_names(rec["n"], launch_id)
    return None


def kept_lines(states: dict, recs: dict | None, now: float) -> list[str]:
    """The kept clusters across launches, with what they keep billing."""
    kept = kept_clusters(states, releasing=True)
    if not kept:
        return ["kept clusters: none"]
    total = sum(k.get("price_per_hour") or 0 for k in kept)
    out = [f"kept clusters: {len(kept)}, ~${total:.2f}/h in all while up"]
    for k in kept:
        rec = (recs or {}).get(k["cluster"])
        state = "?" if recs is None else (rec or {}).get("status", "gone")
        h = (now - k["since_unix"]) / 3600
        what = ("being released (rerun `release` if that stopped)" if k.get("releasing") else
                f"adopt with --adopt-from {k['launch_id']}, or `release --launch-id "
                f"{k['launch_id']}`")
        out.append(f"  {k['cluster']}: {state}, kept by {k['launch_id']} (rank {k['rank']}) "
                   f"{h:.1f} h ago, ~${k.get('price_per_hour') or 0:.3f}/h, autodown after "
                   f"{k.get('autodown_idle_min', '?')} idle min; {what}")
    return out


def unaccounted_clusters(states: dict[str, dict], recs: dict | None) -> list[str]:
    """Clusters named like this study's incremental ones that no state file on this machine
    accounts for (not a rank of any launch here, nor a kept cluster): nothing here would ever
    take them down."""
    known = set()
    for st in states.values():
        known |= {x["cluster"] for x in st.get("ranks", {}).values()
                  if x.get("status") not in ("down",)}
        known |= {k["cluster"] for k in st.get("kept") or [] if not k.get("released")}
    return sorted(nm for nm, r in (recs or {}).items()
                  if inc.OUR_NAME_RE.fullmatch(nm) and nm not in known)


def overview_lines(states: dict[str, dict], recs: dict | None, now: float) -> list[str]:
    out = kept_lines(states, recs, now)
    if recs is None:
        return out + ["(`sky status` failed: clusters not checked)"]
    stray = unaccounted_clusters(states, recs)
    if stray:
        bar = "!" * 78
        out += [bar, f"UNACCOUNTED: {len(stray)} scaling cluster(s) that no launch on this "
                     f"machine owns; nothing here will take them down: "
                     + ", ".join(f"{nm} ({recs[nm].get('status')})" for nm in stray)
                     + ". `sky down` them if they are not someone else's", bar]
    return out


def cmd_status(a) -> int:
    states = launch_states()
    if not a.launch_id:
        recs = inc.Sky().clusters()
        for line in overview_lines(states, recs, dt.datetime.now().timestamp()):
            print(line)
        return 0
    ldir, rec, st = _load_launch(a.launch_id)
    names = _names_of(a.launch_id, rec, st)
    if not names:
        print(f"status: {a.launch_id} is not an incremental launch (no {inc.STATE} or "
              f"launch.json mode incremental under {ldir})", file=sys.stderr)
        return 2
    if st is None:
        st = inc.new_state(a.launch_id, names, 0.0)
        st["phase"] = "unknown (no launcher state)"
    sky = inc.Sky()
    recs = sky.clusters()
    reqs = {nm: (sky.requests(nm) or []) for nm in names}
    done = None
    write = a.write or ac.read_paths(sc.SECTION).get("WRITE")
    if write:
        try:
            done = s3_hooks(write, a.launch_id, len(names), 1)["done_ranks"]()
        except Exception as exc:  # noqa: BLE001
            print(f"status: done markers not read ({type(exc).__name__}: {exc})")
    for line in inc.status_lines(st, recs, reqs, done):
        print(line)
    if os.path.exists(os.path.join(ldir, inc.STOP)):
        print("  a teardown was requested (STOP file present)")
    for line in overview_lines(states, recs, dt.datetime.now().timestamp()):
        print(line)
    return 0


def server_check(a, sky) -> str | None:
    """The API server takes clusters down with its own credentials: the same check as a
    launch (check_api_server), for commands that take clusters down."""
    a = argparse.Namespace(**{**vars(a), "restart_api_server":
                              getattr(a, "restart_api_server", False)})
    return check_api_server(a, sky, getattr(a, "launch_id", "") or "")


def _claim_for_release(ldir: str, launch_id: str) -> tuple[dict | None, list[dict]]:
    """Under the adoption lock: re-read the launch's state and mark its kept clusters that no
    later launch adopted as being released (so none is adopted meanwhile). Returns the state
    and those entries."""
    with adoption_lock(os.path.dirname(ldir)):
        st = _load_launch(launch_id)[2]
        claim = [k for k in (st or {}).get("kept") or []
                 if not k.get("released") and not k.get("adopted_by")]
        for k in claim:
            k["releasing"] = True
        if claim:
            _save_state(ldir, st)
    return st, claim


def cmd_teardown(a) -> int:
    ldir, rec, st = _load_launch(a.launch_id)
    names = _names_of(a.launch_id, rec, st)
    if not names:
        print(f"teardown: {a.launch_id} is not an incremental launch; a gang cluster is "
              f"`sky down bench-novabf-scaling-n<N>`", file=sys.stderr)
        return 2
    sky = inc.Sky()
    sp = server_check(a, sky)
    if sp:
        # refusing would leave everything up; go on, but say why downs may fail
        bar = "!" * 78
        print(f"{bar}\nteardown: WARNING: {sp}; downs may fail until the server is restarted"
              f"\n{bar}", file=sys.stderr)
    st, _claim = _claim_for_release(ldir, a.launch_id)
    handed_on = {k["cluster"] for k in (st or {}).get("kept") or [] if k.get("adopted_by")}
    if handed_on:
        print(f"teardown: leaving {sorted(handed_on)} alone: a later launch adopted them")
        names = [nm for nm in names if nm not in handed_on]
    # a launcher still running sees this, stops launching and tears down itself as well
    with open(os.path.join(ldir, inc.STOP), "w") as f:
        f.write(dt.datetime.now(dt.timezone.utc).isoformat() + "\n")
    print(f"teardown: {len(names)} cluster(s) of {a.launch_id}")
    left = inc.teardown_all(names, sky, inc.Ec2(a.region), print, sweeps=a.sweeps,
                            grace_s=a.sweep_grace_s, terminate_orphans=a.terminate_orphans)
    _record_hand_teardown(ldir, a.launch_id, left)
    if left:
        print(f"teardown: INCOMPLETE: {'; '.join(left)}", file=sys.stderr)
        return 1
    if _claim:
        with adoption_lock(os.path.dirname(ldir)):
            st = _load_launch(a.launch_id)[2]
            for k in st.get("kept") or []:
                if k.get("releasing") and not k.get("adopted_by"):
                    k["released"] = True
            _save_state(ldir, st)
    return 0


def _record_hand_teardown(ldir: str, launch_id: str, left: list[str]) -> None:
    """A teardown by hand ends the launch in its state file too, so status and the adoption
    checks stop counting it as live: torn_down when clean, tearing_down while something is
    left. Kept clusters stay as they are (their release is recorded separately)."""
    with adoption_lock(os.path.dirname(ldir)):
        st = _load_launch(launch_id)[2]
        if not st:
            return
        now = dt.datetime.now().timestamp()
        st["phase"] = "tearing_down" if left else "torn_down"
        st.setdefault("teardown", None)
        st["teardown"] = st["teardown"] or {"why": "launch_scaling.py teardown", "unix": now}
        st["leftovers"] = left
        for x in st.get("ranks", {}).values():
            if x.get("status") not in ("down", "kept", "torn_down") and not left:
                x["status"] = "torn_down"
        if not left:
            st["finished_unix"] = now
        _save_state(ldir, st)


def _save_state(ldir: str, st: dict) -> None:
    p = os.path.join(ldir, inc.STATE)
    with open(p + ".part", "w") as f:
        json.dump(st, f, indent=1)
    os.replace(p + ".part", p)


def cmd_release(a, sky=None, ec2=None, out=print) -> int:
    """Take down the clusters a launch kept, except any a later launch adopted (that launch
    owns them now). Each is marked released only once SkyPilot and EC2 both show it gone."""
    ldir = _load_launch(a.launch_id)[0]
    sky = sky or inc.Sky()
    sp = server_check(a, sky)
    if sp:
        out(f"release: refused: {sp}")
        return 2
    st, kept = _claim_for_release(ldir, a.launch_id)
    if not kept:
        out(f"release: {a.launch_id} has no kept clusters left to release")
        return 0
    ec2 = ec2 if ec2 is not None else inc.Ec2(a.region)
    names = [k["cluster"] for k in kept]
    out(f"release: taking down {len(names)} kept cluster(s) of {a.launch_id}: {names}")
    left = inc.teardown_all(names, sky, ec2, out, sweeps=a.sweeps, grace_s=a.sweep_grace_s,
                            terminate_orphans=a.terminate_orphans)
    # a lookup that failed names no cluster: then nothing counts as confirmed gone
    unsure = any(not any(nm in x for nm in names) for x in left)
    now = dt.datetime.now().timestamp()
    for k in kept:
        if not unsure and not any(k["cluster"] in x for x in left):
            k["released"], k["released_unix"] = True, now
            h = (now - k["since_unix"]) / 3600
            out(f"  ledger: {k['cluster']} released {inc.utc(now)} UTC, kept {h:.2f} h "
                f"(~${h * (k.get('price_per_hour') or 0):.2f} while kept); close its row")
    with adoption_lock(os.path.dirname(ldir)):
        fresh = _load_launch(a.launch_id)[2]
        done = {k["cluster"]: k for k in kept if k.get("released")}
        for k in fresh.get("kept") or []:
            if k["cluster"] in done:
                k.update(released=True, released_unix=done[k["cluster"]]["released_unix"])
        _save_state(ldir, fresh)
    if left:
        out(f"release: INCOMPLETE, still there: {'; '.join(left)}")
        return 1
    return 0


def cmd_watch(a) -> int:
    """Re-attach to an assembled incremental launch whose launcher stopped: take each rank's
    cluster down when its job is done."""
    ldir, rec, st = _load_launch(a.launch_id)
    if not st or st.get("phase") != "running":
        print(f"watch: {a.launch_id}: launcher phase {(st or {}).get('phase')}; only an "
              f"assembled (running) launch can be watched. Use `teardown` otherwise.",
              file=sys.stderr)
        return 2
    sky = inc.Sky()
    sp = server_check(a, sky)
    if sp:
        print(f"watch: refused: {sp}", file=sys.stderr)
        return 2
    write = a.write or ac.read_paths(sc.SECTION).get("WRITE")
    sa = argparse.Namespace(**{**rec.get("settings", {}), **{"rounds": rec["rounds"]}})
    cfg = inc.Settings(**{k: v for k, v in rec["incremental"].items()})
    names = _names_of(a.launch_id, rec, st)
    ctl = inc.Controller(ldir, a.launch_id, names, rec.get("sky_commands") or {}, cfg, sky,
                         inc.Ec2(a.region), creds_left_h=lambda: creds_left_h(sa),
                         price_per_hour=sc.PRICE_PER_HOUR, st=st,
                         **s3_hooks(write, a.launch_id, st["n"], rec["rounds"]))
    return 0 if ctl.watch() else 4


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
    state = os.path.join(RESULTS, "launch", a.launch_id, inc.STATE)
    if os.path.isfile(state):
        os.makedirs(out, exist_ok=True)
        # an incremental launch's per-rank cluster history (up / down times, instances)
        shutil.copy2(state, os.path.join(out, inc.STATE))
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
    la.add_argument("--on-short-creds", choices=("warn", "down"), default=None,
                    help="after `sky launch` returns, if the credentials no longer cover the "
                         "job: warn loudly or take the cluster(s) down (default: warn for a gang "
                         "launch, down for --incremental)")
    la.add_argument("--idle-minutes", type=int, default=5,
                    help="autostop after the job; the cluster is torn down (--down)")
    la.add_argument("--retry-until-up", action="store_true",
                    help="keep trying when us-east-1 has no g5.8xlarge capacity")
    la.add_argument("--allow-dirty", action="store_true",
                    help="stage the working tree instead of the commit (refused by default: "
                         "every N must run one commit)")

    inc_g = la.add_argument_group(
        "incremental launch", "N independent 1-node clusters that form one run (see README.md "
        "'Incremental launches')")
    inc_g.add_argument("--incremental", action="store_true",
                       help="one 1-node cluster per rank instead of one N-node gang cluster; "
                            "with --retry-until-up, each rank retries until it is up")
    inc_g.add_argument("--assembly-deadline-min", type=float, default=60,
                       help="every rank must be up this long after the first one, else every "
                            "cluster of the launch is torn down")
    inc_g.add_argument("--max-concurrent-launches", type=int, default=8,
                       help="sky launch attempts at once; the assembly deadline widens by one "
                            "provisioning time per extra wave this cap makes N need")
    inc_g.add_argument("--max-deep-failures", type=int, default=3,
                       help="per rank: give up after this many attempts that got as far as a "
                            "cluster (capacity refusals retry without limit)")
    inc_g.add_argument("--creds-floor-min", type=float, default=20,
                       help="tear everything down when the credentials have less than this "
                            "left, while they still work")
    inc_g.add_argument("--restart-api-server", action="store_true",
                       help="if the local SkyPilot API server holds other credentials than this "
                            "shell, `sky api stop` it first (refused while requests are in "
                            "flight); without it such a launch is refused")
    inc_g.add_argument("--stagger-s", type=float, default=20,
                       help="seconds between starting two launch attempts")
    inc_g.add_argument("--retry-wait-s", type=float, default=60,
                       help="wait before retrying a rank whose attempt failed")
    inc_g.add_argument("--attempt-timeout-min", type=float, default=30,
                       help="cancel and retry an attempt still running after this long")
    inc_g.add_argument("--max-wait-h", type=float, default=None,
                       help="give up when no node is up after this long (default: retry until "
                            "the credentials no longer cover the run)")
    inc_g.add_argument("--no-watch", action="store_true",
                       help="return once assembled instead of taking each cluster down when its "
                            "job is done (then run `watch` or `teardown` yourself)")
    inc_g.add_argument("--teardown-sweeps", type=int, default=3,
                       help="cancel + down + check rounds of a teardown")
    inc_g.add_argument("--sweep-grace-s", type=float, default=60,
                       help="wait between a teardown's down and its check")
    inc_g.add_argument("--terminate-orphans", action="store_true",
                       help="on the last teardown sweep, terminate (by EC2 id) instances tagged "
                            "with this launch's cluster names that SkyPilot failed to take down")
    inc_g.add_argument("--region", default="us-east-1", help="EC2 lookups (quota, instances)")
    inc_g.add_argument("--adopt", default=None, metavar="CLUSTER[,CLUSTER...]",
                       help="run ranks 0..k-1 on these existing UP 1-node scaling clusters "
                            "(idle job queue, g5.8xlarge, same region); the rest launch fresh")
    inc_g.add_argument("--adopt-from", default=None, metavar="LAUNCH_ID",
                       help="adopt every cluster an earlier launch kept (--keep), by its rank")
    inc_g.add_argument("--keep", action="store_true",
                       help="after a clean run, keep the clusters up (autodown cancelled) for a "
                            "later --adopt-from; a failed run still takes them down")
    inc_g.add_argument("--keep-idle-min", type=int, default=180,
                       help="a kept cluster's autodown: it goes down on its own after this many "
                            "idle minutes unless adopted or released first")
    inc_g.add_argument("--keep-on-failure", action="store_true",
                       help="keep the clusters after a failed run or teardown too (implies "
                            "--keep)")

    for name, hlp in (("status", "each rank's cluster state of an incremental launch, and every "
                                 "kept cluster on this machine"),
                      ("release", "take down the clusters a launch kept (--keep) that no later "
                                  "launch adopted"),
                      ("teardown", "cancel every launch request and take down every cluster of "
                                   "an incremental launch"),
                      ("watch", "re-attach to an assembled incremental launch: take each "
                                "cluster down once its job is done")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("--launch-id", required=name != "status",
                       help="status without it: only the kept clusters")
        p.add_argument("--write", default=None, help="default: [novabf_scaling] WRITE")
        p.add_argument("--region", default="us-east-1")
        if name != "status":
            p.add_argument("--restart-api-server", action="store_true",
                           help="if the API server holds other credentials than this shell, "
                                "`sky api stop` it first (refused while requests are in flight)")
        if name in ("teardown", "release"):
            p.add_argument("--sweeps", type=int, default=3)
            p.add_argument("--sweep-grace-s", type=float, default=60)
            p.add_argument("--terminate-orphans", action="store_true")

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
    if a.cmd in ("status", "teardown", "watch", "release"):
        return {"status": cmd_status, "teardown": cmd_teardown, "watch": cmd_watch,
                "release": cmd_release}[a.cmd](a)
    return cmd_fetch(a)


if __name__ == "__main__":
    sys.exit(main())
