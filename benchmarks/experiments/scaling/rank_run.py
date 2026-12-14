#!/usr/bin/env python3
"""Manage per-node strong-scaling experiments and distributed merging.

Runs on every SkyPilot node through env/paper_run.sh. On a gang cluster
the node rank and count come from SkyPilot's environment variables; an
incremental launch (one 1-node cluster per rank) passes --rank instead.

Commands:
    run     Execute benchmark rounds.
    upload  Upload local records to S3.
    abort   Notify peers of an unfinished run and upload available records.

Each round:
  1. Run novabf_rank.py: warmup, setup, synchronized start, and timed scan.
  2. Write partial results (or final results for single-worker runs),
     save the compute manifest, and signal completion.
  3. For distributed runs, rank 0 waits for all ranks and merges results.
     Other ranks wait for the merge before starting the next round.
  4. Upload run records to S3.

Failed or timed-out processes are terminated, peers are notified, and
available records are uploaded. Subsequent rounds are skipped.

Output: <res-root>/novabf_scaling_<launch-id>/rank<r>/
    node.json              hardware, environment, and validation records
    logs/                  per-round logs and resource usage
    legs/                  benchmark timing records
    barrier_r<k>.json      synchronized scan start times
    result_r<k>.json       output completion times
    manifests/             compute and merge manifests
    runs.jsonl             per-round timings, counters, and status
    merge_r<k>.log         merge logs (rank 0)
    merge.jsonl            merge timings (rank 0)
    finished.json          final run status
    aborted.json           recorded if run never finished
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaling_common as sc  # noqa: E402

ac = sc.ac
SHIM = os.path.join(HERE, "novabf_rank.py")
PER_FILE = re.compile(r"per-file file=(\d+) n=(\d+)/(\d+) t=([-0-9.]+) dwall=([-0-9.]+) "
                      r"dgpu=([-0-9.]+) dio_wait=([-0-9.]+) read=([-0-9.]+) filter=([-0-9.]+) "
                      r"rows=(\d+)")
# free space the warmup's local output needs (one corpus file's top-K for every query, all
# four searches), with room to spare
WARMUP_FREE_GB = 20


def resolve_rank(explicit: int | None, default: str = "-1") -> int:
    """This node's rank: --rank when given (an incremental launch, where every node is rank 0
    of its own 1-node cluster, or a local check), else $SKYPILOT_NODE_RANK (a gang cluster)."""
    if explicit is not None:
        return explicit
    return int(os.environ.get("SKYPILOT_NODE_RANK", default))


def rank_dir(res_root: str, launch_id: str, rank: int) -> str:
    return os.path.join(os.path.expanduser(res_root), f"novabf_scaling_{launch_id}",
                        f"rank{rank:05d}")


def _write_json(path: str, doc: dict) -> None:
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, default=str)


def mark_failed_from(a, rank: int, first_round: int, why: str) -> None:
    """Mark this rank failed in round `first_round` and every later one, so peers waiting at
    a start barrier or for done markers stop at once instead of waiting out their limits. Rank
    0 also marks those rounds' merges failed, for the ranks waiting on a merge. A marker that
    cannot be written is reported and skipped: the peers' own limits still apply."""
    doc = json.dumps({"rank": rank, "why": why, "unix": time.time()})
    for r in range(first_round, a.rounds + 1):
        sync = sc.sync_uri(a.write, a.launch_id, r)
        names = [f"failed_rank{rank:05d}"] + (["failed_merge"] if rank == 0 else [])
        for name in names:
            try:
                sc.put_text(f"{sync}/{name}", doc)
            except Exception as exc:  # noqa: BLE001
                print(f"rank_run: could not write {sync}/{name}: {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)


def upload_records(rdir: str, rec_uri: str) -> None:
    try:
        sc.upload_dir(rdir, rec_uri)
    except Exception as exc:  # noqa: BLE001  the next upload (or abort's) tries again
        print(f"rank_run: record upload failed: {type(exc).__name__}: {exc}", file=sys.stderr,
              flush=True)


# ---------------------------------------------------------------------------------------------
# what this node is
# ---------------------------------------------------------------------------------------------
def _imds(path: str) -> str | None:
    """An EC2 instance metadata value (IMDSv2), None off EC2."""
    import urllib.request
    try:
        tok = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=2).read().decode()
        return urllib.request.urlopen(urllib.request.Request(
            f"http://169.254.169.254/latest/meta-data/{path}",
            headers={"X-aws-ec2-metadata-token": tok}), timeout=2).read().decode()
    except Exception:  # noqa: BLE001
        return None


def _gpus() -> list[dict]:
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in p.stdout.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 4:
            out.append(dict(zip(("index", "name", "uuid", "driver"), f)))
    return out


def node_info() -> dict:
    thp = None
    try:
        thp = open("/sys/kernel/mm/transparent_hugepage/defrag").read().strip()
    except OSError:
        pass
    code_hash = None
    try:
        from nova_bf import thresholds
        code_hash = thresholds.code_hash()
    except Exception:  # noqa: BLE001
        pass
    return {"host": socket.gethostname(),
            "instance_id": _imds("instance-id"), "instance_type": _imds("instance-type"),
            "availability_zone": _imds("placement/availability-zone"),
            "gpus": _gpus(), "thp_defrag": thp,
            "paper_code_sha": os.environ.get("PAPER_CODE_SHA"),
            "paper_stack_sha": os.environ.get("PAPER_STACK_SHA"),
            "paper_run_dir": os.environ.get("PAPER_RUN_DIR"),
            "nova_bf_exchange_code_hash": code_hash,
            "skypilot": {k: os.environ.get(k) for k in
                         ("SKYPILOT_NODE_RANK", "SKYPILOT_NUM_NODES", "SKYPILOT_TASK_ID",
                          "SKYPILOT_CLUSTER_INFO")},
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "nproc": os.cpu_count()}


# ---------------------------------------------------------------------------------------------
# checks before anything runs
# ---------------------------------------------------------------------------------------------
def corpus_problems(corpus: str, include: str, want_keys: list[str]) -> list[str]:
    """nova-bf's own listing of the corpus, after the include filter, must be exactly the
    fixed file list, in order."""
    from nova_bf.compute import filter_corpus_files
    from nova_bf.io import Store
    st = Store(corpus)
    got = filter_corpus_files(st.list_parquets(), include, None)
    keys = [f.key for f in got]
    if keys != want_keys:
        extra = [k for k in keys if k not in set(want_keys)][:5]
        missing = [k for k in want_keys if k not in set(keys)][:5]
        return [f"corpus listing after the include filter has {len(keys)} files, expected "
                f"{len(want_keys)} in corpus_files.json order (extra {extra}, missing {missing})"]
    return []


def parse_per_file(log: str) -> list[dict]:
    """nova-bf's `per-file` lines of the timed pass (the last pass in the log)."""
    cur = []
    try:
        lines = open(log, errors="replace").read().splitlines()
    except OSError:
        return []
    for ln in lines:
        if "novabf_launch: TIMED_RUN_START" in ln:
            cur = []                       # what came before was the warmup
        m = PER_FILE.search(ln)
        if m:
            g = m.groups()
            cur.append({"file": int(g[0]), "n": int(g[1]), "of": int(g[2]), "t": float(g[3]),
                        "dwall": float(g[4]), "dgpu": float(g[5]), "dio_wait": float(g[6]),
                        "read": float(g[7]), "filter": float(g[8]), "rows": int(g[9])})
    return cur


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------
def cmd_run(a) -> int:
    """`run`, with finished.json written whatever way it ends (abort reads it)."""
    rank = resolve_rank(a.rank)
    rc = None
    try:
        rc = _run(a, rank)
        return rc
    finally:
        if 0 <= rank < a.n and not a.dry_run:
            rdir = rank_dir(a.res_root, a.launch_id, rank)
            if os.path.isdir(rdir):
                _write_json(os.path.join(rdir, "finished.json"),
                            {"rank": rank, "rc": rc, "crashed": rc is None, "unix": time.time()})
                if sc.write_is_safe(a.write):
                    upload_records(rdir, f"{sc.records_uri(a.write, a.launch_id)}/rank{rank:05d}")


def _run(a, rank: int) -> int:
    nodes = int(os.environ.get("SKYPILOT_NUM_NODES", str(a.n)))
    if not 0 <= rank < a.n:
        print(f"rank_run: rank {rank} not in [0, {a.n}) (SKYPILOT_NODE_RANK unset?)",
              file=sys.stderr)
        return 2
    if a.rank is None and nodes != a.n:
        print(f"rank_run: --n {a.n} but SKYPILOT_NUM_NODES={nodes}", file=sys.stderr)
        return 2
    if a.rank is not None and nodes not in (1, a.n):
        # an explicit rank runs on its own 1-node cluster (incremental) or a gang of all N
        print(f"rank_run: --rank {a.rank} --n {a.n} on a {nodes}-node cluster", file=sys.stderr)
        return 2
    if not sc.write_is_safe(a.write):
        print(f"rank_run: --write {a.write}: S3 writes go under the agent-writable prefix only",
              file=sys.stderr)
        return 2
    files = sc.load_files(a.files)
    keys = [f["key"] for f in files["files"]]
    include = sc.include_regex(keys)
    corpus = ac.with_region(a.corpus, a.region)
    if "://" in a.queries:
        # every timed process then loads the queries from local disk, as in the ablation
        # per launch: a node kept from an earlier launch never reuses an older download
        queries = os.path.join(os.path.expanduser("~/data"), a.launch_id, os.path.basename(
            a.queries.split("?", 1)[0]))
        if not os.path.isfile(queries):
            fs, path = sc.fs_path(a.queries)
            os.makedirs(os.path.dirname(queries), exist_ok=True)
            with fs.open_input_stream(path) as f, open(queries + ".part", "wb") as out:
                out.write(f.read())
            os.replace(queries + ".part", queries)
    else:
        queries = os.path.abspath(os.path.expanduser(a.queries))
    cenv = sc.config_env(corpus, queries, include, a.io_workers, a.gets, a.part_mib)

    rdir = rank_dir(a.res_root, a.launch_id, rank)
    for d in ("logs", "legs", "manifests"):
        os.makedirs(os.path.join(rdir, d), exist_ok=True)
    rec_uri = f"{sc.records_uri(a.write, a.launch_id)}/rank{rank:05d}"
    warm_root = os.path.join(os.path.expanduser(a.warmup_dir), a.launch_id)
    os.makedirs(warm_root, exist_ok=True)

    problems = sc.config_problems(cenv)
    if "://" not in queries:
        problems += ac.check_parquet(queries, sc.QUERY_COLUMNS, "query_set",
                                     None if a.any_query_counts else sc.QUERY_SETS)
    problems += sc.partition_problems(len(keys), a.n)
    if not a.skip_corpus_check:
        try:
            problems += corpus_problems(a.corpus, include, keys)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"corpus listing failed: {type(exc).__name__}: {exc}")
    pre = ac.preflight(a.python, a.device)
    if "error" in pre:
        problems.append(f"preflight failed: {pre['error'][-300:]}")
    elif a.device.startswith("cuda") and not pre.get("cuda"):
        problems.append("NOVA_BF_DEVICE=cuda but torch sees no GPU")
    elif pre.get("textscan_unavailable") and not a.allow_no_textscan:
        problems.append(f"nova-bf's native text scanner is unavailable "
                        f"({pre['textscan_unavailable']}); filtered_text would run on the slow "
                        f"fallback")
    problems += stray_problems(a)
    free_gb = shutil.disk_usage(warm_root).free / 1e9
    if free_gb < WARMUP_FREE_GB:
        problems.append(f"only {free_gb:.0f} GB free under {warm_root} for the warmup's local "
                        f"output (want {WARMUP_FREE_GB})")
    if not a.round_timeout_s or a.round_timeout_s <= 0:
        print("rank_run: WARNING: no --round-timeout-s: a hung rank keeps the cluster billing",
              file=sys.stderr, flush=True)

    info = node_info()
    info.update(rank=rank, n=a.n, rounds=a.rounds, launch_id=a.launch_id, settings=vars(a),
                corpus=corpus, queries=queries, files=len(keys), rows=files.get("rows_total"),
                rank_files=sc.stride(len(keys), a.n, rank), preflight=pre, problems=problems,
                thp=ac.thp_settings(), thp_defrag_intended=a.thp_defrag,
                git_commit=a.git_commit,
                git_dirty=a.git_dirty, warmup_free_gb=round(free_gb, 1),
                started_unix=time.time())
    _write_json(os.path.join(rdir, "node.json"), info)
    print(f"rank_run: rank {rank}/{a.n}, {len(sc.stride(len(keys), a.n, rank))} of {len(keys)} "
          f"files, {a.rounds} round(s) -> {rdir}")
    for p in problems:
        print(f"  PROBLEM: {p}")
    if a.dry_run:
        return 1 if problems else 0
    if problems:
        # tell the peers, so their barriers stop instead of waiting out the timeout
        mark_failed_from(a, rank, 1, "; ".join(problems))
        upload_records(rdir, rec_uri)
        return 2

    failed = 0
    for rnd in range(1, a.rounds + 1):
        bad, stop = one_round(a, rank, rnd, cenv, rdir, rec_uri, warm_root)
        failed += bad
        if stop:
            # a time limit ran out: later rounds are marked failed already; stop billing
            print(f"rank_run: rank {rank} stops after round {rnd}: {stop}", flush=True)
            break
    print(f"rank_run: rank {rank} done, {failed} failed step(s)")
    return 1 if failed else 0


def _load_cfg(env: dict):
    """The scaling config, loaded by nova-bf with `env` (a round's) in the environment."""
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        from nova_bf.config import load_config
        return load_config(sc.CONFIG)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def copy_manifest(out: str, name: str, dest: str, tries: int = 4) -> dict | None:
    """Copy nova-bf's manifest `<out>/<name>` to `dest` (an S3 listing or read can lag a fresh
    write or fail once, so a few tries with doubling waits). Returns it, None if unreadable."""
    base, sep, q = out.partition("?")
    uri = f"{base.rstrip('/')}/{name}" + (sep + q if sep else "")
    for i in range(tries):
        if i:
            time.sleep(2.0 * 2 ** (i - 1))
        try:
            doc = json.loads(sc.get_text(uri))
        except Exception:  # noqa: BLE001  retried; a missing manifest is reported by the caller
            continue
        _write_json(dest, doc)
        return doc
    return None


# what the run record keeps from a compute manifest (the whole manifest is in manifests/)
FETCH_COUNTERS = ("gets", "retries", "stalls", "part_timeouts", "slow_retries", "errors",
                  "failed_parts", "head_failures")


def manifest_summary(man: dict | None) -> dict | None:
    if not man:
        return None
    p = man.get("params") or {}
    fetch = ((p.get("rust_fetch") or {}).get("fetch_stats")) or {}
    return {"threshold_exchange_stats": p.get("threshold_exchange_stats"),
            "trim_partials_effective": p.get("trim_partials_effective"),
            "fetch_stats": {k: fetch.get(k) for k in FETCH_COUNTERS if k in fetch},
            "sharding": man.get("sharding"), "timing": man.get("timing"),
            "host_peak": {k: v for k, v in (man.get("compute") or {}).items()
                          if "peak" in k}}


def one_round(a, rank: int, rnd: int, cenv: dict, rdir: str, rec_uri: str,
              warm_root: str) -> tuple[int, str | None]:
    """One round on this rank. Returns (failed steps, why it must stop or None)."""
    out = sc.out_uri(a.write, a.launch_id, rnd, a.region)
    sync = sc.sync_uri(a.write, a.launch_id, rnd)
    tag = f"r{rnd}"
    env = sc.run_env(cenv, out, a.device, a.threads, a.read_ahead, a.warmup_files)
    env.update(SCALING_NUM_JOBS=str(a.n), SCALING_JOB_RANK=str(rank), SCALING_BARRIER=sync,
               SCALING_BARRIER_TIMEOUT_S=str(a.barrier_timeout_s),
               SCALING_BARRIER_RECORD=os.path.join(rdir, f"barrier_{tag}.json"),
               SCALING_RESULT_RECORD=os.path.join(rdir, f"result_{tag}.json"),
               SCALING_WARMUP_DIR=os.path.join(warm_root, f"{tag}_rank{rank:05d}"))
    clock = os.path.join(rdir, "legs", f"{tag}.clock.json")
    run = {"tag": tag, "env_add": env, "log": os.path.join(rdir, "logs", f"{tag}.log"),
           "argv": [a.python, SHIM, "compute", sc.CONFIG, "--hooks", "clock",
                    "--clock-json", clock, "--boundary"]}
    print(f"[round {rnd}] rank {rank}: nova-bf ...", flush=True)
    res = ac.spawn(run, timeout_s=a.round_timeout_s or None)
    cj = _load(clock)
    ok = res["exit_code"] == 0 and not res.get("timed_out") and bool((cj or {}).get("ok"))
    cfg = _load_cfg(env)
    from nova_bf.manifest import manifest_name
    sharded = a.n > 1
    man = None
    if res["exit_code"] == 0 and not res.get("timed_out"):
        man = copy_manifest(out, manifest_name(cfg, "compute", rank if sharded else None,
                                               a.n if sharded else None),
                            os.path.join(rdir, "manifests", f"{tag}.compute.json"))
    rec = {"round": rnd, "rank": rank, "n": a.n, "sharded": sharded, "out": out,
           "log": run["log"], **res,
           "timing": ac.parse_timing(run["log"]), "per_file": parse_per_file(run["log"]),
           "legclock_s": (cj or {}).get("clock", {}).get("seconds"),
           "results": (cj or {}).get("results"), "boundary": (cj or {}).get("boundary"),
           "clock_agreement": (cj or {}).get("clock_agreement"),
           "barrier": _load(env["SCALING_BARRIER_RECORD"]),
           "result_written": _load(env["SCALING_RESULT_RECORD"]),
           "manifest": manifest_summary(man), "manifest_copied": man is not None,
           # N = 1 writes the final outputs itself (nova-bf's own naming, as the merge's)
           "final_results": final_outputs(cfg) if ok and not sharded else None,
           "ok": ok}
    with open(os.path.join(rdir, "runs.jsonl"), "a") as jl:
        jl.write(json.dumps(rec) + "\n")
    s = (rec["timing"].get("bf_bench_search") or {})
    print(f"    exit {res['exit_code']}  wall {res['wall_s']:.1f} s  search_s "
          f"{s.get('search_s', '-')}  LegClock {rec['legclock_s']}"
          + ("  TIMED OUT" if res.get("timed_out") else ""), flush=True)
    sc.put_text(f"{sync}/{'done' if ok else 'failed'}_rank{rank:05d}",
                json.dumps({"rank": rank, "ok": ok, "unix": time.time()}))
    bad = 0 if ok else 1
    if res.get("timed_out"):
        why = f"round {rnd}: the rank process timed out after {res['timeout_s']:.0f} s"
        mark_failed_from(a, rank, rnd, why)
        upload_records(rdir, rec_uri)
        return bad, why

    stop = None
    if not sharded:
        pass                                     # N = 1: the outputs are final, no merge
    elif rank == 0:
        mbad, stop = merge(a, rnd, env, cfg, rdir, sync)
        bad += mbad
    else:
        w = sc.wait_for(sync, {"merged"}, fail_prefix="failed_merge",
                        timeout_s=a.merge_wait_timeout_s or 0, poll_s=15)
        if not w["ok"]:
            print(f"    rank {rank}: no merge for round {rnd}: {w['reason']}", flush=True)
            if "timed out" in w["reason"]:
                stop = f"round {rnd}: no merge within {a.merge_wait_timeout_s:.0f} s"
            elif sc.LAUNCHER_FAILED in w["reason"]:
                stop = f"round {rnd}: the launcher tore the launch down while waiting to merge"
    if stop:
        mark_failed_from(a, rank, rnd + 1 if rank else rnd, stop)
    upload_records(rdir, rec_uri)
    return bad, stop


def _load(path: str):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def merge(a, rnd: int, env: dict, cfg, rdir: str, sync: str) -> tuple[int, str | None]:
    """Rank 0: wait for every rank's partials, then `nova-bf merge`, timed as one process.
    Returns (failed steps, why it must stop or None)."""
    # polled every second: the wait lies inside the time to result, so a slow poll would add
    # up to one poll interval to it
    w = sc.wait_for(sync, {f"done_rank{r:05d}" for r in range(a.n)},
                    timeout_s=a.round_timeout_s or 0, poll_s=1.0)
    tag = f"r{rnd}"
    rec = {"round": rnd, "n": a.n, "wait": w}
    stop = None
    if not w["ok"]:
        rec.update(ok=False, error=f"not every rank finished: {w['reason']}")
        sc.put_text(f"{sync}/failed_merge", json.dumps(rec))
        if "timed out" in w["reason"]:
            stop = f"round {rnd}: not every rank finished within {a.round_timeout_s:.0f} s"
    else:
        log = os.path.join(rdir, "logs", f"merge_{tag}.log")
        run = {"tag": f"merge_{tag}", "env_add": env, "log": log,
               "argv": [a.python, "-m", "nova_bf.cli", "merge", sc.CONFIG,
                        "--jobs", str(a.merge_jobs)]}
        print(f"[round {rnd}] rank 0: merge of {a.n} rank(s) ...", flush=True)
        res = ac.spawn(run, timeout_s=a.merge_timeout_s or None)
        ok = res["exit_code"] == 0 and not res.get("timed_out")
        from nova_bf.manifest import manifest_name
        # the merge writes one manifest per search
        copied = [copy_manifest(env["NOVABF_OUT"], manifest_name(cfg, "merge", search=s.name),
                                os.path.join(rdir, "manifests", f"{tag}.merge.{s.name}.json"))
                  is not None for s in cfg.searches] if ok else []
        rec.update(res, log=log, ok=ok, timev=ac.parse_timing(log)["lines"],
                   manifest_copied=bool(copied) and all(copied),
                   results=final_outputs(cfg) if ok else None)
        print(f"    merge exit {res['exit_code']}  wall {res['wall_s']:.1f} s"
              + ("  TIMED OUT" if res.get("timed_out") else ""), flush=True)
        sc.put_text(f"{sync}/{'merged' if ok else 'failed_merge'}",
                    json.dumps({"ok": ok, "unix": time.time()}))
        if res.get("timed_out"):
            stop = f"round {rnd}: the merge timed out after {res['timeout_s']:.0f} s"
    with open(os.path.join(rdir, "merge.jsonl"), "a") as jl:
        jl.write(json.dumps(rec) + "\n")
    return (0 if rec.get("ok") else 1), stop


def final_outputs(cfg) -> dict:
    """{search: URI} of the final outputs (nova-bf's own naming: the merge's, and a plain
    single-worker run's)."""
    from nova_bf.results import result_name
    base, sep, q = cfg.output.path.partition("?")
    return {s.name: f"{base.rstrip('/')}/{result_name(cfg, s)}" + (sep + q if sep else "")
            for s in cfg.searches}


def cmd_upload(a) -> int:
    """Upload a finished directory (paper_run.sh's run dir, after its end-of-job GPU state)."""
    if not sc.write_is_safe(a.write):
        print(f"rank_run: --write {a.write}: S3 writes go under the agent-writable prefix only",
              file=sys.stderr)
        return 2
    rank = resolve_rank(a.rank, "0")
    d = os.path.expanduser(a.dir)
    base = f"{sc.records_uri(a.write, a.launch_id)}/rank{rank:05d}"
    rc = 1
    try:
        if not os.path.isdir(d):
            print(f"rank_run upload: {d} not found", file=sys.stderr)
            return 1
        n = sc.upload_dir(d, f"{base}/{a.as_name}")
        print(f"rank_run upload: {n} file(s) from {d}")
        rc = 0
        return 0
    finally:
        if a.done_marker:
            # the job's last step, written whether or not the upload worked: an incremental
            # launcher takes this node's cluster down once it sees it
            try:
                sc.put_text(f"{base}/{done_marker_name()}",
                            json.dumps({"rank": rank, "upload_rc": rc, "job_rc": a.job_rc,
                                        "unix": time.time()}))
            except Exception as exc:  # noqa: BLE001  the launcher's time cap still applies
                print(f"rank_run upload: done marker not written: {type(exc).__name__}: {exc}",
                      file=sys.stderr)


def stray_problems(a) -> list[str]:
    """Other benchmark processes on this machine, or anything on the GPU (a node kept from an
    earlier launch could still hold either). Skipped with --local-peers, where the other ranks
    run on this machine on purpose."""
    if a.local_peers:
        return []
    out = []
    stray = ac.stray_runs() + study_strays()
    if stray:
        out.append(f"other benchmark processes are running: {stray}")
    gpu = gpu_problem() if a.device.startswith("cuda") else None
    if gpu:
        out.append(gpu)
    return out


def study_strays() -> list[str]:
    """This study's own compute and merge processes (a node kept from an earlier launch could
    still be running one)."""
    p = subprocess.run(["pgrep", "-af", "[n]ovabf_rank.py compute|[n]ova_bf.cli merge"],
                       capture_output=True, text=True)
    return [ln for ln in p.stdout.splitlines() if ln.strip()]


def gpu_problem() -> str | None:
    """Why the GPU is not free for the timed run: processes already holding a CUDA context,
    or nvidia-smi itself failing (then nothing can be said about the GPU, so it refuses too).
    None when the GPU is free."""
    try:
        p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"nvidia-smi could not run ({type(exc).__name__}: {exc})"
    if p.returncode != 0:
        return (f"nvidia-smi failed (exit {p.returncode}): "
                f"{(p.stderr or p.stdout).strip()[-300:]}")
    procs = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    return f"processes already on the GPU: {procs}" if procs else None


def done_marker_name() -> str:
    """Kept equal to incremental.DONE_MARKER (rank_run.py runs on the node without it)."""
    return "job_done.json"


def cmd_abort(a) -> int:
    """After paper_run.sh, whatever happened: if `run` did not finish on its own (the stack
    check failed before it started, it crashed, or it was killed), mark every round failed so
    the peers stop waiting, and upload this rank's records with the job's exit code. Does
    nothing to the markers when `run` finished (it sent its own)."""
    if not sc.write_is_safe(a.write):
        print(f"rank_run: --write {a.write}: S3 writes go under the agent-writable prefix only",
              file=sys.stderr)
        return 2
    rank = resolve_rank(a.rank)
    if not 0 <= rank < a.n:
        print(f"rank_run abort: rank {rank} not in [0, {a.n})", file=sys.stderr)
        return 2
    rdir = rank_dir(a.res_root, a.launch_id, rank)
    fin = _load(os.path.join(rdir, "finished.json"))
    if fin and not fin.get("crashed"):
        print(f"rank_run abort: rank {rank}: run finished (exit {fin.get('rc')}); nothing to do")
        return 0
    why = (f"rank_run.py run crashed; job exit {a.rc}" if fin else
           f"rank_run.py run never finished (job exit {a.rc}: the stack check, the env or the "
           f"process failed before or during it)")
    print(f"rank_run abort: rank {rank}: {why}; marking rounds 1-{a.rounds} failed", flush=True)
    mark_failed_from(a, rank, 1, why)
    os.makedirs(rdir, exist_ok=True)
    _write_json(os.path.join(rdir, "aborted.json"),
                {"rank": rank, "n": a.n, "rounds": a.rounds, "launch_id": a.launch_id,
                 "rc": a.rc, "why": why, "node_json": os.path.isfile(
                     os.path.join(rdir, "node.json")), "unix": time.time()})
    upload_records(rdir, f"{sc.records_uri(a.write, a.launch_id)}/rank{rank:05d}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, required=True, help="ranks (nodes) in this run")
    r.add_argument("--rank", type=int, default=None,
                   help="this rank (default $SKYPILOT_NODE_RANK; incremental launches and "
                        "local checks)")
    r.add_argument("--rounds", type=int, default=1)
    r.add_argument("--launch-id", required=True)
    r.add_argument("--write", required=True, help="output base (${WRITE})")
    r.add_argument("--corpus", required=True, help="corpus URL (${READ}/)")
    r.add_argument("--queries", required=True)
    r.add_argument("--files", default=sc.FILES_JSON, help="corpus_files.json")
    r.add_argument("--region", default="us-east-1", help="added to s3:// corpus/output URLs")
    r.add_argument("--io-workers", type=int, default=4)
    r.add_argument("--gets", type=int, default=512)
    r.add_argument("--part-mib", type=int, default=16)
    r.add_argument("--read-ahead", choices=list(ac.READ_AHEAD), default="on")
    r.add_argument("--threads", type=int, default=32, help="OMP_NUM_THREADS")
    r.add_argument("--warmup-files", type=int, default=1)
    r.add_argument("--merge-jobs", type=int, default=4,
                   help="`nova-bf merge --jobs`: searches merged at once")
    r.add_argument("--barrier-timeout-s", type=float, default=2700)
    r.add_argument("--round-timeout-s", type=float, default=None,
                   help="kill a rank process still running after this long (0/unset: none); "
                        "rank 0 also waits at most this long for its peers' done markers")
    r.add_argument("--merge-timeout-s", type=float, default=None,
                   help="kill a merge still running after this long (0/unset: none)")
    r.add_argument("--merge-wait-timeout-s", type=float, default=None,
                   help="ranks other than 0: how long to wait for the merge after their own "
                        "run (0/unset: none)")
    r.add_argument("--warmup-dir", default="~/novabf_scaling_warmup",
                   help="local directory for the warmup's throwaway output")
    r.add_argument("--thp-defrag", default=None,
                   help="the THP defrag mode the job set (recorded; summarize checks it)")
    r.add_argument("--git-commit", default=None, help="the commit the launch staged (recorded)")
    r.add_argument("--git-dirty", type=int, default=None,
                   help="1 if the stage was the dirty working tree (recorded)")
    r.add_argument("--device", default="cuda")
    r.add_argument("--python", default=sys.executable)
    r.add_argument("--res-root", default="~/res")
    r.add_argument("--any-query-counts", action="store_true", help="local checks only")
    r.add_argument("--allow-no-textscan", action="store_true", help="local checks only")
    r.add_argument("--skip-corpus-check", action="store_true",
                   help="skip the listing check (local checks only)")
    r.add_argument("--local-peers", action="store_true",
                   help="the other ranks run on this machine: skip the stray-process and GPU "
                        "checks (local checks only)")
    r.add_argument("--dry-run", action="store_true", help="checks and node record only")
    u = sub.add_parser("upload")
    u.add_argument("--launch-id", required=True)
    u.add_argument("--write", required=True)
    u.add_argument("--dir", required=True)
    u.add_argument("--as", dest="as_name", default="paper_run")
    u.add_argument("--rank", type=int, default=None)
    u.add_argument("--done-marker", action="store_true",
                   help="then write records/rank<r>/job_done.json (incremental launches)")
    u.add_argument("--job-rc", type=int, default=None,
                   help="the job's exit code, recorded in the done marker")
    b = sub.add_parser("abort")
    b.add_argument("--n", type=int, required=True)
    b.add_argument("--rounds", type=int, required=True)
    b.add_argument("--launch-id", required=True)
    b.add_argument("--write", required=True)
    b.add_argument("--rc", type=int, required=True, help="the job's exit code (paper_run.sh)")
    b.add_argument("--rank", type=int, default=None)
    b.add_argument("--res-root", default="~/res")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "upload": cmd_upload, "abort": cmd_abort}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
