"""Run experiments and parameter sweeps.

Validates the configuration, checks the environment, and executes each leg
in a separate process. Runs verification checks and generates a summary,
failing if any leg or check fails.

Sweeps use the same execution process and support selecting winning
configurations without modifying experiment files.

Dev mode uses the CPU and reports environment issues without failing.
Per-run overrides are applied before validation and recorded in the manifest.
"""

from __future__ import annotations

import copy
import csv
import datetime
import glob
import hashlib
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys

from bench import experiment as experiment_mod
from bench import paths
from bench import timing
from bench.report import summary as summary_mod
from bench.systems import base as systems_base

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(CB)
RESULTS = os.path.join(CB, "results")
NOISE_FRAC = 0.02   # --pick: a runner-up within 2 % of the winner is "within noise"
EVENTS_MIN_FRAC = 0.005   # events table: "worth a look" above max(0.5 %, spread)


# ---------------------------------------------------------------------------------------------
def _git(*a):
    try:
        return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _set(raw: dict, assignments: list[str]) -> dict:
    """Apply `--set a.b.c=VALUE` to a copy of the raw experiment (VALUE is parsed as YAML)."""
    import yaml
    raw = copy.deepcopy(raw)
    for a in assignments or []:
        if "=" not in a:
            raise experiment_mod.ExperimentError(f"--set {a!r}: KEY=VALUE")
        k, v = a.split("=", 1)
        node = raw
        parts = k.split(".")
        for p in parts[:-1]:
            if node.get(p) is None:          # a missing mapping is created
                node[p] = {}
            elif node is raw.get("systems") and isinstance(node[p], str):
                node[p] = {"preset": node[p]}   # `name: PRESET` short form -> its mapping
            if not isinstance(node.get(p), dict):
                raise experiment_mod.ExperimentError(f"--set {k}: {p} is not a mapping")
            node = node[p]
        node[parts[-1]] = yaml.safe_load(v)
    return raw


def env_check(mode: str, run_dir: str) -> dict:
    if mode == "skip":
        return {"mode": "skip", "exit": None}
    cmd = [sys.executable, os.path.join(CB, "env", "check.py"), "--versions",
           os.path.join(CB, "env", "versions.env"), "--json", os.path.join(run_dir, "env_check.json")]
    if mode == "report":
        cmd.append("--report-only")
    with open(os.path.join(run_dir, "logs", "env_check.txt"), "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=CB)
    return {"mode": mode, "exit": rc}


def _gpu():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _imds(path):
    if os.environ.get("HARNESS_NO_IMDS"):
        return None
    import urllib.request
    try:
        tok = urllib.request.urlopen(urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=1).read().decode()
        return urllib.request.urlopen(urllib.request.Request(
            f"http://169.254.169.254/latest/meta-data/{path}",
            headers={"X-aws-ec2-metadata-token": tok}), timeout=1).read().decode()
    except Exception:  # noqa: BLE001
        return None


def gpus(text: str | None) -> list[dict]:
    """nvidia-smi --query-gpu=name,uuid,driver_version lines -> [{name, uuid, driver}]."""
    out = []
    for line in (text or "").splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3:
            out.append({"name": f[0], "uuid": f[1], "driver": f[2]})
    return out


def staged() -> dict | None:
    """The commit, dirty flag and code sha from CB/STAGED, which `bench launch` writes (a node
    has no .git). None outside a stage."""
    p = os.path.join(CB, "STAGED")
    if not os.path.isfile(p):
        return None
    text = open(p).read()
    out = {"text": text, "commit": None, "dirty": None, "code_sha": None}
    for line in text.splitlines():
        if line.startswith("staged ") and "commit=" in line:
            out["commit"] = line.split("commit=", 1)[1].split()[0]
        elif line.startswith("code sha256: "):
            out["code_sha"] = line.split(": ", 1)[1].strip()
        elif line.startswith("dirty: "):
            out["dirty"] = line.split(": ", 1)[1].strip() == "yes"
    return out


def node_info() -> dict:
    out = {}
    try:
        for line in open("/proc/stat"):
            if line.startswith("btime "):
                out["booted_utc"] = datetime.datetime.fromtimestamp(
                    int(line.split()[1]), datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                out["mem_total_kib"] = int(line.split()[1])
        out["transparent_hugepage"] = open("/sys/kernel/mm/transparent_hugepage/enabled").read().strip()
    except (OSError, ValueError):
        pass
    return out


def dirty_paths(exp: dict) -> list[str]:
    """Uncommitted changes in the code a local run executes: benchmarks (minus results/),
    python/nova-bf, and for a filtered experiment crates/nova-textscan. These are the paths
    `bench launch` ships."""
    paths = [CB, os.path.join(REPO, "python", "nova-bf")]
    if exp.get("modality") == "filtered":   # plus the workspace's root Cargo files
        paths += [os.path.join(REPO, "crates", "nova-textscan"), os.path.join(REPO, "Cargo.lock"),
                  os.path.join(REPO, "Cargo.toml")]
    out = _git("status", "--porcelain", "--", *paths, f":(exclude){os.path.join(CB, 'results')}")
    return [x for x in out.splitlines() if x.strip()]


def _sha256_file(path: str, drop_cache: bool = False) -> str:
    """sha256 of a file. With ``drop_cache`` (a corpus file hashed before the legs), the file's
    pages are dropped from the page cache afterwards (POSIX_FADV_DONTNEED), so hashing does not
    warm the cache for the first leg."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        if drop_cache and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    return h.hexdigest()


# A local corpus up to this many bytes is sha256'd file by file before the legs (hashing reads
# every byte). Above it, only size and mtime are recorded, with a note.
LOCAL_CORPUS_SHA_MAX_BYTES = 8 << 30


def _s3_listing(uri: str, region: str | None, recursive: bool) -> list[dict]:
    """[{key, size, etag, last_modified}] of the *.parquet objects under an s3:// prefix (boto3,
    one LIST per 1000 keys)."""
    import re
    import boto3
    # Send no request that is bound to fail: keys that are not AWS key ids (e.g. "<secret>"
    # placeholders), or no keys at all, are recorded as a skipped listing.
    keyid = os.environ.get("AWS_ACCESS_KEY_ID")
    if keyid is not None and not re.fullmatch(r"(AKIA|ASIA)[A-Z0-9]{16}", keyid):
        raise RuntimeError("skipped: AWS_ACCESS_KEY_ID is not an AWS key id (no request sent)")
    if keyid is None and os.environ.get("HARNESS_NO_IMDS"):
        raise RuntimeError("skipped: no AWS keys in the environment and HARNESS_NO_IMDS set")
    bucket, _, prefix = uri[len("s3://"):].partition("/")
    prefix = prefix.split("?", 1)[0]
    if prefix and not prefix.endswith("/") and not prefix.endswith(".parquet"):
        prefix += "/"
    s3 = boto3.client("s3", region_name=region) if region else boto3.client("s3")
    out = []
    kw = {"Bucket": bucket, "Prefix": prefix, **({} if recursive else {"Delimiter": "/"})}
    for page in s3.get_paginator("list_objects_v2").paginate(**kw):
        for o in page.get("Contents") or []:
            if o["Key"].endswith(".parquet"):
                out.append({"key": f"s3://{bucket}/{o['Key']}", "size": o["Size"],
                            "etag": o["ETag"].strip('"'), "last_modified": o["LastModified"].isoformat()})
    return sorted(out, key=lambda r: r["key"])


def _local_listing(path: str, recursive: bool, sha: bool = False) -> list[dict]:
    from bench.data.sources import list_parquet
    _, refs = list_parquet(path, recursive=recursive)
    out = []
    for r in refs:
        st = os.stat(r.path)
        out.append({"key": r.path, "size": st.st_size,
                    "mtime": datetime.datetime.fromtimestamp(st.st_mtime, datetime.UTC).isoformat(),
                    **({"sha256": _sha256_file(r.path)} if sha else {})})
    return out


def data_identity(exp: dict) -> dict:
    """What data the run read, for the manifest. Gathered before the legs, outside every timed
    window: the corpus listing (key, size, S3 ETag or local mtime) and the queries' sha256 and
    size (on S3: ETag and size; nothing is downloaded). Relative paths resolve from the
    benchmarks root, as in the legs. Never fails a run: an error is recorded instead."""
    def resolve(p):
        p = os.path.expanduser(paths.expand(str(p)))
        return p if "://" in p or os.path.isabs(p) else os.path.join(CB, p)
    out = {}
    c = exp["corpus"]
    try:
        p = resolve(c["path"])
        files = _s3_listing(p, c.get("region"), bool(c.get("recursive"))) if p.startswith("s3://") \
            else _local_listing(p, bool(c.get("recursive")))
        tot = sum(f["size"] for f in files)
        out["corpus"] = {"path": c["path"], "n_files": len(files), "total_bytes": tot,
                         "files": files}
        if not p.startswith("s3://"):
            if tot <= LOCAL_CORPUS_SHA_MAX_BYTES:
                for f in files:
                    f["sha256"] = _sha256_file(f["key"], drop_cache=True)
                out["corpus"]["hashed"] = "sha256 of every file"
            else:
                out["corpus"]["hashed"] = (f"not hashed: {tot} bytes > the {LOCAL_CORPUS_SHA_MAX_BYTES}"
                                           "-byte cap (runner.LOCAL_CORPUS_SHA_MAX_BYTES); size + "
                                           "mtime only")
    except Exception as exc:  # noqa: BLE001  provenance never fails a run
        out["corpus"] = {"path": c["path"], "error": f"{type(exc).__name__}: {exc}"}
    q = exp["queries"]
    try:
        p = resolve(q["path"])
        files = _s3_listing(p, c.get("region"), False) if p.startswith("s3://") \
            else _local_listing(p, False, sha=True)
        out["queries"] = {"path": q["path"], "files": files}
    except Exception as exc:  # noqa: BLE001
        out["queries"] = {"path": q["path"], "error": f"{type(exc).__name__}: {exc}"}
    srcs = prep_source_identity(exp)
    if srcs:
        out["prep_sources"] = srcs
    return out


def prep_source_identity(exp: dict) -> list[dict]:
    """The identity of each prep.stage source: the sha256 `bench launch` wrote into STAGED (on a
    node, where the source is absent), else the source file's own sha256, else `absent`."""
    stage = (staged() or {}).get("text") or ""
    out = []
    for d in (exp.get("prep") or {}).get("stage") or []:
        rec = {"key": d.get("key"), "path": d.get("path"), "source": d.get("source")}
        m = [ln for ln in stage.splitlines() if ln.startswith(f"data {d.get('path')}: ")]
        if m and " sha256 " in m[-1]:
            rec.update(sha256=m[-1].rsplit(" sha256 ", 1)[1].split()[0], from_="STAGED")
        else:
            try:
                from bench.prep import steps
                src = steps.prep_source(d["source"])
                rec.update(sha256=_sha256_file(src), size=os.path.getsize(src), from_="source file")
            except (OSError, KeyError, TypeError) as exc:
                rec.update(sha256=None, from_=f"absent ({type(exc).__name__})")
        rec["from"] = rec.pop("from_")
        out.append(rec)
    return out


def import_origins() -> dict:
    """Where this process and the legs' interpreter import bench / nova_bf from."""
    from bench.record import provenance
    # The legs' interpreter is this one. BENCH_ENGINE_PYTHON, a test hook of leg.plan that may
    # point at a stub, is deliberately not used.
    return {"runner": provenance.check(CB), "engine": provenance.probe(CB, sys.executable)}


def manifest(exp: dict, run_dir: str, argv: list, overrides: list, dev: bool, envc: dict,
             launch_id: str | None = None) -> dict:
    stage = staged()
    commit = _git("rev-parse", "HEAD") or (stage or {}).get("commit") or ""
    files = {}
    for p in [exp["_file"], *exp.get("_base", [])]:
        files[os.path.relpath(p, CB)] = open(p).read()
    for sy in exp["systems"].values():
        cfg = sy["knobs"].get("config")
        if cfg:
            files[os.path.relpath(cfg, CB)] = open(cfg).read()
    if exp.get("filter"):
        files[os.path.relpath(exp["filter"]["config"], CB)] = open(exp["filter"]["config"]).read()
    dpaths = dirty_paths(exp)
    return {
        "schema": 1, "experiment": exp["name"], "run_id": os.path.basename(run_dir),
        # the --launch-id of the `bench launch` that started this run (None when started by
        # hand); `bench launch --sync` stamps and counts only runs that carry its id
        "launch_id": launch_id,
        # the private-path variables the experiment uses and a sha256 of their values
        "paths": paths.record(exp),
        "argv": argv, "overrides": overrides, "dev": dev,
        "commit": commit,
        "dirty": (stage or {}).get("dirty") if stage and not _git("rev-parse", "HEAD")
        else bool(dpaths),
        "dirty_paths": None if stage and not _git("rev-parse", "HEAD") else dpaths,
        # the launch's data steps, as the experiment states them
        "prep": exp.get("prep"),
        "stage": stage,
        # the code hash: paper_run.sh's PAPER_CODE_SHA on a node, else the stage's
        "code_sha": os.environ.get("PAPER_CODE_SHA") or (stage or {}).get("code_sha"),
        "stack_sha": os.environ.get("PAPER_STACK_SHA"),
        "paper": {k: os.environ.get(k) for k in ("PAPER_STACK_SHA", "PAPER_CODE_SHA",
                                                  "PAPER_ENV_PREFIX", "PAPER_RUN_DIR")},
        "env_check": envc,
        # the read knobs in the job's environment.
        "read_env": {k: os.environ.get(k) for k in ("NOVA_BF_IO_READ_AHEAD",
                                                     "NOVA_BF_RUST_FETCH_OVERLAP",
                                                     "NOVA_BF_RUST_FETCH_MULTIVECTOR",
                                                     "NOVA_BF_RUST_FETCH_SLOW_FACTOR")},
        "host": socket.gethostname(), "platform": platform.platform(),
        "python": sys.executable, "cpu_count": os.cpu_count(),
        "instance": {"type": _imds("instance-type"), "id": _imds("instance-id"),
                     "az": _imds("placement/availability-zone")} if not dev else None,
        "node": node_info(),   # boot time, memory, transparent huge pages
        "gpu": _gpu(), "gpus": gpus(_gpu()),
        "files": files,
        # an e2e-only run has no warm rounds: rounds 0, the schedule empty
        "protocol": {"rounds": 0 if timing.e2e_only(exp) else timing.rounds(exp),
                     **({"e2e_only": True} if timing.e2e_only(exp) else {}),
                     "warmup_files": timing.WARMUP_FILES,
                     "repeats": timing.REPEATS, "rotation": "by one per round (timing_rotate)"},
        "schedule": [list(x) for x in timing.schedule(exp)],
        "data": data_identity(exp),   # before the legs (execute writes this first)
        # where this process imports bench / nova_bf from, and what an engine process of the
        # legs' interpreter resolves (`python -P`); each leg also checks its own and refuses
        "import_origins": import_origins(),
        "started_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


CUDA_LIB_COLS = ("cuda_libraries", "cuda_lib_versions", "cublas_version", "cuda_lib_duplicates")


def leg_cuda_libs(run_dir: str) -> dict:
    """The CUDA libraries each leg mapped, as its engine recorded them after its pass. Harness
    legs: from the CSV's timed row (provenance.cuda_libs_fields; blank means no CUDA used).
    nova-bf legs: from nova-bf's own manifest next to the leg's result, when readable from here."""
    import csv
    out = {}
    legs = os.path.join(run_dir, "legs")
    for f in sorted(os.listdir(legs)):
        tg, ext = os.path.splitext(f)
        if ext == ".csv" and not f.endswith(".trace.csv"):
            rows = [r for r in csv.DictReader(open(os.path.join(legs, f)))
                    if str(r.get("warmup")) in ("0", "False", "false")]
            if rows:
                out[tg] = {k: rows[-1].get(k, "") for k in CUDA_LIB_COLS}
        elif ext == ".json" and not f.endswith(".clock.json"):
            try:
                rec = json.load(open(os.path.join(legs, f)))
            except ValueError:
                continue
            res = (rec.get("counters") or {}).get("results") if rec.get("kind") == "novabf" else None
            if res:
                out[tg] = _novabf_cuda_libs(res)
    return out


def _novabf_cuda_libs(results: dict) -> dict:
    """CUDA library fields from the nova-bf manifest next to a result; an error dict if none."""
    try:
        import pyarrow.fs as pafs
        first = next(iter(results.values()))
        d = first.rsplit("/", 1)[0]
        fs, p = pafs.FileSystem.from_uri(d) if "://" in d else (pafs.LocalFileSystem(), d)
        for i in fs.get_file_info(pafs.FileSelector(p)):
            if "_bf_manifest" in i.path and i.path.endswith(".json"):
                c = json.loads(fs.open_input_stream(i.path).read()).get("compute") or {}
                return {"manifest": i.path, **{k: c.get(k) for k in (
                    "cuda_libraries", "cuda_library_duplicates", "cublas_version")}}
    except Exception as exc:  # noqa: BLE001  provenance never fails a run
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {"error": "no nova-bf manifest next to the result"}


def leg_field(run_dir: str, key: str) -> dict:
    """{leg tag: record[key]} over the run's leg records that have it."""
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "legs", "*.json"))):
        if p.endswith(".clock.json"):
            continue
        try:
            rec = json.load(open(p))
        except (OSError, ValueError):
            continue
        if rec.get(key) is not None:
            out[rec.get("tag")] = rec[key]
    return out


def __getattr__(name):
    """`runner.checks_mod`, imported on first use: bench/verify/check.py imports numpy, which
    the cold path of `bench run` must not read before its leg."""
    if name == "checks_mod":
        from bench.verify import check
        return check
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def finish_manifest(run_dir: str) -> None:
    """After the legs, add what only the legs know (CUDA libraries, native textscan, end time)."""
    p = os.path.join(run_dir, "manifest.json")
    m = json.load(open(p))
    m["cuda_libs"] = leg_cuda_libs(run_dir)
    m["novabf_native_textscan"] = leg_field(run_dir, "native_textscan")
    m["finished_utc"] = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(p, "w") as f:
        json.dump(paths.mask(m), f, indent=1, sort_keys=True)


def short_sha() -> str:
    """The run dir's commit tag: git's short HEAD, else the STAGED commit's first 7 characters
    (a node has no .git), else "nogit"."""
    return _git("rev-parse", "--short", "HEAD") or ((staged() or {}).get("commit") or "")[:7] \
        or "nogit"


def new_run_dir(root: str) -> str:
    utc = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    sha = short_sha()
    d = os.path.join(root, f"{utc}_{sha}")
    n = 1
    while os.path.exists(d):
        n += 1
        d = os.path.join(root, f"{utc}_{sha}-{n}")
    os.makedirs(os.path.join(d, "legs"))
    os.makedirs(os.path.join(d, "logs"))
    return d


def dev_refusals(exp: dict) -> list[str]:
    out = []
    for name, sy in exp["systems"].items():
        if not systems_base.SYSTEMS[sy["system"]].cpu_ok:
            out.append(f"{name} ({sy['system']}) does not run on a CPU dev box")
    return out


def run_legs(exp: dict, run_dir: str, dev: bool, call=subprocess.call) -> list[str]:
    """Run the e2e leg (if any), then the schedule, each `bench leg` in its own process. Returns
    one problem per leg that exited non-zero (its record, if any, says why)."""
    problems = []
    base = [sys.executable, "-m", "bench", "leg", run_dir] + (["--dev"] if dev else [])
    todo = []
    if exp.get("e2e"):
        todo.append((f"e2e {exp['e2e']['system']}", ["--system", exp["e2e"]["system"], "--e2e"]))
    for r, s, sy in timing.schedule(exp):
        todo.append((f"{s} {sy} r{r}", ["--system", sy, "--search", s, "--round", str(r)]))
    for what, args in todo:
        rc = call(base + args, cwd=CB)
        if rc != 0:
            problems.append(f"bench leg {what}: exit {rc}")
    return problems

# Steps before nova-bf starts on the cold path (env_mode="after"), recorded
# under `cold` in manifest.json. Only lightweight Python imports are loaded.
COLD_BEFORE_LEG = [
    "bench run: parse YAML, write experiment.json and initial manifest.json, "
    "record node uptime and contents of ~/res and ~/stages; "
    "no engine, numpy, pyarrow or boto3 imports",
    "bench leg: plan the leg, list GPU processes (nvidia-smi), "
    "clear kernel caches, and start nova-bf",
]

# Maximum uptime for a node to be considered fresh. Boot, build, and query
# linking should take minutes, not hours.
FRESH_UPTIME_MAX_S = 2 * 3600
# what the task's run block itself writes under ~/res before the job (bench/launch.py)
RES_RUN_BLOCK_FILES = {"progress.log", "install.log", "textscan.log"}


def execute(exp: dict, run_dir: str, argv: list, overrides: list, dev: bool, env_mode: str,
            launch_id: str | None = None, prewarm: bool | None = None) -> int:
    """Run steps 2-6 of `bench run` in an existing run directory and return the exit code.

    In cold mode (env_mode="after", e2e-only), defer environment checks and
    provenance collection until after the legs to avoid warming libraries,
    data, and code caches. An initial manifest.json records the run's identity.
    Missing or failed environment checks fail the run.

    prewarm: whether the node's disk was prewarmed (None if unknown).
    """
    if env_mode == "after":
        return _execute_cold(exp, run_dir, argv, overrides, dev, launch_id, prewarm)
    envc = env_check(env_mode, run_dir)
    m = manifest(exp, run_dir, argv, overrides, dev, envc, launch_id)
    if timing.e2e_only(exp) or prewarm is False:   # recorded only when it is not the default
        m.update(_cold_fields(prewarm, None))
    with open(os.path.join(run_dir, "manifest.json"), "w") as f:
        json.dump(paths.mask(m), f, indent=1, sort_keys=True)
    with open(os.path.join(run_dir, "experiment.json"), "w") as f:
        f.write(experiment_mod.dumps(exp))
    if env_mode == "strict" and envc["exit"] != 0:
        print(f"bench: env/check.py failed (exit {envc['exit']}; {run_dir}/logs/env_check.txt): "
              "not the pinned environment, nothing run", file=sys.stderr)
        return 3
    leg_problems = run_legs(exp, run_dir, dev)
    finish_manifest(run_dir)
    return _check_and_summarize(exp, run_dir, leg_problems)


def _cold_fields(prewarm, before, node=None) -> dict:
    """manifest.json `cold` of an e2e-only or --prewarm no run: whether the node's disk was
    prewarmed, where the environment checks ran and (cold path) what ran before the leg and 
    the node's state then (node_state)."""
    pr_after = os.environ.get("PAPER_CHECK_AFTER") == "1"
    return {"cold": {"prewarm": prewarm, "env_check_after": before is not None,
                     "paper_run_check_after": pr_after,
                     **({"before_the_leg": before} if before is not None else {}),
                     **({"node": node} if node is not None else {})}}


def node_state(run_dir: str) -> dict:
    """The node as the cold leg finds it: its uptime (/proc/uptime) and what other launches
    left in ~/stages (sibling stage dirs, when this tree is a stage) and in the results root
    (anything but this run, the paper_run.sh dir of this job and the run block's logs). Read
    with plain file calls: nothing heavy is loaded."""
    out = {"uptime_s": None, "other_stages": [], "other_results": []}
    try:
        out["uptime_s"] = float(open("/proc/uptime").read().split()[0])
    except (OSError, ValueError, IndexError):
        pass
    if staged() is not None:   # a stage: ~/stages/<launch id>
        here = os.path.basename(CB.rstrip(os.sep))
        out["other_stages"] = sorted(x for x in os.listdir(os.path.dirname(CB.rstrip(os.sep)))
                                     if x != here)
    exp_dir = os.path.dirname(os.path.abspath(run_dir))
    root = os.path.dirname(exp_dir)
    mine = {os.path.basename(exp_dir),
            os.path.basename((os.environ.get("PAPER_RUN_DIR") or "").rstrip(os.sep))}
    others = [x for x in sorted(os.listdir(root)) if x not in mine | RES_RUN_BLOCK_FILES]
    others += [f"{os.path.basename(exp_dir)}/{x}" for x in sorted(os.listdir(exp_dir))
               if x != os.path.basename(run_dir)]
    out["other_results"] = others
    return out


def fresh_node_problems(cold: dict) -> list[str]:
    """Why the node of a cold-node run (prewarm false) was not fresh: other launches' stages or
    results on it, or an uptime above FRESH_UPTIME_MAX_S."""
    node = (cold or {}).get("node")
    if not node or cold.get("prewarm") is not False:
        return []
    why = []
    if node.get("other_stages"):
        why.append(f"other launches' stages in ~/stages: {', '.join(node['other_stages'][:5])}")
    if node.get("other_results"):
        why.append(f"other results in the results root: {', '.join(node['other_results'][:5])}")
    up = node.get("uptime_s")
    if isinstance(up, (int, float)) and up > FRESH_UPTIME_MAX_S:
        why.append(f"up {up:.0f} s when the leg started (a fresh node: under {FRESH_UPTIME_MAX_S} s)")
    return [f"NOT a fresh node (manifest.json cold.node): {'; '.join(why)}: the cold numbers "
            "are not a first boot"] if why else []


# Build lock files the node rewrites when it builds the staged Rust crates (the rust_fetch and
# nova_textscan cargo builds may update a Cargo.lock): left out of the after-the-legs code
# comparison, since a build changing them is expected and is not a code change.
BUILD_REWRITTEN = {"Cargo.lock"}


def stage_code_check(run_dir: str) -> dict:
    """The staged tree's code, hashed after the legs as bench launch hashed it (env/code_sha.py
    over the stage and its data-named code dirs), against what was staged: file by file against
    the stage's STAGED_code.json (its own hash must be STAGED's), leaving out the BUILD_REWRITTEN
    files. ok false when a file was added, removed or changed, or the hashing failed; None
    outside a stage (nothing staged to compare with)."""
    st = staged()
    if st is None:
        return {"ok": None, "why": "not a stage: no STAGED code hash to compare with"}
    from bench.launch import DATA_CODE_DIRS
    roots = [CB] + [os.path.join(CB, d) for d in DATA_CODE_DIRS if os.path.isdir(os.path.join(CB, d))]
    out = {"computed": None, "staged": st.get("code_sha"), "error": None, "ok": False,
           "ignored": sorted(BUILD_REWRITTEN)}
    js = os.path.join(run_dir, "code.json")
    try:
        p = subprocess.run([sys.executable, os.path.join(CB, "env", "code_sha.py"), "--base", CB,
                            "--json", js, *roots], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    if p.returncode != 0:
        out["error"] = f"code_sha.py exit {p.returncode}: {p.stderr[-300:]}"
        return out
    out["computed"] = p.stdout.strip()
    try:
        then = json.load(open(os.path.join(CB, "STAGED_code.json")))
        now = json.load(open(js))
    except (OSError, ValueError) as exc:
        out["error"] = f"no readable STAGED_code.json / code.json ({type(exc).__name__})"
        return out
    if then.get("code_sha") != st.get("code_sha"):
        out["error"] = "STAGED_code.json does not record STAGED's code hash"
        return out

    def files(rec):
        return {f["path"]: f["sha256"] for f in rec.get("files") or []
                if os.path.basename(f["path"]) not in BUILD_REWRITTEN}
    a, b = files(then), files(now)
    diff = sorted(set(a) ^ set(b) | {k for k in set(a) & set(b) if a[k] != b[k]})
    out["differing_files"] = diff[:20]
    out["ok"] = not diff
    if diff:
        out["error"] = f"{len(diff)} code file(s) differ from the staged ones: {', '.join(diff[:5])}"
    return out


def _execute_cold(exp, run_dir, argv, overrides, dev, launch_id, prewarm) -> int:
    """execute's cold path (env_mode "after"): the legs first, everything that reads the
    node's libraries or its code tree after them."""
    started = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    before = list(COLD_BEFORE_LEG)
    if os.environ.get("PAPER_CHECK_AFTER") == "1":
        before.insert(0, "env/paper_run.sh --check-after: activate.sh and the GPU state "
                         "(nvidia-smi); env/check.py and the code / stack hashes after the job")
    node = node_state(run_dir)
    first = {"schema": 1, "experiment": exp["name"], "run_id": os.path.basename(run_dir),
             "launch_id": launch_id, "started_utc": started, "argv": argv, "overrides": overrides,
             "dev": dev, "env_check": {"mode": "after", "exit": None,
                                       "when": "after the legs (not yet run)"},
             "incomplete": "the cold leg runs first; the rest is written after it",
             **_cold_fields(prewarm, before, node)}
    with open(os.path.join(run_dir, "manifest.json"), "w") as f:
        json.dump(paths.mask(first), f, indent=1, sort_keys=True)
    with open(os.path.join(run_dir, "experiment.json"), "w") as f:
        f.write(experiment_mod.dumps(exp))
    leg_problems = run_legs(exp, run_dir, dev)
    envc = {**env_check("strict", run_dir), "mode": "after", "when": "after the legs"}
    m = manifest(exp, run_dir, argv, overrides, dev, envc, launch_id)
    m.update(started_utc=started, **_cold_fields(prewarm, before, node))
    m["data_identity_when"] = "after the legs (cold path)"
    if not m.get("stack_sha"):   # paper_run.sh --check-after exports no hash before the job
        from bench.record import provenance
        m["stack_sha"] = provenance.versions_sha(os.path.join(CB, "env", "versions.env"))
        m["stack_sha_source"] = "versions.env, hashed by bench run after the legs"
    # the code the job ran, hashed after the legs (the summary fails a mismatch with STAGED)
    m["code_sha_check"] = stage_code_check(run_dir)
    if m["code_sha_check"].get("computed"):
        m["code_sha"] = m["code_sha_check"]["computed"]
    with open(os.path.join(run_dir, "manifest.json"), "w") as f:
        json.dump(paths.mask(m), f, indent=1, sort_keys=True)
    finish_manifest(run_dir)
    return _check_and_summarize(exp, run_dir, leg_problems)


def _check_and_summarize(exp, run_dir, leg_problems) -> int:
    """The checks, then the summary; the exit code (1 when anything failed)."""
    from bench.verify import check as checks_mod
    checks, _ = checks_mod.run_or_fail(run_dir, exp)   # never ends without a verdict
    checks_mod.write(run_dir, checks)
    rows, problems, excluded, e2e = summary_mod.summarize(run_dir, exp)
    problems = leg_problems + problems
    print(summary_mod.write(run_dir, rows, problems, excluded, e2e), end="")
    print(f"bench: results in {run_dir}")
    return 1 if problems else 0


def _prepare(path, a, sweep=False):
    if sweep:
        raw = experiment_mod.load_raw(path)
        raw = _set(raw, a.set)
        # a `--set protocol.rounds=N` is the user's choice, so the sweep keeps it
        keep = any(x.split("=", 1)[0].strip() == "protocol.rounds" for x in a.set or [])
        e_raw, variants = experiment_mod.sweep_variants(raw, path, keep_rounds=keep)
        exp = experiment_mod.finish(e_raw, path)
        return _paths_known(exp), variants, raw["sweep"]
    raw = experiment_mod.load_raw(path)
    if "sweep" in raw:
        raise experiment_mod.ExperimentError(f"{path}: a sweep file: use `bench sweep`")
    raw = _set(raw, a.set)
    for nm, sy in (raw.get("systems") or {}).items():   # a system's own io is `io:`
        if isinstance(sy, dict) and "sweep_io" in sy:
            raise experiment_mod.ExperimentError(f"{path}: systems.{nm}.sweep_io: set by `bench "
                                                 "sweep` only (a system's own io is systems.{nm}.io)")
    return _paths_known(experiment_mod.finish(raw, path)), None, None


def _paths_known(exp: dict) -> dict:
    """The experiment, refused when it names a private path (`${READ}` / `${WRITE}`) that has no
    value for it in the environment or in experiments/local_paths.env."""
    try:
        paths.check(exp)
    except paths.PathsError as exc:
        raise experiment_mod.ExperimentError(str(exc)) from None
    return exp


def _common_args(ap):
    ap.add_argument("--dev", action="store_true", help="CPU dev box")
    ap.add_argument("--env-check", choices=["strict", "report", "skip", "after"], default=None,
                    help="default strict (--dev: report); after = strict, but run after the legs "
                         "(e2e-only runs only: a check before would read the libraries the cold "
                         "leg measures)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--rounds", type=positive_int, default=None, help="override protocol.rounds")
    ap.add_argument("--results", default=RESULTS, help="results root (default benchmarks/results)")
    ap.add_argument("--allow-placeholders", action="store_true", help=argparse_suppress())


def launch_id_arg(v: str) -> str:
    """`--launch-id`, the id `bench launch` gives a launch (<UTC>_<sha>-<6 hex>)."""
    import argparse
    from bench.launch import LAUNCH_ID_RE
    if not LAUNCH_ID_RE.fullmatch(v):
        raise argparse.ArgumentTypeError(f"{v!r}: a launch id <UTC>_<sha>-<6 hex> (bench launch's)")
    return v


def add_launch_id(ap) -> None:
    ap.add_argument("--launch-id", type=launch_id_arg, default=None,
                    help="set by `bench launch` on the node: recorded in manifest.json, matched "
                         "by `bench launch --sync`")


def positive_int(v: str) -> int:
    """--rounds is a positive integer."""
    import argparse
    try:
        n = int(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{v!r}: a positive integer") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"{v!r}: a positive integer")
    return n


def argparse_suppress():
    import argparse
    return argparse.SUPPRESS


def io_hint(exp: dict, ph: list[str]) -> str:
    """The pointer to the io sweep, for a refusal that lists io placeholders."""
    if not any(p.startswith("io.") for p in ph):
        return ""
    from bench import tune as tune_mod
    m = exp.get("modality")
    tune = (f"; or, {m}, with the read-only I/O tune: `bench tune EXPERIMENT` prints the "
            "YAML change" if m not in tune_mod.IO_TUNE_REFUSED else "")
    return ("; pick the io values with an io sweep over io.* (a sweep file): "
            "`bench sweep FILE`, then `bench sweep RUN_DIR --pick` prints the YAML change" + tune)


def _checks_before_run(exp, a) -> int:
    if a.env_check == "after" and not timing.e2e_only(exp):
        print("bench: --env-check after is for e2e-only runs (protocol.e2e_only: true); every "
              "other run checks the environment before it starts", file=sys.stderr)
        return 2
    ph = experiment_mod.placeholders(exp)
    if ph and not a.allow_placeholders:
        print("bench: placeholder value(s) (TODO), set them in the file or with --set: "
              + "; ".join(ph) + io_hint(exp, ph), file=sys.stderr)
        return 2
    if a.dev:
        bad = dev_refusals(exp)
        if bad:
            print("bench --dev: " + "; ".join(bad), file=sys.stderr)
            return 2
    return 0


def cmd_run(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="bench run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("--e2e-only", action="store_true",
                    help="= --set protocol.e2e_only=true: run only the cold e2e leg (the "
                         "experiment needs an `e2e:` block), no warm rounds")
    ap.add_argument("--prewarm", choices=["yes", "no"], default=None,
                    help="set by `bench launch`: whether the node's disk was prewarmed before "
                         "the job (recorded in manifest.json `cold`)")
    _common_args(ap)
    add_launch_id(ap)
    a = ap.parse_args(argv)
    if a.e2e_only:
        a.set.append("protocol.e2e_only=true")
    try:
        exp, _, _ = _prepare(a.experiment, a)
    except experiment_mod.ExperimentError as exc:
        print(f"bench run: {exc}", file=sys.stderr)
        return 2
    if a.rounds is not None and timing.e2e_only(exp):
        print("bench run: --rounds with an e2e-only run (protocol.e2e_only): it has no warm "
              "rounds", file=sys.stderr)
        return 2
    if a.rounds is not None:
        exp["protocol"]["rounds"] = a.rounds
    rc = _checks_before_run(exp, a)
    if rc:
        return rc
    run_dir = new_run_dir(os.path.join(a.results, exp["name"]))
    return execute(exp, run_dir, ["bench", "run", *argv], a.set, a.dev,
                   a.env_check or ("report" if a.dev else "strict"), a.launch_id,
                   **({} if a.prewarm is None else {"prewarm": a.prewarm == "yes"}))


# ---- sweeps ---------------------------------------------------------------------------------
def scheduled_systems(run_dir: str, names: list[str]):
    """A function search -> [systems scheduled in it], read from the run's experiment.json. For
    a search it does not name, the answer is every sweep.json variant (or ``names``)."""
    per = {}
    try:
        exp = json.load(open(os.path.join(run_dir, "experiment.json")))
        paths.use(exp)
        per = {s["name"]: list(s["systems"]) for s in exp["searches"]}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    every = list(names)
    try:
        sw = json.load(open(os.path.join(run_dir, "sweep.json")))
        every = sorted(set(every) | {v["variant"] for v in sw.get("variants") or []})
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return lambda search: per.get(search, every)


def variant_checks(run_dir: str, names: list[str]) -> dict:
    """{variant: (ok, why)}: did its checks pass? A variant fails when checks.json is missing or
    unreadable, a search that schedules it could not be checked, that search has no verdict for
    it, its verdict is not ok, a checks problem names it, or it was never given a verdict.
    A failed verdict marked expect_inexact (checks.expect_inexact) is not a failure: ok, with
    why = "expect_inexact: ..."; nor is a verdict the light check could not make (no other exact
    system to compare with): ok, with why = "not checked: ..."; nor a light precision warning
    (scores that look reduced-precision): ok, with why = "precision: ..." (warnings the sweep table
    and --pick show)."""
    import re
    try:
        c = json.load(open(os.path.join(run_dir, "checks.json")))
    except (OSError, ValueError) as exc:
        return {n: (False, f"no readable checks.json ({type(exc).__name__})") for n in names}
    if not c.get("searches") and c.get("problems"):   # the checks could not run at all
        why = "; ".join(c["problems"])
        return {n: (False, why) for n in names}
    seen, bad, warn = {}, {}, {}
    sched = scheduled_systems(run_dir, names)
    for s, d in (c.get("searches") or {}).items():
        d = d or {}
        if "systems" not in d:
            # the search's check crashed before judging anyone: every variant scheduled in
            # this search fails (a missing verdict never means "ok")
            why = d.get("error") or "the search's checks did not run"
            for nm in sched(s):
                bad.setdefault(nm, []).append(f"{s}: the search's checks crashed ({why})")
            continue
        per = d["systems"]
        for nm in sched(s):
            if nm not in per:
                bad.setdefault(nm, []).append(f"{s}: no verdict (its round-1 leg was not checked)")
        for nm, v in per.items():
            seen[nm] = True
            if not v.get("ok"):
                if v.get("expect_inexact"):
                    warn.setdefault(nm, []).append(
                        f"expect_inexact: {s}: " + "; ".join(v.get("fails") or ["not ok"]))
                else:
                    bad.setdefault(nm, []).append(f"{s}: " + "; ".join(v.get("fails") or ["not ok"]))
            elif v.get("not_checked"):
                warn.setdefault(nm, []).append(f"not checked: {s}: {v['not_checked']}")
            if v.get("ok") and v.get("precision_warning"):
                warn.setdefault(nm, []).append(f"precision: {s}: " + "; ".join(v["precision_warning"]))
    out = {}
    for n in names:
        # a name standing alone, or inside a leg tag search__variant__rN
        pat = re.compile(rf"(?:(?<![\w-])|(?<=__)){re.escape(n)}(?:(?![\w-])|(?=__))")
        # the run problems that name it, without the verdict lines already in bad
        # (run() lists each failed verdict as "<search> <system>: <fails>")
        own = tuple(f"{s} {n}: " for s in (c.get("searches") or {}))
        # a skipped leg ("leg <tag> not checked: <its failures>") names only the variant in its
        # tag: its failure text may name other systems (e.g. faiss::gpu in a cuVS error)
        leg = lambda p: re.match(r"leg (\S+) not checked: ", p)   # noqa: E731
        why = list(bad.get(n, [])) + [p for p in c.get("problems") or []
                                      if pat.search(leg(p).group(1) if leg(p) else p)
                                      and not p.startswith(own)]
        if not seen.get(n):   # never given a verdict in any search
            why.append("never checked (every leg failed or was skipped)")
        out[n] = (not why, "; ".join(why)) if why or n not in warn else (True, "; ".join(warn[n]))
    return out


def _md_cell(v) -> str:
    """A value as one Markdown table cell (`|` escaped, line breaks flattened)."""
    return str(v).replace("|", "\\|").replace("\n", " ")


def sweep_table(run_dir: str, exp: dict, variants: list[dict]) -> list[dict]:
    """One row per variant (median, rounds, complete, checks) into sweep_table.csv / .md."""
    rows, problems, excluded, _ = summary_mod.summarize(run_dir, exp)
    ck = variant_checks(run_dir, [v["variant"] for v in variants])
    by = {}
    for r in rows:
        by.setdefault(r["system"], []).append(r)
    R = int(exp["protocol"]["rounds"])
    out = []
    for v in variants:
        rs = by.get(v["variant"], [])
        meds = [r["median_s"] for r in rs if r["median_s"] is not None]
        complete = bool(rs) and all(r["n"] == R for r in rs)
        out.append({"variant": v["variant"], "base_system": v["base_system"],
                    "setting": json.dumps(v["setting"], sort_keys=True),
                    "included": bool(v.get("included")),
                    "median_s": sum(meds) if meds and complete else None,   # summed over searches
                    # one search: its rounds; several: each labelled with its search and
                    # median, joined by "; " (not "|", which splits a Markdown cell)
                    "rounds": rs[0]["rounds_s"] if len(rs) == 1 else "; ".join(
                        f"{r['search']}: median "
                        f"{'-' if r['median_s'] is None else format(r['median_s'], '.4f')}, "
                        f"rounds {r['rounds_s']}" for r in rs),
                    "complete": complete,
                    "checks_ok": ck[v["variant"]][0], "checks_why": ck[v["variant"]][1]})
    with open(os.path.join(run_dir, "sweep_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["variant"])
        w.writeheader()
        w.writerows(paths.mask(out))
    lines = ["| variant | system | setting | median s | per round | complete | checks |",
             "|---|---|---|---|---|---|---|"]
    for r in out:
        med = f"{r['median_s']:.4f}" if r["median_s"] is not None else "-"
        # an ok verdict with a reason is a warning (expect_inexact: ..., not checked: ...)
        chk = (f"ok, WARNING: {r['checks_why']}" if r["checks_why"] else "ok") \
            if r["checks_ok"] else f"FAILED: {r['checks_why']}"
        cells = [r["variant"], r["base_system"], r["setting"], med, r["rounds"], r["complete"], chk]
        lines.append("| " + " | ".join(_md_cell(c) for c in cells) + " |")
    with open(os.path.join(run_dir, "sweep_table.md"), "w") as f:
        f.write(paths.mask("\n".join(lines) + "\n"))
    return out


def cmd_sweep(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="bench sweep", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", help="a sweep file, or (with --pick) a sweep run dir / sweep file")
    ap.add_argument("--pick", action="store_true", help="print the winner + the YAML change")
    _common_args(ap)
    add_launch_id(ap)
    a = ap.parse_args(argv)
    if a.pick:
        return pick(a.target, a.results)
    try:
        exp, variants, sweep_raw = _prepare(a.target, a, sweep=True)
    except experiment_mod.ExperimentError as exc:
        print(f"bench sweep: {exc}", file=sys.stderr)
        return 2
    if a.rounds is not None:
        exp["protocol"]["rounds"] = a.rounds
    rc = _checks_before_run(exp, a)
    if rc:
        return rc
    stem = os.path.splitext(os.path.basename(a.target))[0]
    run_dir = new_run_dir(os.path.join(a.results, "sweeps", stem))
    with open(os.path.join(run_dir, "sweep.json"), "w") as f:
        json.dump(paths.mask({"sweep_file": os.path.abspath(a.target), "base": exp.get("_base"),
                              "sweep": sweep_raw, "variants": variants, "subset": exp.get("subset")}),
                  f, indent=1, sort_keys=True)
    rc = execute(exp, run_dir, ["bench", "sweep", *argv], a.set, a.dev,
                 a.env_check or ("report" if a.dev else "strict"), a.launch_id)
    table = sweep_table(run_dir, exp, variants)
    print(open(os.path.join(run_dir, "sweep_table.md")).read(), end="")
    if events_pairs(variants):
        rows = events_table(run_dir, exp, variants)
        txt = format_events(rows, int(exp["protocol"]["rounds"]))
        with open(os.path.join(run_dir, "events_table.md"), "w") as f:
            f.write(paths.mask(txt))
        with open(os.path.join(run_dir, "events_table.json"), "w") as f:
            json.dump(paths.mask(rows), f, indent=1, sort_keys=True)
        print("\n" + txt, end="")
    return rc if table else 1


# ---- the GPU-events check: a system swept over gpu_events [on, off] (report only) ----------
def events_pairs(variants: list[dict]) -> dict:
    """{base system: {"on": variant, "off": variant}} of the systems swept over gpu_events alone."""
    pairs = {}
    for v in variants:
        if set(v["setting"]) == {"gpu_events"}:
            pairs.setdefault(v["base_system"], {})[v["setting"]["gpu_events"]] = v["variant"]
    return {b: p for b, p in pairs.items() if set(p) == {"on", "off"}}


def _csv_mode(run_dir, tg):
    """The gpu_events value in a leg's timed CSV row; None without one."""
    p = os.path.join(run_dir, "legs", f"{tg}.csv")
    if not os.path.exists(p):
        return None
    rows = [r for r in csv.DictReader(open(p)) if str(r.get("warmup")) in ("0", "False", "false")]
    return rows[-1].get("gpu_events") if rows else None


def events_table(run_dir: str, exp: dict, variants: list[dict]) -> list[dict]:
    """One row per search and engine: median on / off, difference, spread, worth a look.

    "worth a look" when |diff| > max(EVENTS_MIN_FRAC, spread), where spread is the larger
    round-to-round spread of the two sides. With one run per side there is no spread: the row
    is not decidable and never marked. An engine with no CUDA events on its path (a CPU
    backend: its CSV says gpu_events n/a) is n/a."""
    recs = {}
    for f in os.listdir(os.path.join(run_dir, "legs")):
        if f.endswith(".json") and not f.endswith(".clock.json"):
            try:
                r = json.load(open(os.path.join(run_dir, "legs", f)))
            except ValueError:
                continue
            recs[os.path.splitext(f)[0]] = r
    R = timing.rounds(exp)
    rows = []
    for s in exp["searches"]:
        for base, vv in events_pairs(variants).items():
            if vv["on"] not in s["systems"]:
                continue
            row = {"search": s["name"], "system": base}
            for mode in ("on", "off"):
                secs, modes = [], set()
                for r in range(1, R + 1):
                    tg = timing.tag(s["name"], vv[mode], r)
                    rec = recs.get(tg) or {}
                    if rec.get("ok") and rec.get("timed_seconds") is not None:
                        secs.append(float(rec["timed_seconds"]))
                    modes.add(_csv_mode(run_dir, tg))
                row[f"{mode}_s"] = statistics.median(secs) if secs else None
                row[f"{mode}_n"] = len(secs)
                row[f"{mode}_spread"] = ((max(secs) - min(secs)) / statistics.median(secs)
                                         if len(secs) > 1 and statistics.median(secs) else None)
                row[f"{mode}_mode"] = "/".join(sorted(m or "?" for m in modes))
            on, off = row["on_s"], row["off_s"]
            row["na"] = row["on_mode"] == "n/a" and row["off_mode"] == "n/a"
            row["diff"] = (on - off) / off if on is not None and off else None
            spreads = [x for x in (row["on_spread"], row["off_spread"]) if x is not None]
            row["spread"] = max(spreads) if spreads else None
            row["decidable"] = row["on_n"] > 1 and row["off_n"] > 1
            bar = max(EVENTS_MIN_FRAC, row["spread"] or 0.0)
            row["worth_a_look"] = (not row["na"] and row["decidable"] and row["diff"] is not None
                                   and abs(row["diff"]) > bar)
            rows.append(row)
    return rows


def format_events(rows: list[dict], rounds: int) -> str:
    """The events table as Markdown, with how to read it."""
    def pct(x):
        return "" if x is None else f"{100 * x:+.2f} %"
    lines = [f"GPU events on vs off ({rounds} run(s) each; REPORT ONLY: nothing "
             "is decided or changed)",
             "| search | engine | events | on s | off s | diff (on-off)/off | spread | note |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = (lambda x: "-" if x is None else f"{x:.4f}")
        ev = "n/a" if r["na"] else f"{r['on_mode']} / {r['off_mode']}"
        sp = "" if r["spread"] is None else f"{100 * r['spread']:.2f} %"
        note = "n/a (no CUDA events on this path)" if r["na"] else (
            "no spread: not decidable" if not r.get("decidable", True) else
            "worth a look" if r["worth_a_look"] else "")
        if r["on_s"] is None or r["off_s"] is None:
            note = "a leg failed (see the summary)"
        lines.append(f"| {r['search']} | {r['system']} | {ev} | {f(r['on_s'])} | {f(r['off_s'])} | "
                     f"{pct(r['diff'])} | {sp} | {note} |")
    lines.append(f"'worth a look' = |diff| > max({100 * EVENTS_MIN_FRAC:.1f} %, spread). With one "
                 "run per side there is no spread: 'no spread: not decidable'; run "
                 "`bench sweep --rounds 3` to judge the difference.")
    lines.append("Order: the sweep file alternates the on / off legs per engine (1st engine on "
                 "then off, 2nd off then on, ...); they then rotate by one per round.")
    return "\n".join(lines) + "\n"


def _latest_run(target: str, results: str) -> str:
    """A run dir as given, or the newest finished run of a sweep file."""
    if os.path.isdir(target):
        return target
    stem = os.path.splitext(os.path.basename(target))[0]
    runs = sorted(glob.glob(os.path.join(results, "sweeps", stem, "*")))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "sweep_table.csv"))]
    if not runs:
        raise FileNotFoundError(f"no finished run of sweep {stem} under {results}/sweeps/{stem}/")
    return runs[-1]


def pick(target: str, results: str = RESULTS) -> int:
    """Print, per swept system, the fastest complete variant and the YAML change; never edits."""
    try:
        run_dir = _latest_run(target, results)
    except FileNotFoundError as exc:
        print(f"bench sweep --pick: {exc}", file=sys.stderr)
        return 2
    sw = json.load(open(os.path.join(run_dir, "sweep.json")))
    exp = json.load(open(os.path.join(run_dir, "experiment.json")))
    paths.use(exp)
    if not os.path.isfile(os.path.join(run_dir, "checks.json")):
        print(f"bench sweep --pick: {run_dir} has no checks.json (removed by a re-run leg or an "
              "interrupted check): `bench verify RUN_DIR` first", file=sys.stderr)
        return 2
    rows = list(csv.DictReader(open(os.path.join(run_dir, "sweep_table.csv"))))
    run_abs, res_abs = os.path.abspath(run_dir), os.path.abspath(results)
    rel = os.path.relpath(run_abs, res_abs) if run_abs.startswith(res_abs + os.sep) else run_abs
    base_file = (sw.get("base") or [None])[-1]
    report_only = events_pairs(sw.get("variants") or [])
    rc = 0
    for base_sys in dict.fromkeys(r["base_system"] for r in rows if r["included"] != "True"):
        if base_sys in report_only:
            print(f"{base_sys}: gpu_events on vs off is report only (events_table.md in "
                  f"{run_dir}): no winner; set gpu_events by hand if needed")
            continue
        mine = [r for r in rows if r["base_system"] == base_sys and r["included"] != "True"]
        for r in mine:   # a variant whose checks failed is never picked
            if r.get("checks_ok") != "True":
                print(f"  {r['variant']}: REFUSED, its checks failed: "
                      f"{r.get('checks_why') or 'no checks verdict in the sweep table'}")
        cand = [r for r in mine if r["complete"] == "True" and r["median_s"] not in ("", None)
                and r.get("checks_ok") == "True"]
        if not cand:
            print(f"{base_sys}: no complete variant with passing checks (every variant failed, "
                  "missed a round or failed its checks)")
            rc = 1
            continue
        cand.sort(key=lambda r: float(r["median_s"]))
        win = cand[0]
        wmed = float(win["median_s"])
        # a variant judged inexact as expected (checks.expect_inexact), or one the light check
        # could not compare with anything, may be picked, flagged with its warning
        inx = lambda r: f"  (WARNING: {r['checks_why']})" if r.get("checks_why") else ""  # noqa: E731
        print(f"{base_sys}: winner {win['variant']}  median {wmed:.4f} s  setting {win['setting']}{inx(win)}")
        for r in cand[1:]:
            d = (float(r["median_s"]) - wmed) / wmed if wmed else 0.0
            note = "  WITHIN NOISE: re-run the finalists at 3 rounds before picking" if d <= NOISE_FRAC else ""
            print(f"  {r['variant']}: {float(r['median_s']):.4f} s (+{100 * d:.1f} %){note}{inx(r)}")
        entry = dict(exp["systems"][win["variant"]])
        # per_search: the base system's overrides for every search, with the variant's own
        # (only the searches it ran in) over them, so applying the change drops none
        vrec = next((v for v in sw.get("variants") or [] if v["variant"] == win["variant"]), {})
        full_ps = {**(vrec.get("base_per_search") or {}), **(entry.get("per_search") or {})}
        if full_ps:
            entry["per_search"] = full_ps
        chosen, scoped_note = rel, None
        if vrec.get("searches"):
            entry, chosen, scoped_note = _pick_in_searches(entry, vrec, rel)
        # a swept read_ahead is experiment-level (every system reads with it), never the system's
        ra = (entry.get("io") or {}).get("read_ahead") if "io.read_ahead" in win["setting"] else None
        if ra is not None:
            entry = {**entry, "io": {k: v for k, v in entry["io"].items() if k != "read_ahead"}}
            if not entry["io"]:
                entry.pop("io")
        # gpu_memory_guard is a memory-sweep setting, never part of a system's chosen setup
        knobs = {k: v for k, v in entry["knobs"].items() if k != "gpu_memory_guard"}
        y = {"system": entry["system"], "preset": entry["preset"], **{
            k: v for k, v in knobs.items()
            if k not in systems_base.SYSTEMS[entry["system"]].presets[entry["preset"]]
            or systems_base.SYSTEMS[entry["system"]].presets[entry["preset"]][k] != v},
            **({"io": entry["io"]} if entry.get("io") else {}),   # the system's own io
            **({"per_search": entry["per_search"]} if entry.get("per_search") else {}),
            **({"chosen_from": chosen} if chosen else {})}
        if "config" in y and base_file:
            y["config"] = os.path.relpath(y["config"], os.path.dirname(base_file))
        flow = ", ".join(f"{k}: {_yv(v)}" for k, v in y.items())
        print(f"YAML change ({os.path.relpath(base_file, CB) if base_file else 'the base experiment'}, "
              f"apply by hand and record why):")
        print("  systems:")
        print(f"    {base_sys}: {{{flow}}}")
        if ra is not None:
            print(f"  io: {{read_ahead: {ra}}}   (experiment-level: every system in every "
                  "search reads with it; set io.chosen_from to this sweep)")
            if vrec.get("searches"):
                print(f"  NOTE: io.read_ahead was measured only in {vrec['searches']} (the "
                      "sweep entry's searches), but it is experiment-level and applies to every "
                      "search: check the others before setting it")
        if scoped_note:
            print(f"  NOTE: {scoped_note}")
    return rc


def _pick_in_searches(entry: dict, vrec: dict, rel: str):
    """A winner of a sweep entry limited to some searches (`searches:`): its io and
    per-search knobs go into `per_search` for exactly those searches (over the base's overrides
    there, with chosen_from), and the system-level values go back to the base's, so the pick
    does not reach searches it never ran in. Returns (entry, system-level chosen_from, note):
    a swept knob that cannot be set per search stays system-level, with a note."""
    entry = {**entry, "knobs": dict(entry.get("knobs") or {}), "io": dict(entry.get("io") or {})}
    setting, bv, only = vrec.get("setting") or {}, vrec.get("base_values") or {}, vrec["searches"]
    # io.read_ahead is experiment-level, never per search (the caller prints it)
    scoped = [k for k in setting if (k.startswith("io.") and k != "io.read_ahead")
              or k in systems_base.PER_SEARCH_KNOBS]
    ps = {s: dict(o) for s, o in (entry.get("per_search") or {}).items()}
    for s in only:
        o = ps.get(s, {})
        io = {**(o.get("io") or {}), **{k[3:]: setting[k] for k in scoped if k.startswith("io.")}}
        o.update({k: setting[k] for k in scoped if not k.startswith("io.")})
        if io:
            o["io"] = io
        o["chosen_from"] = rel
        ps[s] = o
    entry["per_search"] = ps
    for k in scoped:   # the system-level value back to the base's
        where, key = (entry["io"], k[3:]) if k.startswith("io.") else (entry["knobs"], k)
        if bv.get(k) is None:
            where.pop(key, None)
        else:
            where[key] = bv[k]
    if not entry["io"]:
        entry.pop("io")
    other = [k for k in setting if k not in scoped and k != "io.read_ahead"]
    if other:
        return entry, rel, (f"{other} cannot be set per search: the change sets them for every "
                            f"search, but they were swept only in {only}")
    return entry, bv.get("chosen_from"), None


def _yv(v):
    import yaml
    # one line however long (a wrapped flow value would split the printed YAML line)
    return yaml.safe_dump(v, default_flow_style=True, width=1 << 30).strip().removesuffix("...").strip()
