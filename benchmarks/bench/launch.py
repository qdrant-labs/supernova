"""Launch experiments, sweeps or I/O tunes on a SkyPilot node.

Stages code from a git commit, prepares the node, runs the benchmark, and
syncs results locally. Uncommitted changes require --allow-dirty.

Launches use on-demand instances and restrict S3 writes to the experiment's ${WRITE}.
The experiment's private path values (READ / WRITE, see bench/paths.py) are shipped beside the
staged code, never through git; the launch record keeps the placeholders. So is each optional
local-only directory in LOCAL_DIRS the working tree has (git-ignored); its files' sha256 is
recorded.
Results are matched to their launch ID to avoid collecting stale runs.

--dry-run stages code and generates launch files without starting a node.

Cold-node e2e measurement: `--no-prewarm --e2e-only --cluster <new name>` runs only the cold
e2e leg on a fresh node whose disk was not prewarmed; the cluster must not exist yet. Nothing
heavy reads the paper env's libraries before the leg. Some of the paper env's Python does run
first and so warms libpython, the stdlib and PyYAML: the pip install of the staged code, bench
run and the leg's own wrapper (bench leg). But no engine, numpy, pyarrow, boto3 or CUDA library
is loaded: the queries step runs here at launch and its output ships in the stage; the
environment check (env/check.py imports every engine) and the code / stack hashes run after the
job (env/paper_run.sh --check-after, bench run --env-check after). A failed check still fails
the job.
--no-wait launches without waiting; --sync retrieves results later.

Several launches may share one cluster (--cluster C): SkyPilot queues their jobs, and each job
runs its own stage (code and private path values), copied to ~/stages/<launch ID> on the node.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import json
import re
import os
import secrets
import shlex
import shutil
import subprocess
import sys
import tarfile
import io as _io

from bench import experiment as experiment_mod
from bench import paths as private_paths
from bench import timing
from bench.prep import steps as prep
from bench.prep.steps import RES

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(CB)
RESULTS = os.path.join(CB, "results")
NODE_YAML = os.path.join(CB, "env", "node.yaml")
CB_REL = os.path.relpath(CB, REPO)   # "benchmarks"
NOVABF_REL = "python/nova-bf"
TEXTSCAN_PATHS = ["crates/nova-textscan", "Cargo.lock", "Cargo.toml"]
# outputs and build products: not staged from the benchmarks tree
STAGE_EXCLUDE_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache"}
STAGE_EXCLUDE_SUFFIX = (".so", ".pyc")
STAGE_EXCLUDE_GLOB_DIRS = (".egg-info",)
# local-only dirs (git-ignored) a stage ships when the working tree has them
LOCAL_DIRS = ("experiments/sweeps",)
# the stage's .skyignore (see stage_code): no patterns, so SkyPilot uploads every staged file
SKYIGNORE = "# written by bench launch: upload the whole stage (SkyPilot reads this, not .gitignore)\n"
# code dirs named data/ (code_sha.py skips that name) and the test fixtures, each hashed as
# its own root (must match env/paper_run.sh DATA_CODE_DIRS)
DATA_CODE_DIRS = ("bench/data", "tests/data", "tests/fixtures")
# Each launch's stage goes to its own directory on the node, STAGES/<launch id>, as a task
# file mount (never SkyPilot's shared workdir). SkyPilot copies a task's files when the task is
# submitted, but a job queued behind another only reads them when it starts: in one shared
# directory a queued job would run the code and private paths of whichever launch was
# submitted last.
STAGES = "~/stages"
# reads the private path values bench launch ships beside the code (unexported: the legs
# never see them; the prep lines' ${READ} / ${WRITE} are filled in by this shell)
PATHS_LINE = '. $W/experiments/local_paths.env || { log "FAIL no $W/experiments/local_paths.env (bench launch ships it)"; exit 1; }'
RUN_BEGIN = "# --- run: env/paper_run.sh around bench (begin) ---"
RUN_END = "# --- run (end) ---"


class LaunchError(RuntimeError):
    """A launch refused or failed; `bench launch` prints it and exits 2."""
    pass


def _utc():
    return datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")


def _git(*a, check=True) -> str:
    p = subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, timeout=120)
    if check and p.returncode != 0:
        raise LaunchError(f"git {' '.join(a)}: {p.stderr.strip()}")
    return p.stdout


# ---------------------------------------------------------------------------------------------
# per experiment (the `prep:` data steps themselves are in bench/prep/steps.py)
# ---------------------------------------------------------------------------------------------
def _family(exp: dict) -> str:
    """"filtered" for every filtered* experiment, else the experiment's name."""
    n = exp["name"]
    if n.startswith("filtered"):
        return "filtered"
    return n


# ---------------------------------------------------------------------------------------------
# the node and the task
# ---------------------------------------------------------------------------------------------
def image_id() -> str:
    """The node's machine image: BENCH_IMAGE_ID, else IMAGE_ID from the unsectioned lines of
    experiments/local_paths.env. Kept out of the repo like the S3 paths (bench/paths.py)."""
    from bench import paths
    v = os.environ.get("BENCH_IMAGE_ID") or (paths.read_file(paths.FILE).get("") or {}).get("IMAGE_ID")
    if not v:
        raise LaunchError(
            f"{NODE_YAML}: image_id is ${{IMAGE_ID}}; set IMAGE_ID = ami-... at the top of "
            f"{paths.FILE} (before any [section]) or BENCH_IMAGE_ID in the environment")
    return v


def load_node() -> dict:
    """env/node.yaml with its ${IMAGE_ID} filled in, refused unless it asks for on-demand
    instances only."""
    import yaml
    node = yaml.safe_load(open(NODE_YAML))
    res = node.get("resources") or {}
    if res.get("image_id") == "${IMAGE_ID}":
        res["image_id"] = image_id()
    if res.get("use_spot") is not False:
        raise LaunchError(f"{NODE_YAML}: resources.use_spot must be false (on-demand only)")
    if any(k in res for k in ("spot_recovery", "job_recovery")):
        raise LaunchError(f"{NODE_YAML}: spot recovery keys are not allowed (on-demand only)")
    return node


def cluster_name(exp: dict) -> str:
    """The default SkyPilot cluster name, bench-<experiment>."""
    return "bench-" + exp["name"].replace("_", "-").lower()


def build_lines(exp: dict) -> list[str]:
    """The build step: rustup if there is no cargo, then the staged nova-bf, rust_io and
    bench into the paper env with --no-deps; with prep.textscan also the staged nova_textscan."""
    L = ['log "STEP build (staged nova-bf + rust_fetch + bench into the paper env, --no-deps)"',
         "command -v cargo >/dev/null || { curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q; }",
         '. "$HOME/.cargo/env"',
         't0=$(date +%s)',
         f'( . $W/env/activate.sh && python -m pip install --no-input --no-deps -e "$W/nova-bf" \\',
         '    "$W/nova-bf/rust_io" && python -m pip install --no-input --no-deps -e "$W" ) \\',
         f'    > {RES}/install.log 2>&1 \\',
         '  || { log "FAIL install into the paper env (see install.log)"; tail -30 '
         f'{RES}/install.log; exit 1; }}']
    L += prep.textscan_lines(exp)
    L.append('log "build $(( $(date +%s) - t0 ))s"')
    return L


def prewarm_lines() -> list[str]:
    """Read every shared library of the paper env once, before any leg runs.

    The node's root volume is restored from the image snapshot, and AWS fetches each block
    from S3 the first time it is read. Without this step the first leg on a fresh node pays
    for reading torch, Triton and the CUDA libraries, so whichever system runs first is slower
    than the rest. Parallel reads restore much faster than one process importing libraries in
    order. A failure only logs a warning: the run is still correct, just slower to start."""
    return ['log "STEP prewarm (read the paper env\'s shared libraries once: the volume restores '
            'lazily from the image snapshot)"',
            't0=$(date +%s)',
            '( . $W/env/activate.sh && find "$CONDA_PREFIX" -type f -name "*.so*" -printf "%s\\n" '
            '| awk \'{s+=$1} END {printf "prewarm reads %.2f GB\\n", s/1e9}\' | tee -a '
            f'{RES}/progress.log && find "$CONDA_PREFIX" -type f -name "*.so*" -print0 '
            '| xargs -0 -n 32 -P 32 cat > /dev/null ) \\',
            '  || log "WARN prewarm did not finish (the run goes on; first library reads stay slow)"',
            'log "prewarm $(( $(date +%s) - t0 ))s"']


def no_prewarm_lines() -> list[str]:
    """What the run block logs in place of prewarm_lines() under --no-prewarm: the first reads
    of the paper env's libraries are left cold on purpose (a cold-node measurement)."""
    return ['log "STEP prewarm SKIPPED on purpose (--no-prewarm): the paper env\'s shared libraries '
            'are first read by the job itself, from the lazily restored volume"']


def before_the_job(exp: dict, job: str, prewarm: bool, check_after: bool) -> list[str]:
    """What the run block does on the node before the job command, for launch.json."""
    out = ["build: pip install --no-deps of the staged nova-bf, rust_fetch (cargo build) and "
           "bench into the paper env" + (" + nova_textscan" if exp["modality"] == "filtered" else "")]
    out.append("prewarm: read every shared library of the paper env" if prewarm
               else "prewarm: skipped (--no-prewarm)")
    if job != "tune" or tune_reads_queries(exp):
        if check_after and prep.has_node_queries_step(exp):
            out.append("queries: prepared at launch, only linked into place on the node")
        elif prep.has_node_queries_step(exp):
            out.append("queries: the experiment's queries step (Python) on the node")
    out.append("env/paper_run.sh: activate.sh, GPU state (nvidia-smi)" + (
        "; env/check.py and the code / stack hashes after the job" if check_after
        else ", env/check.py, code / stack hashes"))
    if check_after:
        out.append("bench run: parse the experiment (PyYAML), note the node's uptime and what "
                   "~/res and ~/stages hold; no engine, numpy, pyarrow or boto3 import")
        out.append("bench leg (the e2e leg's wrapper): other GPU processes (nvidia-smi), the "
                   "kernel caches cleared, then nova-bf's engine starts")
    return out


LAUNCH_ID_RE = re.compile(r"\d{8}T\d{6}Z_(?:[0-9a-f]{7,40}|nogit)-[0-9a-f]{6}")   # new_launch_id()'s


def new_launch_id(sha: str) -> str:
    """<UTC>_<sha>-<6 random hex>. The random part keeps ids unique when launches of different
    experiments, jobs or results roots start in the same second: the id names the launch's
    directory on a shared node (remote_stage) and the runs sync matches to it."""
    return f"{_utc()}_{sha}-{secrets.token_hex(3)}"


def remote_stage(launch_id: str) -> str:
    """This launch's own stage directory on the node."""
    if not LAUNCH_ID_RE.fullmatch(launch_id):
        raise LaunchError(f"launch id {launch_id!r}: not <UTC>_<sha>-<6 hex>")
    return f"{STAGES}/{launch_id}"


def remote_run_log(launch_id: str) -> str:
    """This launch's job log on the node, inside its own stage: queued jobs never share it."""
    return f"{remote_stage(launch_id)}/run.log"


def run_line(exp_rel: str, job: str, sets: list[str], launch_id: str,
             job_args: list[str] = (), check_after: bool = False, prewarm: bool = True) -> str:
    """Build the benchmark command using the launch-specific staged directory.

    Pass the launch ID through the CLI for manifest tracking and result sync,
    keeping it out of the execution environment.

    check_after: the environment check runs after the job instead of before it, in
    paper_run.sh (--check-after) and in bench run (--env-check after): the cold-node mode.
    prewarm false (--no-prewarm): bench run is told the node's disk was not prewarmed
    (--prewarm no), which its manifest records. A prewarmed launch's line carries neither.
    """
    setargs = "".join(f" --set {shlex.quote(a)}" for a in sets)
    w = remote_stage(launch_id)
    cmd = job if job in ("sweep", "tune") else "run"
    pr_flags = " --check-after" if check_after else ""
    env_flag = " --env-check after" if check_after else ""
    pre_flag = " --prewarm no" if not prewarm and cmd == "run" else ""
    # Append tune arguments last since they may contain `--`.
    extra = "".join(f" {shlex.quote(x)}" for x in job_args)
    return (f"cd {w} && bash env/paper_run.sh --run-dir {RES}/paper_run_$(date -u +%Y%m%dT%H%M%SZ)"
            f"{pr_flags} python -m bench {cmd} {exp_rel} --launch-id {launch_id} --results {RES}"
            f"{env_flag}{setargs}{pre_flag}{extra} 2>&1 | tee {remote_run_log(launch_id)}")


def fresh_cluster_check(cluster: str | None, dry_run: bool, runner=subprocess.run) -> str:
    """The cold-node mode measures a node's first boot, so it needs a cluster of its own that
    does not exist yet: an explicit --cluster that `sky status <cluster>` does not list in any
    state (a stopped node kept its disk's warm blocks). Raises LaunchError otherwise; returns
    what was checked, for launch.json. A dry run names the check without asking SkyPilot."""
    if not cluster:
        raise LaunchError("--no-prewarm --e2e-only (a cold-node measurement) needs --cluster "
                          "<a new cluster name>: the node must be a fresh one, never a reused one")
    if dry_run:
        return f"not checked (dry run): `sky status {cluster}` must not list it"
    try:
        p = runner(["sky", "status", cluster], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaunchError(f"could not check that cluster {cluster} is new (`sky status {cluster}`: "
                          f"{type(exc).__name__}: {exc})") from None
    if p.returncode != 0:
        raise LaunchError(f"could not check that cluster {cluster} is new (`sky status {cluster}` "
                          f"exit {p.returncode}: {(p.stderr or p.stdout)[-300:].strip()})")
    if any(line.split()[:1] == [cluster] for line in p.stdout.splitlines()):
        raise LaunchError(f"cluster {cluster} already exists (`sky status {cluster}` lists it): a "
                          "cold-node measurement needs a fresh node; pick a new --cluster name "
                          f"(or `sky down {cluster}` first)")
    return f"`sky status {cluster}` listed no such cluster at launch"


def tune_reads_queries(exp: dict) -> bool:
    """A filtered I/O tune reads the query file: its readers evaluate the per-query filters
    and select the query rows, as the harness legs' do. The other tunes read the corpus only."""
    return exp["modality"] == "filtered"


def run_block(exp: dict, exp_rel: str, job: str, sets: list[str], launch_id: str,
              job_args: list[str] = (), prewarm: bool = True, check_after: bool = False) -> str:
    """The task's `run:` script: setup, build, prewarm (unless ``prewarm`` is false), node prep,
    then the job command between markers. Everything runs from this launch's own stage on the
    node ($W). With ``check_after`` (the cold-node e2e mode) the queries were prepared at launch
    and the node only links them into place (prep.local_queries)."""
    if job == "tune" and not tune_reads_queries(exp):
        node_prep = []   # a tune reads the corpus only: no queries to prepare
    elif check_after:
        node_prep = prep.local_queries_node_lines(exp)
    else:
        node_prep = prep.node_prep(exp)
    L = ["set -uo pipefail",
         f"W={remote_stage(launch_id)}; mkdir -p {RES} ~/data; cd $W",
         f'log() {{ echo "[$(date -u +%FT%TZ)] $*" | tee -a {RES}/progress.log; }}',
         PATHS_LINE,
         *build_lines(exp),
         *(prewarm_lines() if prewarm else no_prewarm_lines()),
         *node_prep,
         RUN_BEGIN,
         run_line(exp_rel, job, sets, launch_id, job_args, check_after, prewarm),
         RUN_END]
    return "\n".join(L) + "\n"


def extract_run_line(task_yaml_text: str) -> str:
    """The job command between the RUN markers of a generated task."""
    import yaml
    run = yaml.safe_load(task_yaml_text)["run"]
    lines = run.splitlines()
    i, j = lines.index(RUN_BEGIN), lines.index(RUN_END)
    return "\n".join(lines[i + 1:j])


def task(exp: dict, exp_rel: str, job: str, sets: list[str], launch_id: str, stage: str,
         job_args: list[str] = (), prewarm: bool = True, check_after: bool = False) -> dict:
    """The SkyPilot task: env/node.yaml's keys plus the name, a file mount that copies the
    local `stage` to this launch's own directory on the node, and the generated run block."""
    node = load_node()
    t = {"name": cluster_name(exp), "resources": copy.deepcopy(node["resources"])}
    if node.get("secrets"):
        t["secrets"] = copy.deepcopy(node["secrets"])
    for k in ("file_mounts", "envs", "num_nodes", "setup"):
        if node.get(k) is not None:
            t[k] = copy.deepcopy(node[k])
    t.setdefault("file_mounts", {})[remote_stage(launch_id)] = stage
    t["run"] = run_block(exp, exp_rel, job, sets, launch_id, job_args, prewarm, check_after)
    return t


def dump_task(t: dict) -> str:
    """The task as YAML, multi-line strings as `|` blocks, under a do-not-edit header."""
    import yaml

    class _D(yaml.SafeDumper):
        pass

    def _str(d, s):
        return d.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None)
    _D.add_representer(str, _str)
    head = ("# generated by `bench launch` (bench/launch.py) from env/node.yaml + the experiment;\n"
            "# do not edit: re-run `bench launch --dry-run`\n")
    return head + yaml.dump(t, Dumper=_D, sort_keys=False, default_flow_style=False, width=200)


def sky_command(task_path: str, cluster: str, node: dict) -> list[str]:
    """`sky launch` of the task, detached. No --workdir: the stage travels as the task's own
    file mount (see STAGES)."""
    cmd = ["sky", "launch", "-d", "-y", "-c", cluster, task_path]
    for s in (node.get("secrets") or {}):
        cmd += ["--secret", s]
    return cmd


# ---------------------------------------------------------------------------------------------
# staging
# ---------------------------------------------------------------------------------------------
def shipped_paths(exp: dict) -> list[str]:
    """The repo paths a stage ships for this experiment."""
    p = [CB_REL, NOVABF_REL]
    if _family(exp) == "filtered":
        p += TEXTSCAN_PATHS
    return p


def dirty_paths(paths: list[str]) -> list[str]:
    """`git status --porcelain` lines for those paths, minus benchmarks/results."""
    spec = [*paths, f":(exclude){CB_REL}/results"]
    out = _git("status", "--porcelain", "--", *spec)
    return [x for x in out.splitlines() if x.strip()]


def _keep(rel: str) -> bool:
    """False for caches and build products (STAGE_EXCLUDE_*)."""
    parts = rel.split("/")
    if any(p in STAGE_EXCLUDE_DIRS or p.endswith(STAGE_EXCLUDE_GLOB_DIRS) for p in parts[:-1]):
        return False
    return not rel.endswith(STAGE_EXCLUDE_SUFFIX)


def _place(rel: str) -> str | None:
    """The stage path of a repo path; None when it is not staged."""
    if rel.startswith(CB_REL + "/"):
        sub = rel[len(CB_REL) + 1:]
        if sub.split("/")[0] == "results":
            return None
        return sub
    if rel.startswith(NOVABF_REL + "/"):
        return "nova-bf/" + rel[len(NOVABF_REL) + 1:]
    if rel.startswith("crates/nova-textscan/"):
        return "nova_textscan/" + rel[len("crates/nova-textscan/"):]
    if rel == "Cargo.lock":
        return "nova_textscan/Cargo.lock"
    if rel == "Cargo.toml":
        return None   # only its [profile.release-textscan] is used (appended below)
    return None


def _textscan_profile(cargo_toml: str) -> str:
    """The workspace root's [profile.release-textscan] section, to copy into the staged crate."""
    out, on = [], False
    for line in cargo_toml.splitlines():
        if line.strip() == "[profile.release-textscan]":
            on = True
            out.append(line)
            continue
        if line.startswith("["):
            on = False
        if on:
            out.append(line)
    if not out:
        raise LaunchError("no [profile.release-textscan] in Cargo.toml")
    return "\n".join(out)


def stage_code(exp: dict, stage: str, rev: str, allow_dirty: bool) -> dict:
    """Write the stage's code; returns {"commit", "rev", "dirty", "dirty_paths", "source"}."""
    paths = shipped_paths(exp)
    commit = _git("rev-parse", rev).strip()
    dirty = dirty_paths(paths)
    if dirty and not allow_dirty:
        shown = "\n".join("    " + d for d in dirty[:40])
        more = f"\n    ... ({len(dirty)} paths)" if len(dirty) > 40 else ""
        raise LaunchError(
            f"REFUSING: {' '.join(paths)} has uncommitted changes, and the stage ships the code "
            f"from git ({rev}):\n{shown}{more}\n  Commit them (then re-run), or pass --allow-dirty "
            "to stage the working tree as it is (recorded in the manifest).")
    if os.path.exists(stage):
        shutil.rmtree(stage)
    os.makedirs(stage)
    cargo_toml = None
    if not dirty:   # git archive REV: the committed tree
        data = subprocess.run(["git", "-C", REPO, "archive", "--format=tar", commit, *paths],
                              capture_output=True, timeout=600)
        if data.returncode != 0:
            raise LaunchError(f"git archive: {data.stderr.decode()[-500:]}")
        with tarfile.open(fileobj=_io.BytesIO(data.stdout)) as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                if m.name == "Cargo.toml":
                    cargo_toml = tf.extractfile(m).read().decode()
                dst = _place(m.name)
                if dst is None or not _keep(dst):
                    continue
                p = os.path.join(stage, dst)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(tf.extractfile(m).read())
                os.chmod(p, m.mode & 0o777)
        source = f"git archive {commit}"
    else:           # --allow-dirty: the working tree (tracked + untracked, not ignored)
        files = _git("ls-files", "-co", "--exclude-standard", "--", *paths).splitlines()
        for rel in files:
            src = os.path.join(REPO, rel)
            if not os.path.isfile(src):
                continue   # deleted in the working tree
            if rel == "Cargo.toml":
                cargo_toml = open(src).read()
            dst = _place(rel)
            if dst is None or not _keep(dst):
                continue
            p = os.path.join(stage, dst)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copy2(src, p)
        source = "working tree (--allow-dirty)"
    if _family(exp) == "filtered":
        if cargo_toml is None:
            raise LaunchError("Cargo.toml not staged (needed for nova_textscan's profile)")
        with open(os.path.join(stage, "nova_textscan", "Cargo.toml"), "a") as f:
            f.write("\n# staged standalone (outside the workspace): the workspace root's profile, "
                    "copied\n" + _textscan_profile(cargo_toml) + "\n")
    check_patches(stage)
    # the private path values, beside the code (never through git; not in the code hash)
    with open(os.path.join(stage, os.path.relpath(private_paths.FILE, private_paths.CB)), "w") as f:
        f.write(private_paths.file_text(private_paths.values()))
    # SkyPilot uploads a directory minus what its .gitignore files exclude, and the stage's own
    # .gitignore excludes the paths file just written. A .skyignore at the top of the uploaded
    # directory replaces the .gitignore files: this one excludes nothing, so the whole stage
    # reaches the node
    with open(os.path.join(stage, ".skyignore"), "w") as f:
        f.write(SKYIGNORE)
    local = {d: ship_local_dir(stage, d) for d in LOCAL_DIRS}
    return {"commit": commit, "rev": rev, "dirty": bool(dirty), "dirty_paths": dirty, "source": source,
            "local_dirs": {d: v for d, v in local.items() if v}}


def ship_local_dir(stage: str, rel: str) -> dict | None:
    """Copy benchmarks/rel (a git-ignored local dir) into the stage, as it is in the
    working tree. Returns {"files": {path: sha256}, "sha256": over the sorted "sha256  path"
    lines}, or None when the working tree has no such dir (a public clone)."""
    root = os.path.join(REPO, CB_REL)
    src = os.path.join(root, rel)
    if not os.path.isdir(src):
        return None
    files = {}
    for d, dirs, names in os.walk(src):
        dirs[:] = sorted(x for x in dirs if x not in STAGE_EXCLUDE_DIRS)
        for n in sorted(names):
            r = os.path.relpath(os.path.join(d, n), root).replace(os.sep, "/")
            if not os.path.isfile(os.path.join(d, n)) or not _keep(r):
                continue
            p = os.path.join(stage, r)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copy2(os.path.join(d, n), p)
            files[r] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    text = "".join(f"{h}  {r}\n" for r, h in sorted(files.items()))
    return {"files": files, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def check_patches(stage: str):
    """Check every CUVS_PATCHES file is staged with versions.env's CUVS_PATCH_SHA256."""
    env = parse_env(os.path.join(stage, "env", "versions.env"))
    pins = dict(x.split("=", 1) for x in env.get("CUVS_PATCH_SHA256", "").split())
    for p in env.get("CUVS_PATCHES", "").split():
        f = os.path.join(stage, "baselines", "cuvs", "patches", p)
        if not os.path.isfile(f):
            raise LaunchError(f"{f} not staged")
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != pins.get(p):
            raise LaunchError(f"{p} sha256 is not versions.env's CUVS_PATCH_SHA256 pin ({pins.get(p)})")


def parse_env(path: str) -> dict:
    """KEY=VALUE lines of a versions.env-style file, comments and quotes stripped."""
    out = {}
    for line in open(path):
        line = line.split("#", 1)[0].strip() if not line.lstrip().startswith("#") else ""
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def stack_sha(versions_env: str) -> str:
    """PAPER_STACK_SHA as paper_run.sh / activate.sh compute it: sha256 of versions.env without
    STACK_FROZEN_ON, comments and blank lines (`grep -v | sed | grep -v | sha256sum`)."""
    import re
    lines = []
    for line in open(versions_env).read().splitlines():
        if line.startswith("STACK_FROZEN_ON="):
            continue
        line = re.sub(r"[ \t]*#.*$", "", line)
        if not line.strip():
            continue
        lines.append(line + "\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def code_sha(stage: str) -> str:
    """The stage's code sha256, as env/paper_run.sh's stage branch computes it (code_sha.py
    --base STAGE over the stage and its DATA_CODE_DIRS)."""
    roots = [stage] + [os.path.join(stage, d) for d in DATA_CODE_DIRS
                       if os.path.isdir(os.path.join(stage, d))]
    p = subprocess.run([sys.executable, os.path.join(stage, "env", "code_sha.py"), "--base", stage,
                        "--json", os.path.join(stage, "STAGED_code.json"), *roots],
                       capture_output=True, text=True, timeout=600)
    if p.returncode != 0:
        raise LaunchError(f"code_sha.py: {p.stderr[-500:]}")
    return p.stdout.strip()


def staged_files(stage: str) -> list[str]:
    """Every file in the stage, relative and sorted."""
    out = []
    for d, dirs, files in os.walk(stage):
        dirs.sort()
        for f in sorted(files):
            out.append(os.path.relpath(os.path.join(d, f), stage))
    return out


# ---------------------------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------------------------
def _manifest(run_dir: str) -> dict:
    """A run's manifest.json, or {} when it cannot be read."""
    try:
        return json.load(open(os.path.join(run_dir, "manifest.json")))
    except (OSError, ValueError):
        return {}


def run_verdict(run_dir: str) -> list[str]:
    """What failed in a synced run (empty means it passed). Its checks.json must say ok and its
    summary.md must list no PROBLEMS: the same rule as bench run's exit code (a failed leg, a
    missing round, a failed check)."""
    out = []
    try:
        c = json.load(open(os.path.join(run_dir, "checks.json")))
    except (OSError, ValueError) as exc:
        out.append(f"no readable checks.json ({type(exc).__name__})")
    else:
        if c.get("ok") is not True:
            out.append("checks failed: " + "; ".join((c.get("problems") or ["ok is not true"])[:5]))
    try:
        md = open(os.path.join(run_dir, "summary.md")).read()
    except OSError:
        out.append("no summary.md (the run did not finish)")
    else:
        if "\nPROBLEMS (" in "\n" + md:
            # only the PROBLEMS section: report/summary.py writes its "- " items right under
            # the header, and the section ends at the first other line (before e.g. the
            # "Warnings (N, not failures):" section, which are not problems)
            tail = ("\n" + md).split("\nPROBLEMS (", 1)[1].splitlines()[1:]
            items = []
            for x in tail:
                if not x.startswith("- "):
                    break
                items.append(f"summary: {x[2:]}")
            out += items[:10] or ["summary: a PROBLEMS section with no items"]
    return out


def check_order_problems(path: str, required: bool) -> list[str]:
    """What failed in env/paper_run.sh --check-after's record (check_order.txt at ``path``):
    the library check after the job (check_exit not 0, or results=NOT TRUSTWORTHY) or the
    code / stack hashing after it (hashed=FAILED). With ``required`` (a check-after launch) a
    missing file, check_exit line or hashed line fails too: that step never ran."""
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return ([f"no {os.path.basename(path)} from env/paper_run.sh --check-after (the checks "
                 "after the job never ran)"] if required else [])
    out = []
    exits = [x.split("=", 1)[1] for x in lines if x.startswith("check_exit=")]
    bad_exit = [e for e in exits if e.strip() != "0"]
    if bad_exit:
        out.append(f"paper_run.sh: env/check.py after the job FAILED (check_exit={bad_exit[0]}; "
                   f"{path}): the results are not trustworthy")
    elif any(x.startswith("results=NOT TRUSTWORTHY") for x in lines):
        out.append(f"paper_run.sh: results=NOT TRUSTWORTHY ({path})")
    hashed = [x for x in lines if x.startswith("hashed=")]
    if "hashed=FAILED" in hashed:
        out.append(f"paper_run.sh: the code / stack hashes after the job FAILED ({path})")
    if required and not exits:
        out.append(f"paper_run.sh: the check after the job never ran ({path})")
    if required and not hashed:
        out.append(f"paper_run.sh: the code / stack hashes after the job never ran ({path})")
    return out


def paper_run_problems(run_dir: str, node_res: str, required: bool) -> list[str]:
    """check_order_problems for the paper_run.sh dir of the job that wrote ``run_dir`` (its
    manifest's paper.PAPER_RUN_DIR, synced under ``node_res``)."""
    pr = ((_manifest(run_dir).get("paper") or {}).get("PAPER_RUN_DIR") or "").rstrip("/")
    if not pr:
        return (["the run's manifest names no paper_run.sh dir (PAPER_RUN_DIR), so its "
                 "check_order.txt cannot be read"] if required else [])
    return check_order_problems(os.path.join(node_res, os.path.basename(pr), "check_order.txt"),
                                required)


def sweep_verdict(run_dir: str) -> list[str]:
    """What failed in a synced sweep run: run_verdict's rule, plus its sweep_table.csv."""
    out = run_verdict(run_dir)
    if not os.path.isfile(os.path.join(run_dir, "sweep_table.csv")):
        out.append("no sweep_table.csv (the sweep did not finish)")
    return out


def tune_verdict(run_dir: str) -> list[str]:
    """What failed in a synced I/O tune (empty means it passed): its tune.json must say exit 0
    with a recommendation (bench tune's own exit rule; filtered: one for every harness variant
    and nova-bf search, tune.filtered_missing)."""
    try:
        t = json.load(open(os.path.join(run_dir, "tune.json")))
    except (OSError, ValueError) as exc:
        return [f"no readable tune.json ({type(exc).__name__}: the tune did not finish)"]
    out = []
    if t.get("exit") != 0:
        out.append(f"io_tune exit {t.get('exit')}")
    if "variants" in t:
        from bench import tune as tune_mod
        out += tune_mod.filtered_missing(t)
    elif not t.get("recommended"):
        out.append("no recommendation")
    return out


def tune_notes(run_dir: str) -> list[str]:
    """What to flag in a synced I/O tune that still passed: its floor warnings (every floor
    setting failed; the ceiling read below the pipeline)."""
    try:
        return list(json.load(open(os.path.join(run_dir, "tune.json"))).get("warnings") or [])
    except (OSError, ValueError):
        return []


VERDICTS = {"run": run_verdict, "sweep": sweep_verdict, "tune": tune_verdict}
NOTES = {"tune": tune_notes}   # flagged in the sync summary, never a failure


def results_rel(rec: dict) -> str:
    """Where a launch's runs go under the results root (and ~/res): <exp>, sweeps/<sweep>, or
    tune/<exp>."""
    return rec.get("results_dir") or rec["experiment"]


def sync(launch_dir: str, runner=subprocess.call) -> int:
    """rsync the node's results back and link each run of this launch to its launch record.
    Returns non-zero when an rsync failed or the synced run failed.

    A run launch's results are in ~/res/<exp>/, a `--job sweep` launch's in
    ~/res/sweeps/<sweep file stem>/, a `--job tune` launch's in ~/res/tune/<exp>/ (results_rel). A run belongs to this launch only when its
    manifest's `launch_id` matches (the run line passes `--launch-id`). Any other run, such as an earlier launch's on a reused
    cluster, is `not_this_launch`: never stamped, and it does not count as arrived."""
    rec = json.load(open(os.path.join(launch_dir, "launch.json")))
    cl = rec["cluster"]
    job = rec.get("job", "run")
    lid = rec.get("launch_id")
    if not lid or not LAUNCH_ID_RE.fullmatch(lid):
        # its run log and results are found by this id on the node (its own stage)
        raise LaunchError(f"{launch_dir}: launch.json's launch_id {lid!r} is not a launch id of "
                          "this launcher (<UTC>_<sha>-<6 hex>): its node layout cannot be synced")
    rel = results_rel(rec)
    node_dir = os.path.join(launch_dir, "node")
    os.makedirs(node_dir, exist_ok=True)
    # the runs go where a `chosen_from:` points (relative to the results root)
    dest = os.path.join(os.path.expanduser(rec["results_root"]), *rel.split("/"))
    src = f"{cl}:{RES}/{rel}/"
    os.makedirs(dest, exist_ok=True)
    before = set(os.listdir(dest))
    cmds = [["rsync", "-a", src, dest + "/"],
            ["rsync", "-a", "--exclude", f"/{rel}/", f"{cl}:{RES}/", os.path.join(node_dir, "res") + "/"],
            ["rsync", "-a", f"{cl}:{remote_run_log(lid)}", os.path.join(node_dir, "run.log")]]
    rcs = [runner(c) for c in cmds]
    runs = sorted(d for d in os.listdir(dest) if d != "launch" and
                  os.path.isfile(os.path.join(dest, d, "manifest.json")))
    # only a run whose manifest carries this launch's id is linked to it; an older run (local,
    # or still on a reused cluster) is never stamped with this launch
    mine, others = [], []
    for d in runs:
        (mine if _manifest(os.path.join(dest, d)).get("launch_id") == lid
         else others).append(d)
    for d in mine:
        p = os.path.join(dest, d, "launch.json")
        if not os.path.exists(p):
            shutil.copy2(os.path.join(launch_dir, "launch.json"), p)
    problems = [f"rsync exit {r}: {' '.join(c)}" for c, r in zip(cmds, rcs) if r != 0]
    what = f"bench {job}"
    if not mine:
        problems.append(f"no run of this launch ({lid}) arrived in {dest} (the job died before "
                        f"`{what}` wrote one? see {os.path.join(node_dir, 'run.log')})"
                        + (f"; not this launch's: {', '.join(others)}" if others else ""))
    verdict = VERDICTS.get(job, run_verdict)
    notes = NOTES.get(job, lambda d: [])
    warnings = []
    for d in mine:
        problems += [f"{d}: {x}" for x in verdict(os.path.join(dest, d))]
        # a check-after job (cold-node mode): its checks after the job are paper_run.sh's
        problems += [f"{d}: {x}" for x in paper_run_problems(
            os.path.join(dest, d), os.path.join(node_dir, "res"), bool(rec.get("check_after")))]
        warnings += [f"{d}: {x}" for x in notes(os.path.join(dest, d))]
    with open(os.path.join(launch_dir, "synced.json"), "w") as f:
        json.dump({"rsync": cmds, "exit": rcs, "launch_id": lid, "runs": mine,
                   "new": [d for d in mine if d not in before],
                   "not_this_launch": others, "problems": problems, "warnings": warnings},
                  f, indent=1)
    print(f"bench launch: synced into {dest} (rsync exits {rcs}); tear down with `sky down {cl}`")
    if warnings:
        print(f"bench launch: WARNING ({len(warnings)}, not failures):", file=sys.stderr)
        for x in warnings:
            print(f"  - {x}", file=sys.stderr)
    if problems:
        print(f"bench launch: the launched run FAILED ({len(problems)} problem(s)):", file=sys.stderr)
        for x in problems:
            print(f"  - {x}", file=sys.stderr)
        return 1
    return 0


def _home_masked(x):
    """A launch record with this machine's home directory written as ~ (the record may be shared)."""
    home = os.path.expanduser("~").rstrip("/")
    if not home or home == "/":
        return x
    if isinstance(x, str):
        return re.sub(re.escape(home) + r"(?=/|$)", "~", x)
    if isinstance(x, dict):
        return {k: _home_masked(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_home_masked(v) for v in x]
    return x


# ---------------------------------------------------------------------------------------------
def main(argv=None) -> int:
    """`bench launch` argument parsing; the work is in launch() and sync()."""
    import argparse
    ap = argparse.ArgumentParser(prog="bench launch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?")
    ap.add_argument("--sync", metavar="LAUNCH_DIR", help="rsync a launch's results back")
    ap.add_argument("--rev", default="HEAD", help="the commit staged (default HEAD)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="stage the working tree although it has uncommitted changes (recorded)")
    ap.add_argument("--job", choices=["run", "sweep", "tune"], default="run",
                    help="what the node runs under paper_run.sh: bench run EXPERIMENT (default), "
                         "bench sweep SWEEP, or bench tune EXPERIMENT (read-only I/O tune)")
    ap.add_argument("--tune-args", default=None, metavar="ARGS",
                    help="--job tune: bench tune's own flags as one string, given with `=` (a "
                         "value starting with -- needs it), e.g. "
                         "--tune-args=\"--within 0.05 --max-files 64 -- --prefetch 8 16\" "
                         "(passes: --set protocol.rounds=N)")
    ap.add_argument("--cluster", default=None, help="SkyPilot cluster name (default bench-<exp>)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="passed to bench run / sweep / tune on the node (and validated here)")
    ap.add_argument("--data-src", action="append", default=[], metavar="KEY=PATH",
                    help="override a staged data source (a prep.stage entry's key)")
    ap.add_argument("--queries-src", default=None,
                    help="= --set prep.queries_src=URI (sparse / multivector: fetched to queries.path)")
    ap.add_argument("--textscan", action="store_true",
                    help="= --set prep.textscan=true (filtered: also build the staged nova_textscan)")
    ap.add_argument("--e2e-only", action="store_true",
                    help="= --set protocol.e2e_only=true (--job run): run only the experiment's "
                         "cold e2e leg, no warm rounds")
    ap.add_argument("--no-prewarm", action="store_true",
                    help="skip the run block's prewarm step (reading the paper env's libraries "
                         "once), so the job reads them cold; recorded in launch.json and the "
                         "run's manifest. Cold only on a fresh node: use a new --cluster. With "
                         "an e2e-only run (the cold-node mode, which requires a --cluster that "
                         "does not exist yet) the queries are also prepared here and shipped, "
                         "and the environment check and code hashes move to after the leg "
                         "(paper_run.sh --check-after, bench run --env-check after); otherwise "
                         "they still run first")
    ap.add_argument("--stage", default=None, help="stage dir (default <launch dir>/stage)")
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--dry-run", action="store_true", help="write the task + file list, launch nothing")
    ap.add_argument("--no-wait", action="store_true", help="launch detached and return (sync later)")
    a = ap.parse_args(argv)
    if a.sync:
        try:
            return sync(a.sync)
        except LaunchError as exc:
            print(f"bench launch: {exc}", file=sys.stderr)
            return 2
    if not a.experiment:
        ap.error("an experiment file (or --sync LAUNCH_DIR)")
    # these flags are experiment values (prep:), passed on as --set so the node's `bench run`
    # gets them too and the manifest records them
    if a.queries_src is not None:
        a.set.append(f"prep.queries_src={a.queries_src}")
    if a.textscan:
        a.set.append("prep.textscan=true")
    if a.e2e_only:
        if a.job != "run":
            ap.error("--e2e-only goes with --job run")
        a.set.append("protocol.e2e_only=true")
    if a.tune_args is not None and a.job != "tune":
        ap.error("--tune-args goes with --job tune")
    a.job_args = shlex.split(a.tune_args or "")
    try:
        return launch(a)
    except (LaunchError, prep.PrepError, experiment_mod.ExperimentError) as exc:
        print(f"bench launch: {exc}", file=sys.stderr)
        return 2


def launch(a) -> int:
    """Validate, stage, write the launch record and task, then `sky launch` (unless --dry-run)."""
    from bench import runner
    path = os.path.abspath(a.experiment)
    if not path.startswith(CB + os.sep):
        raise LaunchError(f"{a.experiment}: the experiment must be a file of this benchmarks tree")
    exp_rel = os.path.relpath(path, CB)
    raw = runner._set(experiment_mod.load_raw(path), a.set)
    if a.job == "sweep":
        if "sweep" not in raw:
            raise LaunchError(f"{exp_rel}: not a sweep file (--job sweep launches one)")
        exp = experiment_mod.finish(experiment_mod.sweep_variants(raw, path)[0], path)
    else:
        if "sweep" in raw:
            raise LaunchError(f"{exp_rel}: a sweep file (launch it with --job sweep)")
        exp = experiment_mod.finish(raw, path)
    e2e_only = timing.e2e_only(exp)
    if e2e_only and a.job != "run":
        raise LaunchError("protocol.e2e_only: an e2e-only run is a `--job run` launch")
    # a cold-node e2e measurement: no check before the leg (it would read the libraries first)
    check_after = e2e_only and a.no_prewarm
    fresh = fresh_cluster_check(a.cluster, a.dry_run) if check_after else None
    if a.job == "tune":
        # io TODOs are what a tune measures; anything else it refuses is refused here, before
        # a node is started
        from bench import tune as tune_mod
        why = tune_mod.refusal(exp)
        if why:
            raise LaunchError(why)
        tune_args_problem = tune_mod.launch_args_refusal(exp_rel, a.job_args, exp)
        if tune_args_problem:
            raise LaunchError(f"--tune-args {a.tune_args!r}: {tune_args_problem}")
    else:
        ph = experiment_mod.placeholders(exp)
        if ph:
            raise LaunchError("placeholder value(s) (TODO): " + "; ".join(ph) + runner.io_hint(exp, ph))
    try:
        private_paths.check([exp, a.set])
        out = private_paths.expand(exp.get("novabf_output"))
    except private_paths.PathsError as exc:
        raise LaunchError(str(exc)) from None
    if out and out.startswith("s3://"):
        safe = private_paths.values().get("WRITE")
        dest = out.split("?", 1)[0].rstrip("/")
        if not safe or not (dest == safe or dest.startswith(safe + "/")):
            shown = private_paths.mask(exp["novabf_output"])
            why = "" if safe else f" (WRITE is not set for this experiment: see {private_paths.FILE})"
            raise LaunchError(f"novabf_output {shown}: S3 writes go under the experiment's ${{WRITE}} only{why}")
    keys = [d["key"] for d in exp["prep"]["stage"]]
    srcs = {}
    for kv in a.data_src:
        k, _, v = kv.partition("=")
        if k not in keys:
            raise LaunchError(f"--data-src {k}: one of {sorted(keys)} (this experiment's prep.stage keys)")
        srcs[k] = os.path.abspath(v)
    if a.allow_dirty and _git("rev-parse", a.rev).strip() != _git("rev-parse", "HEAD").strip():
        # --allow-dirty stages the working tree (HEAD plus the edits), never REV, so a launch
        # that says --rev REV must not ship another commit's code
        raise LaunchError(f"--allow-dirty stages the working tree (HEAD + its changes); --rev {a.rev} "
                          "is not HEAD. Check REV out first, or drop --allow-dirty.")
    node = load_node()
    sha = _git("rev-parse", "--short", a.rev).strip()
    dirty = dirty_paths(shipped_paths(exp))
    if dirty and not a.allow_dirty:   # refuse before anything is written
        stage_code(exp, None, a.rev, False)
    # where bench run / sweep / tune put the runs (and this launch's record)
    rel = {"run": exp["name"], "tune": f"tune/{exp['name']}",
           "sweep": "sweeps/" + os.path.splitext(os.path.basename(path))[0]}[a.job]
    while True:
        launch_id = new_launch_id(sha)
        launch_dir = os.path.join(a.results, *rel.split("/"), "launch", launch_id)
        if not os.path.exists(launch_dir):
            break
    os.makedirs(launch_dir)
    stage = os.path.abspath(a.stage or os.path.join(launch_dir, "stage"))
    st = stage_code(exp, stage, a.rev, a.allow_dirty)
    if not os.path.isfile(os.path.join(stage, exp_rel)):
        # the node runs the experiment by this path: a file neither tracked nor in LOCAL_DIRS
        # would only fail there, after the node is paid for
        raise LaunchError(f"{exp_rel}: not staged (git-ignored and outside {', '.join(LOCAL_DIRS)})")
    # a tune needs no staged data, but a filtered tune's queries (their filter values)
    plan = ([] if a.job == "tune" and not tune_reads_queries(exp)
            else prep.data_plan(exp, srcs))
    data_lines = [f"data {d['path']}: WOULD {d['how']} {d['source']} (dry run: not copied)"
                  for d in plan] if a.dry_run else prep.stage_data(stage, plan)
    # the cold-node mode prepares the queries here, so no queries script runs on the node
    try:
        local_q = prep.local_queries(exp, stage, a.dry_run) if check_after else None
    except prep.PrepError as exc:
        # nothing of this launch is usable: its record dir goes (with the stage, when it is
        # inside it); a --stage elsewhere is left, and safe to delete
        shutil.rmtree(launch_dir, ignore_errors=True)
        left = "" if stage.startswith(launch_dir + os.sep) else (
            f"; the stage {stage} is left as it is (safe to delete)")
        raise prep.PrepError(f"{exc} (removed the partial launch dir {launch_dir}{left})") from None
    if local_q and not a.dry_run:
        data_lines.append(f"data {local_q['ships']}: prepared locally "
                          f"({local_q.get('script') or 'copy'}) "
                          f"sha256 {local_q['sha256']}")
    csha = code_sha(stage)
    staged = [f"staged {_utc()} commit={st['commit']} ({a.rev}) from {st['source']}",
              f"code sha256: {csha}", f"dirty: {'yes' if st['dirty'] else 'no'}",
              *[f"  uncommitted (STAGED AS IS, --allow-dirty): {d}" for d in st["dirty_paths"]],
              *[f"local {d}/ (not from git): sha256 {v['sha256']} ({len(v['files'])} files)"
                for d, v in sorted(st["local_dirs"].items())],
              *data_lines]
    with open(os.path.join(stage, "STAGED"), "w") as f:
        f.write(_home_masked("\n".join(staged) + "\n"))
    shutil.copy2(os.path.join(stage, "STAGED"), os.path.join(launch_dir, "STAGED"))
    t = task(exp, exp_rel, a.job, a.set, launch_id, stage, a.job_args, not a.no_prewarm,
             check_after)
    task_path = os.path.join(launch_dir, "task.yaml")
    with open(task_path, "w") as f:
        f.write(dump_task(t))
    files = staged_files(stage)
    with open(os.path.join(launch_dir, "staged_files.txt"), "w") as f:
        f.write("\n".join(files + [f"{d['path']}  (data: {d['how']} of {d['source']})" for d in plan]
                          if a.dry_run else files) + "\n")
    cluster = a.cluster or cluster_name(exp)
    cmd = sky_command(task_path, cluster, node)
    with open(os.path.join(launch_dir, "sky_command.txt"), "w") as f:
        f.write(shlex.join(cmd) + "\n")
    rec = {"schema": 1, "experiment": exp["name"], "experiment_file": exp_rel,
           "experiment_text": open(path).read(), "sets": a.set, "job": a.job, "job_args": a.job_args, "results_dir": rel,
           "commit": st["commit"], "rev": a.rev, "dirty": st["dirty"], "dirty_paths": st["dirty_paths"],
           "allow_dirty": a.allow_dirty,
           # false: the node's disk was not prewarmed (--no-prewarm), the job read it cold
           "prewarm": not a.no_prewarm, "e2e_only": e2e_only,
           # true: env/check.py ran after the job, not before (paper_run.sh --check-after)
           "check_after": check_after,
           # cold-node mode: the queries step, run here at launch (prep.local_queries)
           "local_queries": local_q,
           # cold-node mode: the cluster did not exist before this launch (sky status)
           "fresh_cluster": fresh,
           # what the node runs before the job command (the cold leg reads the rest first)
           "before_the_job": before_the_job(exp, a.job, not a.no_prewarm, check_after),
           "stage_source": st["source"], "stage": stage, "remote_stage": remote_stage(launch_id),
           "code_sha": csha, "stack_sha": stack_sha(os.path.join(stage, "env", "versions.env")),
           "node": node, "cluster": cluster, "sky_command": cmd,
           "run_line": run_line(exp_rel, a.job, a.set, launch_id, a.job_args, check_after,
                                not a.no_prewarm),
           "data": plan, "prep": exp["prep"], "results_root": os.path.abspath(a.results), "dry_run": a.dry_run,
           "launch_id": launch_id, "paths": private_paths.record([exp, a.set]),
           "local_dirs": st["local_dirs"]}
    with open(os.path.join(launch_dir, "launch.json"), "w") as f:
        json.dump(_home_masked(private_paths.mask(rec)), f, indent=1, sort_keys=True)
    print(f"bench launch: {len(files)} staged files, code sha256 {csha}, commit {st['commit'][:12]}"
          + (" (DIRTY: working tree staged)" if st["dirty"] else ""))
    print(f"  task {task_path}\n  run: {rec['run_line']}\n  {shlex.join(cmd)}")
    if a.dry_run:
        print(f"bench launch --dry-run: nothing launched ({launch_dir})")
        return 0
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"bench launch: sky launch exit {rc}", file=sys.stderr)
        return rc
    if a.no_wait:
        print(f"bench launch: detached; then `bench launch --sync {launch_dir}`")
        return 0
    subprocess.call(["sky", "logs", cluster])   # follows the job until it ends
    return sync(launch_dir)


if __name__ == "__main__":
    sys.exit(main())
