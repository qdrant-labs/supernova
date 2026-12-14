"""Incremental provisioning for strong-scaling experiments.

Unlike a gang launch, which provisions all N nodes together in one
availability zone, an incremental launch provisions N independent
single-node clusters. All ranks share the same configuration and
synchronize through an S3 barrier before the timed scan.

The Controller manages provisioning, retries, and cluster lifetimes.
It tears down the launch if assembly fails, deadlines expire,
credentials become insufficient, or a stop is requested. Teardown
cancels pending requests and verifies cluster termination through
both SkyPilot and EC2.

Failed provisioning attempts are retried only after the previous
cluster is confirmed gone, preventing duplicate ranks. Capacity
failures can retry indefinitely within launch deadlines; other
failures have a retry limit. Concurrent attempts are capped and
staggered to limit API server load.

SkyPilot, EC2, and S3 operations use injectable interfaces so the
controller can be tested without cloud resources.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import signal
import subprocess
import time
from dataclasses import dataclass, field

CLUSTER_PREFIX = "bench-novabf-scaling"
# SkyPilot's own cluster name rule (sky/utils/constants.py CLUSTER_NAME_VALID_REGEX); AWS allows
# long names, kept short here so they read well in `sky status`
NAME_RE = re.compile(r"[a-zA-Z]([-_.a-zA-Z0-9]*[a-zA-Z0-9])?")
MAX_NAME = 63
ACTIVE = ("PENDING", "WAITING", "RUNNING")
# requests on our clusters that a teardown cancels (never a `down` in flight)
CANCEL_REQUESTS = ("launch", "exec", "start")
# requests that a restart of the API server would break
BUSY_REQUESTS = CANCEL_REQUESTS + ("down", "stop")
# SkyPilot job states that never change again (sky/skylet/job_lib.py JobStatus)
JOB_ACTIVE = ("INIT", "PENDING", "SETTING_UP", "RUNNING")
STATE = "incremental.json"
STOP = "STOP"
DONE_MARKER = "job_done.json"


# ---------------------------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------------------------
def launch_tag(launch_id: str) -> str:
    """The random 6-hex part of a launch id: makes cluster names unique per launch, so two
    incremental launches of one N never share a cluster."""
    tag = launch_id.rsplit("-", 1)[-1]
    if not re.fullmatch(r"[0-9a-f]{6}", tag):
        raise ValueError(f"launch id {launch_id!r}: no 6-hex suffix")
    return tag


def cluster_name(n: int, rank: int, launch_id: str) -> str:
    return f"{CLUSTER_PREFIX}-n{n}-r{rank:02d}-{launch_tag(launch_id)}"


def cluster_names(n: int, launch_id: str) -> list[str]:
    return [cluster_name(n, r, launch_id) for r in range(n)]


def name_problems(names: list[str]) -> list[str]:
    out = []
    if len(set(names)) != len(names):
        out.append("cluster names are not unique")
    for nm in names:
        if not NAME_RE.fullmatch(nm):
            out.append(f"cluster name {nm!r} is not a valid SkyPilot name")
        if len(nm) > MAX_NAME:
            out.append(f"cluster name {nm!r} is longer than {MAX_NAME}")
    return out


# ---------------------------------------------------------------------------------------------
# adoption: reusing the kept clusters of an earlier incremental launch
# ---------------------------------------------------------------------------------------------
OUR_NAME_RE = re.compile(rf"{CLUSTER_PREFIX}-n\d+-r\d{{2}}-[0-9a-f]{{6}}")


def assign_names(n: int, launch_id: str, adopt: list[str]) -> list[str]:
    """Cluster per rank: the adopted clusters take ranks 0..k-1 in the order given, fresh
    1-node clusters (this launch's own names) the rest."""
    return list(adopt) + [cluster_name(n, r, launch_id) for r in range(len(adopt), n)]


def adoption_problems(adopt: list[str], recs: dict | None, jobs: dict, instance_type: str,
                      region: str, busy: dict) -> list[str]:
    """Why these clusters cannot be adopted (empty: they can). Each must be one of ours by
    name, UP, one node, the study's instance type and region, with no job still queued or
    running, and not held by another live launch (busy: {cluster: launch id})."""
    out = []
    if len(set(adopt)) != len(adopt):
        out.append(f"--adopt names a cluster twice: {adopt}")
    if adopt and recs is None:
        return out + ["`sky status` failed: cannot check the clusters to adopt"]
    for c in adopt:
        rec = (recs or {}).get(c)
        if not OUR_NAME_RE.fullmatch(c):
            out.append(f"{c}: not an incremental scaling cluster name")
        if rec is None:
            out.append(f"{c}: SkyPilot does not list it")
            continue
        if rec.get("status") != "UP":
            out.append(f"{c}: status {rec.get('status')}, not UP")
        if rec.get("nodes") != 1:
            out.append(f"{c}: {rec.get('nodes')} nodes, not 1")
        if instance_type not in str(rec.get("resources_str") or rec.get("resources_str_full")
                                    or ""):
            out.append(f"{c}: not a {instance_type} ({rec.get('resources_str')})")
        if rec.get("region") != region:
            out.append(f"{c}: region {rec.get('region')}, not {region}")
        states = jobs.get(c)
        if states is None:
            out.append(f"{c}: its job queue could not be read")
        elif any(st in JOB_ACTIVE for st in states):
            out.append(f"{c}: a job is still queued or running ({', '.join(states)})")
        if c in busy:
            out.append(f"{c}: held by launch {busy[c]}")
    return out


STAGE_SHA_SH = ("( cd \"$W\" && find . -type f -print0 | LC_ALL=C sort -z "
                "| xargs -0 sha256sum ) | sha256sum | cut -d' ' -f1")


def stage_tree_sha(root: str) -> str:
    """sha256 over every regular file under root (no symlinks), exactly as STAGE_SHA_SH
    computes it on a node: `sha256sum` lines of the sorted `./path`s, hashed again. The node
    checks it before building, so every rank, fresh or adopted, runs byte-identical code."""
    import hashlib
    rels = []
    for d, dirs, files in os.walk(root):
        for f in files:
            full = os.path.join(d, f)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            rels.append("./" + os.path.relpath(full, root).replace(os.sep, "/"))
    rels.sort(key=lambda r: r.encode())
    outer = hashlib.sha256()
    for rel in rels:
        h = hashlib.sha256()
        with open(os.path.join(root, rel[2:]), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        outer.update(f"{h.hexdigest()}  {rel}\n".encode())
    return outer.hexdigest()


def adopt_command(sky_exe: str, cluster: str, stage: str, remote_stage: str, task_path: str,
                  secrets: list[str], idle_minutes: int) -> list[str]:
    """One adopted rank's start: push the stage to the same path fresh nodes get it at (`sky
    exec` does not sync a task's file mounts), submit the rank's exec task with `sky exec`
    (the task asks for the GPU itself: without it the job sees none, see NODE_GOTCHAS), and put
    back the autodown backstop that keeping the cluster had cancelled. Runs as one background
    process, like a fresh rank's `sky launch`."""
    import shlex
    rs = remote_stage.replace("~/", "", 1)
    sec = " ".join(f"--secret {shlex.quote(x)}" for x in secrets)
    q = shlex.quote
    script = (f"set -e; ssh -o BatchMode=yes {q(cluster)} mkdir -p {q(rs)}; "
              f"rsync -a --delete -e 'ssh -o BatchMode=yes' {q(stage.rstrip('/') + '/')} "
              f"{q(cluster + ':' + rs + '/')}; "
              f"{q(sky_exe)} exec -d {sec} {q(cluster)} {q(task_path)}; "
              f"{q(sky_exe)} autostop -y -i {int(idle_minutes)} --down {q(cluster)} "
              f"|| echo 'WARNING: could not set the autodown of {cluster}; it keeps the "
              f"one it had (sky autostop failed)' >&2")
    return ["bash", "-c", script, "adopt", cluster]


# ---------------------------------------------------------------------------------------------
# SkyPilot and EC2 (thin wrappers; tests replace them)
# ---------------------------------------------------------------------------------------------
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def parse_sky_json(text: str):
    """The JSON document in a `sky ... -o json` output. Some commands print a progress line
    first (`sky queue`: "Fetching job queue for: ..."), and output can carry terminal colour
    codes, so parsing starts at the first line that opens a JSON object or array. None when
    there is no parseable document."""
    text = ANSI_RE.sub("", text or "")
    lines = text.splitlines(keepends=True)
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith(("{", "[")):
            try:
                doc, _ = json.JSONDecoder().raw_decode("".join(lines[i:]).lstrip())
                return doc
            except ValueError:
                continue
    return None


def queue_states(doc, cluster: str) -> list[str] | None:
    """Job states from `sky queue -o json <cluster>`: {cluster: [job, ...]} (a bare list is
    accepted too). None when the cluster's queue is not in it."""
    if isinstance(doc, dict):
        doc = doc.get(cluster)
    if not isinstance(doc, list):
        return None
    return [str(r.get("status")) for r in doc if isinstance(r, dict)]


# ---------------------------------------------------------------------------------------------
class Sky:
    """The `sky` CLI: status without refresh, queue, api status / cancel and down (all short
    requests on the API server), plus the launches themselves."""

    def __init__(self, exe: str = "sky", run=subprocess.run, popen=subprocess.Popen):
        self.exe, self._run, self._popen = exe, run, popen

    def _call(self, args: list[str], timeout: float = 300):
        try:
            return self._run([self.exe, *args], capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return subprocess.CompletedProcess(args, 255, "", f"{type(exc).__name__}: {exc}")

    def _json(self, args: list[str]):
        p = self._call(args)
        if p.returncode != 0:
            return None
        return parse_sky_json(p.stdout)

    def clusters(self) -> dict | None:
        """{name: status record} of every cluster SkyPilot knows (None: could not ask)."""
        recs = self._json(["status", "-o", "json"])
        if not isinstance(recs, list):
            return None
        return {r["name"]: r for r in recs if isinstance(r, dict) and r.get("name")}

    def requests(self, cluster: str | None = None) -> list[dict] | None:
        """Active requests (on one cluster, or all of them with their cluster names)."""
        args = ["api", "status", "-o", "json", "-l", "none"]
        args += ["-c", cluster] if cluster else ["-v"]
        recs = self._json(args)
        if not isinstance(recs, list):
            return None
        return [r for r in recs if isinstance(r, dict) and r.get("status") in ACTIVE]

    def cancel(self, request_ids: list[str]) -> int:
        if not request_ids:
            return 0
        return self._call(["api", "cancel", "-y", *request_ids]).returncode

    def down(self, names: list[str]) -> int:
        if not names:
            return 0
        return self._call(["down", "-y", *names], timeout=1800).returncode

    def job_states(self, cluster: str) -> list[str] | None:
        """The states of the cluster's SkyPilot jobs (None: could not ask, e.g. the cluster is
        not reachable)."""
        return queue_states(self._json(["queue", "-o", "json", cluster]), cluster)

    def autodown(self, name: str, idle_minutes: int) -> int:
        """Set the cluster's autodown: down after this many idle minutes."""
        return self._call(["autostop", "-y", "-i", str(int(idle_minutes)), "--down",
                           name]).returncode

    def start(self, cmd: list[str], log_path: str, cluster: str | None = None):
        """Start one `sky launch` attempt in the background, output to log_path (or nowhere,
        when the log cannot be opened: the attempt matters more than its log)."""
        try:
            log = open(log_path, "a")
        except OSError:
            log = subprocess.DEVNULL
        try:
            return self._popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
        finally:
            if log is not subprocess.DEVNULL:
                log.close()

    def api_stop(self) -> int:
        return self._call(["api", "stop"]).returncode

    def stop(self, proc) -> None:
        """Stop a launch attempt's local client (its own process group). The request it made
        lives on in the API server: cancel_requests() is what stops that."""
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


class Ec2:
    """EC2 lookups with boto3 and the shell's credentials (read only, except terminate)."""

    def __init__(self, region: str = "us-east-1", client=None):
        self.region, self._c = region, client

    def _client(self):
        if self._c is None:
            import boto3
            self._c = boto3.client("ec2", region_name=self.region)
        return self._c

    def instances(self, filters: list[dict]) -> list[dict]:
        out = []
        pages = self._client().get_paginator("describe_instances").paginate(Filters=filters)
        for page in pages:
            for res in page["Reservations"]:
                for i in res["Instances"]:
                    tags = {t["Key"]: t["Value"] for t in i.get("Tags") or []}
                    cpu = i.get("CpuOptions") or {}
                    out.append({"id": i["InstanceId"], "type": i["InstanceType"],
                                "state": i["State"]["Name"],
                                "az": (i.get("Placement") or {}).get("AvailabilityZone"),
                                "launch_unix": i["LaunchTime"].timestamp(),
                                "cluster": tags.get("skypilot-cluster-name"),
                                "vcpus": cpu.get("CoreCount", 0) * cpu.get("ThreadsPerCore", 1)})
        return out

    def cluster_instances(self, names: list[str]) -> list[dict]:
        """Instances SkyPilot made for these clusters, still alive. SkyPilot tags them with the
        name on the cloud: the cluster name plus `-<user hash>`."""
        vals = [v for nm in names for v in (nm, f"{nm}-*")]
        return self.instances([{"Name": "tag:skypilot-cluster-name", "Values": vals},
                               {"Name": "instance-state-name",
                                "Values": ["pending", "running", "stopping", "stopped"]}])

    def g_vcpus_in_use(self) -> int:
        """vCPUs of running G and VT instances: what the on-demand G/VT quota counts."""
        ins = self.instances([{"Name": "instance-type", "Values": ["g*", "vt*"]},
                              {"Name": "instance-state-name", "Values": ["pending", "running"]}])
        return sum(i["vcpus"] for i in ins)

    def terminate(self, ids: list[str]) -> None:
        if ids:
            self._client().terminate_instances(InstanceIds=ids)


# ---------------------------------------------------------------------------------------------
# quota
# ---------------------------------------------------------------------------------------------
_GANG = re.compile(rf"{CLUSTER_PREFIX}-n(\d+)$")


def pending_launch_vcpus(requests: list[dict], up: set[str], vcpus_per_node: int) -> int:
    """vCPUs that launch requests still waiting for capacity will take once they get it: a
    gang cluster's whole N, one node for anything else. Clusters already up are in the EC2 count
    and are skipped. Conservative: a request whose cluster SkyPilot no longer tracks still
    counts."""
    tot = 0
    for r in requests:
        name = r.get("cluster_name") or ""
        if not str(r.get("name", "")).endswith("launch") or not name or name in up:
            continue
        m = _GANG.fullmatch(name)
        tot += (int(m.group(1)) if m else 1) * vcpus_per_node
    return tot


def quota_problem(n: int, quota: int, in_use: int, pending: int,
                  vcpus_per_node: int) -> str | None:
    need = n * vcpus_per_node
    if in_use + pending + need > quota:
        return (f"G/VT vCPU quota {quota}: {in_use} in use (EC2) + {pending} for launches still "
                f"waiting + {need} for this launch = {in_use + pending + need}")
    return None


# ---------------------------------------------------------------------------------------------
# the API server's credentials
# ---------------------------------------------------------------------------------------------
API_SERVER_CMD = "-m sky.server.server"     # sky/server/common.py API_SERVER_CMD
CRED_VARS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")


def api_server_envs(proc: str = "/proc") -> list[dict] | None:
    """The environments of the local API server's processes (None: /proc unreadable). Read
    only to compare credentials; never printed."""
    out = []
    try:
        pids = [p for p in os.listdir(proc) if p.isdigit()]
    except OSError:
        return None
    for pid in pids:
        try:
            with open(os.path.join(proc, pid, "cmdline"), "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
            if API_SERVER_CMD not in cmd:
                continue
            with open(os.path.join(proc, pid, "environ"), "rb") as f:
                raw = f.read().split(b"\0")
        except OSError:
            continue
        env = {}
        for kv in raw:
            k, sep, v = kv.partition(b"=")
            if sep and k.decode(errors="replace") in CRED_VARS:
                env[k.decode()] = v.decode(errors="replace")
        out.append(env)
    return out


def server_creds_verdict(server_envs: list[dict] | None, mine: dict) -> str:
    """"ok" (no server yet: the next sky command starts one with this shell's credentials, or
    every server process has them), "stale" (a server holds other credentials) or "unknown"
    (a server takes its credentials from somewhere this cannot see)."""
    if server_envs is None:
        return "unknown"
    if not server_envs:
        return "ok"
    for env in server_envs:
        if not env.get("AWS_ACCESS_KEY_ID"):
            return "unknown"
        if any(env.get(k) != mine.get(k) for k in CRED_VARS):
            return "stale"
    return "ok"


def busy_requests(requests: list[dict]) -> list[dict]:
    """Requests in flight that a restart of the API server would break."""
    return [r for r in requests if str(r.get("name", "")).rsplit(".", 1)[-1] in BUSY_REQUESTS]


# ---------------------------------------------------------------------------------------------
# decisions (pure: state in, verdict out)
# ---------------------------------------------------------------------------------------------
@dataclass
class Settings:
    n: int
    deadline_s: float                     # all ranks up within this of the first one
    retry: bool = True                    # retry a failed attempt (else: tear down)
    retry_wait_s: float = 60.0
    max_concurrent: int = 8               # sky launch attempts at once
    stagger_s: float = 20.0               # between attempt starts
    attempt_timeout_s: float = 1800.0     # one attempt still running after this is cancelled
    max_deep_failures: int = 3            # per rank: failed attempts that left a cluster record
    max_wait_s: float | None = None       # give up when no node is up after this long
    job_after_up_h: float = 0.0           # high estimate of the job once its node is up
    creds_margin: float = 1.5
    on_short_creds: str = "down"
    creds_floor_s: float = 1200.0         # tear down while the credentials still work
    run_cap_s: float | None = None        # after assembly: tear everything down after this
    dead_job_grace_s: float = 180.0       # a job ended without a done marker this long: dead
    poll_s: float = 5.0
    s3_poll_s: float = 60.0
    clean_poll_s: float = 30.0            # re-check of a cluster being taken down
    sweeps: int = 3
    sweep_grace_s: float = 60.0
    terminate_orphans: bool = False
    keep: bool = False                    # keep the clusters after a clean run (for adoption)
    keep_on_failure: bool = False         # ... and also when the run failed
    keep_idle_min: int = 180              # a kept cluster's autodown: its owner of last resort
    node_idle_min: int = 5                # the nodes' normal autodown, put back when not kept


def effective_deadline_s(n: int, base_s: float, max_concurrent: int, stagger_s: float,
                         wave_s: float) -> float:
    """The assembly deadline, widened for launch waves: with at most max_concurrent attempts
    at once, the last ranks can only start once earlier ones are up, so a healthy launch must
    not run out of time just from waiting its turn."""
    waves = -(-n // max(1, max_concurrent))
    return base_s + (waves - 1) * wave_s + (n - 1) * stagger_s


def new_state(launch_id: str, names: list[str], now: float,
              adopted: dict | None = None) -> dict:
    """adopted: {cluster: the launch it was kept by} for the clusters this launch reuses."""
    adopted = adopted or {}
    return {"launch_id": launch_id, "n": len(names), "phase": "assembling",
            "started_unix": now, "first_up_unix": None, "assembled_unix": None,
            "finished_unix": None, "teardown": None, "kept": [],
            "ranks": {str(r): {"cluster": nm, "status": "pending", "attempts": 0,
                               "deep_failures": 0, "next_try_unix": now, "up_unix": None,
                               "down_unix": None, "instances": [], "job_ended_unix": None,
                               "adopted_from": adopted.get(nm)}
                      for r, nm in enumerate(names)}}


def assembly_left_s(st: dict, now: float, cfg: Settings) -> float:
    """How long the assembly may still take: the whole window before any node is up."""
    first = st.get("first_up_unix")
    if first is None:
        return cfg.deadline_s
    return max(0.0, cfg.deadline_s - (now - first))


def creds_need_h(st: dict, now: float, cfg: Settings) -> float:
    """Credential lifetime the run still needs: the rest of the assembly window (the scan
    starts only once the last node is up), then the job after its node came up, with the
    margin."""
    if st.get("assembled_unix") is not None:
        left = cfg.job_after_up_h - (now - st["assembled_unix"]) / 3600
        return max(0.0, left) * cfg.creds_margin
    return assembly_left_s(st, now, cfg) / 3600 + cfg.job_after_up_h * cfg.creds_margin


def creds_expiring(creds_left_h: float | None, cfg: Settings) -> str | None:
    """Whatever the mode: tear down while the credentials still work, because after they expire
    the launcher can no longer read S3, ask EC2, or (through the API server) take clusters
    down."""
    if creds_left_h is not None and creds_left_h * 3600 < cfg.creds_floor_s:
        return (f"teardown: the credentials expire in {creds_left_h * 60:.0f} min; tearing "
                f"down while they still work")
    return None


def dead_jobs(st: dict, now: float, cfg: Settings, done: set[str]) -> list[str]:
    """Ranks whose SkyPilot job ended (job_ended_unix, set by the caller from `sky queue`)
    without a done marker for longer than the grace: the node died before or outside
    rank_run.py, and nothing else will tell its peers or the launcher."""
    return sorted((r for r, x in st["ranks"].items()
                   if x.get("job_ended_unix") is not None and r not in done
                   and now - x["job_ended_unix"] > cfg.dead_job_grace_s), key=int)


def assembly_decision(st: dict, now: float, cfg: Settings, stop: bool = False,
                      run_failed: str | None = None, creds_left_h: float | None = None,
                      dead: list[str] = ()) -> str | None:
    """What the assembly loop does now: None (keep going), "assembled", or "teardown: <why>".
    Short credentials tear down with --on-short-creds down, or with warn while no node is up
    yet; with warn and a node up they are the caller's to report."""
    ranks = st["ranks"]
    up = [r for r, x in ranks.items() if x["status"] == "up"]
    if stop:
        return "teardown: stop requested"
    expiring = creds_expiring(creds_left_h, cfg)
    if expiring:
        return expiring
    if run_failed:
        return f"teardown: the run already failed on S3 ({run_failed})"
    if dead:
        return f"teardown: the job of rank(s) {', '.join(dead)} ended without a done marker"
    failed = [r for r, x in ranks.items() if x["status"] == "failed"]
    if failed:
        return f"teardown: launch of rank(s) {', '.join(sorted(failed, key=int))} failed for good"
    if creds_left_h is not None and creds_left_h < creds_need_h(st, now, cfg):
        # before any node is up nothing is billing yet: stop launching whatever the mode
        if cfg.on_short_creds == "down" or st.get("first_up_unix") is None:
            return (f"teardown: the credentials expire in {creds_left_h:.2f} h; the run may "
                    f"still need {creds_need_h(st, now, cfg):.2f} h"
                    + (" (--on-short-creds down)" if cfg.on_short_creds == "down" else
                       " and no node is up yet"))
    if len(up) == len(ranks):
        return "assembled"
    first = st.get("first_up_unix")
    if first is not None and now - first > cfg.deadline_s:
        return (f"teardown: assembly deadline: {len(up)} of {len(ranks)} rank(s) up "
                f"{(now - first) / 60:.0f} min after the first one (limit "
                f"{cfg.deadline_s / 60:.0f} min)")
    if first is None and cfg.max_wait_s and now - st["started_unix"] > cfg.max_wait_s:
        return f"teardown: no node up after {cfg.max_wait_s / 3600:.1f} h (--max-wait-h)"
    return None


def next_attempts(st: dict, now: float, cfg: Settings, in_flight: int,
                  last_start: float | None) -> list[str]:
    """Ranks to start a launch attempt for now: pending ones whose wait is over, lowest first,
    within the concurrency cap, one per stagger interval."""
    if in_flight >= cfg.max_concurrent:
        return []
    if last_start is not None and now - last_start < cfg.stagger_s:
        return []
    ready = sorted((r for r, x in st["ranks"].items()
                    if x["status"] == "pending" and x["next_try_unix"] <= now), key=int)
    return ready[:1]


def completion_decision(st: dict, now: float, cfg: Settings, done: set[str],
                        gone: set[str], stop: bool = False, creds_left_h: float | None = None,
                        dead: list[str] = ()) -> tuple[list[str], str | None]:
    """After assembly: (ranks to take down now, "finished" / "teardown: <why>" / None). A rank
    is taken down once its done marker is on S3, once its job ended without one (dead; the
    caller also tells the peers), or once SkyPilot no longer lists its cluster. "finished" only
    when every rank is confirmed down."""
    ranks = st["ranks"]
    live = [r for r, x in ranks.items() if x["status"] == "up"]
    if stop:
        return live, "teardown: stop requested"
    expiring = creds_expiring(creds_left_h, cfg)
    if expiring:
        return live, expiring
    if (cfg.run_cap_s and st.get("assembled_unix") is not None
            and now - st["assembled_unix"] > cfg.run_cap_s):
        return live, (f"teardown: the run passed its time cap ({cfg.run_cap_s / 3600:.1f} h after "
                      f"assembly)")
    to_down = sorted((r for r in live if r in done or r in gone or r in dead), key=int)
    if all(x["status"] in ("down", "idle") for x in ranks.values()):
        return [], "finished"
    return to_down, None


# teardowns whose clusters are never kept, even with --keep-on-failure: nobody is left to look
# after them (credentials about to expire), the run hung, or someone asked for everything down
NEVER_KEEP_WHY = ("the credentials expire", "the run passed its time cap", "stop requested")


# ---------------------------------------------------------------------------------------------
# teardown (also run on its own by `launch_scaling.py teardown`)
# ---------------------------------------------------------------------------------------------
def cancel_requests(names: list[str], sky: Sky, out=print) -> int:
    """Cancel every active launch / exec / start request on these clusters."""
    ids = []
    for nm in names:
        reqs = sky.requests(nm) or []
        ids += [r["request_id"] for r in reqs
                if str(r.get("name", "")).rsplit(".", 1)[-1] in CANCEL_REQUESTS]
    if ids:
        out(f"  cancelling {len(ids)} request(s): {' '.join(i[:8] for i in ids)}")
        sky.cancel(ids)
    return len(ids)


def presence(names: list[str], sky: Sky, ec2: Ec2 | None) -> tuple[dict, list[str]]:
    """({name: what is still there}, problems). A name maps to "" when SkyPilot does not list
    it and EC2 has no live instance for it. A failed lookup counts as present."""
    probs: list[str] = []
    recs = sky.clusters()
    if recs is None:
        probs.append("`sky status` failed")
    ins: list[dict] = []
    if ec2 is not None:
        try:
            ins = ec2.cluster_instances(names)
        except Exception as exc:  # noqa: BLE001  reported; the name counts as present
            probs.append(f"EC2 check failed: {type(exc).__name__}: {exc}")
    out = {}
    for nm in names:
        what = []
        if recs is None:
            what.append("sky status unknown")
        elif nm in recs:
            what.append(f"cluster {recs[nm].get('status')}")
        if ec2 is not None and any(p.startswith("EC2") for p in probs):
            what.append("EC2 unknown")
        what += [f"instance {x['id']} {x['state']}" for x in ins
                 if x.get("cluster") in (nm,) or str(x.get("cluster", "")).startswith(nm + "-")]
        out[nm] = ", ".join(what)
    return out, probs


def teardown_all(names: list[str], sky: Sky, ec2: Ec2 | None, out=print, sleep=time.sleep,
                 sweeps: int = 3, grace_s: float = 60.0,
                 terminate_orphans: bool = False) -> list[str]:
    """Cancel the clusters' requests and take every one down, then check again `sweeps` times
    (a cancelled launch can still leave a cluster record, and a request that got capacity
    while this ran can bring one up). Returns what is still left (empty: clean)."""
    left: list[str] = []
    for i in range(max(1, sweeps)):
        cancel_requests(names, sky, out)
        recs = sky.clusters()
        live = [nm for nm in names if recs is None or nm in recs]
        if live:
            out(f"  sky down {' '.join(live)}")
            if recs is None:
                for nm in live:            # unknown which exist: one name at a time
                    sky.down([nm])
            else:
                rc = sky.down(live)
                if rc:
                    out(f"  sky down exit {rc}; trying each cluster on its own")
                    for nm in live:
                        sky.down([nm])
        sleep(grace_s)
        pres, probs = presence(names, sky, ec2)
        left = [f"{nm}: {w}" for nm, w in pres.items() if w]
        left += [f"active request(s) on {nm}" for nm in names if (sky.requests(nm) or [])]
        left += [p for p in probs if not any(p in x for x in left)]
        if ec2 is not None and terminate_orphans and i == max(1, sweeps) - 1:
            try:
                ins = ec2.cluster_instances(names)
            except Exception:  # noqa: BLE001  already reported in `left`
                ins = []
            if ins:
                out(f"  terminating {len(ins)} orphan instance(s) by id")
                ec2.terminate([x["id"] for x in ins])
        if not left:
            out(f"  teardown clean after sweep {i + 1}")
            return []
        out(f"  sweep {i + 1}: still left: {'; '.join(left)}")
    return left


# ---------------------------------------------------------------------------------------------
# the controller
# ---------------------------------------------------------------------------------------------
def utc(t: float | None) -> str:
    if t is None:
        return "-"
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Controller:
    ldir: str
    launch_id: str
    names: list[str]
    commands: dict                        # rank (str) -> sky launch argv
    cfg: Settings
    sky: Sky
    ec2: Ec2 | None = None
    done_ranks: object = None             # () -> set of rank strings with a done marker
    run_failed: object = None             # () -> str | None: a failure marker on S3
    mark_failed: object = None            # (why) -> None: tell any node still alive to stop
    creds_left_h: object = None           # () -> hours | None
    price_per_hour: float = 0.0
    clock: object = time.time
    sleep: object = time.sleep
    out: object = print
    st: dict = field(default_factory=dict)
    procs: dict = field(default_factory=dict)
    adopted: dict = field(default_factory=dict)   # cluster -> the launch that kept it
    failure_markers: object = None        # () -> list of failure markers of any round
    _save_warned: bool = False

    # --- state
    @property
    def state_path(self) -> str:
        return os.path.join(self.ldir, STATE)

    def save(self) -> None:
        """Write the state file. A failure (full disk) is logged, never fatal: the launcher's
        decisions live in memory, and stopping here would leave clusters billing."""
        try:
            tmp = self.state_path + ".part"
            with open(tmp, "w") as f:
                json.dump(self.st, f, indent=1)
            os.replace(tmp, self.state_path)
        except OSError as exc:
            if not self._save_warned:
                self._save_warned = True
                self.log(f"WARNING: state file not written ({exc}); carrying on")

    def stop_requested(self) -> bool:
        return os.path.exists(os.path.join(self.ldir, STOP))

    def log(self, msg: str) -> None:
        self.out(f"[{utc(self.clock())} UTC] {msg}")

    def _creds(self) -> float | None:
        try:
            return self.creds_left_h() if self.creds_left_h else None
        except Exception:  # noqa: BLE001
            return None

    def _done(self) -> set[str] | None:
        try:
            return set(self.done_ranks()) if self.done_ranks else set()
        except Exception as exc:  # noqa: BLE001  S3 hiccup: try again next poll
            self.log(f"done-marker check failed ({type(exc).__name__}: {exc})")
            return None

    def _poll_jobs(self, ranks: list[str]) -> None:
        """Note when each rank's SkyPilot job has ended (any state but the active ones)."""
        now = self.clock()
        for r in ranks:
            x = self.st["ranks"][r]
            if x.get("job_ended_unix") is not None:
                continue
            states = self.sky.job_states(x["cluster"])
            if states and all(s not in JOB_ACTIVE for s in states):
                x["job_ended_unix"] = now
                self.log(f"rank {r}: SkyPilot job ended ({', '.join(states)})")

    # --- launch attempts
    def _start(self, r: str) -> None:
        x = self.st["ranks"][r]
        x["attempts"] += 1
        x["status"] = "launching"
        x["attempt_started_unix"] = self.clock()
        logp = os.path.join(self.ldir, f"sky_r{int(r):02d}.log")
        self.procs[r] = self.sky.start(self.commands[r], logp, cluster=x["cluster"])
        self.log(f"rank {r}: launch attempt {x['attempts']} ({x['cluster']}; log {logp})")

    def _kill(self, r: str) -> None:
        p = self.procs.pop(r, None)
        if p is not None:
            self.sky.stop(p)

    def _attempt_failed(self, r: str, why: str) -> None:
        """Clean up after a failed attempt. The rank is retried only once its cluster is
        confirmed gone (see _clean), so a retry never runs a second copy of a rank."""
        x = self.st["ranks"][r]
        if x.get("adopted_from"):
            # an adopted node is not relaunched: the launch fails (the teardown decides whether
            # it is kept or downed)
            self.log(f"rank {r}: starting the job on adopted {x['cluster']} failed ({why})")
            cancel_requests([x["cluster"]], self.sky, self.log)
            x["status"] = "failed"
            return
        self.log(f"rank {r}: attempt {x['attempts']} failed ({why}); cleaning up {x['cluster']}")
        cancel_requests([x["cluster"]], self.sky, self.log)
        recs = self.sky.clusters()
        if recs is None or x["cluster"] in recs:
            if recs is not None:
                # it got as far as a cluster record: not a capacity refusal
                x["deep_failures"] += 1
            self.sky.down([x["cluster"]])
        x["status"], x["clean_check_unix"] = "cleaning", self.clock()

    def _clean(self, r: str) -> None:
        x = self.st["ranks"][r]
        now = self.clock()
        if now - x.get("clean_check_unix", 0) < self.cfg.clean_poll_s and x.get("cleaned_once"):
            return
        x["clean_check_unix"], x["cleaned_once"] = now, True
        pres, _ = presence([x["cluster"]], self.sky, self.ec2)
        if pres[x["cluster"]]:
            self.log(f"rank {r}: {x['cluster']} still there ({pres[x['cluster']]}); down again")
            cancel_requests([x["cluster"]], self.sky, self.log)
            self.sky.down([x["cluster"]])
            return
        x["cleaned_once"] = False
        if not self.cfg.retry:
            x["status"] = "failed"
        elif x["deep_failures"] >= self.cfg.max_deep_failures:
            self.log(f"rank {r}: {x['deep_failures']} attempts failed after getting a cluster; "
                     f"giving up on it")
            x["status"] = "failed"
        else:
            x["status"] = "pending"
            x["next_try_unix"] = now + self.cfg.retry_wait_s

    def _came_up(self, r: str) -> None:
        now = self.clock()
        x = self.st["ranks"][r]
        x["status"], x["up_unix"] = "up", now
        if self.st["first_up_unix"] is None:
            self.st["first_up_unix"] = now
            self.log(f"first node up: rank {r}; assembly deadline {utc(now + self.cfg.deadline_s)} "
                     f"UTC")
        if self.ec2 is not None:
            try:
                x["instances"] = self.ec2.cluster_instances([x["cluster"]])
            except Exception as exc:  # noqa: BLE001  only for the ledger lines
                self.log(f"rank {r}: EC2 lookup failed ({type(exc).__name__}: {exc})")
        up = sum(1 for y in self.st["ranks"].values() if y["status"] == "up")
        self.log(f"rank {r}: UP ({x['cluster']}) after {x['attempts']} attempt(s); "
                 f"{up} of {self.cfg.n} up")
        if x.get("adopted_from"):
            self.out(f"    ledger: rank {r} runs on {x['cluster']}, adopted from launch "
                     f"{x['adopted_from']}: its ledger row stays open, no new row")
            return
        for line in ledger_start_lines(self.st, r, self.price_per_hour):
            self.out("    " + line)

    def _poll_procs(self) -> None:
        now = self.clock()
        for r in list(self.procs):
            p, x = self.procs[r], self.st["ranks"][r]
            rc = p.poll()
            if rc is None:
                if now - x["attempt_started_unix"] > self.cfg.attempt_timeout_s:
                    self._kill(r)
                    self._attempt_failed(r, f"no result after "
                                            f"{self.cfg.attempt_timeout_s / 60:.0f} min")
                continue
            self.procs.pop(r)
            if rc == 0:
                self._came_up(r)
            else:
                self._attempt_failed(r, f"sky launch exit {rc}")

    # --- the phases
    def assemble(self) -> bool:
        """Launch every rank until all are up (True), or tear everything down (False)."""
        if not self.st:
            self.st = new_state(self.launch_id, self.names, self.clock(), self.adopted)
        last_start, last_s3, warned = None, float("-inf"), False
        failed_on_s3, dead = None, []
        while True:
            now = self.clock()
            self._poll_procs()
            for r, x in self.st["ranks"].items():
                if x["status"] == "cleaning":
                    self._clean(r)
            if self.st["first_up_unix"] and now - last_s3 >= self.cfg.s3_poll_s:
                last_s3 = now
                if self.run_failed:
                    try:
                        failed_on_s3 = self.run_failed()
                    except Exception:  # noqa: BLE001  S3 hiccup: try again next poll
                        failed_on_s3 = None
                self._poll_jobs([r for r, x in self.st["ranks"].items() if x["status"] == "up"])
                done = self._done()
                dead = dead_jobs(self.st, now, self.cfg, done or set())
            left = self._creds()
            verdict = assembly_decision(self.st, now, self.cfg, self.stop_requested(),
                                        failed_on_s3, left, dead)
            if (verdict is None and left is not None and not warned
                    and left < creds_need_h(self.st, now, self.cfg)):
                warned = True
                self.log(f"WARNING: the credentials expire in {left:.2f} h, but the run may "
                         f"still need {creds_need_h(self.st, now, self.cfg):.2f} h; it will fail "
                         f"when they expire. `launch_scaling.py teardown --launch-id "
                         f"{self.launch_id}` and relaunch with fresh ones")
            if verdict == "assembled":
                self.st.update(phase="running", assembled_unix=now)
                self.save()
                self.log(f"assembled: all {self.cfg.n} rank(s) up, "
                         f"{(now - self.st['first_up_unix']) / 60:.1f} min after the first")
                return True
            if verdict:
                self.teardown(verdict.split(": ", 1)[1], run_failed=True)
                return False
            in_flight = len(self.procs)
            for r in next_attempts(self.st, now, self.cfg, in_flight, last_start):
                self._start(r)
                last_start = now
            self.save()
            self.sleep(self.cfg.poll_s)

    def _confirm_down(self, r: str) -> None:
        """A rank being taken down stays on the books until SkyPilot and EC2 both show nothing
        left; until then its down is retried."""
        x = self.st["ranks"][r]
        pres, _ = presence([x["cluster"]], self.sky, self.ec2)
        if not pres[x["cluster"]]:
            x["status"], x["down_unix"] = "down", self.clock()
            self.log(f"rank {r}: {x['cluster']} confirmed gone")
            for line in ledger_end_lines(self.st, r, self.price_per_hour):
                self.out("    " + line)
            return
        self.log(f"rank {r}: {x['cluster']} still there ({pres[x['cluster']]}); sky down again")
        rc = self.sky.down([x["cluster"]])
        if rc:
            self.log(f"rank {r}: sky down exit {rc}")

    def watch(self) -> bool:
        """After assembly: take each rank's cluster down once its job is done. True when every
        rank's cluster is confirmed gone and the final check is clean; False when the run was
        torn down or something is left."""
        last = float("-inf")
        notified: set[str] = set()
        while True:
            now = self.clock()
            stop = self.stop_requested()
            if not stop and now - last < self.cfg.s3_poll_s:
                self.sleep(self.cfg.poll_s)
                continue
            last = now
            done = self._done()
            up = [r for r, x in self.st["ranks"].items() if x["status"] == "up"]
            self._poll_jobs(up)
            dead = dead_jobs(self.st, now, self.cfg, done or set()) if done is not None else []
            dead = [r for r in dead if r in up]
            recs = self.sky.clusters()
            gone = set() if recs is None else {
                r for r, x in self.st["ranks"].items() if x["cluster"] not in recs}
            to_down, verdict = completion_decision(self.st, now, self.cfg, done or set(), gone,
                                                   stop, self._creds(), dead)
            if verdict and verdict.startswith("teardown"):
                self.teardown(verdict.split(": ", 1)[1], run_failed=True)
                return False
            for r in dead:
                if r not in notified:
                    notified.add(r)
                    self._tell_peers(f"rank {r}'s job ended without a done marker")
            for r in to_down:
                x = self.st["ranks"][r]
                if self.cfg.keep and r in (done or set()) and r not in dead and r not in gone:
                    # finished cleanly so far: hold it (long autodown, so it still goes down
                    # on its own if this launcher dies) and decide at the end
                    rc = self.sky.autodown(x["cluster"], self.cfg.keep_idle_min)
                    self.log(f"rank {r}: job done; holding {x['cluster']} (autodown after "
                             f"{self.cfg.keep_idle_min} idle min)"
                             + (f"; autostop exit {rc}" if rc else ""))
                    x["status"], x["idle_unix"] = "idle", self.clock()
                    continue
                if r in dead:
                    self.log(f"rank {r}: sky down {x['cluster']} (job dead)")
                elif r in gone and r not in (done or set()):
                    self.log(f"rank {r}: {x['cluster']} is gone without a done marker")
                    if r not in notified:
                        notified.add(r)
                        self._tell_peers(f"rank {r}'s cluster is gone without a done marker")
                else:
                    self.log(f"rank {r}: job done; sky down {x['cluster']}")
                if r not in gone:
                    rc = self.sky.down([x["cluster"]])
                    if rc:
                        self.log(f"rank {r}: sky down exit {rc}; retried")
                x["status"] = "downing"
            for r, x in self.st["ranks"].items():
                if x["status"] == "downing":
                    self._confirm_down(r)
            self.save()
            if verdict == "finished" or all(x["status"] in ("down", "idle")
                                            for x in self.st["ranks"].values()):
                idle = [r for r, x in self.st["ranks"].items() if x["status"] == "idle"]
                if idle:
                    bad = self._run_failures(dead_or_gone=bool(notified))
                    if bad and not self.cfg.keep_on_failure:
                        self.log(f"the run failed ({bad}): not keeping; taking down "
                                 f"{', '.join(self.st['ranks'][r]['cluster'] for r in idle)}")
                        for r in idle:
                            self.st["ranks"][r]["status"] = "downing"
                            self.sky.down([self.st["ranks"][r]["cluster"]])
                        self.sleep(self.cfg.poll_s)
                        continue
                    self._keep(idle, "the run failed, --keep-on-failure" if bad else
                               "clean run, --keep")
                kept = {x["cluster"] for x in self.st["kept"]}
                left = teardown_all([nm for nm in self.names if nm not in kept], self.sky,
                                    self.ec2, self.log, self.sleep, self.cfg.sweeps,
                                    self.cfg.sweep_grace_s, self.cfg.terminate_orphans)
                self.st.update(phase="finished", finished_unix=self.clock(), leftovers=left)
                self.save()
                if left:
                    self.loud(f"FINISHED, BUT STILL LEFT: {'; '.join(left)}")
                    return False
                self.log("finished: every rank's cluster is down")
                return True
            self.sleep(self.cfg.poll_s)

    def _tell_peers(self, why: str) -> None:
        """A failure marker in every round, so the peers stop at their barrier or merge wait
        instead of waiting out their limits."""
        self.log(f"{why}; telling the peers")
        if not self.mark_failed:
            return
        try:
            self.mark_failed(why)
        except Exception as exc:  # noqa: BLE001  the nodes' own limits still apply
            self.log(f"could not write the failure markers ({type(exc).__name__}: {exc})")

    def _restore_autodown(self) -> None:
        """Ranks held for --keep get the nodes' normal autodown back (the launcher is stopping
        and will not decide about them)."""
        for r, x in self.st.get("ranks", {}).items():
            if x.get("status") == "idle":
                rc = self.sky.autodown(x["cluster"], self.cfg.node_idle_min)
                self.log(f"rank {r}: {x['cluster']} back to autodown after "
                         f"{self.cfg.node_idle_min} idle min" + (f" (exit {rc})" if rc else ""))

    def _run_failures(self, dead_or_gone: bool = False) -> str | None:
        """Why the run counts as failed (None: it does not): a failure marker in any round, or
        a rank that died or vanished without its done marker. An unreadable marker list counts
        as a failure, so nothing is kept on a guess."""
        if dead_or_gone:
            return "a rank's job ended without its done marker"
        if not self.failure_markers:
            return None
        try:
            bad = self.failure_markers()
        except Exception as exc:  # noqa: BLE001
            return f"failure markers unreadable ({type(exc).__name__})"
        return ", ".join(bad) if bad else None

    def _keep(self, ranks: list[str], why: str) -> None:
        """Keep these ranks' clusters (autodown cancelled) for a later launch to adopt, and
        say exactly what keeps billing."""
        now = self.clock()
        for r in sorted(ranks, key=int):
            x = self.st["ranks"][r]
            rc = self.sky.autodown(x["cluster"], self.cfg.keep_idle_min)
            if rc:
                self.log(f"rank {r}: setting the kept cluster's autodown failed (exit {rc})")
            x["status"] = "kept"
            self.st.setdefault("kept", []).append(
                {"rank": int(r), "cluster": x["cluster"], "since_unix": now,
                 "price_per_hour": self.price_per_hour, "released": False,
                 "adopted_by": None, "autodown_idle_min": self.cfg.keep_idle_min})
        self.save()
        total = self.price_per_hour * len(ranks)
        self.loud(f"KEPT {len(ranks)} cluster(s) ({why}), still billing ~${total:.2f}/h in all "
                  f"until adopted, released, or {self.cfg.keep_idle_min} idle min (autodown): "
                  + "; ".join(f"{self.st['ranks'][r]['cluster']} (~${self.price_per_hour:.3f}/h)"
                              for r in sorted(ranks, key=int))
                  + f". Adopt them with `launch --incremental --adopt-from {self.launch_id}`, "
                  f"or release them with `launch_scaling.py release --launch-id "
                  f"{self.launch_id}`")

    def loud(self, msg: str) -> None:
        bar = "!" * 78
        self.out(bar)
        self.log(msg)
        self.out(bar)

    def still_up(self) -> list[str]:
        return [f"rank {r}: {x['cluster']} ({x['status']})"
                for r, x in sorted(self.st.get("ranks", {}).items(), key=lambda kv: int(kv[0]))
                if x["status"] in ("up", "downing", "launching", "cleaning", "idle", "kept")]

    def teardown(self, why: str, run_failed: bool) -> list[str]:
        self.log(f"TEARDOWN: {why}")
        self.st.update(phase="tearing_down", teardown={"why": why, "unix": self.clock()})
        self.save()
        for r in list(self.procs):
            self._kill(r)
        if run_failed and self.mark_failed:
            try:
                self.mark_failed(why)
            except Exception as exc:  # noqa: BLE001  the nodes' own limits still apply
                self.log(f"could not write the failure markers ({type(exc).__name__}: {exc})")
        keepable = not why.startswith(NEVER_KEEP_WHY)
        if self.cfg.keep and self.cfg.keep_on_failure and keepable:
            keep = [r for r, x in self.st["ranks"].items() if x["status"] in ("up", "idle")]
            if keep:
                self._keep(keep, f"teardown ({why}), --keep-on-failure")
        kept = {x["cluster"] for x in self.st.get("kept", [])}
        left = teardown_all([nm for nm in self.names if nm not in kept], self.sky, self.ec2,
                            self.log, self.sleep, self.cfg.sweeps, self.cfg.sweep_grace_s,
                            self.cfg.terminate_orphans)
        now = self.clock()
        for r, x in self.st["ranks"].items():
            if x["status"] == "kept":
                continue
            if x["status"] in ("up", "downing", "idle"):
                x["down_unix"] = now
                for line in ledger_end_lines(self.st, r, self.price_per_hour):
                    self.out("    " + line)
            if x["status"] not in ("down", "kept"):
                x["status"] = "torn_down"
        self.st.update(phase="torn_down", finished_unix=now, leftovers=left)
        self.save()
        if left:
            self.loud(f"TEARDOWN INCOMPLETE, check by hand: {'; '.join(left)}")
        return left

    def run(self, watch: bool = True) -> int:
        """Assemble, then watch. Anything that stops the launcher while assembling (Ctrl-C,
        SIGTERM, SIGHUP unless ignored, or an unexpected error) tears everything down, since
        the launch requests would otherwise keep going with no one to enforce the deadline.
        While watching, an interrupt leaves the running job alone (its nodes have their own
        time limits) and lists, loudly, what is still up and how to re-attach or tear down."""
        os.makedirs(self.ldir, exist_ok=True)

        def _interrupt(signum, frame):
            raise KeyboardInterrupt
        old = {}
        for sig in (signal.SIGTERM, signal.SIGHUP):
            try:
                if signal.getsignal(sig) == signal.SIG_IGN:
                    continue                  # e.g. SIGHUP under nohup: keep ignoring it
                old[sig] = signal.signal(sig, _interrupt)
            except (ValueError, OSError):   # not the main thread (tests)
                pass
        try:
            if not self.assemble():
                return 4
            if not watch:
                self.log(f"not watching (--no-watch): run `launch_scaling.py watch --launch-id "
                         f"{self.launch_id}` or tear down with `teardown`")
                return 0
            return 0 if self.watch() else 4
        except BaseException as exc:  # noqa: BLE001  never leave clusters without an owner
            kind = "interrupted" if isinstance(exc, KeyboardInterrupt) else (
                f"failed ({type(exc).__name__}: {exc})")
            if self.st.get("phase", "assembling") == "assembling":
                self.log(f"launcher {kind} while assembling: tearing everything down")
                try:
                    self.teardown(f"launcher {kind} while assembling", run_failed=True)
                except BaseException as exc2:  # noqa: BLE001
                    self.loud(f"teardown itself stopped ({type(exc2).__name__}); finish it with "
                              f"`launch_scaling.py teardown --launch-id {self.launch_id}`. "
                              f"Possibly still up: {'; '.join(self.still_up()) or 'see status'}")
            elif self.st.get("phase") == "running":
                try:
                    self._restore_autodown()
                except BaseException as exc2:  # noqa: BLE001
                    self.log(f"could not restore autodown ({type(exc2).__name__})")
                self.loud(f"launcher {kind} while the run is going; NO ONE IS WATCHING these "
                          f"clusters now: {'; '.join(self.still_up()) or '(none listed)'}. "
                          f"Re-attach with `launch_scaling.py watch --launch-id {self.launch_id}` "
                          f"or tear down with `launch_scaling.py teardown --launch-id "
                          f"{self.launch_id}`")
            else:
                self.loud(f"launcher {kind} during '{self.st.get('phase')}'; finish with "
                          f"`launch_scaling.py teardown --launch-id {self.launch_id}`")
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
        finally:
            for sig, h in old.items():
                signal.signal(sig, h)


# ---------------------------------------------------------------------------------------------
# ledger lines for benchmarks/COST_LEDGER.md (printed, never written)
# ---------------------------------------------------------------------------------------------
def ledger_start_lines(st: dict, r: str, price: float) -> list[str]:
    x = st["ranks"][r]
    ins = x.get("instances") or []
    ids = ", ".join(f"`{i['id']}`" for i in ins) or "`<instance id>`"
    az = ", ".join(sorted({i['az'] for i in ins if i.get("az")})) or "<az>"
    start = min((i["launch_unix"] for i in ins), default=x["up_unix"])
    return [f"ledger: | scaling-n{st['n']}-r{int(r):02d} ({ids}, {az}) | g5.8xlarge | strong "
            f"scaling N={st['n']} incremental rank {r}, launch {st['launch_id']}; OPEN | "
            f"{utc(start)[11:]} | | | | | |"
            + ("" if ins else "  (start = when sky launch returned; EC2 lookup gave nothing)")]


def ledger_end_lines(st: dict, r: str, price: float) -> list[str]:
    x = st["ranks"][r]
    ins = x.get("instances") or []
    start = min((i["launch_unix"] for i in ins), default=x.get("up_unix"))
    end = x.get("down_unix")
    if start is None or end is None:
        return []
    h = (end - start) / 3600
    return [f"ledger: rank {r} ({x['cluster']}): start {utc(start)} end {utc(end)} UTC "
            f"(end = confirmed gone, or the teardown), {h:.2f} h, ~${h * price:.2f}"]


def status_lines(st: dict, recs: dict | None, reqs: dict, done: set[str] | None) -> list[str]:
    """`launch_scaling.py status`: one line per rank."""
    out = [f"launch {st['launch_id']}: N={st['n']}, phase {st['phase']}, first up "
           f"{utc(st.get('first_up_unix'))}, assembled {utc(st.get('assembled_unix'))}"
           + (f", teardown: {st['teardown']['why']}" if st.get("teardown") else "")]
    for r, x in sorted(st["ranks"].items(), key=lambda kv: int(kv[0])):
        sky_st = "?" if recs is None else (recs.get(x["cluster"]) or {}).get("status", "absent")
        nreq = len(reqs.get(x["cluster"]) or [])
        d = "?" if done is None else ("yes" if r in done else "no")
        out.append(f"  rank {int(r):>2} {x['cluster']}: launcher {x['status']}, sky {sky_st}, "
                   f"{nreq} active request(s), attempts {x['attempts']}, up {utc(x['up_unix'])}, "
                   f"done marker {d}")
    return out
