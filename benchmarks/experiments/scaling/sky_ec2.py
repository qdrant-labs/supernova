"""SkyPilot and EC2 helpers for the strong-scaling SSH pool (pool.py): thin wrappers over the
`sky` CLI and boto3 (tests replace them), the API server's credential check, and the G/VT vCPU
quota check. Generic cloud plumbing, kept apart from pool.py's own logic (slots, runs, the
backstop) and from launch_scaling.py's job scripts.
"""

from __future__ import annotations

import json
import os
import re
import subprocess

# the gang launch's cluster names (launch_scaling.py: bench-novabf-scaling-n<N>)
GANG_RE = re.compile(r"bench-novabf-scaling-n(\d+)")
ACTIVE = ("PENDING", "WAITING", "RUNNING")
# requests on our clusters that a teardown cancels (never a `down` in flight)
CANCEL_REQUESTS = ("launch", "exec", "start")
# requests that a restart of the API server would break
BUSY_REQUESTS = CANCEL_REQUESTS + ("down", "stop")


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


class Sky:
    """The `sky` CLI: status without refresh, api status / cancel / stop and down (all short
    requests on the API server)."""

    def __init__(self, exe: str = "sky", run=subprocess.run):
        self.exe, self._run = exe, run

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

    def api_stop(self) -> int:
        return self._call(["api", "stop"]).returncode


class Ec2:
    """EC2 lookups with boto3 and the shell's credentials (read only, except terminate). Each
    instance carries every tag and the state transition reason (when it was terminated)."""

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
                                "reason": i.get("StateTransitionReason") or "",
                                "tags": tags,
                                "cluster": tags.get("skypilot-cluster-name"),
                                "vcpus": cpu.get("CoreCount", 0) * cpu.get("ThreadsPerCore", 1)})
        return out

    def g_vcpus_in_use(self) -> int:
        """vCPUs of running G and VT instances: what the on-demand G/VT quota counts."""
        ins = self.instances([{"Name": "instance-type", "Values": ["g*", "vt*"]},
                              {"Name": "instance-state-name", "Values": ["pending", "running"]}])
        return sum(i["vcpus"] for i in ins)

    def terminate(self, ids: list[str]) -> None:
        if ids:
            self._client().terminate_instances(InstanceIds=ids)

    def can_terminate(self, iid: str) -> tuple[bool | None, str]:
        """Whether these credentials may terminate the instance, by a dry run (True / False,
        or None: no clear answer)."""
        from botocore.exceptions import ClientError
        try:
            self._client().terminate_instances(InstanceIds=[iid], DryRun=True)
        except ClientError as exc:
            code = (exc.response.get("Error") or {}).get("Code", "")
            if code == "DryRunOperation":
                return True, code
            if code in ("UnauthorizedOperation", "AuthFailure", "ExpiredToken",
                        "RequestExpired", "InvalidClientTokenId"):
                return False, f"{code}: {exc}"
            return None, f"{code}: {exc}"
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        return None, "the dry run returned without an answer"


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


# ---------------------------------------------------------------------------------------------
# quota
# ---------------------------------------------------------------------------------------------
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
        m = GANG_RE.fullmatch(name)
        tot += (int(m.group(1)) if m else 1) * vcpus_per_node
    return tot


def quota_problem(n: int, quota: int, in_use: int, pending: int,
                  vcpus_per_node: int) -> str | None:
    need = n * vcpus_per_node
    if in_use + pending + need > quota:
        return (f"G/VT vCPU quota {quota}: {in_use} in use (EC2) + {pending} for launches still "
                f"waiting + {need} for this launch = {in_use + pending + need}")
    return None


def check_quota(n: int, a, sky, ec2, vcpus_per_node: int) -> str | None:
    """Best effort: G/VT vCPUs in use (EC2) + launches still waiting (the API server's
    requests) + n new nodes must fit --vcpu-quota. Returns a refusal, or None. A failed lookup
    is printed, not fatal."""
    try:
        in_use = ec2.g_vcpus_in_use()
    except Exception as exc:  # noqa: BLE001
        print(f"  quota: EC2 lookup failed ({type(exc).__name__}: {exc}); not checked")
        return None
    reqs = sky.requests() or []
    recs = sky.clusters() or {}
    up = {k for k, v in recs.items() if v.get("status") == "UP"}
    pending = pending_launch_vcpus(reqs, up, vcpus_per_node)
    print(f"  quota: {in_use} G/VT vCPUs in use, {pending} for launches still waiting, "
          f"{n * vcpus_per_node} for this one; quota {a.vcpu_quota}")
    return quota_problem(n, a.vcpu_quota, in_use, pending, vcpus_per_node)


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


def check_api_server(a, sky, envs=None) -> str | None:
    """The API server provisions and takes clusters down with the credentials it was started
    with, not this shell's. Refuse unless they are the same credentials (or no server runs
    yet: the next sky command starts one from this shell). With --restart-api-server, stop a
    server holding other credentials first, but never while requests are in flight."""
    envs = api_server_envs() if envs is None else envs
    v = server_creds_verdict(envs, os.environ)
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
    busy = busy_requests(reqs)
    if busy:
        return (f"the API server {why}, but it is busy ({len(busy)} launch/exec/down request(s) "
                f"in flight): not restarting it")
    print(f"  API server {why}: `sky api stop` (the next sky command starts it from this shell)")
    sky.api_stop()
    return None
