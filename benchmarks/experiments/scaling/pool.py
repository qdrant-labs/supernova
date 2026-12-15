#!/usr/bin/env python3
"""Reusable SSH node pool for strong-scaling experiments.

Provisions single-node g5.8xlarge clusters, reuses them across distributed
runs, and terminates them afterward. Requires active supervision:
nodes have no autostop, only a local deadline backstop.

Run from benchmarks/.

Commands:
    up        Provision nodes, retry capacity failures, and start the backstop.
    run       Stage code and launch distributed rank jobs over SSH.
    status    Report node status, search progress, and projected completion.
    creds     Refresh node and backstop credentials.
    cancel    Stop the current run without terminating nodes.
    down      Terminate all pool instances and verify cleanup.
    stray     Report remaining instances and incomplete cleanup.
    deadline  Backstop process that terminates the pool at its deadline.

Credentials are transferred securely over SSH into a restricted file,
never through command lines or logs. Running jobs retain their initial
credentials; refresh credentials before starting each run as needed.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import launch_scaling as ls  # noqa: E402
import scaling_common as sc  # noqa: E402
import sky_ec2 as se  # noqa: E402

PREFIX = "bench-novabf-pool"
POOL_ID_RE = re.compile(r"[0-9a-f]{6}")
NAME_RE = re.compile(rf"{PREFIX}-r(\d{{2}})-([0-9a-f]{{6}})")
STATE = "pool.json"
UP_LOCK, UP_PID = "up.lock", "up.pid"   # held / written by a running `up`
RUN_LOCK = "run.lock"
STOP = "STOP"            # aborts `up`'s retries (and is written by `down` and the deadline)
DOWN = "DOWN"            # written by `down`: the backstop exits
NOT_CLEAN = "NOT_CLEAN"  # written by the backstop when it could not confirm the pool gone
QUICK_SKY_S = 30         # timeout of the sweeps' API server calls (status, cancel)
DUMMY_INSTANCE = "i-0123456789abcdef0"   # a dry-run terminate target when the pool has none
CREDS_FILE = ".scaling_creds.env"   # in the node's home directory
PREWARM_MARK = ".pool_prewarm_done"
REMOTE_POOL = "pool"     # per-launch job scripts, logs and pids: ~/pool/<launch id>/
CRED_VARS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")
# N=1 search time of the 1008-file corpus (the study's reference for speedups)
N1_SEARCH_S = 4932.63
N1_FILES = 1008
DISK_GB = 200
DEFAULT_DEADLINE_H = 8.0  # `up`'s backstop deadline, hours from now
CREDS_MARGIN_S = 15 * 60   # the backstop acts this long before its credentials expire
DISK_PER_GB_H = 0.000110
INSTANCE_TYPE = "g5.8xlarge"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "LogLevel=ERROR",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
LIVE_STATES = ["pending", "running", "stopping", "stopped"]
ALL_STATES = LIVE_STATES + ["shutting-down", "terminated"]
TAG_KEYS = ("skypilot-cluster-name", "ray-cluster-name")


def utc(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str | None) -> float | None:
    t = ls.parse_expiry(s)
    return t.timestamp() if t else None


# ---------------------------------------------------------------------------------------------
# names and places
# ---------------------------------------------------------------------------------------------
def cluster_name(pool: str, slot: int) -> str:
    return f"{PREFIX}-r{slot:02d}-{pool}"


def is_pool_cluster(name: str, pool: str) -> bool:
    """A SkyPilot cluster name, or the name on the cloud (the name plus `-<user hash>`), of
    one of this pool's clusters."""
    m = re.fullmatch(rf"({PREFIX}-r\d{{2}}-{re.escape(pool)})(-[0-9a-z]+)?", name or "")
    return bool(m)


def pool_root() -> str:
    return os.path.join(ls.RESULTS, "pool")


def pool_dir(pool: str) -> str:
    if not POOL_ID_RE.fullmatch(pool or ""):
        raise ValueError(f"pool {pool!r}: not 6 hex")
    return os.path.join(pool_root(), pool)


def resolve_pool(a) -> str | None:
    """--pool, else the one pool on this machine that is not down."""
    if a.pool:
        return a.pool
    live = []
    for p in sorted(os.listdir(pool_root())) if os.path.isdir(pool_root()) else []:
        f = os.path.join(pool_root(), p, STATE)
        if os.path.isfile(f) and not json.load(open(f)).get("down_utc"):
            live.append(p)
    if len(live) == 1:
        return live[0]
    print(f"pool: pass --pool ({'pools not down: ' + ', '.join(live) if live else 'no pool'})",
          file=sys.stderr)
    return None


# ---------------------------------------------------------------------------------------------
# the outside world (tests replace it)
# ---------------------------------------------------------------------------------------------
def _run(argv: list[str], input: str | None = None, timeout: float | None = None,
         log_path: str | None = None, stop=None) -> subprocess.CompletedProcess:
    """One command. stdin is `input` (credentials travel only this way) or nothing; output is
    captured, or appended to log_path. A timeout or a missing program is a failed result.

    stop (a callable): the command runs in its own session, so a terminal's Ctrl-C does not
    reach it, and is polled; once stop() is true the command's process group is ended and the
    result is exit 130. The caller then decides what to clean up (`up` cancels the request)."""
    if stop is not None:
        return _run_stoppable(argv, timeout, log_path, stop)
    kw = {"input": input} if input is not None else {"stdin": subprocess.DEVNULL}
    try:
        if log_path:
            with open(log_path, "a") as f:
                return subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, text=True,
                                      timeout=timeout, **kw)
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, **kw)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 124, "", f"timed out after {timeout} s")
    except OSError as exc:
        return subprocess.CompletedProcess(argv, 127, "", f"{type(exc).__name__}: {exc}")


def _end_group(p) -> None:
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except OSError:
        return
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def _run_stoppable(argv, timeout, log_path, stop) -> subprocess.CompletedProcess:
    import tempfile
    out = open(log_path, "a") if log_path else tempfile.TemporaryFile("w+")
    try:
        try:
            p = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, text=True, start_new_session=True)
        except OSError as exc:
            return subprocess.CompletedProcess(argv, 127, "", f"{type(exc).__name__}: {exc}")
        t_end = time.monotonic() + timeout if timeout else None
        while True:
            rc = p.poll()
            if rc is not None:
                break
            if stop():
                _end_group(p)
                rc = 130
                break
            if t_end is not None and time.monotonic() > t_end:
                _end_group(p)
                rc = 124
                break
            time.sleep(0.5)
        text = ""
        if not log_path:
            out.seek(0)
            text = out.read()
        return subprocess.CompletedProcess(argv, rc, text, "")
    finally:
        out.close()


class Deps:
    """Everything that leaves this process: commands (ssh, rsync, sky), EC2, the clock,
    detached processes and the API server check."""

    def __init__(self, run=_run, ec2=None, sleep=time.sleep, now=time.time,
                 popen=subprocess.Popen, api_check=None, region: str = "us-east-1",
                 parallel: int = 20):
        self.run, self.sleep, self.now, self.popen = run, sleep, now, popen
        self.ec2 = ec2 if ec2 is not None else se.Ec2(region)
        self.api_check = api_check or se.check_api_server
        self.parallel = parallel
        # se.Sky's calls go through the same runner
        self.sky = se.Sky(run=lambda argv, **kw: self.run(argv, timeout=kw.get("timeout")))
        # for the sweeps: an API server that hangs must not hold up the next EC2 look
        self.sky_quick = se.Sky(run=lambda argv, **kw: self.run(
            argv, timeout=min(kw.get("timeout") or QUICK_SKY_S, QUICK_SKY_S)))

    def ssh(self, host: str, cmd: str, input: str | None = None,
            timeout: float = 120) -> subprocess.CompletedProcess:
        return self.run(["ssh", *SSH_OPTS, host, cmd], input=input, timeout=timeout)

    def pmap(self, fn, items):
        """fn over items, at most self.parallel at once, results in order."""
        items = list(items)
        if not items:
            return []
        with ThreadPoolExecutor(max(1, min(self.parallel, len(items)))) as ex:
            return list(ex.map(fn, items))


# ---------------------------------------------------------------------------------------------
# pool.json
# ---------------------------------------------------------------------------------------------
_LOCK = threading.Lock()


@contextlib.contextmanager
def _file_lock(path: str):
    import fcntl
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with _LOCK, open(path + ".lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def load_state(pool: str) -> dict:
    p = os.path.join(pool_dir(pool), STATE)
    if not os.path.isfile(p):
        return {"pool": pool, "nodes": {}, "runs": []}
    with open(p) as f:
        return json.load(f)


@contextlib.contextmanager
def edit_state(pool: str):
    """pool.json, read-modify-write under a lock (threads of `up` and other commands)."""
    p = os.path.join(pool_dir(pool), STATE)
    with _file_lock(p):
        st = load_state(pool)
        yield st
        with open(p + ".part", "w") as f:
            json.dump(st, f, indent=1)
        os.replace(p + ".part", p)


def update_node(pool: str, slot: int, **kw) -> dict:
    with edit_state(pool) as st:
        nd = st["nodes"].setdefault(str(slot), {"slot": slot,
                                                "cluster": cluster_name(pool, slot)})
        nd.update(kw)
        return dict(nd)


def up_nodes(st: dict) -> list[dict]:
    return sorted((x for x in st["nodes"].values() if x.get("state") == "UP"),
                  key=lambda x: x["slot"])


# ---------------------------------------------------------------------------------------------
# EC2: this pool's instances, by tag
# ---------------------------------------------------------------------------------------------
def pool_tag_filters(pool: str) -> list[list[dict]]:
    """One filter set per tag SkyPilot names the cluster with (the name, or the name plus
    `-<user hash>` on the cloud)."""
    vals = [f"{PREFIX}-r*-{pool}", f"{PREFIX}-r*-{pool}-*"]
    return [[{"Name": f"tag:{k}", "Values": vals}] for k in TAG_KEYS]


def pool_instances(ec2, pool: str, states: list[str]) -> list[dict]:
    """This pool's instances in these states: matched by tag in EC2, then checked again here
    against the exact name pattern, so nothing else is ever touched."""
    out = {}
    for f in pool_tag_filters(pool):
        for i in ec2.instances(f + [{"Name": "instance-state-name", "Values": list(states)}]):
            tags = i.get("tags") or {"skypilot-cluster-name": i.get("cluster") or ""}
            if any(is_pool_cluster(tags.get(k, ""), pool) for k in TAG_KEYS):
                out[i["id"]] = i
    return list(out.values())


def cluster_of(i: dict, pool: str) -> str | None:
    """The SkyPilot cluster name of one of this pool's instances."""
    tags = i.get("tags") or {"skypilot-cluster-name": i.get("cluster") or ""}
    for k in TAG_KEYS:
        m = re.match(rf"{PREFIX}-r\d{{2}}-{re.escape(pool)}", tags.get(k, ""))
        if m:
            return m.group(0)
    return None


_REASON_RE = re.compile(r"\((\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) GMT\)")


def ended_unix(i: dict) -> float | None:
    """When a terminated / shutting-down instance was told to stop, from EC2's state
    transition reason ("User initiated (2026-12-15 01:51:42 GMT)")."""
    m = _REASON_RE.search(i.get("reason") or "")
    if not m:
        return None
    return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=dt.timezone.utc).timestamp()


# ---------------------------------------------------------------------------------------------
# the cost ledger
# ---------------------------------------------------------------------------------------------
LEDGER = os.path.join(sc.CB, "COST_LEDGER.md")
LEDGER_HEAD = ("| instance | type | purpose | start (UTC) | end (UTC) | hours | compute | disk | "
               "total |\n|---|---|---|---|---|---|---|---|---|")


def ledger_row(pool: str, slot: int, iid: str, az: str, start_unix: float,
               deadline_unix: float | None, note: str = "") -> str:
    dl = f"; backstop deadline {utc(deadline_unix)}" if deadline_unix else ""
    r = f"r{slot:02d}" if slot >= 0 else "r??"
    return (f"| scaling-pool-{pool}-{r} (`{iid}`, {az}) | {INSTANCE_TYPE} | strong "
            f"scaling SSH pool {pool} node {r} (attended, no autostop{dl}{note}); OPEN | "
            f"{time.strftime('%H:%M:%S', time.gmtime(start_unix))} | | | | | |")


def ledger_add(path: str, rows: list[tuple[str, str]], day: str, title: str) -> list[str]:
    """Add rows ((instance id, row)) to the day's section (`## <day>...`), or a new section at
    the end; a row whose instance id is in the ledger already is skipped. Returns the ids
    added."""
    with _file_lock(path):
        lines = open(path).read().split("\n") if os.path.isfile(path) else ["# AWS cost ledger", ""]
        text = "\n".join(lines)
        new = [(iid, r) for iid, r in rows if f"`{iid}`" not in text]
        if not new:
            return []
        head = next((i for i, ln in enumerate(lines) if ln.startswith(f"## {day}")), None)
        if head is None:
            while lines and not lines[-1].strip():
                lines.pop()
            lines += ["", f"## {day} ({title})", "", *LEDGER_HEAD.split("\n"),
                      *[r for _, r in new], ""]
        else:
            end = next((i for i in range(head + 1, len(lines)) if lines[i].startswith("## ")),
                       len(lines))
            last = max((i for i in range(head + 1, end) if lines[i].startswith("|")),
                       default=None)
            if last is None:
                lines[head + 1:head + 1] = ["", *LEDGER_HEAD.split("\n"), *[r for _, r in new]]
            else:
                lines[last + 1:last + 1] = [r for _, r in new]
        with open(path + ".part", "w") as f:
            f.write("\n".join(lines))
        os.replace(path + ".part", path)
        return [iid for iid, _ in new]


def ledger_close(path: str, iid: str, start_unix: float, end_unix: float) -> bool:
    """Fill in one OPEN row's end, hours and cost and mark it CLOSED. False when there is no
    open row for the instance."""
    with _file_lock(path):
        if not os.path.isfile(path):
            return False
        lines = open(path).read().split("\n")
        for i, ln in enumerate(lines):
            if f"`{iid}`" not in ln or "OPEN" not in ln or not ln.startswith("|"):
                continue
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) != 9:
                return False
            h = max(0.0, (end_unix - start_unix) / 3600)
            comp = h * sc.PRICE_PER_HOUR
            disk = h * DISK_GB * DISK_PER_GB_H
            end = time.strftime("%H:%M:%S", time.gmtime(end_unix))
            if time.gmtime(end_unix)[:3] != time.gmtime(start_unix)[:3]:
                end += time.strftime(" (%m-%d)", time.gmtime(end_unix))
            cells[2] = cells[2].replace("; OPEN", "; CLOSED")
            cells[4:9] = [end, f"{h:.2f}", f"${comp:.2f}", f"~${disk:.2f}",
                          f"~${comp + disk:.2f}"]
            lines[i] = "| " + " | ".join(cells) + " |"
            with open(path + ".part", "w") as f:
                f.write("\n".join(lines))
            os.replace(path + ".part", path)
            return True
        return False


# ---------------------------------------------------------------------------------------------
# the backstop
# ---------------------------------------------------------------------------------------------
def _pid_is_backstop(pid: int | None, pool: str) -> bool:
    """True when pid is alive and is this pool's deadline process (never signal anything else,
    e.g. a reused pid)."""
    if not pid:
        return False
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()
    except OSError:
        return False
    return "pool.py" in cmd and " deadline " in f" {cmd} " and pool in cmd


def fire_time(at_unix: float, creds_expire: str | None) -> float:
    """When the backstop acts: its deadline, or earlier while its credentials still work
    (CREDS_MARGIN_S before they expire): terminating early is better than never."""
    exp = parse_utc(creds_expire)
    return min(at_unix, exp - CREDS_MARGIN_S) if exp else at_unix


def backstop_note(at_unix: float, creds_expire: str | None) -> str:
    f = fire_time(at_unix, creds_expire)
    if f < at_unix:
        return (f"backstop fires at {utc(f)}, BEFORE its deadline {utc(at_unix)}: its "
                f"credentials expire {creds_expire}. Refresh them and run `pool.py creds` to "
                f"move it back")
    return f"backstop fires at {utc(f)} (its deadline)"


def start_backstop(pool: str, at_unix: float, creds_expire: str | None, deps: Deps) -> int:
    """Start the detached deadline process with this shell's environment (its credentials
    are the ones it terminates with). Any running backstop of the pool is stopped first."""
    stop_backstop(pool)
    pdir = pool_dir(pool)
    argv = [sys.executable, os.path.abspath(__file__), "deadline", "--pool", pool,
            "--at", utc(at_unix)]
    if creds_expire:
        argv += ["--creds-expire", creds_expire]
    log = open(os.path.join(pdir, "deadline.log"), "a")
    try:
        p = deps.popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                       start_new_session=True, cwd=sc.CB)
    finally:
        log.close()
    with edit_state(pool) as st:
        st.update(backstop_pid=p.pid, deadline_utc=utc(at_unix),
                  backstop_creds_expire=creds_expire,
                  backstop_fires_utc=utc(fire_time(at_unix, creds_expire)))
    return p.pid


def stop_backstop(pool: str) -> bool:
    pid = load_state(pool).get("backstop_pid")
    if not _pid_is_backstop(pid, pool):
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    return True


def record_terminated(pool: str, ids: list[str], by: str, when: float) -> None:
    """pool.json keeps when each instance was told to terminate: EC2 forgets terminated
    instances after a while, and `down` closes ledger rows from this then."""
    if not ids:
        return
    with edit_state(pool) as st:
        t = st.setdefault("terminated", {})
        for i in ids:
            t.setdefault(i, {"unix": when, "by": by})


def record_instances(pool: str, ins: list[dict], by: str, now: float) -> None:
    """pool.json keeps every pool instance EC2 showed (launch time, AZ, cluster) and when each
    one ended, whoever ended it (a sweep's EC2 terminate, `sky down`, an attempt's clean up):
    `down` closes ledger rows from this once EC2 has forgotten the instances."""
    if not ins:
        return
    with edit_state(pool) as st:
        seen, term = st.setdefault("seen", {}), st.setdefault("terminated", {})
        for i in ins:
            seen.setdefault(i["id"], {"launch_unix": i.get("launch_unix"), "az": i.get("az"),
                                      "cluster": cluster_of(i, pool)})
            if i.get("state") in ("shutting-down", "terminated"):
                term.setdefault(i["id"], {"unix": ended_unix(i) or now, "by": by})


def look_and_record(pool: str, deps: Deps, by: str, name: str | None = None) -> None:
    """record_instances from a fresh EC2 look (only `name`'s instances when given); a failed
    look is skipped (the next one records them)."""
    try:
        ins = pool_instances(deps.ec2, pool, ALL_STATES)
    except Exception:  # noqa: BLE001
        return
    if name:
        ins = [i for i in ins if (cluster_of(i, pool) or "").startswith(name)]
    record_instances(pool, ins, by, deps.now())


def pool_requests(pool: str, deps: Deps, sky=None) -> list[dict] | None:
    """The API server's active launch / exec / start requests on this pool's clusters (None:
    could not ask)."""
    reqs = (sky or deps.sky).requests()
    if reqs is None:
        return None
    return [r for r in reqs if is_pool_cluster(r.get("cluster_name") or "", pool)
            and str(r.get("name", "")).rsplit(".", 1)[-1] in se.CANCEL_REQUESTS]


def sweep_pool(pool: str, deps: Deps, log, by: str, grace_s: float, max_s: float,
               sky_down_s: float = 1800) -> list[str]:
    """Take the whole pool away and confirm it. Each look: EC2 first (terminate every live
    pool instance by tag with this process's own credentials, with no API server in the way),
    then cancel the pool's in-flight requests (short timeouts), then `sky down` the clusters
    SkyPilot still lists (its records). Looks repeat grace_s apart until one finds nothing
    live and nothing in flight; once max_s has passed, one final look decides. Every look
    records the pool's instances in pool.json. Returns what is left (empty: clean); requests
    that cannot be listed count as left."""
    t_end = deps.now() + max_s
    final = False
    while True:
        left = []
        try:
            every = pool_instances(deps.ec2, pool, ALL_STATES)
        except Exception as exc:  # noqa: BLE001  never confirmed clean without EC2
            log(f"WARNING: EC2 lookup failed: {type(exc).__name__}: {exc}")
            left.append("EC2 lookup failed")
            every = []
        record_instances(pool, every, by, deps.now())
        live = [i for i in every if i["state"] in LIVE_STATES]
        if live:
            ids = sorted(i["id"] for i in live)
            log(f"terminating {len(ids)} live instance(s) through EC2: {', '.join(ids)}")
            try:
                deps.ec2.terminate(ids)
                record_terminated(pool, ids, by, deps.now())
            except Exception as exc:  # noqa: BLE001
                # one call is all or nothing: one bad id must not keep the others billing
                log(f"WARNING: EC2 terminate failed: {type(exc).__name__}: {exc}; one at a "
                    f"time instead")
                for iid in ids:
                    try:
                        deps.ec2.terminate([iid])
                        record_terminated(pool, [iid], by, deps.now())
                    except Exception as exc1:  # noqa: BLE001
                        log(f"WARNING: EC2 terminate {iid} failed: {type(exc1).__name__}: "
                            f"{exc1}")
            left.append("live: " + ", ".join(f"{i['id']} ({i['state']})" for i in live))
        reqs = pool_requests(pool, deps, deps.sky_quick)
        if reqs is None:
            log("WARNING: cannot list the API server's requests: a launch may still be "
                "provisioning")
            left.append("requests unknown (the API server did not answer)")
        elif reqs:
            ids = [r["request_id"] for r in reqs if r.get("request_id")]
            log(f"cancelling {len(ids)} in-flight request(s)")
            deps.sky_quick.cancel(ids)
            left.append(f"{len(reqs)} request(s) in flight")
        recs = deps.sky_quick.clusters()
        listed = sorted(nm for nm in (recs or {}) if is_pool_cluster(nm, pool))
        if listed:
            p = deps.run(["sky", "down", "-y", *listed], timeout=sky_down_s)
            # a failed down is only logged: EC2 is what decides whether anything is left
            log(f"sky down {len(listed)} cluster(s): exit {p.returncode}")
        if not left:
            return []
        if final:
            return left
        final = deps.now() >= t_end
        deps.sleep(grace_s)


def cmd_deadline(a, deps: Deps) -> int:
    pool = a.pool
    pdir = pool_dir(pool)
    at = parse_utc(a.at)
    cexp = a.creds_expire or os.environ.get("AWS_CREDENTIAL_EXPIRATION")
    exp = parse_utc(cexp)
    fire = fire_time(at, cexp)

    def log(msg):
        print(f"[{utc(deps.now())}] deadline {pool}: {msg}", flush=True)

    log(f"armed for {utc(at)}" + (f"; credentials expire {utc(exp)}" if exp else
                                  "; credential expiry unknown"))
    if fire < at:
        log(f"WARNING: the credentials expire before the deadline: firing at {utc(fire)} "
            f"instead, while they still work. Refresh them and run `pool.py creds` to move it")
    warned = False
    while True:
        now = deps.now()
        if os.path.exists(os.path.join(pdir, DOWN)):
            log("the pool was taken down (`down` confirmed it): backstop exits")
            return 0
        if exp and not warned and now >= exp - 30 * 60:
            log(f"WARNING: the credentials expire at {utc(exp)} (in "
                f"{max(0, exp - now) / 60:.0f} min): this backstop fires before then. Refresh "
                f"them and run `pool.py creds`")
            warned = True
        if now >= fire:
            break
        deps.sleep(max(1.0, min(30.0, fire - now)))
    log(f"FIRING ({'deadline' if fire >= at else 'credentials about to expire'}): stopping "
        f"retries, terminating every pool instance, cancelling requests, sky down")
    with open(os.path.join(pdir, STOP), "w") as f:
        f.write(f"deadline {utc(deps.now())}\n")
    # keep at it while the credentials work (sweep_min when their expiry is unknown)
    max_s = max(exp - deps.now(), 0.0) if exp else a.sweep_min * 60
    left = sweep_pool(pool, deps, log, "deadline", a.sweep_grace_s, max_s, sky_down_s=300)
    if left:
        msg = (f"pool {pool} NOT CLEAN at {utc(deps.now())}: {'; '.join(left)}. Check EC2 by "
               f"hand NOW")
        log("!" * 60)
        log(msg)
        log("!" * 60)
        with open(os.path.join(pdir, NOT_CLEAN), "w") as f:
            f.write(msg + "\n")
        alert(deps, f"scaling pool {pool}: backstop NOT CLEAN", msg)
        return 1
    log("clean: no request in flight, no live pool instance")
    return 0


def alert(deps: Deps, title: str, body: str) -> None:
    """A desktop notification, best effort (nothing when notify-send is missing)."""
    try:
        deps.run(["notify-send", "-u", "critical", title, body], timeout=10)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------------------------
# up
# ---------------------------------------------------------------------------------------------
def node_yaml() -> str:
    """The pool's SkyPilot task: env/node.yaml's resources (on-demand g5.8xlarge, the paper
    image) and a job that only prewarms the paper env's shared libraries (the volume restores
    lazily from the image snapshot) and marks it done. No secrets: the job reads nothing."""
    import yaml

    from bench import launch as bl
    node = bl.load_node()
    run = ("E=$HOME/miniforge3/envs/paper\n"
           "t0=$(date +%s)\n"
           'find "$E" -type f -name "*.so*" -print0 | xargs -0 -n 32 -P 32 cat > /dev/null\n'
           f'echo "pool prewarm $(( $(date +%s) - t0 ))s" | tee ~/{PREWARM_MARK}\n')
    t = {"name": "novabf-scaling-pool-node", "num_nodes": 1, "resources": node["resources"],
         "run": run}

    class _D(yaml.SafeDumper):
        pass
    _D.add_representer(str, lambda d, s: d.represent_scalar(
        "tag:yaml.org,2002:str", s, style="|" if "\n" in s else None))
    return ("# generated by experiments/scaling/pool.py from env/node.yaml: a pool node, its "
            "job only prewarms\n" + yaml.dump(t, Dumper=_D, sort_keys=False))


def launch_command(name: str, yaml_path: str) -> list[str]:
    """No -i / --down: a pool node has no autostop (the backstop and `down` end it)."""
    return ["sky", "launch", "-d", "-y", "-c", name, yaml_path]


def creds_problems(a) -> list[str]:
    out = [f"{v} is not set" for v in CRED_VARS if not os.environ.get(v)]
    if ls.creds_left_h(a) is None:
        out.append("credential expiry unknown: pass --creds-expire or set "
                   "AWS_CREDENTIAL_EXPIRATION")
    return out


@contextlib.contextmanager
def exclusive(pool: str, lock_name: str, pid_name: str | None = None):
    """A per-pool lock file held for the duration (yields False when another process holds
    it): one `up` at a time (`down` waits for it), one `run` at a time."""
    import fcntl
    pdir = pool_dir(pool)
    os.makedirs(pdir, exist_ok=True)
    with open(os.path.join(pdir, lock_name), "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            if pid_name:
                with open(os.path.join(pdir, pid_name), "w") as g:
                    g.write(f"{os.getpid()}\n")
            yield True
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def up_running(pool: str) -> bool:
    import fcntl
    p = os.path.join(pool_dir(pool), UP_LOCK)
    if not os.path.exists(p):
        return False
    with open(p, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
        return False


def cmd_up(a, deps: Deps) -> int:
    pool = a.pool or secrets.token_hex(3)
    pdir = pool_dir(pool)
    if os.path.exists(os.path.join(pdir, STOP)) or os.path.exists(os.path.join(pdir, DOWN)):
        print(f"up: {pdir} has a STOP / DOWN file: this pool was stopped; use a new --pool (or "
              f"delete STOP to resume its retries)", file=sys.stderr)
        return 2
    probs = creds_problems(a)
    names = [cluster_name(pool, s) for s in range(a.nodes)]
    st = load_state(pool)
    todo = [s for s in range(a.nodes) if (st["nodes"].get(str(s)) or {}).get("state") != "UP"]
    explicit = a.deadline is not None or a.deadline_h is not None
    live_backstop = _pid_is_backstop(st.get("backstop_pid"), pool)
    restart = live_backstop and explicit
    if live_backstop and not explicit:
        # a resumed `up`: the running backstop's deadline and credentials are what count
        at = parse_utc(st.get("deadline_utc"))
        creds_exp = st.get("backstop_creds_expire")
        print(f"  the pool's backstop is running (pid {st.get('backstop_pid')}): keeping its "
              f"deadline (--deadline / --deadline-h restart it with a new one)")
    else:
        at = (parse_utc(a.deadline) if a.deadline else
              deps.now() + (DEFAULT_DEADLINE_H if a.deadline_h is None else a.deadline_h) * 3600)
        creds_exp = a.creds_expire or os.environ.get("AWS_CREDENTIAL_EXPIRATION")
    if at <= deps.now():
        probs.append(f"the deadline {utc(at)} is in the past")
    elif fire_time(at, creds_exp) - deps.now() < a.min_backstop_h * 3600:
        probs.append(f"the backstop would fire at {utc(fire_time(at, creds_exp))}, under "
                     f"{a.min_backstop_h:g} h from now (deadline or credentials too soon)")
    print(f"pool {pool}: {a.nodes} x 1-node {INSTANCE_TYPE} ({names[0]} .. {names[-1]}), "
          f"{len(todo)} to launch; records {pdir}")
    print(f"  backstop deadline {utc(at)} (terminates every pool instance); "
          f"{backstop_note(at, creds_exp)}")
    print(f"  retries every {a.retry_wait_s:g} s until {a.cutoff_min:g} min from now; Ctrl-C or "
          f"the STOP file {pdir}/{STOP} stops them")
    if a.dry_run:
        print(f"--- {pdir}/node.yaml\n{node_yaml()}")
        for s in todo:
            print("  " + shlex.join(launch_command(cluster_name(pool, s),
                                                   os.path.join(pdir, "node.yaml"))))
        print(f"  backstop: {sys.executable} {os.path.abspath(__file__)} deadline --pool {pool} "
              f"--at {utc(at)}")
        for p in probs:
            print(f"  PROBLEM: {p}")
        return 1 if probs else 0
    if probs:
        for p in probs:
            print(f"up: refused: {p}", file=sys.stderr)
        return 2
    with exclusive(pool, UP_LOCK, UP_PID) as mine:
        if not mine:
            print(f"up: refused: another `up` of pool {pool} is running", file=sys.stderr)
            return 2
        return _up_locked(a, deps, pool, todo, at, creds_exp, restart)


def _up_locked(a, deps: Deps, pool: str, todo: list[int], at: float,
               creds_exp: str | None, restart: bool = False) -> int:
    pdir = pool_dir(pool)
    sp = deps.api_check(a, deps.sky)
    if sp:
        print(f"up: refused: {sp}", file=sys.stderr)
        return 2
    qa = argparse.Namespace(vcpu_quota=a.vcpu_quota)
    qp = (se.check_quota(len(todo), qa, deps.sky, deps.ec2, sc.VCPUS_PER_NODE) if todo
          else None)
    if qp:
        print(f"up: refused: {qp}", file=sys.stderr)
        return 2
    os.makedirs(os.path.join(pdir, "logs"), exist_ok=True)
    with edit_state(pool) as s:
        s.setdefault("created_utc", utc(deps.now()))
        s["region"], s["size"] = a.region, a.nodes
    ypath = os.path.join(pdir, "node.yaml")
    with open(ypath, "w") as f:
        f.write(node_yaml())
    if restart or not _pid_is_backstop(load_state(pool).get("backstop_pid"), pool):
        tp = terminate_problem(pool, deps)
        if tp:
            print(f"up: refused: the backstop needs {tp}", file=sys.stderr)
            return 2
        pid = start_backstop(pool, at, creds_exp, deps)
        print(f"  backstop {'restarted with the new deadline' if restart else 'started'} "
              f"(pid {pid}, log {pdir}/deadline.log)")
    stop_ev = threading.Event()
    stop_file = os.path.join(pdir, STOP)
    first_up = threading.Lock()
    checked = []

    def on_up(slot: int) -> None:
        """The first node that is up: the dry-run terminate again, now on a real instance
        (the start's check may have had only a placeholder). If these credentials cannot
        terminate it, the backstop cannot either: stop launching."""
        with first_up:
            if checked:
                return
            checked.append(slot)
        iid = (load_state(pool)["nodes"].get(str(slot)) or {}).get("instance_id")
        if not iid:
            return
        tp = terminate_problem(pool, deps, iid)
        if tp:
            bar = "!" * 78
            with open(stop_file, "w") as f:
                f.write(f"up: the backstop's credentials cannot terminate {iid}\n")
            print(f"{bar}\nup: STOPPING: the backstop needs {tp}.\nIt cannot terminate this "
                  f"pool. Fix the credentials, then `pool.py down --pool {pool}` (with ones "
                  f"that can terminate)\n{bar}", file=sys.stderr, flush=True)

    def stopped() -> bool:
        return stop_ev.is_set() or os.path.exists(stop_file)

    def on_signal(signum, frame):
        if not stop_ev.is_set():
            stop_ev.set()
            with open(stop_file, "w") as f:
                f.write(f"up stopped by signal {signum} at {utc(time.time())}\n")
            try:   # the terminal may be gone (SIGHUP)
                print(f"\nup: stopping (signal {signum}): ending the attempts, cancelling "
                      f"their requests, downing every slot that is not UP", file=sys.stderr,
                      flush=True)
            except OSError:
                pass
    old = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            # under nohup a hangup is meant to be ignored: keep it so
            if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
                continue
            old[sig] = signal.signal(sig, on_signal)
    try:
        recs = deps.sky.clusters() or {}
        cutoff = deps.now() + a.cutoff_min * 60

        def slot_job(k_s):
            k, s = k_s
            t_go = deps.now() + k * a.stagger_s
            while deps.now() < t_go and not stopped():
                deps.sleep(min(1.0, t_go - deps.now()))
            return launch_slot(pool, s, ypath, recs, cutoff, a, deps, at, stopped, on_up)
        results = deps.pmap(slot_job, list(enumerate(todo)))
        if stopped():
            st = load_state(pool)
            rest = [cluster_name(pool, s) for s in todo
                    if (st["nodes"].get(str(s)) or {}).get("state") != "UP"]
            if rest:
                se.cancel_requests(rest, deps.sky, out=print)
                deps.sky.down(rest)
            n_up = len(up_nodes(load_state(pool)))
            ledger_rows(pool, a, deps, at)
            print(f"up: STOPPED with {n_up} node(s) UP; slots not UP were cancelled and downed. "
                  f"UP nodes keep billing: `pool.py down --pool {pool}` takes everything down",
                  file=sys.stderr)
            return 130
        n_up = len(up_nodes(load_state(pool)))
        print(f"up: {n_up}/{a.nodes} node(s) UP"
              + ("" if all(results) else f"; {results.count(False)} gave up (see {pdir}/logs)"))
        ledger_rows(pool, a, deps, at)
        for ln in unexpected_live(pool, deps):
            print(ln, file=sys.stderr)
        wait_prewarm(pool, a, deps, stopped)
        return 0 if n_up == a.nodes else 1
    finally:
        for sig, h in old.items():
            signal.signal(sig, h)


def launch_slot(pool: str, slot: int, ypath: str, recs: dict, cutoff: float, a,
                deps: Deps, at: float | None = None, stopped=None, on_up=None) -> bool:
    """Bring one cluster up: retry until it is UP, the cutoff passes or a stop (signal, STOP
    file) comes. A failed or stopped attempt cancels its request in the API server and downs
    whatever it left. A node that is up gets its ledger row at once (other slots may retry for
    long)."""
    name = cluster_name(pool, slot)
    pdir = pool_dir(pool)
    log = os.path.join(pdir, "logs", f"sky_r{slot:02d}.log")
    stop_file = os.path.join(pdir, STOP)
    stopped = stopped or (lambda: os.path.exists(stop_file))

    def clean_up():
        # a client that ended early leaves its request provisioning in the API server
        se.cancel_requests([name], deps.sky, out=lambda *_: None)
        deps.sky.down([name])
        look_and_record(pool, deps, "up", name)

    rec = recs.get(name)
    if rec and rec.get("status") == "UP" and not stopped():
        # an earlier `up` got it before it was recorded: it is ours by name
        _mark_up(pool, slot, name, deps)
        ledger_rows(pool, a, deps, at)
        if on_up:
            on_up(slot)
        return True
    if rec:
        deps.sky.down([name])
    attempt = 0
    while True:
        if stopped():
            update_node(pool, slot, state="stopped")
            return False
        if deps.now() > cutoff:
            update_node(pool, slot, state="gave_up")
            return False
        attempt += 1
        update_node(pool, slot, state="launching", attempts=attempt,
                    last_attempt_utc=utc(deps.now()))
        p = deps.run(launch_command(name, ypath), timeout=a.attempt_timeout_min * 60,
                     log_path=log, stop=stopped)
        if p.returncode == 0 and not stopped():
            _mark_up(pool, slot, name, deps)
            ledger_rows(pool, a, deps, at)
            if on_up:
                on_up(slot)
            return True
        # failed, or a stop came while it ran (then even a node that came up is not kept:
        # `down` may already be past it)
        clean_up()
        if stopped():
            update_node(pool, slot, state="stopped", last_rc=p.returncode)
            return False
        update_node(pool, slot, state="retrying", last_rc=p.returncode)
        t_end = deps.now() + a.retry_wait_s
        while deps.now() < t_end and not stopped():
            deps.sleep(min(5.0, max(0.0, t_end - deps.now())))


def _mark_up(pool: str, slot: int, name: str, deps: Deps) -> bool:
    ins = []
    try:
        ins = [i for i in pool_instances(deps.ec2, pool, ["pending", "running"])
               if cluster_of(i, pool) == name]
    except Exception as exc:  # noqa: BLE001  recorded without the instance; ledger by hand
        print(f"up: {name}: EC2 lookup failed ({type(exc).__name__}: {exc})", file=sys.stderr)
    i = ins[0] if ins else {}
    update_node(pool, slot, state="UP", up_utc=utc(deps.now()), instance_id=i.get("id"),
                az=i.get("az"), launch_unix=i.get("launch_unix"), prewarm_done=False)
    print(f"  {name}: UP ({i.get('id') or 'instance not found in EC2'}, {i.get('az')})",
          flush=True)
    return True


def ledger_rows(pool: str, a, deps: Deps, at: float | None) -> None:
    """A ledger row per UP node that has none yet."""
    rows = []
    st = load_state(pool)
    for nd in up_nodes(st):
        if nd.get("instance_id") and not nd.get("ledger_added"):
            rows.append((nd["instance_id"], ledger_row(pool, nd["slot"], nd["instance_id"],
                                                       nd.get("az") or "?",
                                                       nd.get("launch_unix") or deps.now(),
                                                       at)))
        elif not nd.get("instance_id") and not nd.get("ledger_warned"):
            print(f"  ledger: {nd['cluster']} has no instance id: add its row by hand",
                  file=sys.stderr)
            update_node(pool, nd["slot"], ledger_warned=True)
    if not rows:
        return
    day = time.strftime("%Y-%m-%d", time.gmtime(deps.now()))
    added = ledger_add(a.ledger, rows, day, f"strong scaling SSH pool {pool}")
    for nd in up_nodes(st):
        if nd.get("instance_id") in {r[0] for r in rows}:
            update_node(pool, nd["slot"], ledger_added=True)
    if added:
        print(f"  ledger: {len(added)} row(s) added to {a.ledger}", flush=True)


def wait_prewarm(pool: str, a, deps: Deps, stopped=lambda: False) -> None:
    """Poll the UP nodes' prewarm markers (ssh, in parallel) until all are done or the wait
    runs out; pool.json records each."""
    t_end = deps.now() + a.prewarm_wait_min * 60
    while True:
        pending = [nd for nd in up_nodes(load_state(pool)) if not nd.get("prewarm_done")]
        if not pending:
            print("up: every node prewarmed")
            return
        res = deps.pmap(lambda nd: deps.ssh(nd["cluster"], f"test -e ~/{PREWARM_MARK}",
                                            timeout=60), pending)
        for nd, p in zip(pending, res):
            if p.returncode == 0:
                update_node(pool, nd["slot"], prewarm_done=True)
        if deps.now() >= t_end or stopped():
            left = [nd["cluster"] for nd in up_nodes(load_state(pool))
                    if not nd.get("prewarm_done")]
            if left:
                print(f"up: prewarm not confirmed on {len(left)} node(s) yet: {left} (`run` "
                      f"prewarms again anyway)")
            return
        deps.sleep(30)


# ---------------------------------------------------------------------------------------------
# credentials on the nodes
# ---------------------------------------------------------------------------------------------
def creds_text(env: dict | None = None) -> str:
    """~/.scaling_creds.env: the shell's AWS credentials as `export` lines (sourced by the
    pool job wrapper)."""
    env = os.environ if env is None else env
    keys = [*CRED_VARS, "AWS_CREDENTIAL_EXPIRATION"]
    return "".join(f"export {k}={shlex.quote(env[k])}\n" for k in keys if env.get(k))


PUSH_CREDS = (f"umask 077 && cat > ~/{CREDS_FILE}.part && chmod 600 ~/{CREDS_FILE}.part "
              f"&& mv -f ~/{CREDS_FILE}.part ~/{CREDS_FILE}")


def push_creds(host: str, deps: Deps) -> subprocess.CompletedProcess:
    """The credentials through ssh's stdin into a mode-600 file: never in a command line."""
    return deps.ssh(host, PUSH_CREDS, input=creds_text(), timeout=60)


def cmd_creds(a, deps: Deps) -> int:
    """Push the shell's credentials to every UP node and restart the backstop with them;
    --deadline / --deadline-h move the backstop's deadline too."""
    pool = resolve_pool(a)
    if not pool:
        return 2
    probs = creds_problems(a)
    st = load_state(pool)
    at = parse_utc(st.get("deadline_utc"))
    if a.deadline_h is not None and a.deadline_h <= 0:
        probs.append(f"--deadline-h {a.deadline_h:g}: must be above 0")
    elif a.deadline or a.deadline_h is not None:
        at = parse_utc(a.deadline) if a.deadline else deps.now() + a.deadline_h * 3600
        if at <= deps.now():
            probs.append(f"the deadline {utc(at)} is in the past")
    if probs:
        for p in probs:
            print(f"creds: refused: {p}", file=sys.stderr)
        return 2
    nodes = up_nodes(st)
    res = deps.pmap(lambda nd: push_creds(nd["cluster"], deps), nodes)
    bad = [nd["cluster"] for nd, p in zip(nodes, res) if p.returncode != 0]
    print(f"creds: pushed to {len(nodes) - len(bad)}/{len(nodes)} node(s)"
          + (f"; FAILED: {bad}" if bad else "")
          + ". Running jobs keep the credentials they started with.")
    if at and not os.path.exists(os.path.join(pool_dir(pool), DOWN)):
        cexp = a.creds_expire or os.environ.get("AWS_CREDENTIAL_EXPIRATION")
        tp = terminate_problem(pool, deps)
        if tp:
            print(f"creds: the backstop was NOT replaced: it needs {tp}; the running one keeps "
                  f"its own credentials", file=sys.stderr)
            return 1
        pid = start_backstop(pool, at, cexp, deps)
        print(f"creds: backstop restarted with these credentials (pid {pid}, deadline "
              f"{utc(at)}); {backstop_note(at, cexp)}")
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------
def stage_manifest(root: str) -> str:
    """The stage's files as `./path` lines in byte order: exactly the files and order
    ls.stage_tree_sha hashes, so the node's hash over this list (POOL_STAGE_SHA_SH) is the
    launcher's."""
    rels = []
    for d, dirs, files in os.walk(root):
        for f in files:
            full = os.path.join(d, f)
            if os.path.islink(full) or not os.path.isfile(full):
                continue
            rels.append("./" + os.path.relpath(full, root).replace(os.sep, "/"))
    rels.sort(key=lambda r: r.encode())
    return "".join(r + "\n" for r in rels)


def job_header(launch_id: str, rank: int) -> str:
    """The pool job's wrapper lines, before the shared run block: the credentials from the
    file `creds` / `run` pushed, no SkyPilot rank variables from the login environment (the
    rank is explicit in the script), and what SkyPilot's job wrapper gave a job that a login
    shell does not: unbuffered Python output, the one GPU made visible as device 0, and the
    node's own Rust toolchain on PATH (so a build uses it instead of installing one)."""
    return "\n".join([
        "#!/bin/bash",
        f"# pool rank job: launch {launch_id}, rank {rank} (experiments/scaling/pool.py run);",
        "# started over ssh, outside SkyPilot: credentials come from ~/" + CREDS_FILE,
        f'[ -r "$HOME/{CREDS_FILE}" ] || {{ echo "pool job: no ~/{CREDS_FILE} (pool.py creds)" '
        ">&2; exit 1; }",
        f'. "$HOME/{CREDS_FILE}"',
        "unset SKYPILOT_NODE_RANK SKYPILOT_NUM_NODES",
        "export PYTHONUNBUFFERED=1",
        "export CUDA_VISIBLE_DEVICES=0",
        '[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"']) + "\n"


def job_script(n: int, a, launch_id: str, queries_arg: str, git: dict, files: int, rank: int,
               stage_sha: str) -> str:
    return job_header(launch_id, rank) + ls.run_block(n, a, launch_id, queries_arg, git, files,
                                                      rank=rank, stage_sha=stage_sha, pool=True)


def remote_dir(launch_id: str) -> str:
    return f"{REMOTE_POOL}/{launch_id}"


BUSY_SH = r"""busy=""
for f in ~/pool/*/job_r*.pid; do
  [ -f "$f" ] && kill -0 "$(cat "$f")" 2>/dev/null && busy="$busy job:$f"
done
p=$(pgrep -af "[r]ank_run.py|[n]ovabf_rank.py|[p]aper_run.sh|[n]ova_bf.cli merge" | head -5 | tr '\n' ';')
[ -n "$p" ] && busy="$busy procs:$p"
if g=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>&1); then
  g=$(echo "$g" | grep -v '^\s*$' | tr '\n' ';'); [ -n "$g" ] && busy="$busy gpu:$g"
else
  busy="$busy nvidia-smi-failed:$(echo "$g" | head -1)"
fi
[ -e ~/""" + PREWARM_MARK + r""" ] && echo PREWARM=1 || echo PREWARM=0
echo "BUSY=$busy"
"""


def node_busy(host: str, deps: Deps) -> tuple[str | None, bool | None]:
    """(why the node cannot take a job, or None; whether its prewarm finished). An
    unreachable node counts as busy."""
    p = deps.ssh(host, BUSY_SH, timeout=60)
    if p.returncode != 0:
        return f"ssh exit {p.returncode}: {(p.stderr or p.stdout or '').strip()[-200:]}", None
    out = p.stdout or ""
    m = re.search(r"^BUSY=(.*)$", out, re.M)
    if not m:
        return "could not read its state", None
    pre = "PREWARM=1" in out
    return (m.group(1).strip() or None), pre


def start_command(launch_id: str, rank: int) -> str:
    """Start the rank job detached and return at once. Only the job is backgrounded (`cd`
    runs first, on its own): a backgrounded `cd && setsid ...` list would be a subshell that
    keeps ssh's stdout open until the job ends, and $! would name that subshell."""
    d = remote_dir(launch_id)
    j = f"{d}/job_r{rank:02d}"
    return (f"cd ~ || exit 1; setsid nohup bash -l {j}.sh > {j}.log 2>&1 < /dev/null & "
            f"echo $! > {j}.pid; cat {j}.pid")


def cancel_command(launch_id: str, rank: int, wait_s: float) -> str:
    """Stop the rank job's whole process group (setsid made the job's bash its leader, so the
    group id is the pid in its pid file): a TERM to the bash alone waits, as bash runs its
    trap only after the foreground pipeline ends. Only a pid whose command line is exactly
    this launch's job as start_command started it is signalled (not this rank of another
    launch, not a reused pid). Prints CANCEL=<what happened>."""
    d = f"~/{remote_dir(launch_id)}"
    j = f"job_r{rank:02d}"
    return (f'f={d}/{j}.pid; [ -f "$f" ] || {{ echo CANCEL=no-pid-file; exit 0; }}; '
            'pid=$(cat "$f"); '
            'kill -0 "$pid" 2>/dev/null || { echo CANCEL=not-running; exit 0; }; '
            f'case "$(tr "\\0" " " < /proc/$pid/cmdline 2>/dev/null)" in '
            f'"bash -l {remote_dir(launch_id)}/{j}.sh ") ;; '
            '*) echo "CANCEL=pid-is-not-the-job"; exit 0;; esac; '
            'kill -TERM -- -"$pid"; '
            f'for i in $(seq 1 {max(1, int(wait_s))}); do pgrep -g "$pid" > /dev/null || break; '
            'sleep 1; done; '
            'left=$(pgrep -g "$pid" | tr "\\n" " "); '
            '[ -z "$left" ] && echo CANCEL=stopped || echo "CANCEL=still-running:$left"')


def cmd_cancel(a, deps: Deps) -> int:
    """Stop a run (default: the pool's last) on all its nodes at once, then say what is still
    running."""
    pool = resolve_pool(a)
    if not pool:
        return 2
    runs = load_state(pool).get("runs") or []
    run = next((x for x in runs if x["launch_id"] == a.launch_id), None) if a.launch_id \
        else (runs[-1] if runs else None)
    if run is None:
        print(f"cancel: pool {pool} has no run{' ' + a.launch_id if a.launch_id else ''}",
              file=sys.stderr)
        return 2
    lid, names = run["launch_id"], run["nodes"]
    res = deps.pmap(lambda rn: deps.ssh(rn[1], cancel_command(lid, rn[0], a.wait_s),
                                        timeout=a.wait_s + 60), list(enumerate(names)))
    bad = 0
    for r, (nm, p) in enumerate(zip(names, res)):
        m = re.search(r"CANCEL=(\S.*)", p.stdout or "")
        what = m.group(1).strip() if p.returncode == 0 and m else \
            f"UNKNOWN (ssh exit {p.returncode}: {(p.stderr or '').strip()[-120:]})"
        bad += not what.startswith(("stopped", "not-running", "no-pid-file"))
        print(f"  rank {r:>2} {nm}: {what}")
    with edit_state(pool) as st:
        for x in st.get("runs") or []:
            if x["launch_id"] == lid:
                x["cancelled_utc"] = utc(deps.now())
    print(f"cancel: launch {lid}: " + ("every rank job is stopped" if not bad else
                                       f"{bad} node(s) still running or unknown: check them"))
    return 1 if bad else 0


def run_args(a, n: int) -> argparse.Namespace:
    """The settings launch_scaling's run block and checks read, for a pool run (its start
    barrier allows --start-window-min: launch_scaling.pool_timeouts)."""
    b = argparse.Namespace(**vars(a))
    b.vcpu_quota = 10 ** 6      # the nodes are up already: nothing new to fit the quota
    return b


def pick_nodes(st: dict, n: int, want: str | None) -> tuple[list[dict], list[str]]:
    """Ranks 0..n-1: --nodes (slots `3`, `r03` or cluster names, in rank order) or the UP
    nodes by slot."""
    ups = up_nodes(st)
    if not want:
        if len(ups) < n:
            return [], [f"only {len(ups)} UP node(s) in the pool, N={n}"]
        return ups[:n], []
    by = {}
    for nd in ups:
        by[str(nd["slot"])] = by[f"r{nd['slot']:02d}"] = by[nd["cluster"]] = nd
    out, probs = [], []
    for x in [y.strip() for y in want.split(",") if y.strip()]:
        nd = by.get(x) or by.get(x.lstrip("r").lstrip("0") or "0")
        if nd is None:
            probs.append(f"--nodes {x}: not an UP node of the pool")
        elif nd in out:
            probs.append(f"--nodes {x}: named twice")
        else:
            out.append(nd)
    if len(out) != n and not probs:
        probs.append(f"--nodes names {len(out)} node(s), N={n}")
    return out, probs


def cmd_run(a, deps: Deps) -> int:
    pool = resolve_pool(a)
    if not pool:
        return 2
    if a.dry_run:
        return _cmd_run(a, deps, pool)
    with exclusive(pool, RUN_LOCK) as mine:
        if not mine:
            print(f"run: refused: another `pool.py run` of pool {pool} is in progress",
                  file=sys.stderr)
            return 2
        return _cmd_run(a, deps, pool)


def backstop_problem(st: dict, need_h: float, now: float) -> str | None:
    """Why the backstop would end the run before it can finish (None: it would not)."""
    at = parse_utc(st.get("deadline_utc"))
    if at is None:
        return ("the pool has no backstop deadline: arm one with `pool.py creds --deadline-h "
                "<hours from now>`")
    fire = fire_time(at, st.get("backstop_creds_expire"))
    if fire - now < need_h * 3600:
        return (f"the backstop fires at {utc(fire)} ({max(0.0, fire - now) / 3600:.2f} h from "
                f"now) but this run may take {need_h:.2f} h: move it with `pool.py creds "
                f"--deadline-h <hours from now>` (its credentials must outlive it too)")
    return None


def _cmd_run(a, deps: Deps, pool: str) -> int:
    from bench import launch as bl
    from bench import paths as private_paths
    n = a.n
    st = load_state(pool)
    nodes, probs = pick_nodes(st, n, a.nodes)
    b = run_args(a, n)
    private_paths.use({"name": sc.SECTION})
    vals = private_paths.values()
    if not vals.get("READ") or not vals.get("WRITE"):
        probs.append(f"READ / WRITE not set: add [{sc.SECTION}] to {private_paths.FILE}")
    elif not sc.write_is_safe(vals["WRITE"]):
        probs.append("WRITE is not under the agent-writable prefix")
    if not os.path.isfile(a.files):
        print(f"run: {a.files} not found", file=sys.stderr)
        return 2
    files = sc.load_files(a.files)
    n_files = files["files_total"]
    queries_arg = a.queries or f"data/{sc.QUERIES_NAME}"
    probs += sc.partition_problems(n_files, n)
    if n < 2:
        probs.append("a pool run needs N >= 2")
    if vals.get("READ"):
        cenv = sc.config_env(vals["READ"] + "/", "/tmp/queries.parquet", sc.files_include(files))
        probs += [f"config: {p}" for p in sc.config_problems(cenv)]
    git = a.git or ls.git_state()
    if git["dirty"] and not a.allow_dirty:
        probs.append(f"{len(git['dirty_paths'])} uncommitted path(s) in what a stage ships "
                     f"(commit, or --allow-dirty)")
    probs += ls.launch_problems(n, b, n_files)
    need_h = ls.high_estimate(n, a.rounds, n_files)["job_h"] * a.creds_margin
    bp = backstop_problem(st, need_h, deps.now())
    if bp:
        probs.append(bp)
    if not _pid_is_backstop(st.get("backstop_pid"), pool):
        probs.append("the backstop process is not running: `pool.py creds` restarts it")
    launch_id = bl.new_launch_id(git["commit"][:7])
    names = [nd["cluster"] for nd in nodes]
    print(f"===== pool {pool}: N={n}, launch {launch_id}, {n_files} files "
          f"({files.get('rows_total') or '?'} rows)")
    for r, nm in enumerate(names):
        print(f"  rank {r:>2}: {nm}")
    to = ls.pool_timeouts(n, n_files, b)
    print(f"  time limits: round {to['round_s'] / 60:.0f} min, merge {to['merge_s'] / 60:.0f} "
          f"min, start barrier {to['barrier_s'] / 60:.0f} min; THP defrag {a.thp_defrag}")
    for p in probs:
        print(f"  PROBLEM: {p}")
    ldir = os.path.join(ls.RESULTS, "launch", launch_id)
    if a.dry_run:
        sha = "0" * 64
        if len(names) != n:
            names = [cluster_name(pool, r) for r in range(n)]
            print(f"  (dry run: showing slots 0..{n - 1} by name)")
        print(f"  (dry run: nothing staged or sent; the stage hash below is a placeholder, the "
              f"stage would be {os.path.join(pool_dir(pool), 'stage')})")
        for r, nm in enumerate(names):
            print(f"\n--- job_r{r:02d}.sh ({nm})\n"
                  + job_script(n, b, launch_id, queries_arg, git, n_files, r, sha))
        print("--- commands (per node, in parallel)")
        for r, nm in enumerate(names):
            for argv in node_commands(nm, launch_id, r, sha, ldir,
                                      os.path.join(pool_dir(pool), "stage")):
                print("  " + (argv if isinstance(argv, str) else shlex.join(argv)))
        return 1 if probs else 0
    if probs:
        return 2
    # nodes first: nothing is staged or started unless every node is free
    busy = deps.pmap(lambda nd: node_busy(nd["cluster"], deps), nodes)
    refuse = [f"{nd['cluster']}: {why}" for nd, (why, _) in zip(nodes, busy) if why]
    for nd, (why, pre) in zip(nodes, busy):
        if pre is not None:
            update_node(pool, nd["slot"], prewarm_done=pre)
        if pre is False and not why:
            refuse.append(f"{nd['cluster']}: its prewarm job has not finished")
    if refuse:
        for x in refuse:
            print(f"run: refused, node busy: {x}", file=sys.stderr)
        return 2
    stage = os.path.join(pool_dir(pool), "stage")
    stg = ls.make_stage(b, stage)
    if stg is None:
        return 2
    staged = open(os.path.join(stage, "experiments", "scaling", "rank_run.py")).read()
    if "--done-marker" not in staged or "def resolve_rank" not in staged:
        print("run: the staged rank_run.py predates explicit ranks (commit it, or "
              "--allow-dirty)", file=sys.stderr)
        return 2
    shas = ls.finish_stage(stage)
    sha = shas["stage_tree_sha"]
    os.makedirs(ldir)
    with open(os.path.join(ldir, "stage.files"), "w") as f:
        f.write(stage_manifest(stage))
    git_rec = {"commit": stg["commit"], "dirty": bool(stg["dirty"])}
    for r in range(n):
        with open(os.path.join(ldir, f"job_r{r:02d}.sh"), "w") as f:
            f.write(job_script(n, b, launch_id, queries_arg, git_rec, n_files, r, sha))
    rec = {"launch_id": launch_id, "n": n, "rounds": a.rounds, "mode": "pool", "pool": pool,
           "cluster": None, "clusters": names,
           "instances": {nd["cluster"]: nd.get("instance_id") for nd in nodes},
           "commit": stg["commit"], "dirty": stg["dirty"], "dirty_paths": stg.get("dirty_paths"),
           "stage_source": stg.get("source"), "code_sha": shas["code_sha"],
           "stack_sha": shas["stack_sha"], "stage_tree_sha": sha,
           "remote_stage": ls.pool_stage(sha), "files": n_files, "rows": files.get("rows_total"),
           "estimate": ls.estimate_table([n], a.rounds, n_files)[0], "timeouts": to,
           "thp_defrag": a.thp_defrag, "creds_expire": a.creds_expire,
           "settings": {k: v for k, v in vars(a).items() if k not in ("git",)}}
    with open(os.path.join(ldir, "launch.json"), "w") as f:
        json.dump(bl._home_masked(private_paths.mask(rec)), f, indent=1, default=str)
    print(f"  stage {stage} (hash {sha[:12]}); scripts and launch.json in {ldir}")

    def prepare(rn):
        r, nm = rn
        for argv in node_commands(nm, launch_id, r, sha, ldir, stage)[:-1]:
            p = (push_creds(nm, deps) if argv == "push-creds" else
                 deps.run(argv, timeout=900))
            if p.returncode != 0:
                what = argv if isinstance(argv, str) else argv[0]
                return f"{nm}: {what} exit {p.returncode}: {(p.stderr or '').strip()[-200:]}"
        return None
    bad = [x for x in deps.pmap(prepare, list(enumerate(names))) if x]
    if bad:
        for x in bad:
            print(f"run: preparing failed, NOTHING started: {x}", file=sys.stderr)
        return 2

    def start(rn):
        r, nm = rn
        return deps.ssh(nm, start_command(launch_id, r), timeout=60)
    res = deps.pmap(start, list(enumerate(names)))
    failed = [nm for nm, p in zip(names, res) if p.returncode != 0]
    with edit_state(pool) as s:
        s.setdefault("runs", []).append({"launch_id": launch_id, "n": n, "nodes": names,
                                         "stage_sha": sha, "files": n_files,
                                         "started_utc": utc(deps.now()),
                                         "start_failed": failed})
    if failed:
        print(f"run: no pid back from {failed}: the job may or may not be running there. Check "
              f"with `pool.py status` (and ssh: ~/{REMOTE_POOL}/{launch_id}/) before doing "
              f"anything; never start a second job of this launch on a node by hand",
              file=sys.stderr)
        return 1
    print(f"run: {n} rank job(s) started. Follow: pool.py status --pool {pool}; afterwards: "
          f"launch_scaling.py fetch --launch-id {launch_id}")
    return 0


def node_commands(host: str, launch_id: str, rank: int, sha: str, ldir: str,
                  stage: str) -> list:
    """What `run` does on one node, in order (all argv lists, except "push-creds": the
    credentials through ssh stdin, push_creds). The last one starts the job."""
    rs = ls.pool_stage(sha).replace("~/", "", 1)
    rd = remote_dir(launch_id)
    ssh = ["ssh", *SSH_OPTS, host]
    e = "ssh " + " ".join(SSH_OPTS)
    rsync = ["rsync", "-a", "--checksum", "-e", e]
    return [ssh + [f"mkdir -p {shlex.quote(rs)} {shlex.quote(rd)}"],
            rsync + [stage.rstrip("/") + "/", f"{host}:{rs}/"],
            rsync + [os.path.join(ldir, "stage.files"), f"{host}:{rs}.files"],
            rsync + [os.path.join(ldir, f"job_r{rank:02d}.sh"), f"{host}:{rd}/"],
            "push-creds",
            ssh + [start_command(launch_id, rank)]]


# ---------------------------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------------------------
def parse_per_file(lines: list[str]) -> list[dict]:
    """The timed scan's `per-file` lines (from TIMED_RUN_START on) as key=value dicts."""
    out, timed = [], False
    for ln in lines:
        if "TIMED_RUN_START" in ln:
            timed, out = True, []
        if timed and "per-file " in ln:
            out.append(dict(kv.split("=", 1) for kv in ln.split() if "=" in kv))
    return out


def live_fraction(pf: list[dict], search: str) -> float | None:
    """Cumulative rows-weighted fraction of (query, slice) pairs not pruned so far."""
    rows = [(int(d["rows"]), float(d[search])) for d in pf if search in d and "rows" in d]
    w = sum(r for r, _ in rows)
    return sum(r * x for r, x in rows) / w if w else None


def projection(pf: list[dict], ref_cum: list[float] | None) -> float | None:
    """Projected scan time of a rank: elapsed / the share of scan time spent by the share of
    files done, from a reference run's time-vs-files curve (linear without one)."""
    if not pf:
        return None
    k, tot = map(int, pf[-1]["n"].split("/"))
    el = sum(float(d["dwall"]) for d in pf)
    if ref_cum:
        i = max(0, min(len(ref_cum) - 1, int(k / tot * len(ref_cum)) - 1))
        frac = ref_cum[i] / ref_cum[-1]
    else:
        frac = k / tot
    return el / frac if frac > 0 else None


def ref_curve(path: str | None) -> list[float] | None:
    if not path or not os.path.isfile(path):
        return None
    cum, s = [], 0.0
    for d in parse_per_file(open(path, errors="replace").read().splitlines()):
        s += float(d["dwall"])
        cum.append(s)
    return cum or None


def status_command(launch_id: str, rank: int) -> str:
    d = remote_dir(launch_id)
    log = f"~/res/novabf_scaling_{launch_id}/rank{rank:05d}/logs/r1.log"
    return (f"echo '== progress'; grep -a ' rank {rank} ' ~/res/progress.log 2>/dev/null "
            f"| tail -n 2; echo '== job'; (kill -0 $(cat {d}/job_r{rank:02d}.pid 2>/dev/null) "
            f"2>/dev/null && echo alive) || echo ended; echo '== scan'; "
            f"grep -aE 'TIMED_RUN_START|per-file ' {log} 2>/dev/null; true")


def parse_status(out: str) -> dict:
    sec, d = None, {"progress": [], "job": None, "scan": []}
    for ln in (out or "").splitlines():
        if ln.startswith("== "):
            sec = ln[3:].strip()
            continue
        if sec == "progress" and ln.strip():
            d["progress"].append(ln)
        elif sec == "job" and ln.strip():
            d["job"] = ln.strip()
        elif sec == "scan":
            d["scan"].append(ln)
    return d


def s3_markers(write: str, launch_id: str, n: int) -> dict:
    sync = sc.sync_uri(write, launch_id, 1)
    names = set(sc.list_names(sync))
    rec = sc.records_uri(write, launch_id)
    done = [r for r in range(n) if sc.DONE_MARKER in sc.list_names(f"{rec}/rank{r:05d}")]
    return {"arrived": sorted(int(x[len("start_rank"):]) for x in names
                              if x.startswith("start_rank")),
            "done_ranks_scan": sorted(int(x[len("done_rank"):]) for x in names
                                      if x.startswith("done_rank")),
            "merged": "merged" in names, "failed": sorted(x for x in names
                                                          if x.startswith("failed_")),
            "job_done": done}


def cmd_status(a, deps: Deps, out=print) -> int:
    pool = resolve_pool(a)
    if not pool:
        return 2
    st = load_state(pool)
    runs = st.get("runs") or []
    run = next((x for x in runs if x["launch_id"] == a.launch_id), None) if a.launch_id \
        else (runs[-1] if runs else None)
    if run is None:
        out(f"status: pool {pool} has no run{' ' + a.launch_id if a.launch_id else ''}")
        return 2
    for ln in not_clean_lines():
        out(ln)
    lid, names, n = run["launch_id"], run["nodes"], run["n"]
    res = deps.pmap(lambda rn: deps.ssh(rn[1], status_command(lid, rn[0]), timeout=60),
                    list(enumerate(names)))
    ref = ref_curve(a.ref_log)
    n1 = a.n1_search_s if a.n1_search_s is not None else (
        N1_SEARCH_S if run.get("files") == N1_FILES else None)
    now = deps.now()
    out(f"{utc(now)} pool {pool} launch {lid} N={n}"
        + ("" if ref else " (projection: linear in files; no --ref-log curve)"))
    out(f"{'rank':>4} {'node':>8} {'job':>6} {'files':>9} {'elapsed':>8} {'s/file':>7} "
        f"{'avg10':>6} {'dense live':>10} {'struct live':>11} {'proj scan':>9} "
        f"{'finish UTC':>10}  step")
    projs = []
    for r, (nm, p) in enumerate(zip(names, res)):
        short = nm[len(PREFIX) + 1:len(PREFIX) + 4]
        if p.returncode != 0:
            out(f"{r:>4} {short:>8}  ssh failed (exit {p.returncode})")
            projs.append(None)
            continue
        d = parse_status(p.stdout)
        pf = parse_per_file(d["scan"])
        step = d["progress"][-1].split("] ", 1)[-1] if d["progress"] else "-"
        step = re.sub(r"^rank \d+ ", "", step)[:60]
        if not pf:
            out(f"{r:>4} {short:>8} {d['job'] or '?':>6} {'-':>9} {'':>8} {'':>7} {'':>6} "
                f"{'':>10} {'':>11} {'':>9} {'':>10}  {step}")
            projs.append(None)
            continue
        k, tot = pf[-1]["n"].split("/")
        el = sum(float(x["dwall"]) for x in pf)
        a10 = sum(float(x["dwall"]) for x in pf[-10:]) / min(10, len(pf))
        pj = projection(pf, ref)
        projs.append(pj)
        dl, sl = live_fraction(pf, "dense_cosine"), live_fraction(pf, "structured")
        fin = time.strftime("%H:%M:%S", time.gmtime(now + pj - el)) if pj else "-"
        out(f"{r:>4} {short:>8} {d['job'] or '?':>6} {k:>4}/{tot:<4} {el:>7.0f}s "
            f"{el / len(pf):>6.2f}s {a10:>5.2f}s "
            f"{(f'{dl:.4f}' if dl is not None else '-'):>10} "
            f"{(f'{sl:.4f}' if sl is not None else '-'):>11} {pj or 0:>8.0f}s {fin:>10}  {step}")
    got = [x for x in projs if x]
    if got:
        m = max(got)
        line = f"projected search (slowest rank so far) {m:.0f} s"
        if n1:
            line += (f"; speedup vs N=1 ({n1:g} s) {n1 / m:.2f}x, efficiency "
                     f"{n1 / m / n:.1%}; ideal {n1 / n:.0f} s")
        else:
            line += "; no N=1 reference for this corpus (pass --n1-search-s)"
        out(line)
    write = a.write or ls.ac.read_paths(sc.SECTION).get("WRITE")
    if write:
        try:
            mk = s3_markers(write, lid, n)
            out(f"S3: barrier arrivals {len(mk['arrived'])}/{n}; scan done "
                f"{len(mk['done_ranks_scan'])}/{n}; merge "
                f"{'present' if mk['merged'] else 'not yet'}; job_done {len(mk['job_done'])}/{n}"
                + (f"; FAILURE MARKERS {mk['failed']}" if mk["failed"] else ""))
        except Exception as exc:  # noqa: BLE001
            out(f"S3: markers not read ({type(exc).__name__}: {exc})")
    bpid = st.get("backstop_pid")
    out(f"backstop: {'alive' if _pid_is_backstop(bpid, pool) else 'NOT RUNNING'} (deadline "
        f"{st.get('deadline_utc')}; its credentials expire {st.get('backstop_creds_expire')})")
    for ln in backstop_warnings(st, now):
        out(ln)
    for ln in unexpected_live(pool, deps):
        out(ln)
    try:
        for ln in stray_lines(deps, markers=False)[0]:
            out(ln)
    except Exception as exc:  # noqa: BLE001
        out(f"stray: EC2 not checked ({type(exc).__name__}: {exc})")
    return 0


def backstop_warnings(st: dict, now: float) -> list[str]:
    at = parse_utc(st.get("deadline_utc"))
    cexp = parse_utc(st.get("backstop_creds_expire"))
    bar = "!" * 78
    if at and cexp and cexp <= now:
        return [bar, f"BACKSTOP CREDENTIALS EXPIRED at {utc(cexp)}: it cannot terminate "
                     f"anything. Refresh them and run `pool.py creds`", bar]
    if at and cexp and cexp - CREDS_MARGIN_S < at:
        return [bar, f"BACKSTOP FIRES EARLY at {utc(cexp - CREDS_MARGIN_S)} (deadline "
                     f"{utc(at)}): its credentials expire {utc(cexp)}. `pool.py creds` with "
                     f"fresh ones moves it back", bar]
    return []


# ---------------------------------------------------------------------------------------------
# down
# ---------------------------------------------------------------------------------------------
def _pid_is_up(pid: int | None) -> bool:
    """True when pid is a running `pool.py up` other than this process."""
    if not pid or pid == os.getpid():
        return False
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()
    except OSError:
        return False
    return "pool.py" in cmd and " up " in f" {cmd} "


def wait_for_up(pool: str, wait_s: float, log) -> bool:
    """Wait for a running `up` of the pool to stop (it sees STOP and ends its attempts); past
    wait_s, signal it once and wait as long again. True when no `up` holds the pool."""
    if not up_running(pool):
        return True
    log("an `up` of this pool is still running: it sees STOP and stops; waiting for it")
    for attempt in (0, 1):
        t_end = time.monotonic() + wait_s
        while up_running(pool) and time.monotonic() < t_end:
            time.sleep(0.2)
        if not up_running(pool):
            return True
        if attempt == 0:
            try:
                pid = int(open(os.path.join(pool_dir(pool), UP_PID)).read().strip())
            except (OSError, ValueError):
                pid = None
            if _pid_is_up(pid):
                log(f"`up` (pid {pid}) did not stop: sending it SIGTERM")
                with contextlib.suppress(OSError):
                    os.kill(pid, signal.SIGTERM)
    return False


def close_ledger(pool: str, a, deps: Deps, log) -> int:
    """Close a ledger row for every instance of the pool: those pool.json knows and every one
    EC2 still lists by tag (adding the row first when there is none, e.g. a late or brief
    attempt). The end time comes from EC2's transition reason, else from pool.json's record
    of the termination, else now (said so)."""
    try:
        every = {i["id"]: i for i in pool_instances(deps.ec2, pool, ALL_STATES)}
    except Exception as exc:  # noqa: BLE001  pool.json's instances are still closed
        log(f"WARNING: EC2 lookup failed ({type(exc).__name__}: {exc}): only pool.json's "
            f"instances are closed")
        every = {}
    st = load_state(pool)
    term, seen = st.get("terminated") or {}, st.get("seen") or {}
    known = {nd["instance_id"]: nd for nd in st["nodes"].values() if nd.get("instance_id")}
    closed = 0
    for iid in sorted(set(every) | set(known) | set(seen)):
        i, nd = every.get(iid) or {}, known.get(iid) or {}
        sn = seen.get(iid) or {}
        end = ended_unix(i) or (term.get(iid) or {}).get("unix")
        if end is None:
            end = deps.now()
            log(f"WARNING: {iid}: no termination time in EC2 or pool.json: its row ends now")
        start = nd.get("launch_unix") or i.get("launch_unix") or sn.get("launch_unix") or end
        name = ((cluster_of(i, pool) if i else None) or nd.get("cluster") or sn.get("cluster")
                or "")
        m = NAME_RE.fullmatch(name)
        slot = int(m.group(1)) if m else -1
        note = "" if nd else "; found by tag at `down`, not recorded by `up`"
        row = ledger_row(pool, slot, iid, i.get("az") or nd.get("az") or sn.get("az") or "?",
                         start, None, note)
        ledger_add(a.ledger, [(iid, row)], time.strftime("%Y-%m-%d", time.gmtime(start)),
                   f"strong scaling SSH pool {pool}")
        if ledger_close(a.ledger, iid, start, end):
            closed += 1
        if nd:
            update_node(pool, nd["slot"], ended_utc=utc(end))
    return closed


def cmd_down(a, deps: Deps) -> int:
    """STOP first (no new attempts), wait for a running `up`, then cancel, down and terminate
    until EC2 shows nothing of the pool live. Only then: ledger rows closed, DOWN written and
    the backstop stopped. Anything left: the backstop stays armed."""
    pool = resolve_pool(a)
    if not pool:
        return 2
    pdir = pool_dir(pool)
    os.makedirs(pdir, exist_ok=True)

    def log(msg):
        print(f"down: {msg}", flush=True)

    with open(os.path.join(pdir, STOP), "w") as fh:
        fh.write(f"down {utc(deps.now())}\n")
    if not wait_for_up(pool, a.wait_up_s, log):
        log("WARNING: `up` still holds the pool; going on (its requests are cancelled below)")
    sp = deps.api_check(a, deps.sky)
    if sp:
        log(f"WARNING: {sp}; sky calls may fail, EC2 terminate still follows")
    left = sweep_pool(pool, deps, log, "down", a.sweep_grace_s, a.confirm_timeout_s)
    if left:
        bar = "!" * 78
        print(f"{bar}\ndown: INCOMPLETE after {a.confirm_timeout_s:g} s: {'; '.join(left)}\n"
              f"down: the backstop stays ARMED (deadline {load_state(pool).get('deadline_utc')}"
              f"); rerun `pool.py down`, or check EC2 by hand\n{bar}", file=sys.stderr)
        return 1
    log("confirmed: no request in flight, no pool instance pending / running / stopping / "
        "stopped in EC2")
    closed = close_ledger(pool, a, deps, log)
    log(f"{closed} ledger row(s) closed in {a.ledger}")
    if os.path.exists(os.path.join(pdir, NOT_CLEAN)):
        os.remove(os.path.join(pdir, NOT_CLEAN))
        log("the backstop's NOT_CLEAN marker is cleared: EC2 now shows nothing live")
    for nd in load_state(pool)["nodes"].values():
        update_node(pool, nd["slot"], state="down")
    with open(os.path.join(pdir, DOWN), "w") as fh:
        fh.write(f"down {utc(deps.now())}\n")
    stopped = stop_backstop(pool)
    with edit_state(pool) as s:
        s["down_utc"] = utc(deps.now())
    log(f"backstop {'stopped' if stopped else 'was not running'}; pool {pool} is down")
    return 0


def all_pool_instances(ec2) -> dict[str, list[dict]]:
    """Live instances of every SSH pool (any pool id), by pool id."""
    out: dict[str, dict] = {}
    for k in TAG_KEYS:
        for i in ec2.instances([{"Name": f"tag:{k}", "Values": [f"{PREFIX}-r*"]},
                                {"Name": "instance-state-name", "Values": LIVE_STATES}]):
            m = re.match(rf"{PREFIX}-r\d{{2}}-([0-9a-f]{{6}})", (i.get("tags") or {}).get(k, ""))
            if m:
                out.setdefault(m.group(1), {})[i["id"]] = i
    return {p: list(v.values()) for p, v in out.items()}


def stray_lines(deps: Deps, markers: bool = True) -> tuple[list[str], bool]:
    """(lines, whether anything needs attention): the backstops' NOT_CLEAN markers (unless
    markers is False), live instances of any pool, and whether this machine knows the pool and
    has it as down."""
    lines = not_clean_lines() if markers else []
    bad = bool(lines)
    found = all_pool_instances(deps.ec2)
    if not found:
        return lines + ["stray: no live instance of any SSH pool in EC2"], bad
    for pid, ins in sorted(found.items()):
        f = os.path.join(pool_root(), pid, STATE)
        known = os.path.isfile(f)
        down = known and json.load(open(f)).get("down_utc")
        what = ("NOT KNOWN on this machine" if not known else
                "pool marked DOWN here but instances are live" if down else "known here")
        bad |= (not known) or bool(down)
        lines.append(f"stray: pool {pid}: {len(ins)} live instance(s) "
                     f"({', '.join(sorted(i['id'] for i in ins))}): {what}")
    return lines, bad


def not_clean_lines() -> list[str]:
    """The backstops' NOT_CLEAN markers of every pool on this machine, loudly."""
    out = []
    root = pool_root()
    for pid in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        f = os.path.join(root, pid, NOT_CLEAN)
        if os.path.isfile(f):
            bar = "!" * 78
            out += [bar, f"BACKSTOP NOT CLEAN: {open(f).read().strip()} (marker {f}; "
                         f"`pool.py down --pool {pid}` clears it once EC2 shows nothing live)",
                    bar]
    return out


def unexpected_live(pool: str, deps: Deps) -> list[str]:
    """Warning lines for live pool instances that are not an UP node's instance: they bill
    but no run uses them (e.g. a late attempt)."""
    try:
        live = pool_instances(deps.ec2, pool, LIVE_STATES)
    except Exception as exc:  # noqa: BLE001
        return [f"WARNING: EC2 not checked for extra instances ({type(exc).__name__}: {exc})"]
    ups = {nd.get("instance_id") for nd in up_nodes(load_state(pool))}
    extra = sorted(f"{i['id']} ({cluster_of(i, pool) or '?'}, {i['state']})" for i in live
                   if i["id"] not in ups)
    if not extra:
        return []
    return [f"WARNING: {len(extra)} live pool instance(s) are not an UP node and bill anyway: "
            f"{', '.join(extra)}. `pool.py down` takes them (with the rest)"]


def terminate_problem(pool: str, deps: Deps, iid: str | None = None) -> str | None:
    """Why this shell's credentials could not be the backstop's (None: no evidence they
    cannot), by a dry-run terminate. Only an answer about a real pool instance (iid, or a
    live one found by tag) can refuse: against the placeholder id EC2 may answer NotFound, or
    Unauthorized when the terminate permission is conditioned on tags, so anything there but
    an allowed dry run is only a warning (`up` checks again on its first real node)."""
    if iid is None:
        try:
            live = pool_instances(deps.ec2, pool, LIVE_STATES)
        except Exception:  # noqa: BLE001
            live = []
        iid = live[0]["id"] if live else None
    ok, why = deps.ec2.can_terminate(iid or DUMMY_INSTANCE)
    if ok is True:
        return None
    if ok is False and iid:
        return f"these credentials may not terminate instances ({iid}: {why})"
    what = f"instance {iid}" if iid else "a placeholder id (no pool instance yet)"
    print(f"  WARNING: a dry-run terminate of {what} was inconclusive ({why}); checked again "
          f"against the first node that comes up", file=sys.stderr)
    return None


def cmd_stray(a, deps: Deps) -> int:
    lines, bad = stray_lines(deps)
    for ln in lines:
        print(ln)
    return 1 if bad else 0


# ---------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--pool", default=None, help="the pool id (6 hex); default: the one "
                                                    "pool here that is not down")
        p.add_argument("--region", default="us-east-1")
        p.add_argument("--parallel", type=int, default=20,
                       help="ssh / rsync / launch calls at once")

    up = sub.add_parser("up", help="launch the pool's clusters and start the backstop")
    common(up)
    up.add_argument("--nodes", type=int, default=20)
    up.add_argument("--deadline", default=None, help="backstop deadline, UTC ISO 8601")
    up.add_argument("--deadline-h", type=float, default=None,
                    help=f"backstop deadline in hours from now (without --deadline; default "
                         f"{DEFAULT_DEADLINE_H:g}, or the running backstop's when resuming)")
    up.add_argument("--min-backstop-h", type=float, default=1.0,
                    help="refuse when the backstop would fire sooner than this")
    up.add_argument("--creds-expire", default=None)
    up.add_argument("--retry-wait-s", type=float, default=90)
    up.add_argument("--cutoff-min", type=float, default=120,
                    help="stop retrying launches this long from now")
    up.add_argument("--attempt-timeout-min", type=float, default=25)
    up.add_argument("--stagger-s", type=float, default=10,
                    help="between starting two slots' first attempts")
    up.add_argument("--prewarm-wait-min", type=float, default=20)
    up.add_argument("--vcpu-quota", type=int, default=768)
    up.add_argument("--restart-api-server", action="store_true")
    up.add_argument("--ledger", default=LEDGER)
    up.add_argument("--dry-run", action="store_true")

    rn = sub.add_parser("run", help="start one distributed run on nodes 0..N-1")
    common(rn)
    rn.add_argument("--n", type=int, required=True)
    rn.add_argument("--nodes", default=None,
                    help="comma-separated slots / cluster names, rank order (default: the UP "
                         "nodes by slot)")
    rn.add_argument("--files", default=sc.FILES_JSON, help="corpus_files.json")
    rn.add_argument("--queries", default=None,
                    help="queries as the node sees them (s3://... recommended); default: "
                         "--local-queries staged")
    rn.add_argument("--local-queries", default=ls.LOCAL_QUERIES)
    rn.add_argument("--rounds", type=int, default=1)
    rn.add_argument("--merge-jobs", type=int, default=4)
    rn.add_argument("--barrier-timeout-s", type=float, default=2700)
    rn.add_argument("--timeout-factor", type=float, default=ls.TIMEOUT_FACTOR)
    rn.add_argument("--round-timeout-s", type=float, default=None)
    rn.add_argument("--merge-timeout-s", type=float, default=None)
    rn.add_argument("--start-window-min", type=float, default=20,
                    help="extra start barrier allowance for nodes that start up slower")
    rn.add_argument("--thp-defrag", choices=(ls.THP_AUTO, *ls.THP_MODES), default=ls.THP_AUTO,
                    help="transparent huge page defrag mode set on every node before the run "
                         "(default: auto, leave the OS default)")
    rn.add_argument("--creds-expire", default=None)
    rn.add_argument("--creds-margin", type=float, default=1.5)
    rn.add_argument("--allow-dirty", action="store_true")
    rn.add_argument("--dry-run", action="store_true")

    stt = sub.add_parser("status", help="per rank progress of a run")
    common(stt)
    stt.add_argument("--launch-id", default=None, help="default: the pool's last run")
    stt.add_argument("--write", default=None)
    stt.add_argument("--ref-log", default=None,
                     help="a finished rank's r1.log: its time-vs-files curve shapes the "
                          "projection (default: linear)")
    stt.add_argument("--n1-search-s", type=float, default=None,
                     help=f"N=1 search time (default {N1_SEARCH_S} for the {N1_FILES}-file "
                          f"corpus)")

    cr = sub.add_parser("creds", help="push fresh credentials to every node, restart the backstop")
    common(cr)
    cr.add_argument("--creds-expire", default=None)
    cr.add_argument("--deadline", default=None, help="move the backstop deadline (UTC)")
    cr.add_argument("--deadline-h", type=float, default=None,
                    help="move the backstop deadline to this many hours from now")

    dn = sub.add_parser("down", help="take every pool cluster down and close the ledger")
    common(dn)
    dn.add_argument("--confirm-timeout-s", type=float, default=600)
    dn.add_argument("--sweep-grace-s", type=float, default=30,
                    help="wait between taking things down and looking again")
    dn.add_argument("--wait-up-s", type=float, default=120,
                    help="wait this long for a running `up` to stop (then SIGTERM it)")
    dn.add_argument("--ledger", default=LEDGER)
    dn.add_argument("--restart-api-server", action="store_true")

    sy = sub.add_parser("stray", help="live instances of every SSH pool, known here or not")
    common(sy)

    ca = sub.add_parser("cancel", help="stop a run's rank jobs on all its nodes")
    common(ca)
    ca.add_argument("--launch-id", default=None, help="default: the pool's last run")
    ca.add_argument("--wait-s", type=float, default=90,
                    help="how long each job may take to end (its exit trap uploads records)")

    de = sub.add_parser("deadline", help="the backstop (started by up)")
    de.add_argument("--pool", required=True)
    de.add_argument("--at", required=True)
    de.add_argument("--creds-expire", default=None)
    de.add_argument("--sweep-grace-s", type=float, default=30)
    de.add_argument("--sweep-min", type=float, default=10,
                    help="when the credentials' expiry is unknown: keep sweeping this long "
                         "until clean (otherwise until they expire)")
    de.add_argument("--region", default="us-east-1")
    de.add_argument("--parallel", type=int, default=20)
    return ap


def main(argv=None, deps: Deps | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "run":
        a.git = None
    deps = deps or Deps(region=a.region, parallel=a.parallel)
    return {"up": cmd_up, "run": cmd_run, "status": cmd_status, "creds": cmd_creds,
            "down": cmd_down, "deadline": cmd_deadline, "stray": cmd_stray,
            "cancel": cmd_cancel}[a.cmd](a, deps)


if __name__ == "__main__":
    sys.exit(main())
