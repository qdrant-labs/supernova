"""The strong-scaling study's SSH pool (experiments/scaling/pool.py and its pool mode of
launch_scaling.run_block): the job script, the stage hash and build skip on a reused stage,
the busy-node refusal, credential handling, the records fetch / summarize read, the deadline
backstop, the ledger, and parallel ssh. SkyPilot, ssh, rsync, EC2 and S3 are fakes; nothing
here leaves the machine."""

import argparse
import calendar
import difflib
import fnmatch
import json
import os
import re
import subprocess
import sys
import threading
import time

import pytest

SCALING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "experiments", "scaling")
sys.path.insert(0, SCALING)

import launch_scaling as ls  # noqa: E402
import pool as pl  # noqa: E402
import rank_run  # noqa: E402
import scaling_common as sc  # noqa: E402

LID = "20261215T030000Z_c075c78-1a2b3c"
POOL = "abcdef"
SHA = "f" * 64
GIT = {"commit": "a" * 40, "dirty": False, "dirty_paths": []}
SECRET = {"AWS_ACCESS_KEY_ID": "AKIASENTINELKEYID0001",
          "AWS_SECRET_ACCESS_KEY": "sentinel/secret+access+key+value0002",
          "AWS_SESSION_TOKEN": "SENTINELSESSIONTOKEN0003"}
T0 = 1_797_300_000.0


def _args(**kw):
    a = argparse.Namespace(rounds=1, merge_jobs=4, barrier_timeout_s=2700,
                           timeout_factor=ls.TIMEOUT_FACTOR, round_timeout_s=None,
                           merge_timeout_s=None, thp_defrag="defer+madvise", idle_minutes=5,
                           retry_until_up=True, start_window_min=45)
    vars(a).update(kw)
    return a


# ---------------------------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------------------------
class Clock:
    def __init__(self, t=T0):
        self.t, self.lock = t, threading.Lock()

    def now(self):
        with self.lock:
            return self.t

    def sleep(self, s):
        with self.lock:
            self.t += max(0.0, s)


class FakeEc2:
    def __init__(self, instances=()):
        self.ins = {i["id"]: dict(i) for i in instances}
        self.terminated, self.filters = [], []
        self.lock = threading.Lock()

    def add(self, cluster, iid, az="us-east-1a", state="running"):
        with self.lock:
            self.ins[iid] = {"id": iid, "state": state, "az": az, "launch_unix": T0 + 60,
                             "reason": "", "type": "g5.8xlarge", "vcpus": 32,
                             "tags": {"skypilot-cluster-name": f"{cluster}-2ea4",
                                      "ray-cluster-name": f"{cluster}-2ea4"},
                             "cluster": f"{cluster}-2ea4"}

    def instances(self, filters):
        with self.lock:
            self.filters.append(filters)
            out = []
            for i in self.ins.values():
                ok = True
                for f in filters:
                    if f["Name"] == "instance-state-name":
                        ok &= i["state"] in f["Values"]
                    elif f["Name"].startswith("tag:"):
                        v = (i.get("tags") or {}).get(f["Name"][4:])
                        ok &= v is not None and any(fnmatch.fnmatchcase(v, p) for p in f["Values"])
                    elif f["Name"] == "instance-type":
                        ok &= any(fnmatch.fnmatchcase(i["type"], p) for p in f["Values"])
                out.append(dict(i)) if ok else None
            return out

    def g_vcpus_in_use(self):
        return 0

    can = (True, "DryRunOperation")

    def can_terminate(self, iid):
        self.dry_runs = getattr(self, "dry_runs", []) + [iid]
        return self.can

    def terminate(self, ids):
        with self.lock:
            self.terminated.append(list(ids))
            for x in ids:
                self.ins[x]["state"] = "shutting-down"
                self.ins[x]["reason"] = "User initiated (2026-12-15 05:30:00 GMT)"


class Runner:
    """Records every command (argv, stdin, timeout) and answers through handler(argv, input),
    which returns (rc, stdout) or None for (0, "")."""

    def __init__(self, handler=None, delay=0.0):
        self.calls, self.lock = [], threading.Lock()
        self.handler, self.delay = handler, delay
        self.inflight = self.max_inflight = 0

    def __call__(self, argv, input=None, timeout=None, log_path=None, stop=None):
        with self.lock:
            self.calls.append({"argv": list(argv), "input": input, "timeout": timeout,
                               "stop": stop})
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
        try:
            if self.delay:
                time.sleep(self.delay)
            if self.handler is None:
                r = None
            elif self.handler.__code__.co_argcount >= 3:
                r = self.handler(list(argv), input, stop)
            else:
                r = self.handler(list(argv), input)
            rc, out = r if r is not None else (0, "")
            if argv[:2] == ["sky", "status"] or argv[:2] == ["sky", "api"]:
                out = out or "[]"
            if log_path:
                with open(log_path, "a") as f:
                    f.write(out)
            return subprocess.CompletedProcess(argv, rc, out, "")
        finally:
            with self.lock:
                self.inflight -= 1

    def argvs(self):
        return [c["argv"] for c in self.calls]


class FakeProc:
    def __init__(self, argv, **kw):
        self.argv, self.kw, self.pid = argv, kw, 4_000_000


def _deps(runner, ec2=None, clock=None, popens=None):
    clock = clock or Clock()
    popens = [] if popens is None else popens

    def popen(argv, **kw):
        p = FakeProc(argv, **kw)
        popens.append(p)
        return p
    return pl.Deps(run=runner, ec2=ec2 if ec2 is not None else FakeEc2(), sleep=clock.sleep,
                   now=clock.now, popen=popen, api_check=lambda a, sky: None, parallel=20)


@pytest.fixture
def results(tmp_path, monkeypatch):
    r = tmp_path / "results"
    monkeypatch.setattr(ls, "RESULTS", str(r))
    return r


# above any Linux pid_max: never a real process, so nothing can be signalled by mistake
FAKE_BACKSTOP_PID = 2 ** 22 + 1


def _pool_with_nodes(n, pool=POOL):
    with pl.edit_state(pool) as st:
        st.update(deadline_utc="2099-01-01T00:00:00Z", backstop_creds_expire=None,
                  backstop_pid=FAKE_BACKSTOP_PID)
    for s in range(n):
        pl.update_node(pool, s, state="UP", instance_id=f"i-{s:017x}", az="us-east-1a",
                       launch_unix=T0 + 60, prewarm_done=True)


# ---------------------------------------------------------------------------------------------
# the job script
# ---------------------------------------------------------------------------------------------
def _without(lines, drop):
    drop = list(drop)
    out = []
    for ln in lines:
        if drop and ln == drop[0]:
            drop.pop(0)
            continue
        out.append(ln)
    assert not drop, f"not found in order: {drop[:1]}"
    return out


@pytest.mark.parametrize("n,rank", [(8, 0), (16, 7), (20, 19)])
def test_pool_job_differs_from_the_gang_job_only_where_listed(n, rank):
    """The whole pool rank job against the gang run script (same N, code). Allowed
    differences: the creds header / unset of SkyPilot's rank variables, unbuffered Python + the
    cargo env, the explicit rank, the stage dir keyed by hash, the EXIT trap, the stage check
    over the .files list, the skippable build, the node state (page cache drop + compaction),
    the done marker, the queries path and the timeouts. Everything else is the same."""
    from bench import launch as bl
    a = _args()
    pool_a = pl.run_args(a, n)
    old = ls.run_block(n, a, LID, "data/q.parquet", GIT, 1008)
    new = pl.job_script(n, pool_a, LID, "s3://q/x.parquet", GIT, 1008, rank, SHA)
    # creds header, unset, PYTHONUNBUFFERED, cargo env: the job header and nothing else
    head = pl.job_header(LID, rank)
    assert new.startswith(head) and "PYTHONUNBUFFERED=1" in head and ".cargo/env" in head
    assert ". \"$HOME/.scaling_creds.env\"" in head
    assert "unset SKYPILOT_NODE_RANK SKYPILOT_NUM_NODES" in head
    new = new[len(head):]
    # stage dir keyed by the stage hash instead of the launch id
    assert f"W={bl.remote_stage(LID)};" in old and f"W={ls.pool_stage(SHA)};" in new
    old = old.replace(bl.remote_stage(LID), ls.pool_stage(SHA))
    # the explicit rank instead of SkyPilot's
    old = old.replace("$SKYPILOT_NODE_RANK", "$SCALING_RANK")
    for sub in ("rank_run.py run ", "rank_run.py abort "):
        line = next(ln for ln in old.splitlines() if sub in ln)
        end = " 2>&1 | tee" if sub.endswith("run ") else " ) || log"
        old = old.replace(line, line.replace(end, " --rank $SCALING_RANK" + end, 1))
    up = next(ln for ln in old.splitlines() if "rank_run.py upload " in ln)
    old = old.replace(up, up.replace(" ) || log", " --rank $SCALING_RANK --done-marker "
                                                  "--job-rc $rc ) || log", 1))
    # queries path
    old = old.replace("--queries data/q.parquet", "--queries s3://q/x.parquet")
    # timeouts (the start barrier allows the pool's start window)
    tg, tp = ls.timeouts(n, 1008, a), ls.pool_timeouts(n, 1008, pool_a)
    for k, flag in (("barrier_s", "barrier-timeout-s"), ("round_s", "round-timeout-s"),
                    ("merge_s", "merge-timeout-s"), ("merge_wait_s", "merge-wait-timeout-s")):
        old = old.replace(f"--{flag} {tg[k]:.0f} ", f"--{flag} {tp[k]:.0f} ")
    o, w = old.splitlines(), new.splitlines()
    pr = f"{bl.RES}/novabf_scaling_{LID}/paper_run_rank$SCALING_RANK"
    w = _without(w, [f"SCALING_RANK={rank}"])
    w = _without(w, ls.pool_trap_lines(n, pool_a, LID, pr))
    w = _without(w, ls.pool_stage_check_lines(pr, SHA))
    o = _without(o, bl.build_lines(ls.EXP))
    w = _without(w, ls.pool_build_lines(pr, SHA))
    w = _without(w, ls.node_state_lines(pr))
    w = _without(w, [ls.mem_snapshot_line(f"{pr}/mem_after_scan.txt"), "SCALING_FINISHED=1"])
    assert o == w, "\n".join(difflib.unified_diff(o, w, lineterm=""))
    assert "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory" in new
    script = pl.job_script(n, pool_a, LID, "q", GIT, 1008, rank, SHA)
    assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
    assert script.index(". \"$HOME/.scaling_creds.env\"") < script.index("set -uo pipefail")


def test_pool_mode_needs_rank_and_hash():
    with pytest.raises(ValueError):
        ls.run_block(4, _args(), LID, "q", GIT, 1008, rank=None, stage_sha=SHA, pool=True)
    with pytest.raises(ValueError):
        ls.run_block(4, _args(), LID, "q", GIT, 1008, rank=1, stage_sha=None, pool=True)
    with pytest.raises(ValueError):
        ls.pool_stage("../x")


def test_rank_run_accepts_an_explicit_rank_without_skypilot_env(tmp_path, monkeypatch):
    """The pool job unsets SkyPilot's rank variables: --rank alone must pass the rank checks
    (and a gang node, without --rank, still needs $SKYPILOT_NODE_RANK)."""
    monkeypatch.delenv("SKYPILOT_NODE_RANK", raising=False)
    monkeypatch.delenv("SKYPILOT_NUM_NODES", raising=False)
    args = ["run", "--n", "8", "--rank", "5", "--launch-id", LID, "--write",
            str(tmp_path / "w"), "--corpus", str(tmp_path), "--queries", "q.parquet",
            "--res-root", str(tmp_path / "res")]
    monkeypatch.setattr(sc, "load_files", lambda *_: (_ for _ in ()).throw(RuntimeError("got on")))
    with pytest.raises(RuntimeError, match="got on"):
        rank_run.main(args)
    gang = [x for x in args if x not in ("--rank", "5")]
    assert rank_run.main(gang) == 2


# ---------------------------------------------------------------------------------------------
# the stage hash on a reused stage
# ---------------------------------------------------------------------------------------------
def _stage(root):
    for rel, body in (("a.txt", "x"), ("sub/b.py", "print(1)\n"), ("sub/deep/c", ""),
                      ("z z.txt", "space")):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return root


def _node_hash(stage):
    return subprocess.run(["bash", "-c", f"W={stage}; {ls.POOL_STAGE_SHA_SH}"],
                          capture_output=True, text=True).stdout.strip()


def test_pool_stage_hash_is_the_launchers_and_ignores_build_products(tmp_path):
    st = _stage(tmp_path / "s")
    want = ls.stage_tree_sha(str(st))
    (tmp_path / "s.files").write_text(pl.stage_manifest(str(st)))
    assert _node_hash(st) == want
    # what builds and runs leave in a reused stage is not staged code
    for rel in ("built.ok", "sub/__pycache__/b.cpython-313.pyc", "run_rank3.log",
                "nova_textscan/target/x"):
        p = st / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("junk")
    assert _node_hash(st) == want
    (st / "sub" / "b.py").write_text("print(2)\n")            # changed code
    assert _node_hash(st) != want
    (st / "sub" / "b.py").write_text("print(1)\n")
    assert _node_hash(st) == want
    (st / "a.txt").unlink()                                    # missing code
    assert _node_hash(st) != want


def test_pool_stage_check_exits_on_a_mismatch(tmp_path):
    st = _stage(tmp_path / "s")
    sha = ls.stage_tree_sha(str(st))
    (tmp_path / "s.files").write_text(pl.stage_manifest(str(st)))

    def run():
        script = "\n".join(["set -uo pipefail", f"W={st}", 'log() { echo "$*"; }',
                            *ls.pool_stage_check_lines(str(tmp_path / "pr"), sha),
                            "echo REACHED"]) + "\n"
        return subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    p = run()
    assert p.returncode == 0 and "REACHED" in p.stdout
    (tmp_path / "s.files").write_text("./a.txt\n")              # a list that is not ours
    p = run()
    assert p.returncode == 3 and "REACHED" not in p.stdout


# ---------------------------------------------------------------------------------------------
# build skip (the real bash lines, with a fake paper env python)
# ---------------------------------------------------------------------------------------------
FAKE_PY = r"""#!/bin/bash
if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then
  echo "pip ${*:3}" >> "$FAKE_LOG"
  echo "pip-output ${*:3}"
  [ -n "${FAKE_FAIL_BUILD:-}" ] && exit 1
  prev=""
  for x in "$@"; do
    if [ "$prev" = "-e" ] && [ "${x%/nova-bf}" != "$x" ]; then echo "${x%/nova-bf}" > "$FAKE_ENV"; fi
    prev="$x"
  done
  exit 0
fi
if [ "$1" = "-I" ] && [ "$2" = "-" ]; then
  cat > /dev/null
  echo "check $3" >> "$FAKE_LOG"
  [ "$(cat "$FAKE_ENV" 2>/dev/null)" = "$3" ] && exit 0
  echo "env check: NOT this stage"; exit 1
fi
exit 0
"""


@pytest.fixture
def build_env(tmp_path):
    home, fb, w = tmp_path / "home", tmp_path / "bin", tmp_path / "home" / "stages" / SHA
    for d in (home / "res", home / ".cargo", fb, w / "env"):
        d.mkdir(parents=True, exist_ok=True)
    (home / ".cargo" / "env").write_text("")
    (fb / "python").write_text(FAKE_PY)
    (fb / "cargo").write_text("#!/bin/bash\n")
    for f in ("python", "cargo"):
        os.chmod(fb / f, 0o755)
    (w / "env" / "activate.sh").write_text(f'export PATH="{fb}:$PATH"\n')
    env = {"HOME": str(home), "PATH": f"{fb}:/usr/bin:/bin", "FAKE_LOG": str(tmp_path / "log"),
           "FAKE_ENV": str(tmp_path / "env_target")}

    def run(**extra):
        (tmp_path / "log").write_text("")
        script = "\n".join(["set -uo pipefail", f"W={w}; cd $W", 'log() { echo "LOG $*"; }',
                            *ls.pool_build_lines(str(tmp_path / "pr"), SHA),
                            "echo REACHED"]) + "\n"
        (tmp_path / "pr").mkdir(exist_ok=True)
        p = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                           env={**env, **extra})
        return p, (tmp_path / "log").read_text()
    return {"run": run, "w": w, "env_target": tmp_path / "env_target", "home": home,
            "pr": tmp_path / "pr"}


def test_build_skipped_only_when_built_ok_matches_and_env_points_here(build_env):
    w, tgt, run = build_env["w"], build_env["env_target"], build_env["run"]
    # no built.ok: build, then built.ok and the env record name this stage
    p, log = run()
    assert p.returncode == 0 and "REACHED" in p.stdout, p.stdout + p.stderr
    assert "pip install" in log
    assert (w / "built.ok").read_text().strip() == SHA
    assert tgt.read_text().strip() == str(w)
    assert (build_env["home"] / "stages" / "paper_env_stage.txt").read_text().startswith(SHA)
    assert (build_env["pr"] / "build.txt").read_text().startswith("built")
    # same hash + built.ok + env pointing here: skip
    p, log = run()
    assert p.returncode == 0 and "build skipped" in p.stdout and "pip" not in log
    assert (build_env["pr"] / "build.txt").read_text().startswith("skipped")
    # built.ok of another hash: build
    (w / "built.ok").write_text("e" * 64 + "\n")
    p, log = run()
    assert "pip install" in log and (w / "built.ok").read_text().strip() == SHA
    # the env re-pointed at another stage since (built.ok still says this one): rebuild
    tgt.write_text("/home/x/stages/" + "e" * 64 + "\n")
    p, log = run()
    assert "pip install" in log and "build skipped" not in p.stdout
    assert tgt.read_text().strip() == str(w)


def test_failed_build_leaves_no_built_ok(build_env):
    w, run = build_env["w"], build_env["run"]
    (w / "built.ok").write_text("e" * 64 + "\n")
    p, _ = run(FAKE_FAIL_BUILD="1")
    assert p.returncode != 0 and "REACHED" not in p.stdout
    assert not (w / "built.ok").exists()


def _env_check(monkeypatch, w, dist_urls, origins):
    """Run POOL_ENV_CHECK_PY in-process with fake install records and module origins."""
    import importlib.metadata as md
    import importlib.util as iu

    class D:
        def __init__(self, doc):
            self.doc = doc

        def read_text(self, name):
            return json.dumps(self.doc)

    def dist(name):
        if name not in dist_urls:
            raise md.PackageNotFoundError(name)
        return D(dist_urls[name])

    class Spec:
        def __init__(self, o):
            self.origin = o
    monkeypatch.setattr(md, "distribution", dist)
    monkeypatch.setattr(iu, "find_spec", lambda m: Spec(origins[m]) if m in origins else None)
    dists, mods = ls.pool_env_targets()
    monkeypatch.setattr(sys, "argv", ["-", str(w), json.dumps(dists), json.dumps(mods)])
    with pytest.raises(SystemExit) as e:
        exec(compile(ls.POOL_ENV_CHECK_PY, "check", "exec"), {"__name__": "__main__"})
    return e.value.code


def test_env_check_wants_every_install_from_this_stage(tmp_path, monkeypatch):
    w = tmp_path / "stages" / SHA
    good = {"nova-bf": {"url": f"file://{w}/nova-bf", "dir_info": {"editable": True}},
            "rust_fetch": {"url": f"file://{w}/nova-bf/rust_io", "dir_info": {}},
            "bench": {"url": f"file://{w}", "dir_info": {"editable": True}},
            "nova-textscan": {"url": f"file://{w}/nova_textscan", "dir_info": {}}}
    origins = {"nova_bf": f"{w}/nova-bf/src/nova_bf/__init__.py",
               "bench": f"{w}/bench/__init__.py"}
    assert _env_check(monkeypatch, w, good, origins) == 0
    other = tmp_path / "stages" / ("e" * 64)
    assert _env_check(monkeypatch, w, {**good, "nova-textscan": {
        "url": f"file://{other}/nova_textscan", "dir_info": {}}}, origins) == 1
    assert _env_check(monkeypatch, w, good, {**origins,
                                             "bench": f"{other}/bench/__init__.py"}) == 1
    assert _env_check(monkeypatch, w, {k: v for k, v in good.items() if k != "rust_fetch"},
                      origins) == 1
    assert _env_check(monkeypatch, w, {**good, "bench": {"url": f"file://{w}",
                                                         "dir_info": {}}}, origins) == 1
    # rust_io from another stage (pip -e A B: the record's path is the only tie)
    assert _env_check(monkeypatch, w, {**good, "rust_fetch": {
        "url": f"file://{other}/nova-bf/rust_io", "dir_info": {}}}, origins) == 1


def _pkg(root, dist, mod):
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        f'[build-system]\nrequires = ["setuptools>=64"]\nbuild-backend = "setuptools.build_meta"\n'
        f'[project]\nname = "{dist}"\nversion = "0.1"\n'
        f'[tool.setuptools]\npackages = ["{mod}"]\n')
    (root / mod).mkdir(exist_ok=True)
    (root / mod / "__init__.py").write_text("")


def test_env_check_against_what_real_pip_records(tmp_path):
    """C1: the build's real install commands (pip -e A B, -e ., a non-editable dir) through
    real pip, offline, then the real env check: it must accept a fresh build of this stage
    and reject the env once another stage is built into it."""
    import shutil
    import importlib.util as iu
    venv = tmp_path / "venv"
    if subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)],
                      capture_output=True).returncode != 0:
        pytest.skip("venv not available")
    vpy = str(venv / "bin" / "python")
    # only pip and setuptools from this interpreter, nothing else it has installed
    tools = tmp_path / "tools"
    tools.mkdir()
    for mod in ("pip", "setuptools", "pkg_resources", "_distutils_hack"):
        spec = iu.find_spec(mod)
        if spec is None or not spec.origin:
            pytest.skip(f"{mod} not available")
        src = os.path.dirname(spec.origin)
        (tools / mod).symlink_to(src)
        for info in os.listdir(os.path.dirname(src)):
            if info.startswith(f"{mod}-") and info.endswith(".dist-info"):
                (tools / info).symlink_to(os.path.join(os.path.dirname(src), info))
    vsite = subprocess.run([vpy, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                           capture_output=True, text=True).stdout.strip()
    with open(os.path.join(vsite, "zz_tools.pth"), "w") as f:
        f.write(str(tools) + "\n")
    if subprocess.run([vpy, "-c", "import pip, setuptools.build_meta"],
                      capture_output=True).returncode:
        pytest.skip("pip / setuptools not usable in a venv")
    dists, mods = ls.pool_env_targets()
    dists.setdefault("nova-textscan", ("nova_textscan", False))
    shape = {"nova-bf": "nova_bf", "rust_fetch": "rust_fetch", "bench": "bench",
             "nova-textscan": "nova_textscan"}

    def stage(name):
        w = tmp_path / name
        for dist, (sub, _) in dists.items():
            _pkg(w / sub, dist, shape[dist])
        return w

    def build(w):
        pip = [vpy, "-m", "pip", "install", "-q", "--no-input", "--no-deps",
               "--no-build-isolation", "--no-index", "--disable-pip-version-check"]
        for argv in ([*pip, "-e", f"{w}/nova-bf", f"{w}/nova-bf/rust_io"],
                     [*pip, "-e", str(w)],
                     [*pip, "--force-reinstall", "./nova_textscan"]):
            p = subprocess.run(argv, cwd=str(w), capture_output=True, text=True,
                               env={**os.environ, "PIP_NO_CACHE_DIR": "1"})
            assert p.returncode == 0, p.stderr[-2000:]
        for d in w.rglob("build"):
            shutil.rmtree(d, ignore_errors=True)

    def check(w):
        return subprocess.run([vpy, "-I", "-", str(w), json.dumps(dists), json.dumps(mods)],
                              input=ls.POOL_ENV_CHECK_PY, cwd="/", capture_output=True,
                              text=True)
    a, b = stage("stage_a"), stage("stage_b")
    build(a)
    p = check(a)
    assert p.returncode == 0, p.stdout
    build(b)
    p = check(a)
    assert p.returncode == 1 and "rust_fetch" in p.stdout and "nova_bf" in p.stdout, p.stdout
    assert check(b).returncode == 0


# ---------------------------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def run_env(tmp_path, monkeypatch, results):
    """cmd_run's local side faked: private paths (a local WRITE), creds, a tiny stage, a
    backstop that counts as alive."""
    from bench import paths as private_paths
    real = pl._pid_is_backstop
    monkeypatch.setattr(pl, "_pid_is_backstop",
                        lambda pid, pool: pid == FAKE_BACKSTOP_PID or real(pid, pool))
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("AWS_CREDENTIAL_EXPIRATION", "2099-01-01T00:00:00Z")
    write = tmp_path / "write"
    monkeypatch.setattr(private_paths, "use", lambda *a, **k: [])
    monkeypatch.setattr(private_paths, "values",
                        lambda *a, **k: {"READ": "s3://bucket/corpus", "WRITE": str(write)})
    monkeypatch.setattr(sc, "config_problems", lambda cenv: [])
    files = tmp_path / "corpus_files.json"
    files.write_text(json.dumps({"files_total": 1008, "rows_total": 1003142655,
                                 "corpus_files_listed": 2000,
                                 "files": [{"key": f"d/f{i:05d}.parquet"} for i in range(1008)]}))

    def make_stage(a, stage):
        os.makedirs(os.path.join(stage, "experiments", "scaling"), exist_ok=True)
        with open(os.path.join(stage, "experiments", "scaling", "rank_run.py"), "w") as f:
            f.write("def resolve_rank(): pass  # --done-marker\n")
        return {"commit": GIT["commit"], "dirty": False, "dirty_paths": [], "source": "fake"}
    monkeypatch.setattr(ls, "make_stage", make_stage)
    monkeypatch.setattr(ls, "finish_stage", lambda stage: {
        "code_sha": "c" * 64, "stack_sha": "d" * 64, "stage_tree_sha": ls.stage_tree_sha(stage)})
    return {"write": write, "files": str(files)}


def _run_argv(n, files, *extra):
    return ["run", "--pool", POOL, "--n", str(n), "--files", files,
            "--queries", "s3://bucket/q.parquet", *extra]


def _main(argv, deps, git=GIT):
    a = pl.build_parser().parse_args(argv)
    a.git = git
    return {"run": pl.cmd_run, "status": pl.cmd_status, "up": pl.cmd_up, "down": pl.cmd_down,
            "creds": pl.cmd_creds, "deadline": pl.cmd_deadline,
            "stray": pl.cmd_stray, "cancel": pl.cmd_cancel}[a.cmd](a, deps)


def _free(argv, input):
    if argv[0] == "ssh" and "BUSY=" in argv[-1]:
        return 0, "PREWARM=1\nBUSY=\n"
    return None


@pytest.mark.parametrize("why", ["job", "gpu", "unreachable"])
def test_busy_node_refuses_the_run_and_starts_nothing(why, run_env, results):
    _pool_with_nodes(4)
    busy_host = pl.cluster_name(POOL, 2)

    def handler(argv, input):
        if argv[0] == "ssh" and argv[-2] == busy_host and "BUSY=" in argv[-1]:
            if why == "unreachable":
                return 255, ""
            return 0, ("PREWARM=1\nBUSY= job:/home/u/pool/x/job_r02.pid\n" if why == "job"
                       else "PREWARM=1\nBUSY= gpu:1234, python;\n")
        return _free(argv, input)
    r = Runner(handler)
    assert _main(_run_argv(4, run_env["files"]), _deps(r)) == 2
    cmds = r.argvs()
    assert all(c[0] == "ssh" and "BUSY=" in c[-1] for c in cmds)       # only the checks
    assert len(cmds) == 4
    assert not os.path.isdir(os.path.join(str(results), "launch"))      # nothing staged
    assert not pl.load_state(POOL).get("runs")


def test_run_pushes_stage_creds_and_starts_every_rank(run_env, results, capsys):
    _pool_with_nodes(5)
    r = Runner(_free, delay=0.02)
    assert _main(_run_argv(4, run_env["files"]), _deps(r)) == 0
    st = pl.load_state(POOL)
    run = st["runs"][-1]
    lid, sha = run["launch_id"], run["stage_sha"]
    assert run["nodes"] == [pl.cluster_name(POOL, s) for s in range(4)]
    calls = r.calls
    starts = [i for i, c in enumerate(calls) if "setsid nohup" in c["argv"][-1]]
    others = [i for i, c in enumerate(calls) if "setsid nohup" not in c["argv"][-1]]
    assert len(starts) == 4 and max(others) < min(starts)    # every node ready before any start
    for rk in range(4):
        host = pl.cluster_name(POOL, rk)
        mine = [c for c in calls if host in " ".join(c["argv"])]
        joined = [" ".join(c["argv"]) for c in mine]
        assert any(f"{host}:stages/{sha}/" in j for j in joined)
        assert any(f"{host}:stages/{sha}.files" in j for j in joined)
        assert any(f"job_r{rk:02d}.sh" in j and "rsync" in j for j in joined)
        creds = [c for c in mine if c["input"]]
        assert len(creds) == 1 and SECRET["AWS_SESSION_TOKEN"] in creds[0]["input"]
        assert f"bash -l pool/{lid}/job_r{rk:02d}.sh" in joined[-1]
    assert r.max_inflight > 1                                # ssh / rsync calls overlap
    ldir = os.path.join(str(results), "launch", lid)
    for rk in range(4):
        body = open(os.path.join(ldir, f"job_r{rk:02d}.sh")).read()
        assert f"SCALING_RANK={rk}\n" in body and f"W=~/stages/{sha};" in body
    manifest = open(os.path.join(ldir, "stage.files")).read()
    assert manifest == pl.stage_manifest(os.path.join(pl.pool_dir(POOL), "stage"))


def test_credentials_never_in_argv_logs_or_records(run_env, results, tmp_path, capsys):
    _pool_with_nodes(3)
    r = Runner(_free)
    deps = _deps(r)
    assert _main(_run_argv(2, run_env["files"]), deps) == 0
    assert _main(["creds", "--pool", POOL], deps) in (0, 1)
    assert _main(["status", "--pool", POOL, "--write", str(run_env["write"])], deps) == 0
    vals = list(SECRET.values())
    for c in r.calls:
        assert not any(v in x for v in vals for x in c["argv"]), c["argv"]
    pushed = [c for c in r.calls if c["input"]]
    assert pushed and all(pl.PUSH_CREDS in c["argv"][-1] for c in pushed)
    assert all("chmod 600" in c["argv"][-1] and "umask 077" in c["argv"][-1] for c in pushed)
    out = capsys.readouterr()
    assert not any(v in out.out + out.err for v in vals)
    for d, _, fs in os.walk(str(tmp_path)):
        for f in fs:
            text = open(os.path.join(d, f), errors="replace").read()
            assert not any(v in text for v in vals), os.path.join(d, f)


def test_creds_restart_the_backstop_without_creds_in_argv(run_env, results):
    _pool_with_nodes(2)
    with pl.edit_state(POOL) as s:
        s["deadline_utc"] = "2099-01-01T00:00:00Z"
    popens = []
    r = Runner(_free)
    assert _main(["creds", "--pool", POOL], _deps(r, popens=popens)) == 0
    assert len([c for c in r.calls if c["input"]]) == 2
    (p,) = popens
    assert "deadline" in p.argv and "--at" in p.argv and POOL in p.argv
    assert p.kw.get("start_new_session") is True
    assert not any(v in " ".join(p.argv) for v in SECRET.values())


def test_run_dry_run_prints_scripts_and_commands_and_runs_nothing(run_env, results, capsys):
    def boom(*a, **k):
        raise AssertionError("dry run executed a command")
    deps = _deps(Runner(lambda argv, input: boom()))
    deps.popen = boom
    assert _main(_run_argv(3, run_env["files"], "--dry-run"), deps) in (0, 1)
    out = capsys.readouterr().out
    for rk in range(3):
        assert f"--- job_r{rk:02d}.sh" in out and f"SCALING_RANK={rk}" in out
        assert f"job_r{rk:02d}.sh > pool/" in out
    for want in ("rsync -a --checksum", "push-creds", "setsid nohup", "mkdir -p"):
        assert want in out
    assert not os.path.isdir(os.path.join(str(results), "launch"))
    assert not os.path.isdir(os.path.join(pl.pool_dir(POOL), "stage"))


def test_run_records_load_with_fetch_and_summarize(run_env, results, tmp_path):
    import summarize
    _pool_with_nodes(2)
    assert _main(_run_argv(2, run_env["files"]), _deps(Runner(_free))) == 0
    lid = pl.load_state(POOL)["runs"][-1]["launch_id"]
    rec = json.load(open(os.path.join(str(results), "launch", lid, "launch.json")))
    assert rec["mode"] == "pool" and rec["n"] == 2 and rec["files"] == 1008
    # what the nodes would upload: one record per rank
    for rk in range(2):
        d = run_env["write"] / lid / "records" / f"rank{rk:05d}"
        d.mkdir(parents=True)
        (d / "node.json").write_text(json.dumps({"rank": rk, "n": 2, "launch_id": lid,
                                                 "files": 1008, "rows": 1003142655,
                                                 "rounds": 1}))
    out = tmp_path / "fetched"
    a = argparse.Namespace(launch_id=lid, write=str(run_env["write"]), out=str(out))
    assert ls.cmd_fetch(a) == 0
    ld = summarize.load_launch(str(out))
    assert ld["n"] == 2 and ld["launch_id"] == lid and ld["files"] == 1008
    assert ld["launch"]["commit"] == GIT["commit"] and ld["launch"]["thp_defrag"]
    assert sorted(ld["ranks"]) == [0, 1]


def test_pick_nodes():
    st = {"nodes": {str(s): {"slot": s, "cluster": pl.cluster_name(POOL, s), "state": "UP"}
                    for s in range(5)}}
    st["nodes"]["1"]["state"] = "gave_up"
    nodes, probs = pl.pick_nodes(st, 3, None)
    assert [x["slot"] for x in nodes] == [0, 2, 3] and not probs
    nodes, probs = pl.pick_nodes(st, 3, "r04,2," + pl.cluster_name(POOL, 0))
    assert [x["slot"] for x in nodes] == [4, 2, 0] and not probs
    assert pl.pick_nodes(st, 2, "1,2")[1]                     # slot 1 is not UP
    assert pl.pick_nodes(st, 2, "2,r02")[1]                   # twice
    assert pl.pick_nodes(st, 5, None)[1]                      # only 4 UP


# ---------------------------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------------------------
def test_status_parses_progress_in_parallel(results, tmp_path, capsys):
    _pool_with_nodes(4)
    with pl.edit_state(POOL) as s:
        s["runs"] = [{"launch_id": LID, "n": 4, "files": 1008,
                      "nodes": [pl.cluster_name(POOL, x) for x in range(4)]}]
    write = tmp_path / "w"
    sync = sc.sync_uri(str(write), LID, 1)
    os.makedirs(sync)
    for x in ("start_rank00000", "start_rank00001", "done_rank00000"):
        open(os.path.join(sync, x), "w").write("{}")
    d = os.path.join(sc.records_uri(str(write), LID), "rank00000")
    os.makedirs(d)
    open(os.path.join(d, sc.DONE_MARKER), "w").write("{}")
    pf = "\n".join(f"x per-file file={i} n={i + 1}/252 t=0 dwall=10.0 rows=1000 "
                   f"dense_cosine=0.5 structured=0.25" for i in range(126))

    def handler(argv, input):
        if argv[0] == "ssh" and "== scan" in argv[-1]:
            return 0, ("== progress\n[2026-12-15T03:00:00Z] rank 1 STEP warmup\n== job\nalive\n"
                       f"== scan\nTIMED_RUN_START\n{pf}\n")
        return None
    r = Runner(handler, delay=0.05)
    assert _main(["status", "--pool", POOL, "--write", str(write)], _deps(r)) == 0
    out = capsys.readouterr().out
    assert r.max_inflight > 1                       # one ssh per rank, at once
    assert " 126/252 " in out and "10.00s" in out and "0.5000" in out
    assert "projected search (slowest rank so far) 2520 s" in out
    assert f"{4932.63 / 2520:.2f}x" in out
    assert "barrier arrivals 2/4" in out and "job_done 1/4" in out and "merge not yet" in out


# ---------------------------------------------------------------------------------------------
# up, down, the ledger and the deadline backstop
# ---------------------------------------------------------------------------------------------
LEDGER0 = """# AWS cost ledger

## 2026-12-14 (earlier)

| instance | type | purpose | start (UTC) | end (UTC) | hours | compute | disk | total |
|---|---|---|---|---|---|---|---|---|
| other (`i-0aaa`, us-east-1a) | g5.8xlarge | something; CLOSED | 01:00:00 | 02:00:00 | 1.00 | $2.45 | ~$0.02 | ~$2.47 |
"""


def _sky_status(names):
    return json.dumps([{"name": n, "status": "UP"} for n in sorted(names)])


def _up_down_world(clock):
    """EC2 + a sky that knows its clusters: launch adds one (slot 1's first attempt is refused
    for capacity), down removes them and shuts their instances down, except slot 0's, which
    EC2 must terminate itself."""
    ec2 = FakeEc2([{"id": "i-0other", "state": "running", "az": "us-east-1a",
                    "launch_unix": T0, "reason": "", "type": "g5.8xlarge", "vcpus": 32,
                    "tags": {"skypilot-cluster-name": "bench-novabf-scaling-n8-r00-123456-2ea4"}}])
    tries, clusters = {}, set()

    def handler(argv, input):
        if argv[:2] == ["sky", "launch"]:
            name = argv[argv.index("-c") + 1]
            tries[name] = tries.get(name, 0) + 1
            if name.startswith(pl.cluster_name(POOL, 1)) and tries[name] == 1:
                return 1, "InsufficientInstanceCapacity"
            ec2.add(name, f"i-{abs(hash(name)) % 16 ** 12:012x}")
            clusters.add(name)
            return 0, "launched"
        if argv[:2] == ["sky", "status"]:
            return 0, _sky_status(clusters)
        if argv[:2] == ["sky", "down"]:
            for i in list(ec2.ins.values()):
                c = (i.get("tags") or {}).get("skypilot-cluster-name", "")
                if any(c.startswith(n) for n in argv[3:]) and not c.startswith(
                        pl.cluster_name(POOL, 0)) and i["state"] in pl.LIVE_STATES:
                    i["state"] = "shutting-down"
                    i["reason"] = "User initiated (2026-12-15 05:00:00 GMT)"
            clusters.difference_update(argv[3:])
            return 0, ""
        if argv[0] == "ssh" and pl.PREWARM_MARK in argv[-1]:
            return 0, ""
        return None
    return ec2, handler, tries


def test_up_adds_ledger_rows_and_down_closes_them(results, tmp_path, monkeypatch, capsys):
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    ledger = tmp_path / "COST_LEDGER.md"
    ledger.write_text(LEDGER0)
    clock = Clock(T0)   # 2026-12-15
    ec2, handler, tries = _up_down_world(clock)
    r = Runner(handler)
    popens = []
    deps = _deps(r, ec2, clock, popens)
    rc = _main(["up", "--pool", POOL, "--nodes", "3", "--ledger", str(ledger),
                "--creds-expire", "2099-01-01T00:00:00Z", "--stagger-s", "0"], deps)
    assert rc == 0
    launches = [c for c in r.argvs() if c[:2] == ["sky", "launch"]]
    assert all("-i" not in c and "--down" not in c for c in launches)    # no autostop
    assert all("--secret" not in c for c in launches)
    assert tries[pl.cluster_name(POOL, 1)] == 2                          # retried
    st = pl.load_state(POOL)
    assert [n["state"] for n in sorted(st["nodes"].values(), key=lambda x: x["slot"])] == \
        ["UP"] * 3
    assert all(n["instance_id"] and n["az"] and n["prewarm_done"] for n in st["nodes"].values())
    (p,) = popens                                                         # the backstop
    assert p.argv[2:6] == ["deadline", "--pool", POOL, "--at"]
    text = ledger.read_text()
    assert text.count("; OPEN |") == 3 and "## 2026-12-15" in text
    for n in st["nodes"].values():
        assert f"`{n['instance_id']}`" in text

    # down: EC2 terminates every instance first, then one sky down for the records; rows
    # closed at the termination time
    r.calls.clear()
    assert _main(["down", "--pool", POOL, "--ledger", str(ledger)], deps) == 0
    downs = [c for c in r.argvs() if c[:2] == ["sky", "down"]]
    assert len(downs) == 1 and sorted(downs[0][3:]) == sorted(
        pl.cluster_name(POOL, s) for s in range(3))
    ids = sorted(n["instance_id"] for n in st["nodes"].values())
    assert ec2.terminated == [ids]
    assert ec2.ins["i-0other"]["state"] == "running"                     # not ours
    text = ledger.read_text()
    assert "; OPEN" not in text and text.count("; CLOSED |") == 4
    for iid in ids:
        assert "| 05:30:00 |" in next(ln for ln in text.splitlines() if iid in ln)
    assert pl.load_state(POOL).get("down_utc")
    assert os.path.exists(os.path.join(pl.pool_dir(POOL), pl.DOWN))


def test_up_stops_retrying_on_stop_file(results, tmp_path, monkeypatch):
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    clock = Clock()
    stop = None

    def handler(argv, input):
        if argv[:2] == ["sky", "launch"]:
            open(stop, "w").write("stop\n")          # the person gives up mid-way
            return 1, "InsufficientInstanceCapacity"
        return None
    stop = os.path.join(pl.pool_dir(POOL), pl.STOP)
    os.makedirs(pl.pool_dir(POOL), exist_ok=True)
    r = Runner(handler)
    rc = _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                "--creds-expire", "2099-01-01T00:00:00Z"], _deps(r, FakeEc2(), clock))
    assert rc == 130
    assert len([c for c in r.argvs() if c[:2] == ["sky", "launch"]]) == 1
    assert pl.load_state(POOL)["nodes"]["0"]["state"] == "stopped"


def test_ledger_add_appends_to_an_existing_day(tmp_path):
    p = tmp_path / "L.md"
    p.write_text(LEDGER0 + "\n## 2026-12-15 (other)\n\nnotes\n")
    row = pl.ledger_row(POOL, 3, "i-0new", "us-east-1b", T0, None)
    assert pl.ledger_add(str(p), [("i-0new", row)], "2026-12-14", "x") == ["i-0new"]
    lines = p.read_text().splitlines()
    i = lines.index(row)
    assert lines[i - 1].startswith("| other (`i-0aaa`") and lines[i + 1] == ""
    assert pl.ledger_add(str(p), [("i-0new", row)], "2026-12-14", "x") == []     # once
    assert pl.ledger_close(str(p), "i-0new", T0, T0 + 1.5 * 3600)
    closed = next(ln for ln in p.read_text().splitlines() if "i-0new" in ln)
    cells = [c.strip() for c in closed.strip("|").split("|")]
    assert cells[5] == "1.50" and cells[6] == f"${1.5 * sc.PRICE_PER_HOUR:.2f}"
    assert "; CLOSED" in cells[2]
    assert not pl.ledger_close(str(p), "i-0new", T0, T0 + 10)                    # not open


def _pool_instances_world():
    mk = lambda iid, tag, state="running", key="skypilot-cluster-name": {  # noqa: E731
        "id": iid, "state": state, "az": "us-east-1a", "launch_unix": T0, "reason": "",
        "type": "g5.8xlarge", "vcpus": 32, "tags": {key: tag}}
    return FakeEc2([mk("i-p0", f"{pl.cluster_name(POOL, 0)}-2ea4"),
                    mk("i-p7", f"{pl.cluster_name(POOL, 7)}-2ea4"),
                    mk("i-p9", pl.cluster_name(POOL, 9), key="ray-cluster-name"),
                    mk("i-gone", f"{pl.cluster_name(POOL, 3)}-2ea4", state="terminated"),
                    mk("i-otherpool", f"{pl.cluster_name('123456', 0)}-2ea4"),
                    mk("i-incr", "bench-novabf-scaling-n8-r00-abcdef-2ea4"),
                    mk("i-lookalike", f"x-{pl.cluster_name(POOL, 1)}"),
                    {"id": "i-untagged", "state": "running", "tags": {}}])


def test_deadline_terminates_exactly_the_pools_instances(results, capsys):
    ec2 = _pool_instances_world()
    clock = Clock()
    listed = {pl.cluster_name(POOL, 0), pl.cluster_name(POOL, 7), "bench-novabf-scaling-n8-r00-123456"}

    def handler(argv, input):
        if argv[:2] == ["sky", "status"]:
            return 0, _sky_status(listed)
        if argv[:2] == ["sky", "down"]:
            listed.difference_update(argv[3:])
        return None
    r = Runner(handler)
    pl.update_node(POOL, 0, state="UP")
    pl.update_node(POOL, 7, state="UP")
    at = pl.utc(T0 + 3600)
    exp = pl.utc(T0 + 50 * 60)       # before the deadline: warned at once and 30 min before
    rc = _main(["deadline", "--pool", POOL, "--at", at, "--creds-expire", exp],
               _deps(r, ec2, clock))
    assert rc == 0
    assert ec2.terminated == [["i-p0", "i-p7", "i-p9"]]
    assert all(any(f["Name"].startswith("tag:") for f in fs) for fs in ec2.filters)
    downs = [c for c in r.argvs() if c[:2] == ["sky", "down"]]
    assert downs == [["sky", "down", "-y", pl.cluster_name(POOL, 0), pl.cluster_name(POOL, 7)]]
    out = capsys.readouterr().out
    assert "expire before the deadline" in out
    assert "WARNING: the credentials expire at" in out
    assert os.path.exists(os.path.join(pl.pool_dir(POOL), pl.STOP))
    # the credentials expire before the deadline: it fires while they still work
    assert T0 + 50 * 60 - pl.CREDS_MARGIN_S <= clock.now() < T0 + 50 * 60
    assert "credentials about to expire" in out


def test_deadline_exits_quietly_after_down(results):
    ec2 = _pool_instances_world()
    os.makedirs(pl.pool_dir(POOL))
    open(os.path.join(pl.pool_dir(POOL), pl.DOWN), "w").write("x")
    r = Runner()
    assert _main(["deadline", "--pool", POOL, "--at", pl.utc(T0 + 60)],
                 _deps(r, ec2, Clock())) == 0
    assert ec2.terminated == [] and r.calls == []


def test_pool_names_are_ours():
    nm = pl.cluster_name(POOL, 3)
    assert nm == "bench-novabf-pool-r03-abcdef"
    # SkyPilot's own cluster name rule (sky/utils/constants.py CLUSTER_NAME_VALID_REGEX)
    assert re.fullmatch(r"[a-zA-Z]([-_.a-zA-Z0-9]*[a-zA-Z0-9])?", nm) and len(nm) <= 63
    assert pl.is_pool_cluster(nm, POOL) and pl.is_pool_cluster(nm + "-2ea4", POOL)
    assert not pl.is_pool_cluster(pl.cluster_name("123456", 3), POOL)
    i = {"tags": {"skypilot-cluster-name": nm + "-2ea4"}}
    assert pl.cluster_of(i, POOL) == nm
    assert pl.ended_unix({"reason": "User initiated (2026-12-15 01:51:42 GMT)"}) == \
        calendar.timegm((2026, 12, 15, 1, 51, 42, 0, 0, 0))
    assert pl.ended_unix({"reason": ""}) is None


# ---------------------------------------------------------------------------------------------
# fix round 1
# ---------------------------------------------------------------------------------------------
def test_start_command_returns_at_once_and_records_the_job_pid(tmp_path):
    """R1: through a pipe (as ssh waits for EOF on the remote command's stdout) the start
    command returns at once, and its pid file names the job's own bash."""
    import signal
    home = tmp_path / "home"
    d = home / pl.remote_dir("L")
    d.mkdir(parents=True)
    (d / "job_r00.sh").write_text("sleep 4\n")
    t0 = time.time()
    subprocess.run(["bash", "-c", f"bash -c {pl.shlex.quote(pl.start_command('L', 0))} | cat"],
                   cwd=str(tmp_path), env={**os.environ, "HOME": str(home)}, timeout=30,
                   capture_output=True)
    took = time.time() - t0
    pid = int((d / "job_r00.pid").read_text().strip())
    args = ""
    try:
        # setsid -> nohup -> bash exec one after another: read until the job's bash is there
        t_end = time.time() + 2
        while time.time() < t_end:
            try:
                args = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode()
            except OSError:
                args = ""
            if args.startswith("bash -l "):
                break
            time.sleep(0.02)
    finally:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            pass
    assert took < 2.5, f"held the channel for {took:.1f} s"
    assert args.startswith("bash -l ") and "job_r00.sh" in args, args


def test_job_header_gives_what_skypilots_wrapper_gave(tmp_path):
    """R2: unbuffered Python and the node's own cargo env, as SkyPilot's job wrapper did."""
    h = pl.job_header(LID, 0)
    assert "export PYTHONUNBUFFERED=1" in h
    home = tmp_path / "h"
    (home / ".cargo").mkdir(parents=True)
    (home / ".cargo" / "env").write_text("export FROM_CARGO_ENV=yes\n")
    (home / ".scaling_creds.env").write_text("")
    p = subprocess.run(["bash", "-c", h + 'echo "$FROM_CARGO_ENV $PYTHONUNBUFFERED '
                        '$CUDA_VISIBLE_DEVICES"'],
                       env={"HOME": str(home), "PATH": "/usr/bin:/bin"}, capture_output=True,
                       text=True)
    assert p.stdout.strip() == "yes 1 0"      # R5: the GPU as SkyPilot's jobs saw it


@pytest.mark.parametrize("case", ["soon", "creds", "none"])
def test_run_refuses_when_the_backstop_would_end_it(case, run_env, results, capsys):
    """R3: the backstop (deadline, or its credentials' expiry) must leave time for the run."""
    _pool_with_nodes(4)
    with pl.edit_state(POOL) as st:
        if case == "soon":
            st["deadline_utc"] = pl.utc(T0 + 1800)
        elif case == "creds":
            st["backstop_creds_expire"] = pl.utc(T0 + 1800)
        else:
            st.pop("deadline_utc")
    r = Runner(_free)
    assert _main(_run_argv(4, run_env["files"]), _deps(r)) == 2
    assert r.calls == []
    assert "pool.py creds --deadline-h" in capsys.readouterr().out


def test_skipped_build_labels_the_install_log(build_env):
    """R4: a skipped build's records carry the earlier build's install log, labelled."""
    run = build_env["run"]
    run()                                                    # builds
    res = build_env["home"] / "res" / "install.log"
    assert "pip-output" in res.read_text() and "build skipped" not in res.read_text()
    p, log = run()                                           # skips
    assert "build skipped" in p.stdout
    text = res.read_text()
    assert text.startswith("build skipped in this run") and "pip-output" in text


def test_run_refuses_while_another_run_holds_the_pool(run_env, results):
    """R4: one `pool.py run` at a time."""
    _pool_with_nodes(2)
    r = Runner(_free)
    with pl.exclusive(POOL, pl.RUN_LOCK) as mine:
        assert mine
        assert _main(_run_argv(2, run_env["files"]), _deps(r)) == 2
    assert r.calls == []


def test_no_launch_dir_when_staging_fails(run_env, results, monkeypatch):
    """R4: the launch dir is created only once the stage is there."""
    _pool_with_nodes(2)
    monkeypatch.setattr(ls, "make_stage", lambda a, stage: None)
    assert _main(_run_argv(2, run_env["files"]), _deps(Runner(_free))) == 2
    assert not os.path.isdir(os.path.join(str(results), "launch"))


def test_run_refuses_a_node_still_prewarming(run_env, results):
    """R4: a node whose prewarm job has not finished takes no rank."""
    _pool_with_nodes(3)
    slow = pl.cluster_name(POOL, 1)

    def handler(argv, input):
        if argv[0] == "ssh" and "BUSY=" in argv[-1]:
            return 0, ("PREWARM=0\nBUSY=\n" if argv[-2] == slow else "PREWARM=1\nBUSY=\n")
        return None
    r = Runner(handler)
    assert _main(_run_argv(3, run_env["files"]), _deps(r)) == 2
    assert all("BUSY=" in c["argv"][-1] for c in r.calls)
    assert pl.load_state(POOL)["nodes"]["1"]["prewarm_done"] is False


def test_stoppable_run_ends_the_command_group(tmp_path):
    """M1: a command run with stop= is in its own session and is ended once stop() is true."""
    t0 = time.time()
    p = pl._run(["bash", "-c", f"sleep 30 & echo $! > {tmp_path}/child; wait"], timeout=60,
                stop=lambda: time.time() > t0 + 0.5)
    assert p.returncode == 130 and time.time() - t0 < 20
    child = int((tmp_path / "child").read_text())
    time.sleep(0.2)
    assert not os.path.exists(f"/proc/{child}") or \
        open(f"/proc/{child}/stat").read().split()[2] == "Z"


def test_ctrl_c_stops_up_cancels_and_downs(results, tmp_path, monkeypatch):
    """M1: SIGINT during `up` ends every attempt (no relaunch), cancels their requests and
    downs every slot that is not UP."""
    import signal
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    started, seen = threading.Event(), set()

    def handler(argv, input, stop):
        if argv[:2] == ["sky", "launch"]:
            name = argv[argv.index("-c") + 1]
            if name in seen:
                return 1, "relaunched"             # without the fix: fail fast, not hang
            seen.add(name)
            if len(seen) == 2:
                started.set()
            t_end = time.time() + 10
            while not (stop and stop()) and time.time() < t_end:
                time.sleep(0.02)
            return 130, ""
        if argv[:3] == ["sky", "api", "status"]:
            c = argv[argv.index("-c") + 1] if "-c" in argv else pl.cluster_name(POOL, 0)
            return 0, json.dumps([{"request_id": f"req-{c}", "name": "sky.launch",
                                   "status": "RUNNING", "cluster_name": c}])
        return None
    r = Runner(handler)
    threading.Thread(target=lambda: (started.wait(10), time.sleep(0.2),
                                     os.kill(os.getpid(), signal.SIGINT)), daemon=True).start()
    before = signal.getsignal(signal.SIGINT)
    rc = _main(["up", "--pool", POOL, "--nodes", "2", "--ledger", str(tmp_path / "L.md"),
                "--creds-expire", "2099-01-01T00:00:00Z", "--stagger-s", "0"],
               _deps(r, FakeEc2(), Clock()))
    assert rc == 130
    assert signal.getsignal(signal.SIGINT) is before
    argvs = r.argvs()
    assert len([c for c in argvs if c[:2] == ["sky", "launch"]]) == 2     # no relaunch
    cancelled = {x for c in argvs if c[:3] == ["sky", "api", "cancel"] for x in c[4:]}
    assert {f"req-{pl.cluster_name(POOL, s)}" for s in range(2)} <= cancelled
    downed = {x for c in argvs if c[:2] == ["sky", "down"] for x in c[3:]}
    assert {pl.cluster_name(POOL, s) for s in range(2)} <= downed
    assert os.path.exists(os.path.join(pl.pool_dir(POOL), pl.STOP))
    assert {n["state"] for n in pl.load_state(POOL)["nodes"].values()} == {"stopped"}


def test_down_waits_for_up_and_a_late_node_is_not_kept(results, tmp_path, monkeypatch):
    """M2: `down` during an attempt that then gets capacity: `up` does not hand the node over
    (STOP), `down` waits for `up`, and in the end nothing is live and no row is open."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    ledger = tmp_path / "L.md"
    ledger.write_text(LEDGER0)
    ec2, clusters, reqs = FakeEc2(), set(), {}
    stop_file = os.path.join(pl.pool_dir(POOL), pl.STOP)
    in_launch = threading.Event()

    def handler(argv, input):
        if argv[:2] == ["sky", "launch"]:
            name = argv[argv.index("-c") + 1]
            reqs[name] = "req-1"
            in_launch.set()
            while not os.path.exists(stop_file):     # capacity arrives as down starts
                time.sleep(0.02)
            ec2.add(name, "i-0late")
            clusters.add(name)
            reqs.pop(name, None)
            return 0, "launched"
        if argv[:2] == ["sky", "status"]:
            return 0, _sky_status(clusters)
        if argv[:3] == ["sky", "api", "status"]:
            return 0, json.dumps([{"request_id": v, "name": "sky.launch", "status": "RUNNING",
                                   "cluster_name": k} for k, v in reqs.items()])
        if argv[:2] == ["sky", "down"]:
            for i in ec2.ins.values():
                if any(i["cluster"].startswith(n) for n in argv[3:]):
                    i["state"] = "shutting-down"
                    i["reason"] = "User initiated (2026-12-15 03:00:00 GMT)"
            clusters.difference_update(argv[3:])
        return None
    r = Runner(handler)
    deps = _deps(r, ec2, Clock())
    up = threading.Thread(target=lambda: _main(
        ["up", "--pool", POOL, "--nodes", "1", "--ledger", str(ledger), "--creds-expire",
         "2099-01-01T00:00:00Z", "--stagger-s", "0"], deps))
    up.start()
    assert in_launch.wait(10)
    rc = _main(["down", "--pool", POOL, "--ledger", str(ledger), "--wait-up-s", "20"], deps)
    up.join(20)
    assert not up.is_alive() and rc == 0
    st = pl.load_state(POOL)
    assert st["nodes"]["0"]["state"] != "UP"
    assert ec2.ins["i-0late"]["state"] == "shutting-down"
    text = ledger.read_text()
    assert "; OPEN" not in text and "`i-0late`" in text          # brief instance: row closed
    assert os.path.exists(os.path.join(pl.pool_dir(POOL), pl.DOWN))


def test_down_cancels_in_flight_requests_and_resweeps(results, tmp_path):
    """M2: `down` cancels the pool's requests and looks again after a grace period: an
    instance that appears after the first look is terminated, and its row added and closed
    (M6)."""
    _pool_with_nodes(1)
    ledger = tmp_path / "L.md"
    ledger.write_text(LEDGER0)
    ec2 = FakeEc2()
    ec2.add(pl.cluster_name(POOL, 0), "i-00000000000000000", state="terminated")
    ec2.ins["i-00000000000000000"]["reason"] = "User initiated (2026-12-15 04:00:00 GMT)"
    pending = {"req-9": pl.cluster_name(POOL, 3)}
    looks = []
    orig = ec2.instances

    def instances(filters):
        looks.append(1)
        if len(looks) == 2:              # capacity arrived for the request just cancelled
            ec2.add(pl.cluster_name(POOL, 3), "i-0brief")
        return orig(filters)
    ec2.instances = instances

    def handler(argv, input):
        if argv[:3] == ["sky", "api", "status"]:
            return 0, json.dumps([{"request_id": k, "name": "sky.launch", "status": "RUNNING",
                                   "cluster_name": v} for k, v in pending.items()])
        if argv[:3] == ["sky", "api", "cancel"]:
            for x in argv[4:]:
                pending.pop(x, None)
        return None
    r = Runner(handler)
    assert _main(["down", "--pool", POOL, "--ledger", str(ledger)], _deps(r, ec2, Clock())) == 0
    assert ["sky", "api", "cancel", "-y", "req-9"] in r.argvs()
    assert ec2.terminated == [["i-0brief"]]
    text = ledger.read_text()
    row = next(ln for ln in text.splitlines() if "`i-0brief`" in ln)
    assert "; CLOSED" in row and "not recorded by `up`" in row and "| 05:30:00 |" in row
    assert "; OPEN" not in text


@pytest.mark.parametrize("how", ["terminate_ignored", "ec2_error"])
def test_down_leaves_the_backstop_armed_when_not_confirmed(how, results, tmp_path, capsys):
    """M3: DOWN (which disarms the backstop) is written only after EC2 confirms."""
    _pool_with_nodes(1)
    ec2 = FakeEc2()
    ec2.add(pl.cluster_name(POOL, 0), "i-00000000000000000")
    if how == "terminate_ignored":
        ec2.terminate = lambda ids: None
    else:
        def bad(filters):
            raise RuntimeError("ExpiredToken")
        ec2.instances = bad
    rc = _main(["down", "--pool", POOL, "--ledger", str(tmp_path / "L.md"),
                "--confirm-timeout-s", "30"], _deps(Runner(), ec2, Clock()))
    assert rc == 1
    assert not os.path.exists(os.path.join(pl.pool_dir(POOL), pl.DOWN))
    assert os.path.exists(os.path.join(pl.pool_dir(POOL), pl.STOP))
    assert "backstop stays ARMED" in capsys.readouterr().err
    assert not pl.load_state(POOL).get("down_utc")


def test_up_refuses_a_past_deadline_and_reports_an_early_fire(results, tmp_path, monkeypatch,
                                                              capsys):
    """M4."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    r = Runner()
    assert _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                  "--creds-expire", "2099-01-01T00:00:00Z", "--deadline",
                  pl.utc(T0 - 60)], _deps(r, FakeEc2(), Clock())) == 2
    assert "in the past" in capsys.readouterr().err and r.calls == []
    assert _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                  "--creds-expire", pl.utc(T0 + 2 * 3600), "--dry-run"],
                 _deps(r, FakeEc2(), Clock())) == 0
    assert f"backstop fires at {pl.utc(T0 + 2 * 3600 - pl.CREDS_MARGIN_S)}, BEFORE" in \
        capsys.readouterr().out


def test_status_warns_about_the_backstops_credentials():
    """M4."""
    st = {"deadline_utc": pl.utc(T0 + 6 * 3600), "backstop_creds_expire": pl.utc(T0 + 3600)}
    assert any("FIRES EARLY" in x for x in pl.backstop_warnings(st, T0))
    assert any("EXPIRED" in x for x in pl.backstop_warnings(st, T0 + 7200))
    st["backstop_creds_expire"] = pl.utc(T0 + 8 * 3600)
    assert pl.backstop_warnings(st, T0) == []


def test_backstop_cancels_resweeps_and_records_terminations(results, tmp_path):
    """M5: the backstop cancels the pool's requests, terminates by tag, looks again until
    clean, and records what it terminated so a later `down` closes rows with those times even
    after EC2 has forgotten the instances."""
    _pool_with_nodes(1)
    pl.update_node(POOL, 0, instance_id="i-0node", launch_unix=T0 + 60)
    ec2 = FakeEc2()
    ec2.add(pl.cluster_name(POOL, 0), "i-0node")
    pending = {"req-5": pl.cluster_name(POOL, 4)}
    looks = []
    orig = ec2.instances

    def instances(filters):
        looks.append(1)
        if len(looks) == 3:
            ec2.add(pl.cluster_name(POOL, 4), "i-0late")
        return orig(filters)
    ec2.instances = instances

    def handler(argv, input):
        if argv[:3] == ["sky", "api", "status"]:
            return 0, json.dumps([{"request_id": k, "name": "sky.launch", "status": "PENDING",
                                   "cluster_name": v} for k, v in pending.items()])
        if argv[:3] == ["sky", "api", "cancel"]:
            for x in argv[4:]:
                pending.pop(x, None)
        return None
    r = Runner(handler)
    clock = Clock()
    assert _main(["deadline", "--pool", POOL, "--at", pl.utc(T0 + 60)],
                 _deps(r, ec2, clock)) == 0
    assert ["sky", "api", "cancel", "-y", "req-5"] in r.argvs()
    assert sorted(x for t in ec2.terminated for x in t) == ["i-0late", "i-0node"]
    term = pl.load_state(POOL)["terminated"]
    assert set(term) == {"i-0late", "i-0node"} and term["i-0node"]["by"] == "deadline"
    # later, EC2 no longer lists them: down closes the row at the recorded time, not now
    ledger = tmp_path / "L.md"
    ledger.write_text(LEDGER0)
    pl.ledger_add(str(ledger), [("i-0node", pl.ledger_row(POOL, 0, "i-0node", "us-east-1a",
                                                         T0 + 60, None))], "2026-12-15", "x")
    ec2.ins.clear()
    clock.sleep(5 * 3600)
    assert _main(["down", "--pool", POOL, "--ledger", str(ledger)],
                 _deps(Runner(), ec2, clock)) == 0
    row = next(ln for ln in ledger.read_text().splitlines() if "`i-0node`" in ln)
    assert "; CLOSED" in row
    assert f"| {time.strftime('%H:%M:%S', time.gmtime(term['i-0node']['unix']))} |" in row


def test_stray_lists_every_pools_live_instances(results, capsys):
    """M7: live instances of any pool, known on this machine or not."""
    _pool_with_nodes(1)
    ec2 = _pool_instances_world()
    assert _main(["stray"], _deps(Runner(), ec2, Clock())) == 1
    out = capsys.readouterr().out
    assert f"pool {POOL}: 3 live instance(s) (i-p0, i-p7, i-p9): known here" in out
    assert "pool 123456: 1 live instance(s) (i-otherpool): NOT KNOWN on this machine" in out
    assert "i-incr" not in out and "i-gone" not in out


def test_up_does_not_keep_a_node_that_came_up_after_stop(results, tmp_path, monkeypatch):
    """M2: an attempt that succeeds after STOP was written downs its cluster instead of
    recording it UP (a `down` may already be past it)."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    stop = os.path.join(pl.pool_dir(POOL), pl.STOP)

    def handler(argv, input):
        if argv[:2] == ["sky", "launch"]:
            open(stop, "w").write("down\n")       # `down` starts while this attempt runs
            return 0, "launched"
        return None
    r = Runner(handler)
    rc = _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                "--creds-expire", "2099-01-01T00:00:00Z", "--stagger-s", "0"],
               _deps(r, FakeEc2(), Clock()))
    assert rc == 130
    assert pl.load_state(POOL)["nodes"]["0"]["state"] == "stopped"
    assert ["sky", "down", "-y", pl.cluster_name(POOL, 0)] in r.argvs()
    assert not (tmp_path / "L.md").exists() or "; OPEN" not in (tmp_path / "L.md").read_text()



# ---------------------------------------------------------------------------------------------
# fix round 2
# ---------------------------------------------------------------------------------------------
def _ps_alive(pid):
    try:
        return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
    except OSError:
        return False


def test_cancel_command_stops_the_whole_job_group(tmp_path):
    """R6: the job's TERM trap runs only once its foreground pipeline ends, so the cancel
    signals the whole group: the job ends promptly, its trap runs, nothing is left."""
    home = tmp_path / "home"
    d = home / pl.remote_dir("L")
    d.mkdir(parents=True)
    (d / "job_r00.sh").write_text(
        f"trap 'echo trapped > {tmp_path}/trap; exit 143' TERM\n"
        f"sleep 60 | cat\n")
    env = {**os.environ, "HOME": str(home)}
    subprocess.run(["bash", "-c", pl.start_command("L", 0)], cwd=str(tmp_path), env=env,
                   capture_output=True, timeout=30)
    pid = int((d / "job_r00.pid").read_text())
    group, t_end = [], time.time() + 5
    while time.time() < t_end and len(group) < 3:          # bash, sleep, cat started
        time.sleep(0.05)
        group = subprocess.run(["pgrep", "-g", str(pid)], capture_output=True,
                               text=True).stdout.split()
    assert len(group) >= 3, group
    t0 = time.time()
    p = subprocess.run(["bash", "-c", pl.cancel_command("L", 0, 20)], env=env,
                       capture_output=True, text=True, timeout=60)
    assert "CANCEL=stopped" in p.stdout, p.stdout + p.stderr
    assert time.time() - t0 < 10
    assert not any(_ps_alive(int(x)) for x in group)
    assert (tmp_path / "trap").read_text().strip() == "trapped"


def test_cancel_command_never_signals_a_pid_that_is_not_the_job(tmp_path):
    """R6: a stale pid file naming some other process: nothing is signalled."""
    home = tmp_path / "home"
    d = home / pl.remote_dir("L")
    d.mkdir(parents=True)
    other = subprocess.Popen(["sleep", "30"], start_new_session=True)
    try:
        (d / "job_r00.pid").write_text(f"{other.pid}\n")
        p = subprocess.run(["bash", "-c", pl.cancel_command("L", 0, 5)],
                           env={**os.environ, "HOME": str(home)}, capture_output=True,
                           text=True, timeout=30)
        assert "CANCEL=pid-is-not-the-job" in p.stdout
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()


def test_cancel_runs_on_every_node_of_the_run_and_reports(results, capsys):
    """R6: `pool.py cancel` runs the cancel on all the run's nodes and reports the rest."""
    _pool_with_nodes(3)
    names = [pl.cluster_name(POOL, s) for s in range(3)]
    with pl.edit_state(POOL) as st:
        st["runs"] = [{"launch_id": LID, "n": 3, "nodes": names}]

    def handler(argv, input):
        if argv[0] == "ssh" and "CANCEL=" in argv[-1]:
            return 0, ("CANCEL=still-running:123 \n" if argv[-2] == names[2]
                       else "CANCEL=stopped\n")
        return None
    r = Runner(handler)
    assert _main(["cancel"], _deps(r)) == 1
    hosts = sorted(c["argv"][-2] for c in r.calls)
    assert hosts == sorted(names)
    assert all(f"job_r{k:02d}" in c["argv"][-1] for k, c in
               enumerate(sorted(r.calls, key=lambda c: c["argv"][-2])))
    out = capsys.readouterr().out
    assert "rank  2" in out and "still-running" in out and "1 node(s) still running" in out


def test_run_refuses_without_a_live_backstop(run_env, results, capsys):
    """R7: a deadline on record is not enough: the backstop process must be alive."""
    _pool_with_nodes(2)
    with pl.edit_state(POOL) as st:
        st["backstop_pid"] = None
    r = Runner(_free)
    assert _main(_run_argv(2, run_env["files"]), _deps(r)) == 2
    assert r.calls == []
    assert "backstop process is not running" in capsys.readouterr().out


def test_down_not_confirmed_while_requests_cannot_be_listed(results, tmp_path, capsys):
    """M8: an API server that does not answer may hide a provisioning launch."""
    _pool_with_nodes(1)
    r = Runner(lambda argv, input: (1, "") if argv[:3] == ["sky", "api", "status"] else None)
    rc = _main(["down", "--pool", POOL, "--ledger", str(tmp_path / "L.md"),
                "--confirm-timeout-s", "60"], _deps(r, FakeEc2(), Clock()))
    assert rc == 1
    assert "requests unknown" in capsys.readouterr().err
    assert not os.path.exists(os.path.join(pl.pool_dir(POOL), pl.DOWN))


def test_backstop_terminates_before_asking_the_api_server(results):
    """M9: the backstop's EC2 terminate comes first; its API server calls are short."""
    _pool_with_nodes(1)
    events = []
    ec2 = FakeEc2()
    ec2.add(pl.cluster_name(POOL, 0), "i-0node")
    term = ec2.terminate
    ec2.terminate = lambda ids: (events.append("terminate"), term(ids))

    def handler(argv, input):
        events.append(" ".join(argv[:3]))
        return None
    r = Runner(handler)
    assert _main(["deadline", "--pool", POOL, "--at", pl.utc(T0 + 60)],
                 _deps(r, ec2, Clock())) == 0
    assert events[0] == "terminate"
    assert all(c["timeout"] <= pl.QUICK_SKY_S for c in r.calls
               if c["argv"][:2] in (["sky", "api"], ["sky", "status"]))


@pytest.mark.parametrize("late_ok", [False, True])
def test_backstop_sweeps_until_its_creds_expire_then_marks_not_clean(late_ok, results, capsys):
    """M10: the backstop keeps at it while its credentials work (not a fixed few minutes);
    a final look decides; NOT_CLEAN is a marker `stray` / `status` show, plus a desktop
    notification."""
    _pool_with_nodes(1)
    clock = Clock()
    ec2 = FakeEc2()
    ec2.add(pl.cluster_name(POOL, 0), "i-0stuck")
    exp = T0 + 3600
    real = ec2.terminate

    def terminate(ids):
        # refused (e.g. throttled) until the window's very end; then it works (a final look
        # must confirm it) or never does
        if late_ok and clock.now() >= exp:
            real(ids)
    ec2.terminate = terminate
    r = Runner()
    rc = _main(["deadline", "--pool", POOL, "--at", pl.utc(T0 + 60), "--creds-expire",
                pl.utc(exp), "--sweep-min", "1"], _deps(r, ec2, clock))
    marker = os.path.join(pl.pool_dir(POOL), pl.NOT_CLEAN)
    if late_ok:
        assert rc == 0 and not os.path.exists(marker)
        return
    assert rc == 1 and os.path.exists(marker)
    assert clock.now() >= exp                                      # swept until expiry
    assert any(c["argv"][0] == "notify-send" for c in r.calls)
    capsys.readouterr()
    assert _main(["stray"], _deps(Runner(), FakeEc2(), clock)) == 1
    assert "BACKSTOP NOT CLEAN" in capsys.readouterr().out


def test_instances_ended_by_sky_down_keep_their_end_time(results, tmp_path, monkeypatch):
    """M11: an attempt's instance ended by its clean up `sky down` is recorded then: a `down`
    hours later, after EC2 has forgotten it, closes its row at that time, not now."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    ledger = tmp_path / "L.md"
    ledger.write_text(LEDGER0)
    clock = Clock()
    ec2 = FakeEc2()
    tries = []

    def handler(argv, input):
        if argv[:2] == ["sky", "launch"]:
            tries.append(1)
            name = argv[argv.index("-c") + 1]
            if len(tries) == 1:                     # came up, then the launch failed
                ec2.add(name, "i-0brief")
                return 1, "provisioning failed"
            ec2.add(name, "i-0kept")
            return 0, "launched"
        if argv[:2] == ["sky", "down"]:
            for i in ec2.ins.values():
                if i["state"] in pl.LIVE_STATES and i["id"] == "i-0brief":
                    i["state"] = "shutting-down"
                    i["reason"] = "User initiated (2026-12-15 02:10:00 GMT)"
        if argv[0] == "ssh" and pl.PREWARM_MARK in argv[-1]:
            return 0, ""
        return None
    r = Runner(handler)
    assert _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(ledger),
                  "--creds-expire", "2099-01-01T00:00:00Z", "--stagger-s", "0"],
                 _deps(r, ec2, clock)) == 0
    del ec2.ins["i-0brief"]                         # EC2 forgets it
    clock.sleep(6 * 3600)
    assert _main(["down", "--pool", POOL, "--ledger", str(ledger)], _deps(Runner(), ec2,
                                                                         clock)) == 0
    row = next(ln for ln in ledger.read_text().splitlines() if "`i-0brief`" in ln)
    assert "; CLOSED" in row and "| 02:10:00 |" in row


def test_up_and_status_flag_live_instances_that_are_not_up_nodes(results, tmp_path,
                                                                 monkeypatch, capsys):
    """L2: a live pool instance that is no UP node's (it bills, nothing uses it) is named."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    ec2 = FakeEc2()
    ec2.add(pl.cluster_name(POOL, 7), "i-0extra")

    def handler(argv, input):
        if argv[:2] == ["sky", "launch"]:
            ec2.add(argv[argv.index("-c") + 1], "i-0up")
            return 0, "launched"
        if argv[0] == "ssh" and pl.PREWARM_MARK in argv[-1]:
            return 0, ""
        return None
    assert _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                  "--creds-expire", "2099-01-01T00:00:00Z", "--stagger-s", "0"],
                 _deps(Runner(handler), ec2, Clock())) == 0
    err = capsys.readouterr().err
    assert "i-0extra" in err and "not an UP node" in err and "i-0up" not in err
    assert any("i-0extra" in x for x in pl.unexpected_live(POOL, _deps(Runner(), ec2)))


def test_up_refuses_a_backstop_that_would_fire_too_soon(results, tmp_path, monkeypatch,
                                                         capsys):
    """L3."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    r = Runner()
    assert _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                  "--creds-expire", pl.utc(T0 + 40 * 60)], _deps(r, FakeEc2(), Clock())) == 2
    assert "under 1 h from now" in capsys.readouterr().err and r.calls == []


def test_up_and_creds_refuse_a_backstop_that_could_not_terminate(results, tmp_path,
                                                                  monkeypatch, capsys):
    """L4 / round 3: a dry-run terminate decides, but only on a real pool instance. Against
    the placeholder (no instance yet) an Unauthorized answer only warns; the first node that
    comes up is checked again, and a refusal there stops `up` (STOP, loud) before it launches
    more."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    ec2 = FakeEc2()
    ec2.can = (False, "UnauthorizedOperation")
    launched, tried = [], set()

    def handler(argv, input, stop):
        if argv[:2] == ["sky", "launch"]:
            name = argv[argv.index("-c") + 1]
            if name != pl.cluster_name(POOL, 0):
                if name in tried:
                    return 1, "relaunched"       # without a stop: fail fast, not hang
                tried.add(name)
                # the other slots are still provisioning when the first node's check runs
                t_end = time.time() + 10
                while not stop() and time.time() < t_end:
                    time.sleep(0.02)
                return 130, ""
            launched.append(name)
            ec2.add(name, f"i-0{len(launched):016x}")
            return 0, "launched"
        if argv[0] == "ssh" and pl.PREWARM_MARK in argv[-1]:
            return 0, ""
        return None
    popens = []
    rc = _main(["up", "--pool", POOL, "--nodes", "3", "--ledger", str(tmp_path / "L.md"),
                "--creds-expire", "2099-01-01T00:00:00Z", "--stagger-s", "0"],
               _deps(Runner(handler), ec2, Clock(), popens))
    err = capsys.readouterr().err
    assert ec2.dry_runs[0] == pl.DUMMY_INSTANCE and "inconclusive" in err
    assert len(popens) == 1                              # armed: the placeholder cannot refuse
    assert ec2.dry_runs[1] == "i-0" + f"{1:016x}"        # the first real node, checked again
    assert "STOPPING: the backstop needs" in err
    assert os.path.exists(os.path.join(pl.pool_dir(POOL), pl.STOP))
    assert len(launched) == 1 and rc == 130              # the others were stopped
    states = {k: n["state"] for k, n in pl.load_state(POOL)["nodes"].items()}
    assert states == {"0": "UP", "1": "stopped", "2": "stopped"}
    # creds: a real instance is there, so a refusal counts; pushed, backstop not replaced
    popens.clear()
    _pool_with_nodes(1)
    ec2.add(pl.cluster_name(POOL, 0), "i-00000000000000000")
    assert _main(["creds", "--pool", POOL, "--creds-expire", "2099-01-01T00:00:00Z"],
                 _deps(Runner(), ec2, Clock(), popens)) == 1
    assert popens == []
    assert "NOT replaced" in capsys.readouterr().err


def test_placeholder_dry_run_never_refuses(results, capsys):
    """Round 3: NotFound or Unauthorized about the placeholder id says nothing either way."""
    for ans in [(False, "UnauthorizedOperation"), (None, "InvalidInstanceID.NotFound")]:
        ec2 = FakeEc2()
        ec2.can = ans
        assert pl.terminate_problem(POOL, _deps(Runner(), ec2)) is None
        ec2.add(pl.cluster_name(POOL, 0), "i-0real")
        got = pl.terminate_problem(POOL, _deps(Runner(), ec2))
        assert (got is not None) == (ans[0] is False)


def test_up_keeps_an_ignored_sighup_ignored(results, tmp_path, monkeypatch):
    """L5: under nohup a hangup stays ignored while `up` runs."""
    import signal
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    seen = {}

    def handler(argv, input):
        if argv[:2] == ["sky", "launch"]:
            seen["hup"] = signal.getsignal(signal.SIGHUP)
            seen["int"] = signal.getsignal(signal.SIGINT)
            return 0, "launched"
        if argv[0] == "ssh" and pl.PREWARM_MARK in argv[-1]:
            return 0, ""
        return None
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
               "--creds-expire", "2099-01-01T00:00:00Z", "--stagger-s", "0"],
              _deps(Runner(handler), FakeEc2(), Clock()))
        assert seen["hup"] == signal.SIG_IGN
        assert seen["int"] not in (signal.SIG_IGN, signal.default_int_handler)
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, old)


def test_default_backstop_deadline_is_8_h(results, tmp_path, monkeypatch, capsys):
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    assert _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                  "--creds-expire", "2099-01-01T00:00:00Z", "--dry-run"],
                 _deps(Runner(), FakeEc2(), Clock())) == 0
    assert f"backstop deadline {pl.utc(T0 + 8 * 3600)}" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# fix round 3
# ---------------------------------------------------------------------------------------------
class _LiveBackstop:
    """A real process whose command line reads like this pool's backstop."""

    def __enter__(self):
        self.p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)",
                                   "pool.py", "deadline", "--pool", POOL, "--at", "x"],
                                  start_new_session=True)
        t_end = time.time() + 5
        while time.time() < t_end and not pl._pid_is_backstop(self.p.pid, POOL):
            time.sleep(0.02)
        return self.p.pid

    def __exit__(self, *exc):
        self.p.kill()
        self.p.wait()


@pytest.mark.parametrize("explicit", [False, True])
def test_resumed_up_uses_or_restarts_the_running_backstop(explicit, results, tmp_path,
                                                          monkeypatch, capsys):
    """Round 3: a resumed `up` with a live backstop reports and checks that backstop's
    deadline, unless a new one is given: then the backstop is restarted with it."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    with _LiveBackstop() as pid:
        with pl.edit_state(POOL) as st:
            st.update(backstop_pid=pid, deadline_utc=pl.utc(T0 + 3 * 3600),
                      backstop_creds_expire="2099-01-01T00:00:00Z",
                      backstop_fires_utc=pl.utc(T0 + 3 * 3600))
        popens = []
        extra = ["--deadline-h", "5"] if explicit else []

        def handler(argv, input):
            if argv[:2] == ["sky", "launch"]:
                return 0, "launched"
            if argv[0] == "ssh" and pl.PREWARM_MARK in argv[-1]:
                return 0, ""
            return None
        _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
               "--creds-expire", pl.utc(T0 + 24 * 3600), "--stagger-s", "0", *extra],
              _deps(Runner(handler), FakeEc2(), Clock(), popens))
        out = capsys.readouterr().out
        st = pl.load_state(POOL)
        if explicit:
            assert len(popens) == 1 and f"--at {pl.utc(T0 + 5 * 3600)}" in " ".join(
                popens[0].argv)
            assert st["deadline_utc"] == pl.utc(T0 + 5 * 3600)
        else:
            assert popens == []
            assert f"backstop deadline {pl.utc(T0 + 3 * 3600)}" in out
            assert st["deadline_utc"] == pl.utc(T0 + 3 * 3600)


def test_resumed_up_checks_the_running_backstops_fire_time(results, tmp_path, monkeypatch,
                                                           capsys):
    """Round 3: the too-soon check applies to the backstop that is actually running."""
    for k, v in SECRET.items():
        monkeypatch.setenv(k, v)
    with _LiveBackstop() as pid:
        with pl.edit_state(POOL) as st:
            st.update(backstop_pid=pid, deadline_utc=pl.utc(T0 + 1800),
                      backstop_creds_expire=None)
        r = Runner()
        assert _main(["up", "--pool", POOL, "--nodes", "1", "--ledger", str(tmp_path / "L.md"),
                      "--creds-expire", "2099-01-01T00:00:00Z"],
                     _deps(r, FakeEc2(), Clock())) == 2
        assert "under 1 h from now" in capsys.readouterr().err and r.calls == []


def test_sweep_terminates_one_at_a_time_when_the_batch_fails(results):
    """Round 3: one bad id must not keep the others billing."""
    _pool_with_nodes(1)
    ec2 = FakeEc2()
    for k in range(3):
        ec2.add(pl.cluster_name(POOL, k), f"i-0{k}")
    real = ec2.terminate

    def terminate(ids):
        if "i-01" in ids:
            raise RuntimeError("IncorrectInstanceState")
        real(ids)
    ec2.terminate = terminate
    left = pl.sweep_pool(POOL, _deps(Runner(), ec2, Clock()), lambda m: None, "down", 30, 60)
    assert ec2.ins["i-00"]["state"] == "shutting-down"
    assert ec2.ins["i-02"]["state"] == "shutting-down"
    assert any("i-01" in x for x in left)
    assert set(pl.load_state(POOL)["terminated"]) == {"i-00", "i-02"}


def test_cancel_never_signals_the_same_rank_of_another_launch(tmp_path):
    """Round 3: the pid check names this launch's job script, not any job_rNN.sh."""
    home = tmp_path / "home"
    for lid in ("OLD", "NEW"):
        (home / pl.remote_dir(lid)).mkdir(parents=True)
    (home / pl.remote_dir("OLD") / "job_r00.sh").write_text("sleep 30\n")
    env = {**os.environ, "HOME": str(home)}
    subprocess.run(["bash", "-c", pl.start_command("OLD", 0)], cwd=str(tmp_path), env=env,
                   capture_output=True, timeout=30)
    pid = int((home / pl.remote_dir("OLD") / "job_r00.pid").read_text())
    try:
        t_end = time.time() + 2
        while time.time() < t_end and b"job_r00.sh" not in open(f"/proc/{pid}/cmdline",
                                                                 "rb").read():
            time.sleep(0.02)
        (home / pl.remote_dir("NEW") / "job_r00.pid").write_text(f"{pid}\n")   # stale / wrong
        p = subprocess.run(["bash", "-c", pl.cancel_command("NEW", 0, 2)], env=env,
                           capture_output=True, text=True, timeout=30)
        assert "CANCEL=pid-is-not-the-job" in p.stdout
        assert _ps_alive(pid)
        p = subprocess.run(["bash", "-c", pl.cancel_command("OLD", 0, 10)], env=env,
                           capture_output=True, text=True, timeout=30)
        assert "CANCEL=stopped" in p.stdout
    finally:
        try:
            os.killpg(pid, 15)
        except OSError:
            pass


@pytest.mark.parametrize("h", ["0", "-2"])
def test_creds_refuses_a_non_positive_deadline_h(h, results, capsys):
    _pool_with_nodes(1)
    r = Runner()
    assert _main(["creds", "--pool", POOL, "--creds-expire", "2099-01-01T00:00:00Z",
                  "--deadline-h", h], _deps(r, FakeEc2(), Clock())) == 2
    assert "must be above 0" in capsys.readouterr().err and r.calls == []
