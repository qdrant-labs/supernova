"""The strong-scaling study's incremental launch mode (experiments/scaling/incremental.py and
its wiring in launch_scaling.py / rank_run.py): rank plumbing, identical run identity across
ranks, and the launcher's assembly / deadline / teardown decisions with SkyPilot, EC2 and S3
replaced by fakes. Nothing here talks to SkyPilot, AWS or S3."""

import argparse
import hashlib
import json
import os
import re
import shlex
import sys

import pytest

SCALING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "experiments", "scaling")
sys.path.insert(0, SCALING)

import incremental as inc  # noqa: E402
import launch_scaling as ls  # noqa: E402
import rank_run  # noqa: E402
import scaling_common as sc  # noqa: E402

LID = "20261214T221142Z_a87b979-2d4c84"


# ---------------------------------------------------------------------------------------------
# rank plumbing
# ---------------------------------------------------------------------------------------------
def test_explicit_rank_overrides_skypilot_node_rank(monkeypatch):
    monkeypatch.setenv("SKYPILOT_NODE_RANK", "0")
    assert rank_run.resolve_rank(3) == 3
    assert rank_run.resolve_rank(0) == 0
    assert rank_run.resolve_rank(None) == 0
    monkeypatch.delenv("SKYPILOT_NODE_RANK")
    assert rank_run.resolve_rank(None) == -1
    assert rank_run.resolve_rank(None, "0") == 0


def test_upload_and_abort_use_explicit_rank(tmp_path, monkeypatch):
    """On a 1-node cluster SkyPilot says rank 0 for every node; --rank must win, or every
    rank's records would land in rank00000."""
    monkeypatch.setenv("SKYPILOT_NODE_RANK", "0")
    write = str(tmp_path / "write")
    d = tmp_path / "pr"
    d.mkdir()
    (d / "job_exit.json").write_text('{"rc": 0}')
    assert rank_run.main(["upload", "--launch-id", LID, "--write", write, "--dir", str(d),
                          "--rank", "2", "--done-marker"]) == 0
    rec = os.path.join(write, LID, "records")
    assert os.listdir(rec) == ["rank00002"]
    assert os.path.isfile(os.path.join(rec, "rank00002", "paper_run", "job_exit.json"))
    done = json.load(open(os.path.join(rec, "rank00002", inc.DONE_MARKER)))
    assert done["rank"] == 2 and done["upload_rc"] == 0
    assert rank_run.done_marker_name() == inc.DONE_MARKER

    # the marker is written even when the upload has nothing to upload
    assert rank_run.main(["upload", "--launch-id", LID, "--write", write, "--dir",
                          str(tmp_path / "missing"), "--rank", "3", "--done-marker"]) == 1
    assert json.load(open(os.path.join(rec, "rank00003", inc.DONE_MARKER)))["upload_rc"] == 1

    res = str(tmp_path / "res")
    assert rank_run.main(["abort", "--n", "4", "--rounds", "2", "--launch-id", LID, "--write",
                          write, "--rc", "1", "--rank", "3", "--res-root", res]) == 0
    for rnd in (1, 2):
        assert "failed_rank00003" in os.listdir(sc.sync_uri(write, LID, rnd))
    assert os.path.isfile(os.path.join(rank_run.rank_dir(res, LID, 3), "aborted.json"))


def test_run_refuses_explicit_rank_on_a_wrong_size_cluster(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SKYPILOT_NUM_NODES", "3")
    args = ["run", "--n", "2", "--rank", "1", "--launch-id", LID, "--write",
            str(tmp_path / "w"), "--corpus", str(tmp_path), "--queries", "q.parquet",
            "--res-root", str(tmp_path / "res")]
    assert rank_run.main(args) == 2
    assert "on a 3-node cluster" in capsys.readouterr().err
    assert not (tmp_path / "res").exists()              # refused before any work
    monkeypatch.setenv("SKYPILOT_NUM_NODES", "1")
    monkeypatch.setattr(sc, "load_files", lambda *_: (_ for _ in ()).throw(RuntimeError("got on")))
    with pytest.raises(RuntimeError, match="got on"):     # 1-node cluster: allowed past the check
        rank_run.main(args)


def _args(**kw):
    a = argparse.Namespace(rounds=1, merge_jobs=4, barrier_timeout_s=2700,
                           timeout_factor=ls.TIMEOUT_FACTOR, round_timeout_s=None,
                           merge_timeout_s=None, thp_defrag="defer+madvise", idle_minutes=5,
                           retry_until_up=True, assembly_deadline_min=60,
                           max_concurrent_launches=8, stagger_s=20, retry_wait_s=60,
                           attempt_timeout_min=30, max_deep_failures=3, max_wait_h=None,
                           creds_margin=1.5, on_short_creds=None, incremental=True,
                           creds_floor_min=20, teardown_sweeps=3, sweep_grace_s=60,
                           terminate_orphans=False)
    vars(a).update(kw)
    return a


GIT = {"commit": "a" * 40, "dirty": False}


def _task_text(n, rank, a=None):
    t = ls.task(n, a or _args(), LID, "/tmp/stage", "data/q.parquet", GIT, 1008, rank)
    return ls.dump_task(t)


def _rank_run_argv(text: str, sub: str) -> list[str]:
    line = next(ln for ln in text.splitlines()
                if f"rank_run.py {sub} " in ln and "scaling_on_exit" not in ln)
    tail = line.split(f"rank_run.py {sub} ", 1)[1]
    tail = re.split(r"\s+(?:2>&1|\)\s)", tail)[0]
    return shlex.split(tail)


@pytest.mark.parametrize("n", [4, 16])
def test_incremental_tasks_differ_only_in_rank(n):
    texts = [_task_text(n, r) for r in range(n)]
    for r, t in enumerate(texts):
        assert "SKYPILOT_NODE_RANK" not in t
        assert f"SCALING_RANK={r}\n" in t
        assert "num_nodes: 1\n" in t
        for sub in ("run", "abort", "upload"):
            argv = _rank_run_argv(t, sub)
            assert argv[argv.index("--rank") + 1] == "$SCALING_RANK", sub
        assert "--done-marker" in _rank_run_argv(t, "upload")
        norm = (t.replace(f"SCALING_RANK={r}\n", "SCALING_RANK=X\n")
                 .replace(f"-r{r:02d}\n", "-rXX\n"))
        assert norm == (texts[0].replace("SCALING_RANK=0\n", "SCALING_RANK=X\n")
                        .replace("-r00\n", "-rXX\n"))


def test_gang_task_keeps_skypilot_rank():
    t = _task_text(4, None)
    assert "num_nodes: 4\n" in t
    assert "SCALING_RANK" not in t and "--rank" not in t and "--done-marker" not in t
    assert "paper_run_rank$SKYPILOT_NODE_RANK" in t


def test_all_ranks_derive_the_same_run_identity():
    """What nova-bf's run id, the threshold exchange scope and the output prefix are built from
    (rank_run.py's --n / --launch-id / --write / --corpus / --queries / --files, the config, the
    staged code) is the same on every rank; only the rank itself differs."""
    n = 8
    argvs = [_rank_run_argv(_task_text(n, r), "run") for r in range(n)]
    assert all(a == argvs[0] for a in argvs)
    p = argparse.ArgumentParser()
    for f in ("--n", "--launch-id", "--write", "--corpus", "--queries"):
        p.add_argument(f)
    known, _ = p.parse_known_args(argvs[0])
    assert known.launch_id == LID and known.n == str(n)
    write = "s3://bucket/safe-seg/x"
    for rnd in (1, 2):
        outs = {sc.out_uri(write, LID, rnd, "us-east-1") for _ in range(n)}
        assert len(outs) == 1
    # nova-bf's run identity takes no rank at all
    results = pytest.importorskip("nova_bf.results")
    import inspect
    assert "rank" not in " ".join(inspect.signature(results.run_identity).parameters)


def test_incremental_timeouts_cover_the_assembly_window():
    a = _args()
    base = ls.timeouts(16, 1008, a)
    inc_to = ls.incremental_timeouts(16, 1008, a)
    assert inc_to["barrier_s"] > a.assembly_deadline_min * 60
    assert inc_to["round_s"] >= base["round_s"] + inc_to["barrier_s"]
    assert inc_to["merge_wait_s"] == inc_to["round_s"] + inc_to["merge_s"]
    longer = ls.incremental_timeouts(16, 1008, _args(assembly_deadline_min=120))
    assert longer["barrier_s"] - inc_to["barrier_s"] == pytest.approx(3600)


def test_incremental_sky_command_never_retries_inside_sky():
    a = _args(retry_until_up=True)
    assert "--retry-until-up" in ls.sky_command("t.yaml", "c", a)
    cmd = ls.sky_command("t.yaml", "c", a, incremental=True)
    assert "--retry-until-up" not in cmd and cmd[-3:] == ["-i", "5", "--down"]


# ---------------------------------------------------------------------------------------------
# names and quota
# ---------------------------------------------------------------------------------------------
def test_cluster_names_unique_valid_and_per_launch():
    names = inc.cluster_names(16, LID)
    assert names[0] == "bench-novabf-scaling-n16-r00-2d4c84"
    assert not inc.name_problems(names)
    other = inc.cluster_names(16, LID[:-6] + "abcdef")
    assert not set(names) & set(other)
    assert inc.name_problems(["x", "x"]) and inc.name_problems(["9bad"])
    with pytest.raises(ValueError):
        inc.launch_tag("nolaunchid")


def test_quota():
    reqs = [{"name": "sky.launch", "cluster_name": "bench-novabf-scaling-n4", "status": "PENDING"},
            {"name": "sky.launch", "cluster_name": "bench-novabf-scaling-n8-r03-abcdef"},
            {"name": "sky.launch", "cluster_name": "already-up"},
            {"name": "sky.exec", "cluster_name": "bench-novabf-scaling-n2"}]
    assert inc.pending_launch_vcpus(reqs, {"already-up"}, 32) == 4 * 32 + 32
    assert inc.quota_problem(16, 768, 64, 160, 32) is None          # 64 + 160 + 512 = 736
    assert "quota 768" in inc.quota_problem(16, 768, 96, 192, 32)


# ---------------------------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------------------------
def _cfg(**kw):
    c = inc.Settings(n=3, deadline_s=3600, job_after_up_h=4.0, poll_s=1, s3_poll_s=10,
                     stagger_s=20, retry_wait_s=60, max_concurrent=2, sweep_grace_s=0,
                     clean_poll_s=5, on_short_creds="warn")
    vars(c).update(kw)
    return c


def _st(statuses, first=None, t0=0.0):
    st = inc.new_state(LID, [f"c{r}" for r in range(len(statuses))], t0)
    for r, s in enumerate(statuses):
        st["ranks"][str(r)]["status"] = s
    st["first_up_unix"] = first
    return st


def test_assembly_decision():
    cfg = _cfg()
    assert inc.assembly_decision(_st(["up"] * 3, 0), 10, cfg) == "assembled"
    st = _st(["up", "up", "launching"], first=100)
    assert inc.assembly_decision(st, 100 + 3599, cfg) is None
    v = inc.assembly_decision(st, 100 + 3601, cfg)
    assert v.startswith("teardown: assembly deadline") and "2 of 3" in v
    # no deadline before the first node is up, unless --max-wait-h
    assert inc.assembly_decision(_st(["pending"] * 3), 10 ** 6, cfg) is None
    assert inc.assembly_decision(_st(["pending"] * 3), 10 ** 6,
                                 _cfg(max_wait_s=3600)).startswith("teardown: no node up")
    assert inc.assembly_decision(st, 101, cfg, stop=True) == "teardown: stop requested"
    assert inc.assembly_decision(st, 101, cfg, run_failed="failed_rank00000").startswith(
        "teardown: the run already failed")
    assert "rank(s) 2" in inc.assembly_decision(_st(["up", "up", "failed"], 0), 1, cfg)


def test_short_credentials():
    st = _st(["up", "pending", "pending"], first=0)
    # 1 h of the window left + 4 h x 1.5 = 7 h needed
    assert inc.creds_need_h(st, 0, _cfg()) == pytest.approx(1 + 6)
    assert inc.creds_need_h(st, 1800, _cfg()) == pytest.approx(0.5 + 6)
    down = _cfg(on_short_creds="down")
    assert inc.assembly_decision(st, 0, down, creds_left_h=6.9).startswith(
        "teardown: the credentials")
    assert inc.assembly_decision(st, 0, down, creds_left_h=7.1) is None
    assert inc.assembly_decision(st, 0, _cfg(), creds_left_h=1.0) is None   # warn, a node up
    # nothing up yet: short credentials stop the launch in either mode
    assert "no node is up yet" in inc.assembly_decision(_st(["pending"] * 3), 0, _cfg(),
                                                        creds_left_h=1.0)
    st["assembled_unix"] = 0
    assert inc.creds_need_h(st, 3600, _cfg()) == pytest.approx(3 * 1.5)


def test_next_attempts_caps_and_staggers():
    cfg = _cfg(n=4, max_concurrent=2)
    st = _st(["pending"] * 4)
    assert inc.next_attempts(st, 0, cfg, 0, None) == ["0"]
    assert inc.next_attempts(st, 10, cfg, 1, 0) == []                # stagger
    assert inc.next_attempts(st, 20, cfg, 2, 0) == []                # cap
    st["ranks"]["0"]["status"] = "launching"
    st["ranks"]["1"]["next_try_unix"] = 100                          # waiting to retry
    assert inc.next_attempts(st, 20, cfg, 1, 0) == ["2"]


def test_completion_decision():
    cfg = _cfg(run_cap_s=1000)
    st = _st(["up"] * 3, 0)
    st["assembled_unix"] = 0
    assert inc.completion_decision(st, 10, cfg, set(), set()) == ([], None)
    assert inc.completion_decision(st, 10, cfg, {"1"}, set()) == (["1"], None)
    assert inc.completion_decision(st, 10, cfg, {"0"}, {"2"}, dead=["1"]) == \
        (["0", "1", "2"], None)                      # not finished until confirmed down
    for x in st["ranks"].values():
        x["status"] = "down"
    assert inc.completion_decision(st, 10, cfg, set(), set()) == ([], "finished")
    st = _st(["up"] * 3, 0)
    st["assembled_unix"] = 0
    to_down, v = inc.completion_decision(st, 1001, cfg, set(), set())
    assert to_down == ["0", "1", "2"] and v.startswith("teardown: the run passed")
    assert inc.completion_decision(st, 10, cfg, set(), set(), stop=True)[1] == \
        "teardown: stop requested"


def test_cap_versus_credentials():
    """The credential floor acts in both phases and in either --on-short-creds mode, before
    the run cap would."""
    cfg = _cfg(run_cap_s=10 ** 6, on_short_creds="warn", creds_floor_s=1200)
    st = _st(["up"] * 3, 0)
    st["assembled_unix"] = 0
    assert inc.completion_decision(st, 10, cfg, set(), set(), creds_left_h=0.5)[1] is None
    to_down, v = inc.completion_decision(st, 10, cfg, set(), set(), creds_left_h=0.3)
    assert to_down == ["0", "1", "2"] and "credentials expire" in v
    st = _st(["up", "pending", "pending"], first=0)
    assert "credentials expire in 18 min" in inc.assembly_decision(st, 0, cfg, creds_left_h=0.3)


def test_dead_jobs():
    cfg = _cfg(dead_job_grace_s=100)
    st = _st(["up"] * 3, 0)
    st["ranks"]["1"]["job_ended_unix"] = 0
    st["ranks"]["2"]["job_ended_unix"] = 0
    assert inc.dead_jobs(st, 50, cfg, set()) == []
    assert inc.dead_jobs(st, 101, cfg, {"2"}) == ["1"]
    assert "ended without a done marker" in inc.assembly_decision(
        _st(["up", "up", "pending"], 0), 1, cfg, dead=["1"])


def test_effective_deadline_scales_with_waves():
    assert inc.effective_deadline_s(8, 3600, 8, 0, 900) == 3600
    assert inc.effective_deadline_s(16, 3600, 8, 0, 900) == 3600 + 900
    assert inc.effective_deadline_s(16, 3600, 3, 20, 900) == 3600 + 5 * 900 + 15 * 20
    a = _args(max_concurrent_launches=8, stagger_s=20)
    s16 = ls.incremental_settings(16, a, 1008)
    assert s16.deadline_s == ls.assembly_deadline_s(16, a) > 3600
    # the barrier covers the widened deadline; the cap after assembly holds no barrier allowance
    to = ls.incremental_timeouts(16, 1008, a)
    assert to["barrier_s"] > s16.deadline_s
    base = ls.timeouts(16, 1008, a)
    assert base["round_s"] + base["merge_s"] < s16.run_cap_s < to["merge_wait_s"]
    assert s16.on_short_creds == "down" and s16.creds_floor_s == 20 * 60
    assert ls.short_creds_mode(argparse.Namespace(on_short_creds=None)) == "warn"
    assert ls.short_creds_mode(argparse.Namespace(on_short_creds="warn", incremental=True)) == \
        "warn"


def test_api_server_credentials():
    mine = {"AWS_ACCESS_KEY_ID": "A", "AWS_SECRET_ACCESS_KEY": "S", "AWS_SESSION_TOKEN": "T"}
    assert inc.server_creds_verdict([], mine) == "ok"
    assert inc.server_creds_verdict([dict(mine)], mine) == "ok"
    assert inc.server_creds_verdict([{**mine, "AWS_SESSION_TOKEN": "old"}], mine) == "stale"
    assert inc.server_creds_verdict([{}], mine) == "unknown"
    assert inc.server_creds_verdict(None, mine) == "unknown"


def test_check_api_server(monkeypatch):
    mine = {"AWS_ACCESS_KEY_ID": "A", "AWS_SECRET_ACCESS_KEY": "S", "AWS_SESSION_TOKEN": "T"}
    for k, v in mine.items():
        monkeypatch.setenv(k, v)
    stale = [{**mine, "AWS_SESSION_TOKEN": "old"}]

    class S:
        stopped = 0
        reqs = []

        def requests(self, cluster=None):
            return self.reqs

        def api_stop(self):
            self.stopped += 1
            return 0
    sky = S()
    assert ls.check_api_server(argparse.Namespace(restart_api_server=False), sky, LID,
                               [dict(mine)], []) is None
    assert "--restart-api-server" in ls.check_api_server(
        argparse.Namespace(restart_api_server=False), sky, LID, stale, [])
    sky.reqs = [{"name": "sky.launch", "status": "RUNNING"}]
    assert "not restarting" in ls.check_api_server(
        argparse.Namespace(restart_api_server=True), sky, LID, stale, [])
    sky.reqs = [{"name": "sky.status-refresh", "status": "RUNNING"}]
    assert "not restarting" in ls.check_api_server(
        argparse.Namespace(restart_api_server=True), sky, LID, stale, ["x (assembling)"])
    assert sky.stopped == 0
    assert ls.check_api_server(argparse.Namespace(restart_api_server=True), sky, LID, stale,
                               []) is None
    assert sky.stopped == 1


def test_other_live_launches(tmp_path):
    for lid, ph in (("a", "assembling"), ("b", "running"), ("c", "tearing_down")):
        (tmp_path / lid).mkdir()
        (tmp_path / lid / inc.STATE).write_text(json.dumps({"phase": ph}))
    assert sorted(ls.other_live_launches("c", str(tmp_path))) == ["a (assembling)"]


def test_s3_hooks_on_a_local_tree(tmp_path):
    write = str(tmp_path / "w")
    h = ls.s3_hooks(write, LID, 3, 2)
    assert h["done_ranks"]() == set() and h["run_failed"]() is None
    sc.put_text(f"{sc.records_uri(write, LID)}/rank00001/{inc.DONE_MARKER}", "{}")
    assert h["done_ranks"]() == {"1"}
    assert "rank(s) ['1'] already ended" in h["run_failed"]()
    sc.put_text(f"{sc.sync_uri(write, LID, 1)}/failed_rank00002", "{}")
    assert "failed_rank00002" in h["run_failed"]()
    h["mark_failed"]("deadline")
    for rnd in (1, 2):
        assert "failed_launcher" in os.listdir(sc.sync_uri(write, LID, rnd))


def test_early_exit_trap_marks_failed_and_writes_done_marker(tmp_path):
    """A job that dies before rank_run.py (here: the install step) still runs abort and the
    done marker, with its exit code, through the EXIT trap."""
    import subprocess
    a = _args()
    pr = str(tmp_path / "pr")
    lines = ls.incremental_trap_lines(4, a, LID, pr)
    calls = tmp_path / "calls"
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "activate.sh").write_text(
        f'python() {{ echo "$*" >> {calls}; }}\n')
    script = "\n".join(["set -uo pipefail", "SCALING_RANK=3", f"W={tmp_path}",
                         'log() { :; }', *lines, 'WRITE=s3://x/y',
                         "false || exit 7", "SCALING_FINISHED=1"]) + "\n"
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert p.returncode == 7
    got = calls.read_text().splitlines()
    assert got[0].startswith("experiments/scaling/rank_run.py abort") and "--rc 7" in got[0]
    assert "--rank 3" in got[0] and "--rank 3" in got[1]
    assert "--done-marker --job-rc 7" in got[1]
    # a normal end does not fire it
    calls.unlink()
    ok = script.replace("false || exit 7\nSCALING_FINISHED=1", "SCALING_FINISHED=1\nexit 0")
    assert subprocess.run(["bash", "-c", ok]).returncode == 0 and not calls.exists()
    # no WRITE (the private paths never loaded): nothing it could write
    nowrite = script.replace("WRITE=s3://x/y\n", "")
    subprocess.run(["bash", "-c", nowrite])
    assert not calls.exists()


def test_incremental_run_block_has_the_trap_and_gang_does_not():
    t = _task_text(4, 2)
    assert "trap scaling_on_exit EXIT" in t and "SCALING_FINISHED=1\n  exit 0" in t
    assert "--done-marker --job-rc $rc" in t
    g = _task_text(4, None)
    assert "trap" not in g and "--job-rc" not in g


# ---------------------------------------------------------------------------------------------
# the controller against fake SkyPilot / EC2
# ---------------------------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 0.5)


class FakeProc:
    """rc 0: the cluster comes UP. rc < 0 here means: the attempt fails AFTER leaving an INIT
    cluster record (exit 1)."""

    def __init__(self, sky, name, rc, after_s):
        self.sky, self.name, self.rc, self.at = sky, name, rc, sky.clock() + after_s
        self.stopped = self.ended = False

    def poll(self):
        if self.stopped:
            return -15
        if self.sky.clock() >= self.at:
            if not self.ended:
                if self.rc == 0:
                    self.sky.recs[self.name] = {"name": self.name, "status": "UP"}
                    self.sky.jobs[self.name] = ["RUNNING"]
                elif self.rc < 0:
                    self.sky.recs[self.name] = {"name": self.name, "status": "INIT"}
            self.ended = True
            return 1 if self.rc < 0 else self.rc
        return None


class FakeSky:
    """`plan[cluster]`: list of (rc, seconds) per attempt; the last entry repeats. A launch
    still in flight has an active request until it ends or is cancelled. `late_up`: clusters
    a cancelled request still brings up once (the orphan case)."""

    def __init__(self, clock, plan, late_up=()):
        self.clock, self.plan, self.late_up = clock, plan, set(late_up)
        self.recs, self.reqs, self.downs, self.cancelled, self.started = {}, {}, [], [], []
        self.procs, self.jobs = {}, {}
        self.down_failures = {}       # cluster -> how many downs fail before one works
        self.removed_at = {}
        self.autodowns = []
        self.start_error = None

    def start(self, cmd, log_path, cluster=None):
        if self.start_error:
            raise self.start_error
        name = cluster or cmd[cmd.index("-c") + 1]
        k = sum(1 for c in self.started if c == name)
        self.started.append(name)
        rc, after = self.plan[name][min(k, len(self.plan[name]) - 1)]
        p = FakeProc(self, name, rc, after)
        self.procs[name] = p
        self.reqs[name] = [{"request_id": f"req-{name}-{k}", "name": "sky.launch",
                            "status": "RUNNING"}]
        return p

    def stop(self, proc):
        proc.stopped = True

    def clusters(self):
        for name, p in self.procs.items():
            if p.poll() is not None and not p.stopped:
                self.reqs.pop(name, None)
        return dict(self.recs)

    def requests(self, cluster=None):
        self.clusters()
        return list(self.reqs.get(cluster, []))

    def cancel(self, ids):
        self.cancelled += ids
        for name in list(self.reqs):
            if any(r["request_id"] in ids for r in self.reqs[name]):
                del self.reqs[name]
                if name in self.late_up:
                    # the request had got capacity just as it was cancelled
                    self.late_up.discard(name)
                    self.recs[name] = {"name": name, "status": "INIT"}
        return 0

    def down(self, names):
        self.downs.append(list(names))
        rc = 0
        for nm in names:
            if self.down_failures.get(nm, 0) > 0:
                self.down_failures[nm] -= 1
                rc = 1
                continue
            if self.recs.pop(nm, None) is not None:
                self.removed_at[nm] = self.clock()
            self.jobs.pop(nm, None)
        return rc

    def job_states(self, cluster):
        if cluster not in self.recs:
            return None
        return list(self.jobs.get(cluster, []))

    def api_stop(self):
        return 0

    def autodown(self, name, idle_minutes):
        self.autodowns.append((name, idle_minutes))
        return 0


class FakeEc2:
    def __init__(self, orphans=()):
        self.orphans = list(orphans)
        self.terminated = []

    def cluster_instances(self, names):
        return [{"id": f"i-{nm}", "cluster": nm + "-u1", "state": "running", "az": "us-east-1a",
                 "launch_unix": 0.0} for nm in self.orphans if nm in names]

    def terminate(self, ids):
        self.terminated += ids
        self.orphans = []


def _controller(tmp_path, plan, cfg, late_up=(), ec2=None, **kw):
    clock = Clock()
    names = list(plan)
    sky = FakeSky(clock, plan, late_up)
    cmds = {str(r): ["sky", "launch", "-c", nm, "t.yaml"] for r, nm in enumerate(names)}
    lines = []
    ctl = inc.Controller(str(tmp_path), LID, names, cmds, cfg, sky, ec2 or FakeEc2(),
                         clock=clock, sleep=clock.sleep, out=lines.append, **kw)
    return ctl, sky, clock, lines


def test_deadline_tears_down_every_cluster(tmp_path):
    plan = {"c0": [(0, 60)], "c1": [(0, 600)], "c2": [(1, 120)]}       # c2 never gets capacity
    marks = []
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(deadline_s=1800),
                                         mark_failed=marks.append)
    assert ctl.run() == 4
    st = json.load(open(tmp_path / inc.STATE))
    assert st["phase"] == "torn_down" and "assembly deadline" in st["teardown"]["why"]
    assert st["ranks"]["2"]["attempts"] > 3                            # kept retrying
    assert not sky.recs and not any(sky.reqs.values())
    assert marks and "assembly deadline" in marks[0]
    assert clock.t - st["first_up_unix"] - 1000 < 1800 + 120         # gave up close to it
    assert any("ledger:" in ln for ln in lines)


def test_launch_that_gets_capacity_during_teardown_is_downed(tmp_path):
    plan = {"c0": [(0, 30)], "c1": [(0, 10 ** 9)]}                    # c1 pending forever
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, deadline_s=600),
                                         late_up=["c1"])
    assert ctl.run() == 4
    assert "req-c1-0" in sky.cancelled
    assert not sky.recs                                               # the late c1 went down too
    assert any("c1" in d for d in sky.downs)
    assert json.load(open(tmp_path / inc.STATE))["leftovers"] == []


def test_failure_on_s3_before_assembly_tears_down(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(1, 30)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2),
                                     run_failed=lambda: "failed_rank00000")
    assert ctl.run() == 4
    assert "already failed" in json.load(open(tmp_path / inc.STATE))["teardown"]["why"]
    assert not sky.recs


def test_no_retry_tears_down_on_first_failure(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(1, 30)]}
    ctl, sky, _, _ = _controller(tmp_path, plan, _cfg(n=2, retry=False))
    assert ctl.run() == 4
    assert sky.started.count("c1") == 1 and not sky.recs


def test_short_credentials_down_mode_tears_down(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9)]}
    ctl, sky, _, _ = _controller(tmp_path, plan, _cfg(n=2, on_short_creds="down"),
                                 creds_left_h=lambda: 2.0)
    assert ctl.run() == 4
    assert "credentials" in json.load(open(tmp_path / inc.STATE))["teardown"]["why"]


def test_stop_file_tears_down(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2))
    orig = clock.sleep

    def sleep(s):
        orig(s)
        if clock.t > 1_000_100:
            open(tmp_path / inc.STOP, "w").close()
    ctl.sleep = sleep
    assert ctl.run() == 4
    assert json.load(open(tmp_path / inc.STATE))["teardown"]["why"] == "stop requested"


def test_assembled_run_downs_each_cluster_when_done(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(1, 5), (0, 50)], "c2": [(0, 100)]}
    done = set()
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(run_cap_s=10 ** 6),
                                         done_ranks=lambda: set(done))
    assert ctl.assemble()
    st = ctl.st
    assert st["phase"] == "running" and st["ranks"]["1"]["attempts"] == 2
    t_asm = clock.t
    orig = clock.sleep

    def sleep(s):
        orig(s)
        if clock.t > t_asm + 100:
            done.add("1")
        if clock.t > t_asm + 200:
            done.update({"0", "2"})
    ctl.sleep = sleep
    assert ctl.watch()
    assert st["phase"] == "finished" and not sky.recs
    assert sky.downs[0] == ["c1"]
    assert all(x["status"] == "down" and x["down_unix"] for x in st["ranks"].values())


def test_teardown_all_reports_and_terminates_orphans():
    clock = Clock()
    sky = FakeSky(clock, {})
    sky.recs = {"c0": {"name": "c0", "status": "UP"}}
    ec2 = FakeEc2(orphans=["c1"])
    out = []
    left = inc.teardown_all(["c0", "c1"], sky, ec2, out.append, clock.sleep, sweeps=2,
                            grace_s=0)
    assert left and "i-c1" in left[0] and not ec2.terminated
    ec2 = FakeEc2(orphans=["c1"])
    left = inc.teardown_all(["c0", "c1"], sky, ec2, out.append, clock.sleep, sweeps=2,
                            grace_s=0, terminate_orphans=True)
    assert ec2.terminated == ["i-c1"]


def test_interrupt_while_assembling_tears_down(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2))
    orig = clock.sleep

    fired = []

    def sleep(s):
        orig(s)
        if clock.t > 1_000_200 and not fired:
            fired.append(1)
            raise KeyboardInterrupt
    ctl.sleep = sleep
    assert ctl.run() == 130
    ctl.sleep = orig
    st = json.load(open(tmp_path / inc.STATE))
    assert st["phase"] == "torn_down" and not sky.recs and "req-c1-0" in sky.cancelled


def test_interrupt_while_watching_leaves_the_run(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2), done_ranks=set)
    orig = clock.sleep

    fired = []

    def sleep(s):
        orig(s)
        if ctl.st.get("phase") == "running" and clock.t > 1_000_500 and not fired:
            fired.append(1)
            raise KeyboardInterrupt
    ctl.sleep = sleep
    assert ctl.run() == 130
    assert set(sky.recs) == {"c0", "c1"} and not sky.downs
    assert any("watch --launch-id" in ln for ln in lines)


def test_status_lines():
    st = _st(["up", "pending"], first=0)
    lines = inc.status_lines(st, {"c0": {"status": "UP"}}, {"c1": [{"request_id": "x"}]},
                             {"0"})
    assert "sky UP" in lines[1] and "done marker yes" in lines[1]
    assert "sky absent" in lines[2] and "1 active request" in lines[2]


# ---------------------------------------------------------------------------------------------
# the review's money-risk cases
# ---------------------------------------------------------------------------------------------
def test_failed_attempt_with_a_cluster_record_is_downed_and_capped(tmp_path):
    """An attempt that fails after leaving an INIT record is taken down, counted, retried only
    once gone, and given up on after max_deep_failures (which tears the launch down)."""
    plan = {"c0": [(0, 10)], "c1": [(-1, 30)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, max_deep_failures=2))
    assert ctl.run() == 4
    st = json.load(open(tmp_path / inc.STATE))
    assert st["ranks"]["1"]["deep_failures"] == 2 and sky.started.count("c1") == 2
    assert "failed for good" in st["teardown"]["why"]
    assert ["c1"] in sky.downs and not sky.recs


def test_retry_waits_until_the_failed_cluster_is_gone(tmp_path):
    """A down that does not take (the record stays) blocks the rank's retry: it is downed again
    and never relaunched while its old cluster is still there."""
    plan = {"c0": [(0, 10)], "c1": [(-1, 30), (0, 30)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2))
    sky.down_failures["c1"] = 3
    starts = []
    orig = sky.start

    def start(cmd, log, cluster=None):
        nm = cmd[cmd.index("-c") + 1]
        starts.append((nm, nm in sky.recs))
        return orig(cmd, log, cluster)
    sky.start = start
    assert ctl.assemble()
    assert starts.count(("c1", True)) == 0 and starts.count(("c1", False)) == 2
    assert sum(d == ["c1"] for d in sky.downs) >= 4


def test_attempt_timeout_kills_cancels_and_retries(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9), (0, 30)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2, attempt_timeout_s=300))
    assert ctl.assemble()
    assert sky.procs["c1"] is not None and "req-c1-0" in sky.cancelled
    assert sky.started.count("c1") == 2


def test_teardown_stops_launch_clients(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9)]}
    ctl, sky, _, _ = _controller(tmp_path, plan, _cfg(n=2, deadline_s=600))
    procs = {}
    orig = sky.start

    def start(cmd, log, cluster=None):
        p = orig(cmd, log, cluster)
        procs[cmd[cmd.index("-c") + 1]] = p
        return p
    sky.start = start
    assert ctl.run() == 4
    assert procs["c1"].stopped and "req-c1-0" in sky.cancelled


def test_unexpected_error_while_assembling_tears_down(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9)], "c2": [(0, 10 ** 9)]}
    marks = []
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=3, max_concurrent=3),
                                         mark_failed=marks.append)
    orig = clock.sleep

    def sleep(s):
        orig(s)
        if sky.recs.get("c0") and len(sky.started) >= 3:
            sky.start_error = OSError(28, "No space left on device")
            sky.plan["c1"] = [(1, 0)]                # c1's attempt fails, so a retry is due
    ctl.sleep = sleep
    rc = ctl.run()
    assert rc in (1, 4)
    assert not sky.recs and not any(sky.reqs.values()) and marks


def test_state_file_errors_are_not_fatal(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2))
    os.makedirs(tmp_path / inc.STATE)              # a directory: every write fails
    assert ctl.assemble()
    assert sum("state file not written" in ln for ln in lines) == 1


def test_sighup_stays_ignored_under_nohup(tmp_path):
    import signal
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2), done_ranks=lambda: {"0", "1"})
    seen = []
    orig = clock.sleep

    def sleep(s):
        seen.append(signal.getsignal(signal.SIGHUP))
        orig(s)
    ctl.sleep = sleep
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        assert ctl.run() == 0
        assert seen and all(h == signal.SIG_IGN for h in seen)
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, old)


def test_interrupt_while_watching_lists_what_is_up(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2), done_ranks=set)
    orig, fired = clock.sleep, []

    def sleep(s):
        orig(s)
        if ctl.st.get("phase") == "running" and clock.t > 1_000_500 and not fired:
            fired.append(1)
            raise KeyboardInterrupt
    ctl.sleep = sleep
    assert ctl.run() == 130
    msg = "\n".join(lines)
    assert "NO ONE IS WATCHING" in msg and "rank 0: c0 (up)" in msg and "rank 1: c1 (up)" in msg
    assert f"teardown --launch-id {LID}" in msg


def test_failed_downs_in_watch_are_retried_until_gone(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2),
                                         done_ranks=lambda: {"0", "1"})
    sky.down_failures["c1"] = 3
    assert ctl.assemble()
    assert ctl.watch()
    assert sum(d == ["c1"] for d in sky.downs) == 4 and not sky.recs
    x = ctl.st["ranks"]["1"]
    assert x["status"] == "down" and x["down_unix"] >= sky.removed_at["c1"]
    assert sum("c1 still there" in ln for ln in lines) == 3


def test_watch_reports_leftovers_as_failure(tmp_path):
    """Every rank confirmed gone one by one, but the final sweep still finds an instance (one
    SkyPilot lost track of): watch must fail loudly, not report success."""
    class LateOrphanEc2(FakeEc2):
        def cluster_instances(self, names):
            return ([{"id": "i-x", "cluster": "c1-u1", "state": "running"}]
                    if len(names) > 1 else [])
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, sweeps=2),
                                         ec2=LateOrphanEc2(), done_ranks=lambda: {"0", "1"})
    assert ctl.assemble()
    assert ctl.watch() is False
    assert ctl.st["leftovers"] and any("FINISHED, BUT STILL LEFT" in ln for ln in lines)


def test_dead_job_in_watch_tells_peers_and_downs_it(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    marks, done = [], set()
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, dead_job_grace_s=100),
                                         done_ranks=lambda: set(done), mark_failed=marks.append)
    assert ctl.assemble()
    sky.jobs["c1"] = ["FAILED_SETUP"]            # died before rank_run.py: no marker, ever
    orig = clock.sleep

    def sleep(s):
        orig(s)
        if marks:
            done.add("0")                          # the peer stops on the marker and ends
    ctl.sleep = sleep
    assert ctl.watch()
    assert marks and "rank 1" in marks[0]
    assert ["c1"] in sky.downs and not sky.recs


def test_dead_job_while_assembling_tears_down(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2, dead_job_grace_s=100),
                                     done_ranks=set)
    orig = clock.sleep

    def sleep(s):
        orig(s)
        if "c0" in sky.jobs:
            sky.jobs["c0"] = ["FAILED"]
    ctl.sleep = sleep
    assert ctl.run() == 4
    assert "ended without a done marker" in json.load(open(tmp_path / inc.STATE))["teardown"]["why"]
    assert not sky.recs


def test_watch_tears_down_before_credentials_expire(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    left = [5.0]
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2, creds_floor_s=1200,
                                                          job_after_up_h=0.1),
                                     done_ranks=set, creds_left_h=lambda: left[0])
    assert ctl.assemble()
    left[0] = 0.2
    assert ctl.watch() is False
    assert "credentials expire" in ctl.st["teardown"]["why"] and not sky.recs


# ---------------------------------------------------------------------------------------------
# adoption and --keep
# ---------------------------------------------------------------------------------------------
A0 = "bench-novabf-scaling-n2-r00-aaaaaa"
A1 = "bench-novabf-scaling-n2-r01-aaaaaa"
OLD = "20261214T200000Z_a87b979-aaaaaa"


def _rec(status="UP", nodes=1, itype="g5.8xlarge", region="us-east-1"):
    return {"status": status, "nodes": nodes, "region": region,
            "resources_str": f"{nodes}x(gpus=A10G:1, {itype}, ...)"}


def test_adoption_refusals():
    good = {A0: _rec(), A1: _rec()}
    idle = {A0: ["SUCCEEDED"], A1: []}
    ok = inc.adoption_problems([A0, A1], good, idle, "g5.8xlarge", "us-east-1", {})
    assert ok == []
    cases = [
        (["my-cluster"], {"my-cluster": _rec()}, {"my-cluster": []}, {}, "not an incremental"),
        ([A0], {}, {A0: []}, {}, "SkyPilot does not list it"),
        ([A0], {A0: _rec(status="INIT")}, {A0: []}, {}, "status INIT"),
        ([A0], {A0: _rec(nodes=2)}, {A0: []}, {}, "2 nodes"),
        ([A0], {A0: _rec(itype="g5.xlarge")}, {A0: []}, {}, "not a g5.8xlarge"),
        ([A0], {A0: _rec(region="us-west-2")}, {A0: []}, {}, "region us-west-2"),
        ([A0], good, {A0: ["SUCCEEDED", "RUNNING"]}, {}, "still queued or running"),
        ([A0], good, {A0: None}, {}, "could not be read"),
        ([A0], good, {A0: []}, {A0: LID}, "held by launch"),
        ([A0, A0], good, {A0: []}, {}, "twice"),
    ]
    for adopt, recs, jobs, busy, want in cases:
        got = inc.adoption_problems(adopt, recs, jobs, "g5.8xlarge", "us-east-1", busy)
        assert any(want in g for g in got), (want, got)
    assert "`sky status` failed" in inc.adoption_problems([A0], None, {}, "g5.8xlarge",
                                                          "us-east-1", {})[0]


def _states():
    return {OLD: {"phase": "finished", "ranks": {},
                  "kept": [{"rank": 1, "cluster": A1, "since_unix": 0, "price_per_hour": 2.4,
                            "released": False, "adopted_by": None},
                           {"rank": 0, "cluster": A0, "since_unix": 0, "price_per_hour": 2.4,
                            "released": False, "adopted_by": None}]},
            "20261214T210000Z_a87b979-bbbbbb": {
                "phase": "running",
                "ranks": {"0": {"cluster": "bench-novabf-scaling-n2-r00-bbbbbb", "status": "up"},
                          "1": {"cluster": "bench-novabf-scaling-n2-r01-bbbbbb",
                                "status": "down"}}}}


def test_adopted_clusters_take_the_first_ranks():
    a = argparse.Namespace(adopt_from=OLD, adopt=None)
    adopt, origin, probs = ls.resolve_adoption(a, 4, _states())
    assert adopt == [A0, A1] and probs == [] and origin == {A0: OLD, A1: OLD}
    names = inc.assign_names(4, LID, adopt)
    assert names[:2] == [A0, A1]
    assert names[2:] == [inc.cluster_name(4, 2, LID), inc.cluster_name(4, 3, LID)]
    a = argparse.Namespace(adopt_from=None, adopt=f"{A1},{A0}")
    adopt, origin, _ = ls.resolve_adoption(a, 4, _states())
    assert adopt == [A1, A0] and origin[A1] == OLD
    assert "N=1" in ls.resolve_adoption(a, 1, _states())[2][0]
    gone = _states()
    gone[OLD]["kept"][0]["adopted_by"] = LID
    gone[OLD]["kept"][1]["released"] = True
    assert "no kept clusters" in ls.resolve_adoption(
        argparse.Namespace(adopt_from=OLD, adopt=None), 4, gone)[2][0]


def test_held_clusters_and_mark_adopted(tmp_path):
    held = ls.held_clusters(_states())
    assert held == {"bench-novabf-scaling-n2-r00-bbbbbb": "20261214T210000Z_a87b979-bbbbbb"}
    (tmp_path / OLD).mkdir()
    (tmp_path / OLD / inc.STATE).write_text(json.dumps(_states()[OLD]))
    ls.mark_adopted(str(tmp_path), {A0: OLD}, LID)
    kept = json.loads((tmp_path / OLD / inc.STATE).read_text())["kept"]
    assert {k["cluster"]: k["adopted_by"] for k in kept} == {A0: LID, A1: None}


def _stage(root):
    for rel, body in (("a.txt", "x"), ("sub/b.py", "print(1)\n"), ("sub/deep/c", "")):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return root


def test_stage_sha_matches_the_node_side_hash(tmp_path):
    import subprocess
    st = _stage(tmp_path / "stage")
    want = inc.stage_tree_sha(str(st))
    got = subprocess.run(["bash", "-c", f"W={st}; {inc.STAGE_SHA_SH}"], capture_output=True,
                         text=True).stdout.strip()
    assert got == want


def _stage_check_script(stage, sha, pr):
    return "\n".join(["set -uo pipefail", f"W={stage}", 'log() { echo "$*"; }',
                      *ls.stage_check_lines(str(pr), sha), "echo REACHED"]) + "\n"


def test_stage_check_passes_and_fails_on_a_mismatch(tmp_path):
    import subprocess
    st = _stage(tmp_path / "stage")
    sha = inc.stage_tree_sha(str(st))
    p = subprocess.run(["bash", "-c", _stage_check_script(st, sha, tmp_path / "pr")],
                       capture_output=True, text=True)
    assert p.returncode == 0 and "REACHED" in p.stdout
    assert (tmp_path / "pr" / "stage_sha.txt").read_text().strip() == sha
    (st / "sub" / "b.py").write_text("print(2)\n")          # the node got other code
    p = subprocess.run(["bash", "-c", _stage_check_script(st, sha, tmp_path / "pr")],
                       capture_output=True, text=True)
    assert p.returncode == 3 and "FAIL stage hash" in p.stdout and "REACHED" not in p.stdout


def test_every_incremental_rank_checks_the_stage_and_gang_does_not():
    t = ls.dump_task(ls.task(4, _args(), LID, "/tmp/stage", "q", GIT, 1008, 2, "f" * 64))
    assert "STEP stage check" in t and "f" * 64 in t
    run = t.split("STEP stage check")[0]
    assert ". $W/experiments/local_paths.env" in run      # WRITE known: the trap can report
    assert "STEP build" not in run                         # before anything writes into $W
    assert "stage check" not in _task_text(4, None)


def test_exec_task_drops_file_mounts_and_launch_resources():
    t = ls.task(4, _args(), LID, "/tmp/stage", "q", GIT, 1008, 0, "f" * 64)
    e = ls.exec_task(t)
    assert "file_mounts" not in e and e["resources"] == {"accelerators": "A10G:1"}
    assert e["run"] == t["run"] and e.get("secrets") == t.get("secrets")


def test_adopt_command_pushes_the_stage_then_execs(tmp_path):
    import subprocess
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "calls"
    for tool in ("ssh", "rsync", "sky"):
        (bindir / tool).write_text(f'#!/bin/bash\necho "{tool} $*" >> {log}\n')
        (bindir / tool).chmod(0o755)
    st = _stage(tmp_path / "stage")
    cmd = inc.adopt_command(str(bindir / "sky"), A0, str(st), f"~/stages/{LID}",
                            "/l/task_r00_exec.yaml", ["AWS_ACCESS_KEY_ID", "AWS_SESSION_TOKEN"], 5)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    assert subprocess.run(cmd, env=env).returncode == 0
    calls = log.read_text().splitlines()
    assert calls[0] == f"ssh -o BatchMode=yes {A0} mkdir -p stages/{LID}"
    assert calls[1].startswith("rsync -a --delete") and calls[1].endswith(
        f"{st}/ {A0}:stages/{LID}/")
    assert calls[2] == (f"sky exec -d --secret AWS_ACCESS_KEY_ID --secret AWS_SESSION_TOKEN "
                        f"{A0} /l/task_r00_exec.yaml")
    assert calls[3] == f"sky autostop -y -i 5 --down {A0}"
    # a failed push stops before any job is submitted
    (bindir / "rsync").write_text("#!/bin/bash\nexit 12\n")
    log.unlink()
    assert subprocess.run(cmd, env=env).returncode == 12
    assert all("exec" not in c for c in log.read_text().splitlines())


def _adopt_controller(tmp_path, plan, cfg, adopted, **kw):
    ctl, sky, clock, lines = _controller(tmp_path, plan, cfg, **kw)
    ctl.adopted = adopted
    for c in adopted:                              # adopted clusters exist before the launch
        sky.recs[c] = {"name": c, "status": "UP"}
    return ctl, sky, clock, lines


def test_keep_after_a_clean_run(tmp_path):
    plan = {A0: [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _adopt_controller(
        tmp_path, plan, _cfg(n=2, keep=True), {A0: OLD}, done_ranks=lambda: {"0", "1"},
        failure_markers=list)
    assert ctl.run() == 0
    st = json.load(open(tmp_path / inc.STATE))
    assert [k["cluster"] for k in st["kept"]] == [A0, "c1"]
    assert {x["status"] for x in st["ranks"].values()} == {"kept"}
    assert set(sky.recs) == {A0, "c1"} and sky.downs == []
    # never left without an autodown: a long one while held and once kept
    assert (A0, 180) in sky.autodowns and ("c1", 180) in sky.autodowns
    assert all(m == 180 for _, m in sky.autodowns)
    msg = "\n".join(lines)
    assert "KEPT 2 cluster(s)" in msg and "/h" in msg and f"--adopt-from {LID}" in msg
    assert "adopted from launch" in msg                     # no new ledger row for it


def test_keep_but_the_run_failed_downs_everything(tmp_path):
    plan = {A0: [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _adopt_controller(
        tmp_path, plan, _cfg(n=2, keep=True), {A0: OLD}, done_ranks=lambda: {"0", "1"},
        failure_markers=lambda: ["round 1: failed_rank00001"])
    assert ctl.run() == 0
    st = json.load(open(tmp_path / inc.STATE))
    assert st["kept"] == [] and not sky.recs
    assert any("not keeping" in ln for ln in lines)


def test_keep_on_failure_keeps_after_a_failed_run(tmp_path):
    plan = {A0: [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _adopt_controller(
        tmp_path, plan, _cfg(n=2, keep=True, keep_on_failure=True), {A0: OLD},
        done_ranks=lambda: {"0", "1"}, failure_markers=lambda: ["round 1: failed_rank00001"])
    assert ctl.run() == 0
    assert set(sky.recs) == {A0, "c1"}
    assert any("--keep-on-failure" in ln for ln in lines)


def test_no_keep_downs_adopted_clusters_too(tmp_path):
    plan = {A0: [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _adopt_controller(tmp_path, plan, _cfg(n=2), {A0: OLD},
                                               done_ranks=lambda: {"0", "1"})
    assert ctl.run() == 0 and not sky.recs


def test_failed_adopted_rank_is_not_relaunched_and_fails_the_launch(tmp_path):
    plan = {A0: [(1, 10)], "c1": [(0, 20)]}                 # the push / exec failed
    ctl, sky, clock, lines = _adopt_controller(tmp_path, plan, _cfg(n=2, keep=True), {A0: OLD})
    assert ctl.run() == 4
    st = json.load(open(tmp_path / inc.STATE))
    assert sky.started.count(A0) == 1 and st["ranks"]["0"]["status"] == "torn_down"
    assert not sky.recs                                    # no --keep-on-failure: downed


def test_teardown_with_keep_on_failure_keeps_up_ranks(tmp_path):
    plan = {A0: [(0, 10)], "c1": [(1, 20)]}
    ctl, sky, clock, lines = _adopt_controller(
        tmp_path, plan, _cfg(n=2, retry=False, keep=True, keep_on_failure=True), {A0: OLD})
    assert ctl.run() == 4
    st = json.load(open(tmp_path / inc.STATE))
    assert [k["cluster"] for k in st["kept"]] == [A0] and A0 in sky.recs
    assert "c1" not in sky.recs


def _write_state(root, lid, st):
    (root / "launch" / lid).mkdir(parents=True, exist_ok=True)
    (root / "launch" / lid / inc.STATE).write_text(json.dumps(st))


@pytest.fixture
def server_ok(monkeypatch):
    """The API server check sees no server (the real one on this machine is not asked)."""
    monkeypatch.setattr(inc, "api_server_envs", lambda proc="/proc": [])


def test_release_downs_only_unadopted_kept_clusters(tmp_path, monkeypatch, server_ok):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    st = _states()[OLD]
    st["kept"][1]["adopted_by"] = LID                       # A0 now belongs to LID
    _write_state(tmp_path, OLD, st)
    clock = Clock()
    sky = FakeSky(clock, {})
    sky.recs = {A0: {"name": A0, "status": "UP"}, A1: {"name": A1, "status": "UP"}}
    out = []
    a = argparse.Namespace(launch_id=OLD, region="us-east-1", sweeps=1, sweep_grace_s=0,
                           terminate_orphans=False)
    monkeypatch.setattr(inc.time, "sleep", lambda s: None)
    assert ls.cmd_release(a, sky, FakeEc2(), out.append) == 0
    assert set(sky.recs) == {A0} and sky.downs == [[A1]]
    kept = {k["cluster"]: k for k in json.loads(
        (tmp_path / "launch" / OLD / inc.STATE).read_text())["kept"]}
    assert kept[A1]["released"] and not kept[A0]["released"]
    assert any("ledger:" in ln and A1 in ln for ln in out)
    out.clear()
    assert ls.cmd_release(a, sky, FakeEc2(), out.append) == 0 and "no kept" in out[0]


def test_release_does_not_mark_released_when_a_lookup_failed(tmp_path, monkeypatch, server_ok):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    _write_state(tmp_path, OLD, _states()[OLD])
    sky = FakeSky(Clock(), {})
    sky.clusters = lambda: None                              # `sky status` failing
    monkeypatch.setattr(inc.time, "sleep", lambda s: None)
    a = argparse.Namespace(launch_id=OLD, region="us-east-1", sweeps=1, sweep_grace_s=0,
                           terminate_orphans=False)
    assert ls.cmd_release(a, sky, FakeEc2(), lambda *_: None) == 1
    kept = json.loads((tmp_path / "launch" / OLD / inc.STATE).read_text())["kept"]
    assert not any(k["released"] for k in kept)


def test_status_lists_kept_clusters_across_launches():
    states = _states()
    states["20261214T230000Z_a87b979-cccccc"] = {"phase": "finished", "ranks": {}, "kept": [
        {"rank": 0, "cluster": "bench-novabf-scaling-n4-r00-cccccc", "since_unix": 0,
         "price_per_hour": 2.448, "released": True, "adopted_by": None}]}
    lines = ls.kept_lines(states, {A0: {"status": "UP"}}, 7200)
    assert lines[0].startswith("kept clusters: 2, ~$4.80/h")
    assert any(A0 in ln and "UP" in ln and "2.0 h ago" in ln for ln in lines)
    assert any(A1 in ln and "gone" in ln for ln in lines)
    assert not any("cccccc" in ln for ln in lines)          # released: not listed
    assert ls.kept_lines({}, {}, 0) == ["kept clusters: none"]


def test_quota_counts_only_fresh_nodes(tmp_path, monkeypatch):
    """Adopted clusters are running already (EC2 counts them in use); the launch asks the
    quota only for its fresh nodes."""
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    _write_state(tmp_path, OLD, _states()[OLD])
    for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(v, "x")
    sky = FakeSky(Clock(), {})
    sky.recs = {A0: {"name": A0, **_rec()}, A1: {"name": A1, **_rec()}}
    monkeypatch.setattr(inc, "Sky", lambda: sky)
    monkeypatch.setattr(inc, "Ec2", lambda region: FakeEc2())
    monkeypatch.setattr(ls, "check_api_server", lambda *a_, **k: None)
    monkeypatch.setattr(ls, "creds_left_h", lambda a_: 100.0)
    asked = []

    def quota(n, a_, s_, e_):
        asked.append(n)
        return "stop here"
    monkeypatch.setattr(ls, "check_quota", quota)
    a = _args(adopt_from=OLD, adopt=None, dry_run=False, vcpu_quota=768, keep=False,
              keep_on_failure=False, no_watch=False, region="us-east-1")
    assert ls.launch_incremental(4, a, "a87b979", GIT, 1008, None, True, "q") == 2
    assert asked == [2]
    # an adopted cluster that is busy is refused before the quota is even asked
    sky.jobs[A0] = ["RUNNING"]
    asked.clear()
    assert ls.launch_incremental(4, a, "a87b979", GIT, 1008, None, True, "q") == 2
    assert asked == []


# ---------------------------------------------------------------------------------------------
# second review
# ---------------------------------------------------------------------------------------------
def test_real_stage_hash_matches_the_node_side_hash(tmp_path):
    """The real staging sequence (make_stage, then finish_stage, whose code_sha writes
    STAGED_code.json into the stage) gives the hash the node computes over what ships."""
    import subprocess
    q = tmp_path / "q.parquet"
    q.write_bytes(b"not read here")
    a = argparse.Namespace(allow_dirty=True, files=os.path.join(SCALING, "corpus_files.json"),
                           queries=None, local_queries=str(q))
    if not os.path.isfile(a.files):
        pytest.skip("corpus_files.json not generated")
    stage = str(tmp_path / "stage")
    assert ls.make_stage(a, stage) is not None
    shas = ls.finish_stage(stage)
    assert os.path.isfile(os.path.join(stage, "STAGED_code.json"))
    node = subprocess.run(["bash", "-c", f"W={stage}; {inc.STAGE_SHA_SH}"], capture_output=True,
                          text=True).stdout.strip()
    assert node == shas["stage_tree_sha"]


def test_node_yaml_has_no_setup_or_envs():
    """`sky exec` (adopted ranks) skips a task's setup, and the exec task carries no file
    mounts: a setup or envs key in env/node.yaml would make adopted ranks run differently."""
    import yaml
    from bench import launch as bl
    node = bl.load_node()
    assert "setup" not in node and "envs" not in node and "file_mounts" not in node
    assert yaml.safe_load(open(os.path.join(os.path.dirname(SCALING), "..", "env",
                                            "node.yaml"))) is not None


QUEUE_OUT = """Fetching job queue for: bench-novabf-scaling-n2
{
  "bench-novabf-scaling-n2": [
    {"job_id": 9, "job_name": "novabf-scaling-n2", "resources": "2x[A10G:1]",
     "status": "RUNNING", "metadata": {"git_commit": "abc"}},
    {"job_id": 8, "job_name": "paperenv", "status": "SUCCEEDED", "metadata": {}}
  ]
}
"""
STATUS_OUT = """[
  {"name": "bench-novabf-scaling-n2", "status": "UP", "nodes": 2, "region": "us-east-1",
   "resources_str": "2x(gpus=A10G:1, g5.8xlarge, ...)", "autostop": 5, "to_down": true,
   "cluster_name_on_cloud": null}
]
"""
API_OUT = """[
  {"request_id": "expired-token-cleanup-daemon", "name": "sky.expired-token-cleanup",
   "status": "RUNNING", "schedule_type": "short", "cluster_name": null},
  {"request_id": "abc123", "name": "sky.launch", "status": "PENDING", "cluster_name": "c"},
  {"request_id": "def456", "name": "sky.launch", "status": "SUCCEEDED", "cluster_name": "c"}
]
"""


def _sky_with(out, rc=0):
    import subprocess

    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, rc, out, "")
    return inc.Sky(run=run)


def test_sky_parses_real_output_shapes():
    """Shapes captured from SkyPilot 0.13 (`sky queue` prints a progress line, then a dict
    keyed by cluster)."""
    assert _sky_with(QUEUE_OUT).job_states("bench-novabf-scaling-n2") == ["RUNNING", "SUCCEEDED"]
    assert _sky_with(QUEUE_OUT).job_states("other") is None
    ansi = "\x1b[1mFetching job queue for: c\x1b[0m\n\x1b[32m" + '{"c": []}' + "\x1b[0m\n"
    assert _sky_with(ansi).job_states("c") == []
    recs = _sky_with(STATUS_OUT).clusters()
    assert recs["bench-novabf-scaling-n2"]["nodes"] == 2
    reqs = _sky_with(API_OUT).requests()
    assert [r["request_id"] for r in reqs] == ["expired-token-cleanup-daemon", "abc123"]
    assert _sky_with("no json here\n").clusters() is None
    assert _sky_with(STATUS_OUT, rc=1).clusters() is None
    assert _sky_with('{"not": "a list"}').clusters() is None
    assert inc.parse_sky_json('noise [x]\n[1, 2]\n') == [1, 2]


def test_sky_parses_the_captured_files_if_present():
    # real `sky` outputs captured on a controller, when SCALING_SKY_CAPTURES names their folder
    d = os.environ.get("SCALING_SKY_CAPTURES", "")
    if not os.path.isdir(d):
        pytest.skip("captured outputs not on this machine")
    q = open(os.path.join(d, "queue.json")).read()
    cl = q.split("Fetching job queue for: ", 1)[1].split("\n", 1)[0].strip()
    assert _sky_with(q).job_states(cl)
    assert _sky_with(open(os.path.join(d, "status.json")).read()).clusters()
    assert _sky_with(open(os.path.join(d, "api.json")).read()).requests() is not None


def test_ec2_parses_describe_instances():
    import datetime as _dt

    class Pager:
        def paginate(self, Filters):
            return [{"Reservations": [{"Instances": [{
                "InstanceId": "i-1", "InstanceType": "g5.8xlarge", "State": {"Name": "running"},
                "Placement": {"AvailabilityZone": "us-east-1b"},
                "LaunchTime": _dt.datetime(2026, 12, 14, tzinfo=_dt.timezone.utc),
                "Tags": [{"Key": "skypilot-cluster-name", "Value": "c-3e9a"}],
                "CpuOptions": {"CoreCount": 16, "ThreadsPerCore": 2}}]}]}]

    class Client:
        def get_paginator(self, name):
            assert name == "describe_instances"
            return Pager()
    e = inc.Ec2(client=Client())
    (i,) = e.cluster_instances(["c"])
    assert i == {"id": "i-1", "type": "g5.8xlarge", "state": "running", "az": "us-east-1b",
                 "launch_unix": i["launch_unix"], "cluster": "c-3e9a", "vcpus": 32}
    assert e.g_vcpus_in_use() == 32


def test_keep_never_holds_a_dead_rank_or_one_without_its_marker(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    marks, done = [], {"0"}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, keep=True, dead_job_grace_s=50),
                                         done_ranks=lambda: set(done), mark_failed=marks.append,
                                         failure_markers=list)
    assert ctl.assemble()
    sky.jobs["c1"] = ["FAILED"]                  # rank 1 died before its done marker
    assert ctl.watch()
    st = ctl.st
    assert st["kept"] == [] and not sky.recs     # the run failed: nothing kept
    assert all(c != "c1" for c, _ in sky.autodowns)  # the dead rank was never held
    assert marks


def test_unreadable_failure_markers_count_as_failed(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}

    def boom():
        raise OSError("S3 down")
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, keep=True),
                                         done_ranks=lambda: {"0", "1"}, failure_markers=boom)
    assert ctl.run() == 0
    assert ctl.st["kept"] == [] and not sky.recs
    assert any("failure markers unreadable" in ln for ln in lines)


def test_gone_without_marker_tells_the_peers(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    marks, done = [], set()
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2), done_ranks=lambda: set(done),
                                         mark_failed=marks.append)
    assert ctl.assemble()
    del sky.recs["c1"]                            # vanished (e.g. autodown, AWS)
    orig = clock.sleep

    def sleep(s):
        orig(s)
        if marks:
            done.add("0")
    ctl.sleep = sleep
    assert ctl.watch()
    assert marks and "rank 1's cluster is gone" in marks[0]


def test_never_keep_on_credential_cap_or_stop_teardowns(tmp_path):
    for why_cfg, kw in (("creds", {"creds_left_h": lambda: 0.1}),
                        ("stop", {})):
        d = tmp_path / why_cfg
        d.mkdir()
        plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
        ctl, sky, clock, lines = _controller(d, plan, _cfg(n=2, keep=True, keep_on_failure=True,
                                                           on_short_creds="warn"),
                                             done_ranks=set, **kw)
        if why_cfg == "stop":
            assert ctl.assemble()
            (d / inc.STOP).write_text("x")
            assert ctl.watch() is False
        else:
            assert ctl.run() == 4
        assert ctl.st["kept"] == [] and not sky.recs, why_cfg
    # the run cap
    d = tmp_path / "cap"
    d.mkdir()
    ctl, sky, clock, _ = _controller(d, {"c0": [(0, 10)], "c1": [(0, 20)]},
                                     _cfg(n=2, keep=True, keep_on_failure=True, run_cap_s=100),
                                     done_ranks=set)
    assert ctl.run() == 4 and ctl.st["kept"] == [] and not sky.recs


def test_keep_on_failure_never_keeps_launching_or_cleaning_ranks(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 10 ** 9)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2, deadline_s=600, keep=True,
                                                          keep_on_failure=True))
    assert ctl.run() == 4
    assert [k["cluster"] for k in ctl.st["kept"]] == ["c0"] and "c1" not in sky.recs
    assert ("c0", 180) in sky.autodowns


def test_interrupt_while_holding_restores_normal_autodown(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    done = {"0"}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, keep=True, node_idle_min=7),
                                         done_ranks=lambda: set(done))
    orig, fired = clock.sleep, []

    def sleep(s):
        orig(s)
        if ctl.st.get("ranks", {}).get("0", {}).get("status") == "idle" and not fired:
            fired.append(1)
            raise KeyboardInterrupt
    ctl.sleep = sleep
    assert ctl.run() == 130
    assert ("c0", 180) in sky.autodowns and sky.autodowns[-1] == ("c0", 7)
    assert "rank 0: c0 (idle)" in "\n".join(lines)


def test_still_up_lists_idle_and_kept():
    c = inc.Controller("/tmp", LID, ["a", "b", "c"], {}, _cfg(), None, None)
    c.st = {"ranks": {"0": {"cluster": "a", "status": "idle"},
                      "1": {"cluster": "b", "status": "kept"},
                      "2": {"cluster": "c", "status": "down"}}}
    assert c.still_up() == ["rank 0: a (idle)", "rank 1: b (kept)"]


def test_keep_on_failure_implies_keep():
    s = ls.incremental_settings(4, _args(keep=False, keep_on_failure=True, keep_idle_min=60),
                                1008)
    assert s.keep and s.keep_on_failure and s.keep_idle_min == 60 and s.node_idle_min == 5
    s = ls.incremental_settings(4, _args(), 1008)
    assert not s.keep and s.keep_idle_min == 180


def test_held_clusters_cases():
    st = _states()
    st[OLD]["kept"][0]["adopted_by"] = "20261214T230000Z_a87b979-dddddd"   # adopter: no state yet
    st[OLD]["kept"][1]["releasing"] = True
    held = ls.held_clusters(st)
    assert held[A1].startswith("20261214T230000Z") and "release" in held[A0]
    assert "bench-novabf-scaling-n2-r00-bbbbbb" in held
    # kept and not adopted: free; a finished launch's ranks: free; an adopter that finished: free
    st2 = _states()
    st2["20261214T210000Z_a87b979-bbbbbb"]["phase"] = "finished"
    st2[OLD]["kept"][0]["adopted_by"] = "20261214T210000Z_a87b979-bbbbbb"
    assert ls.held_clusters(st2) == {}
    assert ls.held_clusters(_states(), exclude="20261214T210000Z_a87b979-bbbbbb") == {}


def test_rank_command_execs_on_adopted_ranks(monkeypatch):
    names = [A0, inc.cluster_name(2, 1, LID)]
    a = _args()
    c0 = ls.rank_command(0, names, [A0], "/l", "/l/stage", LID, a)
    c1 = ls.rank_command(1, names, [A0], "/l", "/l/stage", LID, a)
    assert c0[0] == "bash" and "sky exec -d" in c0[2] and "/l/task_r00_exec.yaml" in c0[2]
    assert "rsync" in c0[2] and f"stages/{LID}/" in c0[2]
    assert c1[:3] == ["sky", "launch", "-d"] and names[1] in c1


def _launch_env(tmp_path, monkeypatch, sky):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    for v in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(v, "x")
    monkeypatch.setattr(inc, "Sky", lambda: sky)
    monkeypatch.setattr(inc, "Ec2", lambda region: FakeEc2())
    monkeypatch.setattr(ls, "check_api_server", lambda *a_, **k: None)
    monkeypatch.setattr(ls, "creds_left_h", lambda a_: 100.0)
    return _args(adopt_from=OLD, adopt=None, dry_run=False, vcpu_quota=768, keep=False,
                 keep_on_failure=False, no_watch=False, region="us-east-1")


def _old_kept(tmp_path):
    return {k["cluster"]: k for k in json.loads(
        (tmp_path / "launch" / OLD / inc.STATE).read_text())["kept"]}


def test_launch_marks_adoption_before_staging_and_undoes_it_on_refusal(tmp_path, monkeypatch):
    _write_state(tmp_path, OLD, _states()[OLD])
    sky = FakeSky(Clock(), {})
    sky.recs = {A0: {"name": A0, **_rec()}, A1: {"name": A1, **_rec()}}
    a = _launch_env(tmp_path, monkeypatch, sky)
    seen = {}

    def quota(n, a_, s_, e_):
        seen["adopted_by"] = {c: k["adopted_by"] for c, k in _old_kept(tmp_path).items()}
        seen["placeholders"] = [p.name for p in (tmp_path / "launch").iterdir()
                                if p.name != OLD and (p / inc.STATE).exists()]
        return "stop here"
    monkeypatch.setattr(ls, "check_quota", quota)
    assert ls.launch_incremental(4, a, "a87b979", GIT, 1008, None, True, "q") == 2
    (lid,) = seen["placeholders"]
    assert seen["adopted_by"] == {A0: lid, A1: lid}             # marked before the quota/stage
    assert all(k["adopted_by"] is None for k in _old_kept(tmp_path).values())   # undone
    assert json.loads((tmp_path / "launch" / lid / inc.STATE).read_text())["phase"] == \
        "not_started"


def test_two_launches_cannot_adopt_the_same_cluster(tmp_path, monkeypatch):
    _write_state(tmp_path, OLD, _states()[OLD])
    sky = FakeSky(Clock(), {})
    sky.recs = {A0: {"name": A0, **_rec()}, A1: {"name": A1, **_rec()}}
    a = _launch_env(tmp_path, monkeypatch, sky)
    second = {}

    def quota(n, a_, s_, e_):
        # while the first launch owns them, a second one asks for the same clusters
        if not second:
            second["rc"] = ls.launch_incremental(
                4, _args(**{**vars(a), "adopt_from": None, "adopt": f"{A0},{A1}"}),
                "a87b979", GIT, 1008, None, True, "q")
        return "stop here"
    monkeypatch.setattr(ls, "check_quota", quota)
    err = []
    monkeypatch.setattr(sys, "stderr", type("E", (), {"write": lambda s, x: err.append(x),
                                                      "flush": lambda s: None})())
    assert ls.launch_incremental(4, a, "a87b979", GIT, 1008, None, True, "q") == 2
    assert second["rc"] == 2 and any("held by launch" in e for e in err)


def test_teardown_command_leaves_clusters_a_later_launch_adopted(tmp_path, monkeypatch, server_ok):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    st = _states()[OLD]
    st["ranks"] = {"0": {"cluster": A0, "status": "kept"}, "1": {"cluster": A1, "status": "kept"}}
    st["n"] = 2
    st["kept"][1]["adopted_by"] = LID                         # A0 now belongs to LID
    _write_state(tmp_path, OLD, st)
    sky = FakeSky(Clock(), {})
    sky.recs = {A0: {"name": A0, "status": "UP"}, A1: {"name": A1, "status": "UP"}}
    monkeypatch.setattr(inc, "Sky", lambda: sky)
    monkeypatch.setattr(inc, "Ec2", lambda region: FakeEc2())
    a = argparse.Namespace(launch_id=OLD, region="us-east-1", sweeps=1, sweep_grace_s=0,
                           terminate_orphans=False, restart_api_server=False)
    assert ls.cmd_teardown(a) == 0
    assert set(sky.recs) == {A0} and all(A0 not in d for d in sky.downs)
    kept = _old_kept(tmp_path)
    assert kept[A1]["released"] and not kept[A0].get("released")


def test_release_refuses_with_a_stale_api_server(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    _write_state(tmp_path, OLD, _states()[OLD])
    for k, v in (("AWS_ACCESS_KEY_ID", "A"), ("AWS_SECRET_ACCESS_KEY", "S"),
                 ("AWS_SESSION_TOKEN", "T")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(inc, "api_server_envs", lambda proc="/proc": [
        {"AWS_ACCESS_KEY_ID": "A", "AWS_SECRET_ACCESS_KEY": "S", "AWS_SESSION_TOKEN": "old"}])
    sky = FakeSky(Clock(), {})
    out = []
    a = argparse.Namespace(launch_id=OLD, region="us-east-1", sweeps=1, sweep_grace_s=0,
                           terminate_orphans=False, restart_api_server=False)
    assert ls.cmd_release(a, sky, FakeEc2(), out.append) == 2
    assert "--restart-api-server" in out[0] and sky.downs == []


def test_status_flags_unaccounted_clusters():
    recs = {A0: {"status": "UP"}, "bench-novabf-scaling-n8-r03-eeeeee": {"status": "UP"},
            "bench-novabf-scaling-n2-r00-bbbbbb": {"status": "UP"}, "other": {"status": "UP"}}
    assert ls.unaccounted_clusters(_states(), recs) == ["bench-novabf-scaling-n8-r03-eeeeee"]
    lines = ls.overview_lines(_states(), recs, 0)
    assert any("UNACCOUNTED: 1" in ln for ln in lines)


def test_incremental_run_block_records_node_state_and_gang_does_not():
    import subprocess
    t = ls.task(4, _args(), LID, "/tmp/stage", "q", GIT, 1008, 1, "f" * 64)
    run = t["run"]
    i_state, i_run = run.index("STEP node state"), run.index("bash env/paper_run.sh")
    assert run.index("STEP prewarm") < i_state < i_run
    for want in ("toolchain.txt", "rustc -V", "drop_caches", "compact_memory",
                 "mem_before_warmup.txt", "/proc/buddyinfo", "compact_(stall|fail)"):
        assert want in run, want
    assert run.index("mem_after_scan.txt") > run.index("# --- run (end) ---")
    assert subprocess.run(["bash", "-n"], input=run, text=True).returncode == 0
    g = _task_text(4, None)
    assert "drop_caches" not in g and "toolchain.txt" not in g


def test_queries_are_cached_per_launch(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "SAFE_SEGMENT_SHA256", hashlib.sha256(b"safe-seg").hexdigest())
    src = tmp_path / "q.parquet"
    src.write_bytes(b"q")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SKYPILOT_NUM_NODES", "1")
    got = {}

    class FS:
        def open_input_stream(self, path):
            got["path"] = path
            return open(src, "rb")
    monkeypatch.setattr(sc, "fs_path", lambda uri: (FS(), "b/q.parquet"))
    monkeypatch.setattr(sc, "load_files", lambda *_: {"files": [{"key": "k"}]})
    monkeypatch.setattr(sc, "config_env",
                        lambda corpus, queries, *a_: (_ for _ in ()).throw(RuntimeError(queries)))
    with pytest.raises(RuntimeError) as e:
        rank_run.main(["run", "--n", "2", "--rank", "1", "--launch-id", LID, "--write",
                       "s3://x/safe-seg/w", "--corpus", "s3://c/", "--queries",
                       "s3://b/q.parquet", "--res-root", str(tmp_path / "res")])
    assert str(e.value) == str(tmp_path / "home" / "data" / LID / "q.parquet")


# ---------------------------------------------------------------------------------------------
# third review
# ---------------------------------------------------------------------------------------------
def test_merge_wait_stops_on_the_launchers_marker(tmp_path):
    sync = str(tmp_path / "sync")
    os.makedirs(sync)
    sc.put_text(f"{sync}/{sc.LAUNCHER_FAILED}", "{}")
    w = sc.wait_for(sync, {"merged"}, fail_prefix="failed_merge", timeout_s=5, poll_s=0.01)
    assert not w["ok"] and sc.LAUNCHER_FAILED in w["reason"]
    # a peer's own failure marker still does not stop a merge wait (only failed_merge does)
    sync2 = str(tmp_path / "sync2")
    os.makedirs(sync2)
    sc.put_text(f"{sync2}/failed_rank00002", "{}")
    w = sc.wait_for(sync2, {"merged"}, fail_prefix="failed_merge", timeout_s=0.05, poll_s=0.01)
    assert "timed out" in w["reason"]


def test_merge_waiting_rank_stops_its_later_rounds_on_teardown(tmp_path, monkeypatch):
    """Rank 1 waiting for rank 0's merge sees the launcher's marker: it stops and marks its
    next round failed, instead of waiting until the run cap."""
    import inspect
    src = inspect.getsource(rank_run)
    assert "elif sc.LAUNCHER_FAILED in w[\"reason\"]:" in src
    write = str(tmp_path / "w")
    ls.s3_hooks(write, LID, 2, 2)["mark_failed"]("x")
    for rnd in (1, 2):
        assert sc.LAUNCHER_FAILED in os.listdir(sc.sync_uri(write, LID, rnd))


def test_adopt_command_survives_a_failing_autostop(tmp_path):
    import subprocess
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "calls"
    for tool in ("ssh", "rsync"):
        (bindir / tool).write_text(f'#!/bin/bash\necho "{tool} $*" >> {log}\n')
        (bindir / tool).chmod(0o755)
    (bindir / "sky").write_text(f'#!/bin/bash\necho "sky $*" >> {log}\n'
                                '[ "$1" = autostop ] && exit 1\nexit 0\n')
    (bindir / "sky").chmod(0o755)
    st = _stage(tmp_path / "stage")
    cmd = inc.adopt_command(str(bindir / "sky"), A0, str(st), f"~/stages/{LID}", "/t.yaml",
                            [], 5)
    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}"}
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert p.returncode == 0 and "WARNING: could not set the autodown" in p.stderr
    assert any(c.startswith("sky exec") for c in log.read_text().splitlines())


def test_hand_teardown_ends_the_launch_phase(tmp_path, monkeypatch, server_ok):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    names = ["bench-novabf-scaling-n2-r00-cccccc", "bench-novabf-scaling-n2-r01-cccccc"]
    st = inc.new_state(LID, names, 0.0)
    st["phase"] = "running"
    for x in st["ranks"].values():
        x["status"] = "up"
    _write_state(tmp_path, LID, st)
    sky = FakeSky(Clock(), {})
    sky.recs = {nm: {"name": nm, "status": "UP"} for nm in names}
    monkeypatch.setattr(inc, "Sky", lambda: sky)
    monkeypatch.setattr(inc, "Ec2", lambda region: FakeEc2())
    monkeypatch.setattr(inc.time, "sleep", lambda s: None)
    a = argparse.Namespace(launch_id=LID, region="us-east-1", sweeps=1, sweep_grace_s=0,
                           terminate_orphans=False, restart_api_server=False)
    assert ls.held_clusters(ls.launch_states()) != {}
    assert ls.cmd_teardown(a) == 0 and not sky.recs
    got = json.loads((tmp_path / "launch" / LID / inc.STATE).read_text())
    assert got["phase"] == "torn_down" and got["leftovers"] == []
    assert {x["status"] for x in got["ranks"].values()} == {"torn_down"}
    assert ls.held_clusters(ls.launch_states()) == {}


def test_summarize_flags_ranks_that_differ_in_stage_or_toolchain(tmp_path):
    import summarize
    ranks = {}
    for r, (sha, tc) in enumerate((("aa", "rustc 1.90"), ("aa", "rustc 1.90"),
                                   ("bb", "rustc 1.80"), (None, None))):
        d = tmp_path / f"rank{r:05d}"
        (d / "paper_run").mkdir(parents=True)
        if sha:
            (d / "paper_run" / "stage_sha.txt").write_text(sha + "\n")
            (d / "paper_run" / "toolchain.txt").write_text(tc + "\ncargo 1\n")
        ranks[r] = {"dir": str(d)}
    out = summarize.node_uniformity({"n": 4, "ranks": ranks})
    assert len(out) == 2 and "stage hash" in out[0] and "ranks [2]" in out[0]
    assert "rustc 1.80" in out[1]
    del ranks[2]
    assert summarize.node_uniformity({"n": 4, "ranks": ranks}) == []


def test_exit_trap_records_the_signal_status(tmp_path):
    import subprocess
    pr = str(tmp_path / "pr")
    calls = tmp_path / "calls"
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "activate.sh").write_text(f'python() {{ echo "$*" >> {calls}; }}\n')
    script = "\n".join(["set -uo pipefail", "SCALING_RANK=1", f"W={tmp_path}", 'log() { :; }',
                        *ls.incremental_trap_lines(4, _args(), LID, pr), "WRITE=s3://x/y",
                        "kill -TERM $$", "sleep 5", "SCALING_FINISHED=1"]) + "\n"
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert p.returncode == 143
    got = calls.read_text().splitlines()
    assert "--rc 143" in got[0] and "--job-rc 143" in got[1]


def test_stage_check_uses_a_subshell_not_arithmetic():
    line = next(ln for ln in ls.stage_check_lines("/p", "s") if "got=" in ln)
    assert "got=$( (" in line and "$((" not in line


def _fake_tool(tmp_path, monkeypatch, name, body):
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / name).write_text("#!/bin/bash\n" + body + "\n")
    (bindir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin:/bin")


def test_gpu_preflight(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    assert "could not run" in rank_run.gpu_problem()
    _fake_tool(tmp_path, monkeypatch, "nvidia-smi", "exit 0")
    assert rank_run.gpu_problem() is None
    _fake_tool(tmp_path, monkeypatch, "nvidia-smi", 'echo "1234, python"')
    assert rank_run.gpu_problem() == "processes already on the GPU: ['1234, python']"
    _fake_tool(tmp_path, monkeypatch, "nvidia-smi", 'echo "NVIDIA-SMI has failed" >&2; exit 9')
    p = rank_run.gpu_problem()
    assert p.startswith("nvidia-smi failed (exit 9)") and "processes" not in p


def test_stray_process_preflight_and_local_peers(tmp_path, monkeypatch):
    _fake_tool(tmp_path, monkeypatch, "pgrep",
               'case "$*" in *ovabf_rank.py\ compute*) echo "42 python novabf_rank.py compute x";; esac')
    _fake_tool(tmp_path, monkeypatch, "nvidia-smi", 'echo "42, python"')
    assert rank_run.study_strays() == ["42 python novabf_rank.py compute x"]
    a = argparse.Namespace(local_peers=False, device="cuda")
    got = rank_run.stray_problems(a)
    assert any("other benchmark processes" in g for g in got)
    assert any("processes already on the GPU" in g for g in got)
    assert rank_run.stray_problems(argparse.Namespace(local_peers=True, device="cuda")) == []
    cpu = rank_run.stray_problems(argparse.Namespace(local_peers=False, device="cpu"))
    assert not any("GPU" in g for g in cpu)


def test_poll_jobs_waits_for_every_job_on_an_adopted_cluster(tmp_path):
    plan = {"c0": [(0, 10)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=1))
    ctl.st = inc.new_state(LID, ["c0"], 0)
    sky.recs["c0"] = {"name": "c0", "status": "UP"}
    sky.jobs["c0"] = ["SUCCEEDED", "RUNNING"]           # the old launch's job + this one
    ctl._poll_jobs(["0"])
    assert ctl.st["ranks"]["0"]["job_ended_unix"] is None
    sky.jobs["c0"] = ["SUCCEEDED", "FAILED"]
    ctl._poll_jobs(["0"])
    assert ctl.st["ranks"]["0"]["job_ended_unix"] is not None


def test_failed_lookups_never_count_as_gone(monkeypatch):
    sky = FakeSky(Clock(), {})
    sky.recs = {"c0": {"name": "c0", "status": "UP"}}
    sky.clusters = lambda: None

    class BadEc2(FakeEc2):
        def cluster_instances(self, names):
            raise OSError("throttled")
    pres, probs = inc.presence(["c0", "c1"], sky, BadEc2())
    assert all(pres.values()) and len(probs) == 2
    left = inc.teardown_all(["c0", "c1"], sky, BadEc2(), lambda *_: None, lambda s: None,
                            sweeps=2, grace_s=0)
    assert left and [["c0"], ["c1"]] == sky.downs[:2]      # still tried, one at a time
    assert ["c0"] in sky.downs[2:] and ["c1"] in sky.downs[2:]   # and again next sweep


def test_failed_keep_run_downs_idle_ranks_through_confirmation(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    ctl, sky, clock, lines = _controller(tmp_path, plan, _cfg(n=2, keep=True),
                                         done_ranks=lambda: {"0", "1"},
                                         failure_markers=lambda: ["round 1: failed_rank00001"])
    assert ctl.assemble()
    sky.down_failures["c0"] = 2
    assert ctl.watch()
    assert sum(d == ["c0"] for d in sky.downs) == 3 and not sky.recs
    assert ctl.st["ranks"]["0"]["status"] == "down"
    assert any("c0 still there" in ln for ln in lines)


def test_attempt_failed_with_unknown_cluster_list(tmp_path):
    plan = {"c0": [(0, 10)]}
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=1))
    ctl.st = inc.new_state(LID, ["c0"], 0)
    sky.clusters = lambda: None                          # `sky status` failing
    ctl._attempt_failed("0", "test")
    x = ctl.st["ranks"]["0"]
    assert ["c0"] in sky.downs and x["deep_failures"] == 0 and x["status"] == "cleaning"


def test_watch_ignores_dead_jobs_of_ranks_already_down(tmp_path):
    plan = {"c0": [(0, 10)], "c1": [(0, 20)]}
    marks, done = [], set()
    ctl, sky, clock, _ = _controller(tmp_path, plan, _cfg(n=2, dead_job_grace_s=0),
                                     done_ranks=lambda: set(done), mark_failed=marks.append)
    assert ctl.assemble()
    x = ctl.st["ranks"]["1"]
    x.update(status="down", job_ended_unix=0)            # already taken down, no marker
    del sky.recs["c1"]
    done.add("0")
    assert ctl.watch()
    assert marks == []


def test_adoption_is_re_resolved_under_the_lock(tmp_path, monkeypatch):
    _write_state(tmp_path, OLD, _states()[OLD])
    sky = FakeSky(Clock(), {})
    sky.recs = {A0: {"name": A0, **_rec()}, A1: {"name": A1, **_rec()}}
    a = _launch_env(tmp_path, monkeypatch, sky)

    def race(*a_, **k):
        # between the first look and the lock, another launch adopts one of them
        st = json.loads((tmp_path / "launch" / OLD / inc.STATE).read_text())
        st["kept"][0]["adopted_by"] = "20261214T235959Z_a87b979-ffffff"
        (tmp_path / "launch" / OLD / inc.STATE).write_text(json.dumps(st))
    monkeypatch.setattr(ls, "check_api_server", race)
    monkeypatch.setattr(ls, "check_quota", lambda *a_: pytest.fail("got past the lock"))
    assert ls.launch_incremental(4, a, "a87b979", GIT, 1008, None, True, "q") == 2


def test_adoption_lock_is_exclusive(tmp_path):
    import fcntl
    with ls.adoption_lock(str(tmp_path)):
        with open(tmp_path / ".adoption.lock", "a") as f:
            with pytest.raises(BlockingIOError):
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(tmp_path / ".adoption.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)     # free again


def test_old_staged_rank_run_is_refused_and_adoption_undone(tmp_path, monkeypatch):
    _write_state(tmp_path, OLD, _states()[OLD])
    sky = FakeSky(Clock(), {})
    sky.recs = {A0: {"name": A0, **_rec()}, A1: {"name": A1, **_rec()}}
    a = _launch_env(tmp_path, monkeypatch, sky)
    monkeypatch.setattr(ls, "check_quota", lambda *a_: None)
    monkeypatch.setattr(ls.inc.Controller, "run", lambda *a_, **k: pytest.fail("launched"))
    import bench.paths as bp
    monkeypatch.setattr(bp, "values", lambda: {"WRITE": "s3://x/y", "READ": "s3://x/r"})

    def old_stage(a_, stage):
        p = os.path.join(stage, "experiments", "scaling")
        os.makedirs(p)
        open(os.path.join(p, "rank_run.py"), "w").write("# an old rank_run.py\n")
        return {"commit": "a" * 40, "dirty": False}
    monkeypatch.setattr(ls, "make_stage", old_stage)
    assert ls.launch_incremental(4, a, "a87b979", GIT, 1008, None, True, "q") == 2
    assert all(k["adopted_by"] is None for k in _old_kept(tmp_path).values())
    (lid,) = [p.name for p in (tmp_path / "launch").iterdir() if p.name != OLD
              and p.name != ".adoption.lock"]
    assert not (tmp_path / "launch" / lid / "stage").exists()


def test_watch_command_refuses_with_a_stale_api_server(tmp_path, monkeypatch):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    st = inc.new_state(LID, ["c0"], 0.0)
    st["phase"] = "running"
    _write_state(tmp_path, LID, st)
    for k, v in (("AWS_ACCESS_KEY_ID", "A"), ("AWS_SECRET_ACCESS_KEY", "S"),
                 ("AWS_SESSION_TOKEN", "T")):
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(inc, "api_server_envs", lambda proc="/proc": [
        {"AWS_ACCESS_KEY_ID": "A", "AWS_SECRET_ACCESS_KEY": "S", "AWS_SESSION_TOKEN": "old"}])
    monkeypatch.setattr(inc, "Sky", lambda: FakeSky(Clock(), {}))
    monkeypatch.setattr(ls.inc.Controller, "watch", lambda *a_: pytest.fail("watched"))
    a = argparse.Namespace(launch_id=LID, region="us-east-1", write=None,
                           restart_api_server=False)
    assert ls.cmd_watch(a) == 2


def test_release_unsure_when_only_ec2_fails(tmp_path, monkeypatch, server_ok):
    monkeypatch.setattr(ls, "RESULTS", str(tmp_path))
    _write_state(tmp_path, OLD, _states()[OLD])
    sky = FakeSky(Clock(), {})

    class BadEc2(FakeEc2):
        def cluster_instances(self, names):
            raise OSError("throttled")
    monkeypatch.setattr(inc.time, "sleep", lambda s: None)
    a = argparse.Namespace(launch_id=OLD, region="us-east-1", sweeps=1, sweep_grace_s=0,
                           terminate_orphans=False)
    assert ls.cmd_release(a, sky, BadEc2(), lambda *_: None) == 1
    assert not any(k["released"] for k in _old_kept(tmp_path).values())


def test_unaccounted_includes_a_downed_ranks_cluster_still_up():
    st = _states()
    recs = {"bench-novabf-scaling-n2-r01-bbbbbb": {"status": "UP"}}   # its rank says down
    assert ls.unaccounted_clusters(st, recs) == ["bench-novabf-scaling-n2-r01-bbbbbb"]
