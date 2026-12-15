"""The strong-scaling study's shared launch plumbing (experiments/scaling): the gang task,
the per-rank parts of the pool job script that launch_scaling.run_block writes (explicit rank,
start-window timeouts, EXIT trap, node state), the stage hash, rank_run.py's rank handling and
preflights, summarize.py's node uniformity check, and the SkyPilot / EC2 wrappers in
sky_ec2.py. Nothing here talks to SkyPilot, AWS or S3."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys

import pytest

SCALING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "experiments", "scaling")
sys.path.insert(0, SCALING)

import launch_scaling as ls  # noqa: E402
import pool as pl  # noqa: E402
import rank_run  # noqa: E402
import scaling_common as sc  # noqa: E402
import sky_ec2 as se  # noqa: E402

LID = "20261214T221142Z_a87b979-2d4c84"
SHA = "f" * 64
GIT = {"commit": "a" * 40, "dirty": False}


def _args(**kw):
    a = argparse.Namespace(rounds=1, merge_jobs=4, barrier_timeout_s=2700,
                           timeout_factor=ls.TIMEOUT_FACTOR, round_timeout_s=None,
                           merge_timeout_s=None, thp_defrag="defer+madvise", idle_minutes=5,
                           retry_until_up=True, start_window_min=20, creds_margin=1.5,
                           on_short_creds=None)
    vars(a).update(kw)
    return a


def _gang_text(n, a=None):
    return ls.dump_task(ls.task(n, a or _args(), LID, "/tmp/stage", "data/q.parquet", GIT, 1008))


def _pool_job(n, rank, a=None):
    return pl.job_script(n, pl.run_args(a or _args(), n), LID, "data/q.parquet", GIT, 1008,
                         rank, SHA)


def _rank_run_argv(text: str, sub: str) -> list[str]:
    line = next(ln for ln in text.splitlines()
                if f"rank_run.py {sub} " in ln and "scaling_on_exit" not in ln)
    tail = line.split(f"rank_run.py {sub} ", 1)[1]
    tail = re.split(r"\s+(?:2>&1|\)\s)", tail)[0]
    return shlex.split(tail)


# ---------------------------------------------------------------------------------------------
# rank plumbing (rank_run.py)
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
    done = json.load(open(os.path.join(rec, "rank00002", sc.DONE_MARKER)))
    assert done["rank"] == 2 and done["upload_rc"] == 0
    assert sc.DONE_MARKER == "job_done.json"

    # the marker is written even when the upload has nothing to upload
    assert rank_run.main(["upload", "--launch-id", LID, "--write", write, "--dir",
                          str(tmp_path / "missing"), "--rank", "3", "--done-marker"]) == 1
    assert json.load(open(os.path.join(rec, "rank00003", sc.DONE_MARKER)))["upload_rc"] == 1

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


def test_merge_wait_ignores_a_peers_own_failure_marker(tmp_path):
    """Only failed_merge stops a merge wait; a peer's failed_rank marker does not."""
    sync = str(tmp_path / "sync")
    os.makedirs(sync)
    sc.put_text(f"{sync}/failed_rank00002", "{}")
    w = sc.wait_for(sync, {"merged"}, fail_prefix="failed_merge", timeout_s=0.05, poll_s=0.01)
    assert "timed out" in w["reason"]
    sc.put_text(f"{sync}/failed_merge", "{}")
    w = sc.wait_for(sync, {"merged"}, fail_prefix="failed_merge", timeout_s=5, poll_s=0.01)
    assert not w["ok"] and "failed_merge" in w["reason"]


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
               'case "$*" in *ovabf_rank.py\\ compute*) echo "42 python novabf_rank.py compute x";; esac')
    _fake_tool(tmp_path, monkeypatch, "nvidia-smi", 'echo "42, python"')
    assert rank_run.study_strays() == ["42 python novabf_rank.py compute x"]
    a = argparse.Namespace(local_peers=False, device="cuda")
    got = rank_run.stray_problems(a)
    assert any("other benchmark processes" in g for g in got)
    assert any("processes already on the GPU" in g for g in got)
    assert rank_run.stray_problems(argparse.Namespace(local_peers=True, device="cuda")) == []
    cpu = rank_run.stray_problems(argparse.Namespace(local_peers=False, device="cpu"))
    assert not any("GPU" in g for g in cpu)


# ---------------------------------------------------------------------------------------------
# the gang task and the pool rank job (launch_scaling.run_block)
# ---------------------------------------------------------------------------------------------
def test_gang_task_keeps_skypilot_rank():
    t = _gang_text(4)
    assert "num_nodes: 4\n" in t
    assert "SCALING_RANK" not in t and "--rank" not in t and "--done-marker" not in t
    assert "paper_run_rank$SKYPILOT_NODE_RANK" in t
    assert "trap" not in t and "--job-rc" not in t
    assert "drop_caches" not in t and "toolchain.txt" not in t and "stage check" not in t


def test_gang_sky_command_retries_inside_sky_only_when_asked():
    cmd = ls.sky_command("t.yaml", "c", _args(retry_until_up=True))
    assert "--retry-until-up" in cmd and cmd[-4:-1] == ["-i", "5", "--down"]
    cmd = ls.sky_command("t.yaml", "c", _args(retry_until_up=False))
    assert "--retry-until-up" not in cmd and cmd[-3:] == ["-i", "5", "--down"]


def test_run_block_rank_only_for_a_pool_rank():
    with pytest.raises(ValueError):
        ls.run_block(4, _args(), LID, "q", GIT, 1008, rank=1)
    with pytest.raises(ValueError):
        ls.run_block(4, _args(), LID, "q", GIT, 1008, stage_sha=SHA)


@pytest.mark.parametrize("n", [4, 16])
def test_pool_jobs_differ_only_in_rank(n):
    texts = [_pool_job(n, r) for r in range(n)]
    for r, t in enumerate(texts):
        assert f"SCALING_RANK={r}\n" in t
        for sub in ("run", "abort", "upload"):
            argv = _rank_run_argv(t, sub)
            assert argv[argv.index("--rank") + 1] == "$SCALING_RANK", sub
        assert "--done-marker" in _rank_run_argv(t, "upload")
        def norm(text, rank):
            head = pl.job_header(LID, rank)
            assert text.startswith(head)
            return text[len(head):].replace(f"SCALING_RANK={rank}\n", "SCALING_RANK=X\n")
        assert norm(t, r) == norm(texts[0], 0)


def test_all_ranks_derive_the_same_run_identity():
    """What nova-bf's run id, the threshold exchange scope and the output prefix are built from
    (rank_run.py's --n / --launch-id / --write / --corpus / --queries / --files, the config, the
    staged code) is the same on every rank; only the rank itself differs."""
    n = 8
    argvs = [_rank_run_argv(_pool_job(n, r), "run") for r in range(n)]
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


def test_pool_timeouts_cover_the_start_window():
    a = _args()
    base = ls.timeouts(16, 1008, a)
    to = ls.pool_timeouts(16, 1008, a)
    assert to["barrier_s"] > a.start_window_min * 60
    assert to["round_s"] >= base["round_s"] + to["barrier_s"]
    assert to["merge_wait_s"] == to["round_s"] + to["merge_s"]
    longer = ls.pool_timeouts(16, 1008, _args(start_window_min=80))
    assert longer["barrier_s"] - to["barrier_s"] == pytest.approx(3600)


def test_early_exit_trap_marks_failed_and_writes_done_marker(tmp_path):
    """A job that dies before rank_run.py (here: the install step) still runs abort and the
    done marker, with its exit code, through the EXIT trap."""
    a = _args()
    pr = str(tmp_path / "pr")
    lines = ls.pool_trap_lines(4, a, LID, pr)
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


def test_exit_trap_records_the_signal_status(tmp_path):
    pr = str(tmp_path / "pr")
    calls = tmp_path / "calls"
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "activate.sh").write_text(f'python() {{ echo "$*" >> {calls}; }}\n')
    script = "\n".join(["set -uo pipefail", "SCALING_RANK=1", f"W={tmp_path}", 'log() { :; }',
                        *ls.pool_trap_lines(4, _args(), LID, pr), "WRITE=s3://x/y",
                        "kill -TERM $$", "sleep 5", "SCALING_FINISHED=1"]) + "\n"
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert p.returncode == 143
    got = calls.read_text().splitlines()
    assert "--rc 143" in got[0] and "--job-rc 143" in got[1]


def test_pool_job_has_the_trap_and_records_node_state():
    run = _pool_job(4, 2)
    assert "trap scaling_on_exit EXIT" in run and "SCALING_FINISHED=1\nexit 0" in run
    assert "--done-marker --job-rc $rc" in run
    i_state, i_run = run.index("STEP node state"), run.index("bash env/paper_run.sh")
    assert run.index("STEP prewarm") < i_state < i_run
    for want in ("toolchain.txt", "rustc -V", "drop_caches", "compact_memory",
                 "mem_before_warmup.txt", "/proc/buddyinfo", "compact_(stall|fail)"):
        assert want in run, want
    assert run.index("mem_after_scan.txt") > run.index("# --- run (end) ---")
    assert subprocess.run(["bash", "-n"], input=run, text=True).returncode == 0


def test_pool_stage_check_comes_before_the_build_and_after_the_paths():
    run = _pool_job(4, 2)
    assert "STEP stage check" in run and SHA in run
    before = run.split("STEP stage check")[0]
    assert ". $W/experiments/local_paths.env" in before    # WRITE known: the trap can report
    assert "STEP build" not in before                       # before anything writes into $W
    line = next(ln for ln in ls.pool_stage_check_lines("/p", "s") if "got=" in ln)
    assert "got=$( (" in line and "$((" not in line          # a subshell, not arithmetic


def test_real_stage_hash_matches_the_node_side_hash(tmp_path):
    """The real staging sequence (make_stage, then finish_stage, whose code_sha writes
    STAGED_code.json into the stage) gives the hash the node computes over what ships."""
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
    with open(stage + ".files", "w") as f:
        f.write(pl.stage_manifest(stage))
    node = subprocess.run(["bash", "-c", f"W={stage}; {ls.POOL_STAGE_SHA_SH}"],
                          capture_output=True, text=True).stdout.strip()
    assert node == shas["stage_tree_sha"]


# ---------------------------------------------------------------------------------------------
# summarize.py
# ---------------------------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------------------------
# SkyPilot / EC2 wrappers, quota, API server (sky_ec2.py)
# ---------------------------------------------------------------------------------------------
def test_quota():
    reqs = [{"name": "sky.launch", "cluster_name": "bench-novabf-scaling-n4", "status": "PENDING"},
            {"name": "sky.launch", "cluster_name": "bench-novabf-pool-r03-abcdef"},
            {"name": "sky.launch", "cluster_name": "already-up"},
            {"name": "sky.exec", "cluster_name": "bench-novabf-scaling-n2"}]
    assert se.pending_launch_vcpus(reqs, {"already-up"}, 32) == 4 * 32 + 32
    assert se.quota_problem(16, 768, 64, 160, 32) is None          # 64 + 160 + 512 = 736
    assert "quota 768" in se.quota_problem(16, 768, 96, 192, 32)


def test_check_quota_counts_ec2_and_waiting_launches(capsys):
    class S:
        def requests(self, cluster=None):
            return [{"name": "sky.launch", "cluster_name": "bench-novabf-scaling-n4"}]

        def clusters(self):
            return {}

    class E:
        def g_vcpus_in_use(self):
            return 64
    a = argparse.Namespace(vcpu_quota=768)
    assert se.check_quota(16, a, S(), E(), 32) is None                # 64 + 128 + 512 = 704
    assert "quota 768" in se.check_quota(19, a, S(), E(), 32)          # 64 + 128 + 608

    class Bad:
        def g_vcpus_in_use(self):
            raise OSError("throttled")
    assert se.check_quota(100, a, S(), Bad(), 32) is None             # printed, not fatal
    assert "EC2 lookup failed" in capsys.readouterr().out


def test_api_server_credentials():
    mine = {"AWS_ACCESS_KEY_ID": "A", "AWS_SECRET_ACCESS_KEY": "S", "AWS_SESSION_TOKEN": "T"}
    assert se.server_creds_verdict([], mine) == "ok"
    assert se.server_creds_verdict([dict(mine)], mine) == "ok"
    assert se.server_creds_verdict([{**mine, "AWS_SESSION_TOKEN": "old"}], mine) == "stale"
    assert se.server_creds_verdict([{}], mine) == "unknown"
    assert se.server_creds_verdict(None, mine) == "unknown"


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
    assert se.check_api_server(argparse.Namespace(restart_api_server=False), sky,
                               [dict(mine)]) is None
    assert "--restart-api-server" in se.check_api_server(
        argparse.Namespace(restart_api_server=False), sky, stale)
    sky.reqs = [{"name": "sky.launch", "status": "RUNNING"}]
    assert "not restarting" in se.check_api_server(
        argparse.Namespace(restart_api_server=True), sky, stale)
    assert sky.stopped == 0
    sky.reqs = [{"name": "sky.status-refresh", "status": "RUNNING"}]
    assert se.check_api_server(argparse.Namespace(restart_api_server=True), sky, stale) is None
    assert sky.stopped == 1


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
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, rc, out, "")
    return se.Sky(run=run)


def test_sky_parses_real_output_shapes():
    """Shapes captured from SkyPilot 0.13 (`sky queue` prints a progress line, then a dict
    keyed by cluster; output can carry colour codes)."""
    doc = se.parse_sky_json(QUEUE_OUT)
    assert [j["status"] for j in doc["bench-novabf-scaling-n2"]] == ["RUNNING", "SUCCEEDED"]
    ansi = "\x1b[1mFetching job queue for: c\x1b[0m\n\x1b[32m" + '{"c": []}' + "\x1b[0m\n"
    assert se.parse_sky_json(ansi) == {"c": []}
    recs = _sky_with(STATUS_OUT).clusters()
    assert recs["bench-novabf-scaling-n2"]["nodes"] == 2
    reqs = _sky_with(API_OUT).requests()
    assert [r["request_id"] for r in reqs] == ["expired-token-cleanup-daemon", "abc123"]
    assert _sky_with("no json here\n").clusters() is None
    assert _sky_with(STATUS_OUT, rc=1).clusters() is None
    assert _sky_with('{"not": "a list"}').clusters() is None
    assert se.parse_sky_json('noise [x]\n[1, 2]\n') == [1, 2]


def test_sky_parses_the_captured_files_if_present():
    # real `sky` outputs captured on a controller, when SCALING_SKY_CAPTURES names their folder
    d = os.environ.get("SCALING_SKY_CAPTURES", "")
    if not os.path.isdir(d):
        pytest.skip("captured outputs not on this machine")
    assert _sky_with(open(os.path.join(d, "status.json")).read()).clusters()
    assert _sky_with(open(os.path.join(d, "api.json")).read()).requests() is not None


def test_cancel_requests_cancels_only_launch_exec_start():
    class S:
        cancelled = []

        def requests(self, cluster=None):
            return [{"request_id": f"{cluster}-1", "name": "sky.launch"},
                    {"request_id": f"{cluster}-2", "name": "sky.down"},
                    {"request_id": f"{cluster}-3", "name": "sky.exec"}]

        def cancel(self, ids):
            self.cancelled += ids
            return 0
    sky = S()
    assert se.cancel_requests(["a", "b"], sky, out=lambda *_: None) == 4
    assert sky.cancelled == ["a-1", "a-3", "b-1", "b-3"]


def test_ec2_parses_describe_instances():
    import datetime as _dt

    class Pager:
        def paginate(self, Filters):
            return [{"Reservations": [{"Instances": [{
                "InstanceId": "i-1", "InstanceType": "g5.8xlarge", "State": {"Name": "running"},
                "Placement": {"AvailabilityZone": "us-east-1b"},
                "LaunchTime": _dt.datetime(2026, 12, 14, tzinfo=_dt.timezone.utc),
                "StateTransitionReason": "",
                "Tags": [{"Key": "skypilot-cluster-name", "Value": "c-3e9a"}],
                "CpuOptions": {"CoreCount": 16, "ThreadsPerCore": 2}}]}]}]

    class Client:
        def get_paginator(self, name):
            assert name == "describe_instances"
            return Pager()
    e = se.Ec2(client=Client())
    (i,) = e.instances([])
    assert i == {"id": "i-1", "type": "g5.8xlarge", "state": "running", "az": "us-east-1b",
                 "launch_unix": i["launch_unix"], "reason": "",
                 "tags": {"skypilot-cluster-name": "c-3e9a"}, "cluster": "c-3e9a", "vcpus": 32}
    assert e.g_vcpus_in_use() == 32


def test_thp_auto_leaves_the_os_default_and_other_modes_set_it():
    thp = "/sys/kernel/mm/transparent_hugepage/defrag"
    auto = "\n".join(ls.thp_lines(ls.THP_AUTO, thp))
    assert thp not in auto and "sudo" not in auto
    for mode in ls.THP_MODES:
        lines = "\n".join(ls.thp_lines(mode, thp))
        assert f"echo {mode} > {thp}" in lines


def test_summarize_does_not_flag_an_auto_thp_launch():
    import summarize
    ld = {"n": 1, "launch": {"thp_defrag": "auto"},
          "ranks": {0: {"node": {"instance_id": "i-x", "thp_defrag_intended": "auto",
                                 "thp_defrag": "always defer defer+madvise [madvise] never"},
                        "aborted": None, "job_exit": {"rc": 0}, "stack_ok": True}}}
    assert not [p for p in summarize.rank_checks(ld, {}) if "THP" in p]
    ld["ranks"][0]["node"]["thp_defrag_intended"] = "defer"
    assert [p for p in summarize.rank_checks(ld, {}) if "THP" in p]
