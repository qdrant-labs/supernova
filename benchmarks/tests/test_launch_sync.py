"""bench/launch.py: syncing a launch's results back, and which runs belong to the launch."""

import json
import os
import sys

import pytest


def _sweep_launch(root, ok=True, table=True):
    ld = os.path.join(root, "sweeps", "dense_coyo_io", "launch", "20991119T000000Z_bbbbbbb-abc123")
    os.makedirs(ld)
    json.dump({"cluster": "bench-x", "experiment": "dense_coyo_io", "results_root": root,
               "commit": "bbbbbbb", "code_sha": "c0de", "job": "sweep",
               "results_dir": "sweeps/dense_coyo_io", "launch_id": "20991119T000000Z_bbbbbbb-abc123"},
              open(os.path.join(ld, "launch.json"), "w"))
    calls = []

    def rsync(cmd):
        calls.append(cmd)
        if cmd[2] == "bench-x:~/res/sweeps/dense_coyo_io/":      # the node's ~/res/sweeps/<sweep>/
            d = os.path.join(cmd[3], "20991119T010000Z_bbbbbbb-abc123")
            os.makedirs(d)
            json.dump({"launch_id": "20991119T000000Z_bbbbbbb-abc123"}, open(os.path.join(d, "manifest.json"), "w"))
            json.dump({"ok": ok, "problems": [] if ok else ["x failed"]},
                      open(os.path.join(d, "checks.json"), "w"))
            open(os.path.join(d, "summary.md"), "w").write("| a |\n")
            if table:
                open(os.path.join(d, "sweep_table.csv"), "w").write("variant\n")
        return 0
    return ld, calls, rsync


def test_a_sweep_launch_syncs_its_results_where_chosen_from_points(tmp_path):
    from bench import launch as LA
    root = str(tmp_path)
    ld, calls, rsync = _sweep_launch(root)
    assert LA.sync(ld, runner=rsync) == 0
    run = os.path.join(root, "sweeps", "dense_coyo_io", "20991119T010000Z_bbbbbbb-abc123")
    assert os.path.isfile(os.path.join(run, "launch.json"))
    assert ["rsync", "-a", "bench-x:~/res/sweeps/dense_coyo_io/",
            os.path.join(root, "sweeps", "dense_coyo_io") + "/"] in calls
    assert ["rsync", "-a", "--exclude", "/sweeps/dense_coyo_io/", "bench-x:~/res/",
            os.path.join(ld, "node", "res") + "/"] in calls


@pytest.mark.parametrize("ok,table,want", [(False, True, "checks failed"),
                                           (True, False, "no sweep_table.csv")])
def test_a_failed_sweep_is_a_sync_problem(tmp_path, ok, table, want):
    from bench import launch as LA
    ld, _, rsync = _sweep_launch(str(tmp_path), ok, table)
    assert LA.sync(ld, runner=rsync) == 1
    assert any(want in p for p in json.load(open(os.path.join(ld, "synced.json")))["problems"])


LID = "20261120T100000Z_bbbbbbb-0a1b2c"


def _launch_dir(root, job="run", exp="dense_coyo", lid=LID, rel=None):
    res = os.path.join(root, "results")
    ld = os.path.join(res, *(rel or exp).split("/"), "launch", lid)
    os.makedirs(ld)
    json.dump({"cluster": "bench-x", "experiment": exp, "results_root": res, "job": job,
               "code_sha": "NEWSHA", "launch_id": lid, **({"results_dir": rel} if rel else {})},
              open(os.path.join(ld, "launch.json"), "w"))
    return res, ld


def _run(d, lid, ok=True):
    os.makedirs(d, exist_ok=True)
    json.dump({"code_sha": "NEWSHA", "launch_id": lid}, open(os.path.join(d, "manifest.json"), "w"))
    json.dump({"ok": ok}, open(os.path.join(d, "checks.json"), "w"))
    open(os.path.join(d, "summary.md"), "w").write("ok\n")


def _missing_source(cmd):
    print(f'rsync: [sender] change_dir "/home/ubuntu/res/{cmd[2].split("/res/")[1]}" failed: No '
          "such file or directory (2)\nrsync error: some files/attrs were not transferred (see "
          "previous errors) (code 23) at main.c(1338) [Receiver=3.2.7]", file=sys.stderr)
    return 23


def test_a_sweep_launch_never_rsyncs_the_run_results_dir(tmp_path):
    from bench import launch as LA
    res, ld = _launch_dir(str(tmp_path), job="sweep", exp="dense_coyo_io", rel="sweeps/dense_coyo_io")
    calls = []

    def rsync(cmd):
        calls.append(cmd)
        if cmd[2] == "bench-x:~/res/dense_coyo_io/":   # a sweep writes nothing there
            return _missing_source(cmd)
        if cmd[2] == "bench-x:~/res/sweeps/dense_coyo_io/":
            d = os.path.join(cmd[3], "20261120T110000Z_bbbbbbb-abc123")
            _run(d, LID)
            open(os.path.join(d, "sweep_table.csv"), "w").write("variant\n")
        return 0
    assert LA.sync(ld, runner=rsync) == 0
    assert not any(c[2] == "bench-x:~/res/dense_coyo_io/" for c in calls)
    s = json.load(open(os.path.join(ld, "synced.json")))
    assert s["runs"] == ["20261120T110000Z_bbbbbbb-abc123"] and s["problems"] == []
    assert os.path.isfile(os.path.join(res, "sweeps", "dense_coyo_io", "20261120T110000Z_bbbbbbb-abc123",
                                       "launch.json"))


def test_p_sync_an_earlier_launchs_run_on_a_reused_cluster_is_not_this_launch(tmp_path):
    """p_sync.py: the cluster's ~/res/<exp> holds an EARLIER launch's run; this launch's job died."""
    from bench import launch as LA
    res, ld = _launch_dir(str(tmp_path))

    def rsync(cmd):
        if cmd[2] == "bench-x:~/res/dense_coyo/":
            _run(os.path.join(cmd[3], "20261119T090000Z_aaaaaaa-abc123"), "20261119T080000Z_aaaaaaa-abc123")
        return 0
    assert LA.sync(ld, runner=rsync) != 0
    s = json.load(open(os.path.join(ld, "synced.json")))
    assert s["runs"] == [] and s["not_this_launch"] == ["20261119T090000Z_aaaaaaa-abc123"]
    assert any("no run of this launch" in p for p in s["problems"])
    assert not os.path.exists(os.path.join(res, "dense_coyo", "20261119T090000Z_aaaaaaa-abc123", "launch.json"))


def test_only_the_run_naming_this_launch_id_is_stamped(tmp_path):
    from bench import launch as LA
    res, ld = _launch_dir(str(tmp_path))
    _run(os.path.join(res, "dense_coyo", "20261101T000000Z_aaaaaaa-abc123"), None)   # an old local run

    def rsync(cmd):
        if cmd[2] == "bench-x:~/res/dense_coyo/":
            _run(os.path.join(cmd[3], "20261119T090000Z_aaaaaaa-abc123"), "20261119T080000Z_aaaaaaa-abc123")
            _run(os.path.join(cmd[3], "20261120T110000Z_bbbbbbb-abc123"), LID)
        return 0
    assert LA.sync(ld, runner=rsync) == 0
    s = json.load(open(os.path.join(ld, "synced.json")))
    assert s["runs"] == ["20261120T110000Z_bbbbbbb-abc123"] and s["new"] == ["20261120T110000Z_bbbbbbb-abc123"]
    assert s["not_this_launch"] == ["20261101T000000Z_aaaaaaa-abc123", "20261119T090000Z_aaaaaaa-abc123"]
    stamped = [d for d in os.listdir(os.path.join(res, "dense_coyo"))
               if os.path.exists(os.path.join(res, "dense_coyo", d, "launch.json"))]
    assert stamped == ["20261120T110000Z_bbbbbbb-abc123"]
    # a second sync of the same launch still finds its run (already here) and passes
    assert LA.sync(ld, runner=lambda c: 0) == 0


def _tune_rsync(calls, ok=True, warnings=()):
    def rsync(cmd):
        calls.append(cmd)
        if cmd[2] == "bench-x:~/res/dense_coyo/":    # a tune writes nothing there
            return _missing_source(cmd)
        if cmd[2] == "bench-x:~/res/tune/dense_coyo/":
            d = os.path.join(cmd[3], "20261120T110000Z_bbbbbbb-abc123")
            os.makedirs(d)
            json.dump({"launch_id": LID}, open(os.path.join(d, "manifest.json"), "w"))
            json.dump({"exit": 0 if ok else 1, "recommended": {"prefetch": 8} if ok else None,
                       "chosen_from": "tune/dense_coyo/20261120T110000Z_bbbbbbb-abc123",
                       "warnings": list(warnings)},
                      open(os.path.join(d, "tune.json"), "w"))
        return 0
    return rsync


def test_a_tune_launch_syncs_its_results_where_chosen_from_points(tmp_path):
    """--job tune: ~/res/tune/<exp>/ comes back to results/tune/<exp>/ (what chosen_from names);
    ~/res/<exp>/ is never asked for"""
    from bench import launch as LA
    res, ld = _launch_dir(str(tmp_path), job="tune", rel="tune/dense_coyo")
    calls = []
    assert LA.sync(ld, runner=_tune_rsync(calls)) == 0
    assert ["rsync", "-a", "bench-x:~/res/tune/dense_coyo/",
            os.path.join(res, "tune", "dense_coyo") + "/"] in calls
    assert not any(c[2] == "bench-x:~/res/dense_coyo/" for c in calls)
    run = os.path.join(res, "tune", "dense_coyo", "20261120T110000Z_bbbbbbb-abc123")
    t = json.load(open(os.path.join(run, "tune.json")))
    assert os.path.isfile(os.path.join(res, *t["chosen_from"].split("/"), "tune.json"))
    assert os.path.isfile(os.path.join(run, "launch.json"))
    assert json.load(open(os.path.join(ld, "synced.json")))["problems"] == []


def test_a_failed_tune_is_a_sync_problem(tmp_path):
    from bench import launch as LA
    res, ld = _launch_dir(str(tmp_path), job="tune", rel="tune/dense_coyo")
    assert LA.sync(ld, runner=_tune_rsync([], ok=False)) == 1
    problems = json.load(open(os.path.join(ld, "synced.json")))["problems"]
    assert any("io_tune exit 1" in p for p in problems)
    assert any("no recommendation" in p for p in problems)


def test_a_tune_with_floor_warnings_passes_but_is_flagged(tmp_path, capsys):
    """every floor setting failed (or the ceiling read below the pipeline): the tune still
    passes, and the sync summary flags it"""
    from bench import launch as LA
    res, ld = _launch_dir(str(tmp_path), job="tune", rel="tune/dense_coyo")
    w = "every floor setting failed: no network ceiling; the bar is the best median's"
    assert LA.sync(ld, runner=_tune_rsync([], warnings=[w])) == 0
    s = json.load(open(os.path.join(ld, "synced.json")))
    assert s["problems"] == [] and s["warnings"] == [f"20261120T110000Z_bbbbbbb-abc123: {w}"]
    err = capsys.readouterr().err
    assert "WARNING (1, not failures)" in err and w in err


def test_each_launch_logs_to_and_syncs_its_own_run_log(tmp_path):
    """queued launches on one cluster: each run line tees into its own stage's run.log, and
    sync fetches that launch's log, never another's"""
    from bench import launch as LA
    other = "20261120T100001Z_ccccccc-3d4e5f"
    lines = [LA.run_line("experiments/dense/coyo.yaml", "run", [], x) for x in (LID, other)]
    logs = [x.rsplit("| tee ", 1)[1] for x in lines]
    assert logs == [f"~/stages/{LID}/run.log", f"~/stages/{other}/run.log"]
    for lid, log in zip((LID, other), logs):
        res, ld = _launch_dir(str(tmp_path / lid), lid=lid)
        rec = json.load(open(os.path.join(ld, "launch.json")))
        json.dump({**rec, "remote_stage": LA.remote_stage(lid)}, open(os.path.join(ld, "launch.json"), "w"))
        calls = []
        LA.sync(ld, runner=lambda c: calls.append(c) or 0)
        fetched = [c for c in calls if c[-1].endswith("run.log")]
        assert fetched == [["rsync", "-a", f"bench-x:{log}", os.path.join(ld, "node", "run.log")]]


@pytest.mark.parametrize("lid", ["20261127T165930Z_d5e00e5", None])
def test_sync_refuses_a_record_without_a_launch_id_of_this_launcher(tmp_path, capsys, lid):
    """An older launch (shared workdir, no id suffix) or an id-less record: a clear refusal with
    exit 2, before anything is created or fetched."""
    from bench import launch as LA
    ld = tmp_path / "launch" / "x"
    ld.mkdir(parents=True)
    rec = {"cluster": "c", "job": "run", "experiment": "dense_coyo", "results_root": str(tmp_path)}
    if lid:
        rec["launch_id"] = lid
    json.dump(rec, open(ld / "launch.json", "w"))
    calls = []
    with pytest.raises(LA.LaunchError, match="not a launch id of this launcher"):
        LA.sync(str(ld), runner=lambda c: calls.append(c) or 0)
    assert calls == [] and not (ld / "node").exists()
    assert LA.main(["--sync", str(ld)]) == 2
    assert "not a launch id of this launcher" in capsys.readouterr().err
