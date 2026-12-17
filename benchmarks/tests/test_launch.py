"""`bench launch` (stage at a commit, the task, the job, results sync), the manifest fields
and the code-hash roots. No real `sky` / `rsync` / cloud call:
a recording fake `sky` / `rsync` is first on PATH wherever a launch could reach them."""

import glob
import json
import os
from bench import experiment as E
import shutil
import subprocess
import sys

import pytest
import yaml

from bench import launch as L
from bench import launch as LA
from bench import runner

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(CB, "tests", "fixtures", "experiments")
DUMMIES = {"sparse_fineweb": ["corpus.path=s3://DUMMY/corpus/", "queries.nq=1000"],
           "dense_pubmed": ["io.files_in_flight=4", "io.gets=512", "io.part_mib=16"],
           "filtered_structured": ["io.files_in_flight=4", "io.gets=512", "io.part_mib=16"],
           "filtered_text": ["io.files_in_flight=4", "io.gets=512", "io.part_mib=16"]}
NAMES = ["dense_coyo", "dense_pes2o", "sparse_pubmed", "sparse_fineweb", "multivector_pubmed",
         "dense_pubmed", "filtered_structured",
         "filtered_text"]
TODO = set()                    # experiments with TODO placeholders beyond io.* (not launchable yet)


@pytest.fixture
def dirty_index(tmp_path):
    """A git index (a copy of the checkout's) in which one benchmarks file is not tracked:
    git run with GIT_INDEX_FILE set to it sees an uncommitted change in the shipped paths, as on
    a dev box, also in a clean clone. The checkout itself is not touched."""
    g = ["git", "-C", L.REPO]
    idx = subprocess.run(g + ["rev-parse", "--path-format=absolute", "--git-path", "index"],
                         capture_output=True, text=True, check=True).stdout.strip()
    copy = tmp_path / "index"
    shutil.copy(idx, copy)
    env = {**os.environ, "GIT_INDEX_FILE": str(copy)}
    one = subprocess.run(g + ["ls-files", "--", L.CB_REL], env=env, capture_output=True, text=True,
                         check=True).stdout.splitlines()[0]
    subprocess.run(g + ["update-index", "--force-remove", "--", one], env=env, check=True, capture_output=True)
    return str(copy)


@pytest.fixture
def fake_cloud(tmp_path, dirty_index):
    """`sky` and `rsync` that only record their argv (and rsync fakes one synced run dir); git
    sees a dirty tree (dirty_index), which every launch here stages with --allow-dirty."""
    b = tmp_path / "fakebin"
    b.mkdir()
    log = tmp_path / "calls.jsonl"
    for name in ("sky", "rsync", "aws"):
        (b / name).write_text(
            f"#!{sys.executable}\nimport glob, json, os, sys\n"
            f"open({str(log)!r}, 'a').write(json.dumps([{name!r}] + sys.argv[1:]) + '\\n')\n"
            "if sys.argv[0].endswith('rsync') and sys.argv[-1].endswith('/') and ':' in sys.argv[-2] "
            "and '--exclude' not in sys.argv:\n"
            "    d = os.path.join(sys.argv[-1], '20991231T000000Z_abc1234'); os.makedirs(d, exist_ok=True)\n"
            # the run names the launch that started it (bench run --launch-id)
            "    lj = glob.glob(os.path.join(sys.argv[-1], 'launch', '*', 'launch.json'))\n"
            "    lid = json.load(open(lj[0]))['launch_id'] if lj else None\n"
            "    open(os.path.join(d, 'manifest.json'), 'w').write(json.dumps({'launch_id': lid}))\n"
            "    ok = os.environ.get('FAKE_RUN_FAILS') is None\n"
            "    open(os.path.join(d, 'checks.json'), 'w').write(json.dumps({'ok': ok, 'problems': "
            "[] if ok else ['dense r1: oracle cuvs: 3 float64 disagreements']}))\n"
            "    open(os.path.join(d, 'summary.md'), 'w').write('| x |\\n' + ('' if ok else "
            "'\\nPROBLEMS (1):\\n- dense cuvs r2: excluded: exit status 1\\n'))\n")
        (b / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "PYTHONDONTWRITEBYTECODE": "1",
           "GIT_INDEX_FILE": dirty_index}
    return env, log


def calls(log):
    return [json.loads(x) for x in open(log)] if os.path.exists(log) else []


def bench(*args, env=None, timeout=600):
    return subprocess.run([sys.executable, "-m", "bench", *args], cwd=CB, capture_output=True,
                          text=True, timeout=timeout, env=env or {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


def dry(name, res, env=None, extra=()):
    sets = [z for s in DUMMIES.get(name, []) for z in ("--set", s)]
    p = bench("launch", E.path_of(name), "--dry-run", "--allow-dirty",
              "--results", str(res), *sets, *extra, env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    d = glob.glob(os.path.join(str(res), "*", "launch", "*"))
    assert len(d) == 1
    return d[0]


# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", NAMES)
def test_dry_run_writes_the_task_and_launches_nothing(name, tmp_path, fake_cloud):
    if name in TODO:
        pytest.skip(f"{name} still has TODO placeholders")
    env, log = fake_cloud
    d = dry(name, tmp_path / "res", env=env)
    for f in ("task.yaml", "staged_files.txt", "STAGED", "launch.json", "sky_command.txt"):
        assert os.path.isfile(os.path.join(d, f)), f
    assert calls(log) == []                                    # nothing reached sky / rsync / aws
    # SkyPilot uploads a directory minus its .gitignore patterns; the stage's .skyignore (no
    # patterns) replaces them, so the gitignored paths file reaches the node
    st = os.path.join(d, "stage")
    assert os.path.isfile(os.path.join(st, "experiments", "local_paths.env"))
    sky = [x.strip() for x in open(os.path.join(st, ".skyignore")) if x.strip()]
    assert sky and all(x.startswith("#") for x in sky)
    t = yaml.safe_load(open(os.path.join(d, "task.yaml")))
    node = L.load_node()
    assert t["resources"] == node["resources"] and t["resources"]["use_spot"] is False
    assert t["secrets"] == node["secrets"]
    rec = json.load(open(os.path.join(d, "launch.json")))
    assert rec["dirty"] is True and rec["allow_dirty"] is True and rec["dry_run"] is True
    assert rec["experiment_text"] == open(E.path_of(name)).read()
    assert rec["prep"]["stage"] == yaml.safe_load(open(E.path_of(name)))["prep"].get("stage", [])
    assert [d["path"] for d in rec["data"]] == [d["path"] for d in rec["prep"]["stage"]]
    cmd = rec["sky_command"]
    assert cmd[:6] == ["sky", "launch", "-d", "-y", "-c", L.cluster_name({"name": name})]
    assert "--use-spot" not in cmd and "-i" not in cmd and "--workdir" not in cmd
    # the stage goes to this launch's own directory on the node, and the job runs from there
    own = f"~/stages/{rec['launch_id']}"
    assert rec["remote_stage"] == own and t["file_mounts"] == {own: st}
    assert "sky_workdir" not in open(os.path.join(d, "task.yaml")).read()
    run = t["run"]
    assert run.splitlines()[1].startswith(f"W={own}; ")
    line = L.extract_run_line(open(os.path.join(d, "task.yaml")).read())
    assert line == rec["run_line"]
    assert line.startswith(f"cd {own} && bash env/paper_run.sh --run-dir ~/res/paper_run_$(date")
    rel = os.path.relpath(E.path_of(name), CB)   # the launcher names the file relative to benchmarks
    assert f" python -m bench run {rel} --launch-id {rec['launch_id']} --results ~/res" in line
    assert run.index("pip install") < run.index(L.RUN_BEGIN)   # build before the launcher
    files = open(os.path.join(d, "staged_files.txt")).read().splitlines()
    for need in ("env/paper_run.sh", "env/versions.env", "bench/launch.py", "bench/data/sources.py",
                 "nova-bf/pyproject.toml", "pyproject.toml", rel,
                 "tests/test_launch.py", "baselines/cuvs/patches/0002-cutile-opt-out.diff"):
        assert need in files, need
    assert not any(f.startswith("results/") or "__pycache__" in f or f.endswith(".so") for f in files)
    if name.startswith("filtered"):
        assert "nova_textscan/Cargo.lock" in files
        assert any("(data: filtered_" in f for f in files)            # listed, not copied
        assert not os.path.exists(os.path.join(rec["stage"], "data", "corpus"))


@pytest.mark.parametrize("extra,prewarm,e2e_only", [((), True, False),
                                                     (("--no-prewarm",), False, False),
                                                     (("--e2e-only",), True, True),
                                                     (("--no-prewarm", "--e2e-only",
                                                       "--cluster", "bench-coldnode"), False, True)])
def test_no_prewarm_and_e2e_only_in_the_task_and_the_launch_record(extra, prewarm, e2e_only,
                                                                   tmp_path, fake_cloud):
    """--no-prewarm drops the prewarm step (logged as skipped, recorded); --e2e-only passes
    protocol.e2e_only to the node's bench run; together they move the environment check to after
    the job, in paper_run.sh and bench run."""
    env, log = fake_cloud
    d = dry("dense_coyo", tmp_path / "res", env=env, extra=extra)
    assert calls(log) == []
    run = yaml.safe_load(open(os.path.join(d, "task.yaml")))["run"]
    line = L.extract_run_line(open(os.path.join(d, "task.yaml")).read())
    rec = json.load(open(os.path.join(d, "launch.json")))
    check_after = not prewarm and e2e_only
    assert rec["prewarm"] is prewarm and rec["e2e_only"] is e2e_only
    assert rec["check_after"] is check_after and rec["run_line"] == line
    assert ("xargs -0 -n 32 -P 32 cat" in run) is prewarm
    assert ("STEP prewarm SKIPPED on purpose (--no-prewarm)" in run) is not prewarm
    assert run.index("pip install") < run.index("STEP prewarm") < run.index(L.RUN_BEGIN)
    assert ("--set protocol.e2e_only=true" in line) is e2e_only
    assert ("paper_run_$(date -u +%Y%m%dT%H%M%SZ) --check-after python -m bench run " in line) \
        is check_after
    assert ("--results ~/res --env-check after --set" in line) is check_after
    assert rec["sets"] == (["protocol.e2e_only=true"] if e2e_only else [])
    # only the cold-node mode tells bench run the disk was not prewarmed; otherwise the line
    # is the one any launch gets
    assert line.endswith(f"{' --prewarm no' if not prewarm else ''} 2>&1 | tee "
                         f"~/stages/{rec['launch_id']}/run.log")
    assert "--prewarm yes" not in line
    assert (rec["fresh_cluster"] is not None) is check_after
    # cold-node mode: the queries step ran at launch (dry run: would), the node only links it
    assert ("prep_queries_coyo.py" in run) is not check_after
    assert ("STEP queries: prepared at launch" in run) is check_after
    assert ('ln -sfn "$W/data/prepared/queries_25k.parquet" "$HOME/data/queries_25k.parquet"'
            in run) is check_after
    lq = rec["local_queries"]
    assert (lq is not None) is check_after
    if lq:
        assert lq["script"] == "bench/prep/prep_queries_coyo.py" and lq["dry_run"]
        assert lq["ships"] == "data/prepared/queries_25k.parquet"
    assert any(x.startswith("prewarm: skipped" if not prewarm else "prewarm: read")
               for x in rec["before_the_job"])
    # both nvidia-smi calls before the engine are listed in the cold-node mode
    assert any("bench leg" in x and "nvidia-smi" in x for x in rec["before_the_job"]) is check_after


def test_the_cold_node_mode_needs_a_new_explicit_cluster(tmp_path):
    p = bench("launch", E.path_of("dense_coyo"), "--no-prewarm", "--e2e-only", "--dry-run",
              "--allow-dirty", "--results", str(tmp_path))
    assert p.returncode == 2 and "needs --cluster" in p.stderr
    assert not os.listdir(tmp_path)

    def sky(out, rc=0):
        return lambda cmd, **k: subprocess.CompletedProcess(cmd, rc, out, "boom")
    listed = ("Clusters\nNAME            INFRA  RESOURCES  STATUS\n"
              "bench-coldnode  AWS    1x(...)    STOPPED\n")
    with pytest.raises(L.LaunchError, match="already exists"):
        L.fresh_cluster_check("bench-coldnode", False, runner=sky(listed))
    with pytest.raises(L.LaunchError, match="could not check"):
        L.fresh_cluster_check("bench-coldnode", False, runner=sky("", 1))
    assert "listed no such cluster" in L.fresh_cluster_check(
        "bench-coldnode", False, runner=sky("Cluster(s) not found: bench-coldnode.\n"))
    # another cluster whose name only starts the same does not count
    assert "listed no such cluster" in L.fresh_cluster_check(
        "bench-cold", False, runner=sky(listed))
    assert "dry run" in L.fresh_cluster_check("bench-coldnode", True)


def test_sync_fails_a_check_after_run_on_paper_runs_record(tmp_path):
    pr = tmp_path / "node_res" / "paper_run_X"
    pr.mkdir(parents=True)
    run = tmp_path / "run"
    run.mkdir()
    json.dump({"paper": {"PAPER_RUN_DIR": "/home/u/res/paper_run_X"}},
              open(run / "manifest.json", "w"))
    f = pr / "check_order.txt"
    f.write_text("check=after\ncheck_exit=0\nhashed=after the command\n")
    assert L.paper_run_problems(str(run), str(tmp_path / "node_res"), True) == []
    f.write_text("check=after\ncheck_exit=1\nresults=NOT TRUSTWORTHY (x)\nhashed=FAILED\n")
    got = L.paper_run_problems(str(run), str(tmp_path / "node_res"), True)
    assert len(got) == 2 and "check_exit=1" in got[0] and "hashes after the job FAILED" in got[1]
    # a failed check_exit alone fails; so does a record that never got to the hashing
    f.write_text("check=after\ncheck_exit=2\n")
    got = L.paper_run_problems(str(run), str(tmp_path / "node_res"), True)
    assert len(got) == 2 and "check_exit=2" in got[0] and "never ran" in got[1]
    f.unlink()
    assert L.paper_run_problems(str(run), str(tmp_path / "node_res"), False) == []
    assert "never ran" in L.paper_run_problems(str(run), str(tmp_path / "node_res"), True)[0]


def test_e2e_only_is_refused_without_an_e2e_block_or_outside_job_run(tmp_path):
    p = bench("launch", E.path_of("sparse_fineweb"), "--e2e-only", "--dry-run", "--allow-dirty",
              *[z for s in DUMMIES["sparse_fineweb"] for z in ("--set", s)],
              "--results", str(tmp_path))
    assert p.returncode == 2 and "protocol.e2e_only" in p.stderr and "no `e2e:` block" in p.stderr
    p = bench("launch", E.path_of("dense_coyo"), "--e2e-only", "--job", "tune", "--dry-run",
              "--allow-dirty", "--results", str(tmp_path))
    assert p.returncode == 2 and "--e2e-only goes with --job run" in p.stderr
    p = bench("launch", E.path_of("dense_coyo"), "--set", "protocol.e2e_only=true", "--job", "tune",
              "--dry-run", "--allow-dirty", "--results", str(tmp_path))
    assert p.returncode == 2 and "an e2e-only run is a `--job run` launch" in p.stderr
    assert not os.listdir(tmp_path)


def test_dirty_tree_is_refused_and_nothing_is_written(tmp_path):
    if not L.dirty_paths(L.shipped_paths({"name": "dense_coyo"})):
        pytest.skip("the checkout is clean")
    p = bench("launch", E.path_of("dense_coyo"), "--dry-run", "--results", str(tmp_path))
    assert p.returncode == 2 and "REFUSING" in p.stderr and "--allow-dirty" in p.stderr
    assert not os.listdir(tmp_path)


def test_placeholders_refused_and_a_sweep_launches_with_job_sweep(tmp_path):
    p = bench("launch", E.path_of("filtered_structured"), "--dry-run", "--allow-dirty",
              "--set", "io.files_in_flight=TODO", "--results", str(tmp_path))
    assert p.returncode == 2 and "TODO" in p.stderr
    assert "an io sweep over io.*" in p.stderr
    sw = os.path.join(EXP, "sweeps", "filtered_structured_io.yaml")
    p = bench("launch", sw, "--dry-run", "--allow-dirty", "--results", str(tmp_path / "t"))
    assert p.returncode == 2 and "--job sweep" in p.stderr
    p = bench("launch", E.path_of("dense_coyo"), "--job", "sweep", "--dry-run",
              "--allow-dirty", "--results", str(tmp_path / "t"))
    assert p.returncode == 2 and "not a sweep file" in p.stderr
    p = bench("launch", sw, "--job", "sweep", "--dry-run", "--allow-dirty",
              "--results", str(tmp_path / "t"))
    assert p.returncode == 0, p.stderr
    ld, = glob.glob(str(tmp_path / "t" / "sweeps" / "filtered_structured_io" / "launch" / "*"))
    rec = json.load(open(os.path.join(ld, "launch.json")))
    assert rec["job"] == "sweep" and rec["results_dir"] == "sweeps/filtered_structured_io"
    assert (" python -m bench sweep tests/fixtures/experiments/sweeps/filtered_structured_io.yaml "
            f"--launch-id {rec['launch_id']} "
            "--results ~/res") in rec["run_line"]


def test_a_tune_launches_with_job_tune_and_io_todos_allowed(tmp_path):
    """--job tune: io TODOs are what it measures (allowed), the run line is `bench tune`, the
    results go under tune/<exp>; what bench tune refuses is refused before any node"""
    p = bench("launch", E.path_of("dense_pubmed"), "--job", "tune", "--dry-run", "--allow-dirty",
              "--results", str(tmp_path))
    assert p.returncode == 0, p.stderr
    ld, = glob.glob(str(tmp_path / "tune" / "dense_pubmed" / "launch" / "*"))
    rec = json.load(open(os.path.join(ld, "launch.json")))
    assert rec["job"] == "tune" and rec["results_dir"] == "tune/dense_pubmed"
    rel = os.path.relpath(E.path_of("dense_pubmed"), CB)
    assert (f" python -m bench tune {rel} --launch-id {rec['launch_id']} --results ~/res"
            in rec["run_line"])
    for args, want in (([E.path_of("dense_coyo"), "--set", "queries.nq=TODO"], "queries.nq"),
                       ([os.path.join(EXP, "sweeps", "filtered_structured_io.yaml")], "--job sweep")):
        p = bench("launch", *args, "--job", "tune", "--dry-run", "--allow-dirty",
                  "--results", str(tmp_path / "x"))
        assert p.returncode == 2 and want in p.stderr, (args, p.stderr)
    assert not os.path.exists(tmp_path / "x")


def test_a_tune_launch_carries_its_flags_and_skips_the_query_prep(tmp_path):
    """--tune-args reaches the node's `bench tune` line (checked by its parser first), and a
    tune neither stages data nor prepares queries; run launches keep both"""
    path = E.path_of("dense_pes2o")
    args = "--within 0.05 --max-files 64 --seed 3 -- --prefetch 8 16"
    p = bench("launch", path, "--job", "tune", "--dry-run", "--allow-dirty", "--results",
              str(tmp_path / "t"), "--set", "protocol.rounds=5", "--tune-args", args)
    assert p.returncode == 0, p.stderr
    ld, = glob.glob(str(tmp_path / "t" / "tune" / "dense_pes2o" / "launch" / "*"))
    rec = json.load(open(os.path.join(ld, "launch.json")))
    assert rec["job_args"] == args.split() and rec["data"] == []
    assert rec["run_line"].endswith(f"--set protocol.rounds=5 {args} 2>&1 | "
                                    f"tee ~/stages/{rec['launch_id']}/run.log")
    task = open(os.path.join(ld, "task.yaml")).read()
    assert "STEP queries" not in task and L.extract_run_line(task) == rec["run_line"]
    # the same line, run locally, is the tune it asks for (5 passes from protocol.rounds)
    rel = os.path.relpath(path, CB)
    q = bench("tune", rel, "--set", "protocol.rounds=5", *args.split()[:6], "--dry-run", "--",
              "--prefetch", "8", "16")
    assert q.returncode == 0, q.stderr
    for want in ("--passes 5", "--within 0.05", "--max-files 64", "--seed 3", "--prefetch 8 16"):
        assert want in q.stdout, want
    # a run launch of the same experiment still prepares its queries
    p = bench("launch", path, "--dry-run", "--allow-dirty", "--results", str(tmp_path / "r"))
    assert p.returncode == 0, p.stderr
    ld, = glob.glob(str(tmp_path / "r" / "dense_pes2o" / "launch" / "*"))
    assert "STEP queries" in open(os.path.join(ld, "task.yaml")).read()
    # bad tune flags, or tune flags on another job, are refused before any node
    for extra, want in ((["--job", "tune", "--tune-args=--no-such-flag"], "not valid flags"),
                        (["--job", "tune", "--tune-args=--within 2"], "not valid flags"),
                        (["--job", "tune", "--tune-args=-- --prefetch x"], "not valid flags"),
                        (["--job", "tune", "--tune-args=-- --no-such-io-flag"], "not valid flags"),
                        (["--job", "tune", "--tune-args=--results /tmp/x"], "--results is not allowed"),
                        (["--job", "tune", "--tune-args=--res /tmp/x"], "--results is not allowed"),
                        (["--job", "tune", "--tune-args=--out /tmp/x"], "--out is not allowed"),
                        (["--job", "tune", "--tune-args=--set queries.nq=5"], "bench launch's own --set"),
                        (["--job", "tune", "--tune-args=--dry-run"], "--dry-run is not allowed"),
                        (["--job", "tune", f"--tune-args=--launch-id {LID}"], "--launch-id is not allowed"),
                        (["--job", "tune", "--tune-args=-- --out /tmp/y"], "io_tune flag --out"),
                        (["--tune-args=--within 0.05"], "--job tune")):
        p = bench("launch", path, "--dry-run", "--allow-dirty", "--results", str(tmp_path / "x"),
                  *extra)
        assert p.returncode == 2 and want in p.stderr, (extra, p.stderr)
    assert not os.path.exists(tmp_path / "x")


def test_a_filtered_tune_launch_stages_its_queries(tmp_path):
    """a filtered tune reads the queries' filter values, so its launch stages the experiment's
    prep data as a run launch does; its io_tune_filtered flags are checked before any node"""
    path = E.path_of("filtered_structured")
    src = tmp_path / "q.parquet"
    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"query_id": [1], "sparse_embedding": [1.0]}), str(src))
    common = ["--job", "tune", "--dry-run", "--allow-dirty", "--set", "corpus.path=s3://DUMMY/c/",
              "--data-src", f"FILTERED_QUERIES_SRC={src}"]
    p = bench("launch", path, *common, "--results", str(tmp_path / "t"),
              "--tune-args=-- --filter-threads auto 2")
    assert p.returncode == 0, p.stderr
    ld, = glob.glob(str(tmp_path / "t" / "tune" / "filtered_structured" / "launch" / "*"))
    rec = json.load(open(os.path.join(ld, "launch.json")))
    assert [d["path"] for d in rec["data"]] == ["data/queries/queries.parquet"]
    p = bench("launch", path, *common, "--results", str(tmp_path / "x"),
              "--tune-args=-- --filter-threads x")
    assert p.returncode == 2 and "not valid flags" in p.stderr
    # one recommendation per variant: a variant without one fails the synced tune
    run = tmp_path / "run"
    run.mkdir()
    (run / "tune.json").write_text(json.dumps({"exit": 0, "variants": [
        {"variant": "a:bitmap", "recommended": {"prefetch": 2}},
        {"variant": "b:gather", "recommended": None}]}))
    assert LA.tune_verdict(str(run)) == ["no recommendation for b:gather"]


def test_s3_writes_outside_the_out_prefix_are_refused(tmp_path):
    p = bench("launch", E.path_of("dense_coyo"), "--dry-run", "--allow-dirty",
              "--set", "novabf_output=${READ}/coyo", "--results", str(tmp_path))
    assert p.returncode == 2 and "${WRITE} only" in p.stderr


def test_a_missing_data_source_is_refused_before_sky(tmp_path, fake_cloud):
    """a prep step's refusal (bench/prep/steps.py) exits 2 like a launch refusal; no sky call"""
    env, log = fake_cloud
    p = bench("launch", E.path_of("dense_pes2o"), "--allow-dirty", "--results",
              str(tmp_path / "r"), "--data-src", f"PES2O_QUERIES={tmp_path / 'nope.parquet'}", env=env)
    assert p.returncode == 2, p.stderr
    assert "bench launch: data source " in p.stderr and "--data-src PES2O_QUERIES=PATH" in p.stderr
    assert not calls(log)


def test_spot_is_refused(tmp_path, monkeypatch):
    y = tmp_path / "node.yaml"
    node = yaml.safe_load(open(L.NODE_YAML))
    node["resources"]["use_spot"] = True
    y.write_text(yaml.safe_dump(node))
    monkeypatch.setattr(L, "NODE_YAML", str(y))
    with pytest.raises(L.LaunchError, match="on-demand"):
        L.load_node()
    node["resources"].pop("use_spot")
    y.write_text(yaml.safe_dump(node))
    with pytest.raises(L.LaunchError, match="on-demand"):
        L.load_node()


def test_the_image_id_is_private(tmp_path, monkeypatch):
    # committed node.yaml names no AMI: load_node fills ${IMAGE_ID} from the environment or
    # the unsectioned IMAGE_ID of local_paths.env, and refuses a launch with neither
    from bench import paths
    assert yaml.safe_load(open(L.NODE_YAML))["resources"]["image_id"] == "${IMAGE_ID}"
    monkeypatch.setenv("BENCH_IMAGE_ID", "ami-0aaaaaaaaaaaaaaaa")
    assert L.load_node()["resources"]["image_id"] == "ami-0aaaaaaaaaaaaaaaa"
    monkeypatch.delenv("BENCH_IMAGE_ID")
    f = tmp_path / "local_paths.env"
    f.write_text("IMAGE_ID = ami-0bbbbbbbbbbbbbbbb\n[dense_coyo]\nREAD = s3://x/y\n")
    monkeypatch.setattr(paths, "FILE", str(f))
    assert L.load_node()["resources"]["image_id"] == "ami-0bbbbbbbbbbbbbbbb"
    f.write_text("[dense_coyo]\nIMAGE_ID = ami-0bbbbbbbbbbbbbbbb\n")   # inside a section: not used
    with pytest.raises(L.LaunchError, match="IMAGE_ID"):
        L.load_node()


def test_a_launch_calls_sky_follows_the_job_and_syncs_back(tmp_path, fake_cloud):
    """The real (non dry-run) path, with sky / rsync faked: `sky launch -d -y -c ... TASK
    --secret ...` (the stage is the task's file mount, no --workdir), `sky logs`, then the
    three rsyncs."""
    env, log = fake_cloud
    res = tmp_path / "res"
    p = bench("launch", E.path_of("dense_coyo"), "--allow-dirty", "--results", str(res),
              env=env)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    c = calls(log)
    d = glob.glob(str(res / "dense_coyo" / "launch" / "*"))[0]
    assert c[0][:7] == ["sky", "launch", "-d", "-y", "-c", "bench-dense-coyo", os.path.join(d, "task.yaml")]
    assert c[0][7:] == ["--secret", "AWS_ACCESS_KEY_ID",
                        "--secret", "AWS_SECRET_ACCESS_KEY", "--secret", "AWS_SESSION_TOKEN"]
    assert c[1] == ["sky", "logs", "bench-dense-coyo"]
    assert [x[0] for x in c[2:]] == ["rsync"] * 3
    assert c[2][-2:] == ["bench-dense-coyo:~/res/dense_coyo/", str(res / "dense_coyo") + "/"]
    assert not any(x[0] == "aws" or "down" in x for x in c)          # never torn down / no aws
    run = res / "dense_coyo" / "20991231T000000Z_abc1234"
    assert json.load(open(run / "launch.json"))["commit"] == json.load(open(os.path.join(d, "launch.json")))["commit"]
    assert json.load(open(os.path.join(d, "synced.json")))["runs"] == ["20991231T000000Z_abc1234"]
    # the stage was really built (code + hash), outside a dry run
    staged = open(os.path.join(d, "stage", "STAGED")).read()
    assert "code sha256: " in staged and "dirty: yes" in staged


# ---------------------------------------------------------------------------------------------
# staging from a clean commit (a scratch repo with the same layout)
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def scratch_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    cb = repo / "benchmarks"
    for d in ("env", "baselines"):
        shutil.copytree(os.path.join(CB, d), cb / d, ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    for d in ("bench/data", "tests/data", "experiments"):
        (cb / d).mkdir(parents=True)
    (cb / "bench" / "data" / "sources.py").write_text("X = 1\n")
    (cb / "bench" / "launch.py").write_text("Y = 1\n")
    (cb / "tests" / "data" / "test_x.py").write_text("def test(): pass\n")
    (cb / "experiments" / "e.yaml").write_text("name: e\n")
    (cb / "pyproject.toml").write_text("[project]\nname='bench'\n")
    nb = repo / "python" / "nova-bf"
    nb.mkdir(parents=True)
    (nb / "pyproject.toml").write_text("[project]\nname='nova-bf'\n")
    g = ["git", "-C", str(repo)]
    subprocess.run(g + ["init", "-q"], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"], check=True)
    monkeypatch.setattr(L, "REPO", str(repo))
    return repo


def test_a_clean_commit_is_staged_by_git_archive(scratch_repo, tmp_path):
    st = L.stage_code({"name": "dense_coyo"}, str(tmp_path / "s"), "HEAD", allow_dirty=False)
    assert st["dirty"] is False and st["source"].startswith("git archive")
    s = tmp_path / "s"
    assert (s / "bench" / "data" / "sources.py").read_text() == "X = 1\n"
    assert (s / "nova-bf" / "pyproject.toml").exists() and (s / "tests" / "data" / "test_x.py").exists()
    # an uncommitted edit is refused without --allow-dirty, staged as is with it
    (scratch_repo / "benchmarks" / "bench" / "data" / "sources.py").write_text("X = 2\n")
    with pytest.raises(L.LaunchError, match="REFUSING"):
        L.stage_code({"name": "dense_coyo"}, str(tmp_path / "s2"), "HEAD", allow_dirty=False)
    st = L.stage_code({"name": "dense_coyo"}, str(tmp_path / "s3"), "HEAD", allow_dirty=True)
    assert st["dirty"] and any("sources.py" in x for x in st["dirty_paths"])
    assert (tmp_path / "s3" / "bench" / "data" / "sources.py").read_text() == "X = 2\n"


def test_a_git_ignored_sweep_file_is_staged(scratch_repo, tmp_path):
    """Sweep files are local-only (git-ignored); a sweep launch runs one by its path, so the
    stage must carry experiments/sweeps/ from the working tree, with its hash recorded."""
    cb = scratch_repo / "benchmarks"
    (scratch_repo / ".gitignore").write_text("/benchmarks/experiments/sweeps/\n")
    g = ["git", "-C", str(scratch_repo)]
    subprocess.run(g + ["add", ".gitignore"], check=True)
    subprocess.run(g + ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"], check=True)
    (cb / "experiments" / "sweeps").mkdir()
    (cb / "experiments" / "sweeps" / "sw.yaml").write_text("sweep: x\n")
    st = L.stage_code({"name": "dense_coyo"}, str(tmp_path / "s"), "HEAD", allow_dirty=False)
    assert st["dirty"] is False
    assert (tmp_path / "s" / "experiments" / "sweeps" / "sw.yaml").read_text() == "sweep: x\n"
    assert "experiments/sweeps/sw.yaml" in st["local_dirs"]["experiments/sweeps"]["files"]


def test_the_retired_s8_dir_is_not_staged(scratch_repo, tmp_path):
    """s8/ (git-ignored, local-only) stays on this machine: a stage never ships it"""
    cb = scratch_repo / "benchmarks"
    (scratch_repo / ".gitignore").write_text("/benchmarks/s8/\n")
    g = ["git", "-C", str(scratch_repo)]
    subprocess.run(g + ["add", ".gitignore"], check=True)
    subprocess.run(g + ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "i"], check=True)
    (cb / "s8").mkdir()
    (cb / "s8" / "x.yaml").write_text("name: x\n")
    st = L.stage_code({"name": "dense_coyo"}, str(tmp_path / "s"), "HEAD", allow_dirty=False)
    assert not (tmp_path / "s" / "s8").exists() and "s8" not in st["local_dirs"]


def test_a_staged_patch_with_the_wrong_hash_is_refused(scratch_repo, tmp_path):
    p = scratch_repo / "benchmarks" / "baselines" / "cuvs" / "patches" / "0002-cutile-opt-out.diff"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(L.LaunchError, match="CUVS_PATCH_SHA256"):
        L.stage_code({"name": "dense_coyo"}, str(tmp_path / "s"), "HEAD", allow_dirty=True)


# ---------------------------------------------------------------------------------------------
# the code hash
# ---------------------------------------------------------------------------------------------
def test_paper_run_and_launch_hash_the_same_data_named_dirs():
    text = open(os.path.join(CB, "env", "paper_run.sh")).read()
    line = next(x for x in text.splitlines() if x.strip().startswith("DATA_CODE_DIRS="))
    assert tuple(line.split("=", 1)[1].strip('" ').split()) == L.DATA_CODE_DIRS
    for d in L.DATA_CODE_DIRS:
        assert os.path.isdir(os.path.join(CB, d)), d


@pytest.mark.parametrize("edit", ["bench/data/sources.py", "tests/data/test_x.py", "bench/launch.py"])
def test_a_change_in_a_code_root_changes_the_stage_hash(scratch_repo, tmp_path, edit):
    s = tmp_path / "s"
    L.stage_code({"name": "dense_coyo"}, str(s), "HEAD", allow_dirty=False)
    h0 = L.code_sha(str(s))
    with open(s / edit, "a") as f:
        f.write("# edited\n")
    assert L.code_sha(str(s)) != h0
    roots = json.load(open(s / "STAGED_code.json"))["roots"]
    assert "bench/data" in roots and "tests/data" in roots


def test_the_staged_hash_is_what_paper_run_recomputes_on_the_node(tmp_path):
    """env/paper_run.sh's stage branch over a real `bench launch` stage == STAGED's hash."""
    d = dry("dense_coyo", tmp_path / "res")
    stage = os.path.expanduser(json.load(open(os.path.join(d, "launch.json")))["stage"])   # recorded with ~ for a home path
    act, chk = tmp_path / "act.sh", tmp_path / "chk.py"
    act.write_text(f"export CONDA_PREFIX={os.path.dirname(os.path.dirname(sys.executable))}\n"
                   f"export PATH={os.path.dirname(sys.executable)}:$PATH\n")
    chk.write_text("import sys; sys.exit(0)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PAPER_")}
    env.update(PAPER_ACTIVATE=str(act), PAPER_CHECK_ENV=str(chk), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(["bash", os.path.join(stage, "env", "paper_run.sh"), "--run-dir",
                        str(tmp_path / "pr"), "true"], env=env, cwd=stage, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    staged = open(os.path.join(stage, "STAGED")).read().split("code sha256: ")[1].split()[0]
    assert json.load(open(tmp_path / "pr" / "code.json"))["code_sha"] == staged
    assert "differs from the stage" not in r.stderr


# ---------------------------------------------------------------------------------------------
# the manifest
# ---------------------------------------------------------------------------------------------
def test_manifest_reads_the_stage_record(tmp_path, monkeypatch):
    (tmp_path / "STAGED").write_text("staged 20261119T000000Z commit=abcdef0123 (HEAD) from git archive abcdef0123\n"
                                     "code sha256: " + "c" * 64 + "\ndirty: no\n")
    monkeypatch.setattr(runner, "CB", str(tmp_path))
    st = runner.staged()
    assert st["commit"] == "abcdef0123" and st["code_sha"] == "c" * 64 and st["dirty"] is False
    assert runner.gpus("NVIDIA A10G, GPU-1234, 570.86.15\n") == [
        {"name": "NVIDIA A10G", "uuid": "GPU-1234", "driver": "570.86.15"}]


@pytest.mark.slow
def test_manifest_fields_on_a_cpu_run(tmp_path_factory):
    from helpers import fixture_runs   # the shared, cached `bench run --dev` of dense.yaml
    d = fixture_runs.ok_runs(tmp_path_factory, "manifest_run", ("dense",))["dense"]
    m = json.load(open(os.path.join(d, "manifest.json")))
    for k in ("commit", "dirty", "stage", "code_sha", "stack_sha", "paper", "files", "instance",
              "gpu", "gpus", "node", "cuda_libs", "finished_utc"):
        assert k in m, k
    assert "tests/fixtures/experiments/dense.yaml" in m["files"]          # a copy of the experiment
    tags = set(m["cuda_libs"])
    assert {"dense__cpu__r1", "dense__novabf__r1"} <= tags
    assert set(m["cuda_libs"]["dense__cpu__r1"]) == set(runner.CUDA_LIB_COLS)


# ---------------------------------------------------------------------------------------------
# the old-vs-new launch comparison and the env fingerprint's run block
# ---------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------
# sync links only this launch's runs; a failed run fails the launch
# ---------------------------------------------------------------------------------------------
LAUNCH_ID = "20991119T000000Z_bbbbbbb-abc123"


def _launch_dir(root, code_sha="c0de"):
    ld = os.path.join(root, "dense_coyo", "launch", LAUNCH_ID)
    os.makedirs(ld)
    json.dump({"cluster": "bench-x", "experiment": "dense_coyo", "results_root": root,
               "commit": "bbbbbbb", "code_sha": code_sha, "job": "run", "launch_id": LAUNCH_ID},
              open(os.path.join(ld, "launch.json"), "w"))
    return ld


def _arrive(root, name, ok=True, code_sha=None, launch_id=LAUNCH_ID):
    """a run's manifest names the launch that started it (None: by hand)."""
    d = os.path.join(root, "dense_coyo", name)
    os.makedirs(d, exist_ok=True)
    json.dump({"commit": name[-7:], "launch_id": launch_id,
               **({"stage": {"code_sha": code_sha}} if code_sha else {})},
              open(os.path.join(d, "manifest.json"), "w"))
    json.dump({"ok": ok, "problems": [] if ok else ["s r1: oracle x: boom"]}, open(os.path.join(d, "checks.json"), "w"))
    open(os.path.join(d, "summary.md"), "w").write("| x |\n" + ("" if ok else "\nPROBLEMS (1):\n- s x r1: excluded: boom\n"))
    return d


def test_sync_links_only_the_runs_of_this_launch(tmp_path, capsys):
    """sync_probe.py's shape: an OLD local run of the experiment (no launch.json) must not be
    stamped with this launch's record; the run that arrives is."""
    root = str(tmp_path)
    old = _arrive(root, "20991101T000000Z_aaaaaaa", launch_id=None)
    ld = _launch_dir(root)

    def rsync(cmd):
        if cmd[2].endswith("/dense_coyo/"):
            _arrive(root, "20991119T010000Z_bbbbbbb")
        return 0
    assert L.sync(ld, runner=rsync) == 0
    assert not os.path.exists(os.path.join(old, "launch.json"))
    new = os.path.join(root, "dense_coyo", "20991119T010000Z_bbbbbbb", "launch.json")
    assert json.load(open(new))["commit"] == "bbbbbbb"
    s = json.load(open(os.path.join(ld, "synced.json")))
    assert s["runs"] == ["20991119T010000Z_bbbbbbb"] and s["not_this_launch"] == ["20991101T000000Z_aaaaaaa"]
    # a second sync: nothing new, but the run names this launch's id: still this launch's
    # (the launch id, not the staged code sha, says so)
    os.remove(new)
    L.sync(ld, runner=lambda c: 0)
    assert os.path.exists(new) and not os.path.exists(os.path.join(old, "launch.json"))


def test_sync_fails_when_the_synced_run_failed_or_none_arrived(tmp_path, capsys):
    root = str(tmp_path)
    ld = _launch_dir(root)
    assert L.sync(ld, runner=lambda c: (_arrive(root, "20991119T010000Z_bbbbbbb", ok=False)
                                        if c[2].endswith("/dense_coyo/") else None) or 0) == 1
    err = capsys.readouterr().err
    assert "the launched run FAILED" in err and "checks failed: s r1: oracle x: boom" in err
    assert "summary: s x r1: excluded: boom" in err
    ld2 = os.path.join(root, "dense_coyo", "launch", "20991119T000000Z_ccccccc")
    shutil.copytree(ld, ld2)
    rec = json.load(open(os.path.join(ld2, "launch.json")))
    json.dump({**rec, "launch_id": "20991119T000000Z_ccccccc-abc123"}, open(os.path.join(ld2, "launch.json"), "w"))
    assert L.sync(ld2, runner=lambda c: 0) == 1                 # no run of THIS launch arrived
    assert "no run of this launch" in capsys.readouterr().err


def test_a_launch_whose_run_failed_exits_non_zero(tmp_path, fake_cloud):
    env, log = fake_cloud
    p = bench("launch", E.path_of("dense_coyo"), "--allow-dirty", "--results",
              str(tmp_path / "res"), env={**env, "FAKE_RUN_FAILS": "1"})
    assert p.returncode == 1, p.stdout[-2000:] + p.stderr[-2000:]
    assert "the launched run FAILED" in p.stderr and "excluded: exit status 1" in p.stderr


def test_allow_dirty_refuses_another_rev(tmp_path):
    """--allow-dirty stages the working tree (HEAD + edits); --rev REV != HEAD is refused."""
    prev = subprocess.run(["git", "-C", LA.REPO, "rev-parse", "HEAD~1"], capture_output=True, text=True)
    if prev.returncode != 0:
        pytest.skip("no parent commit")
    p = subprocess.run([sys.executable, "-m", "bench", "launch", E.path_of("dense_coyo"),
                        "--dry-run", "--allow-dirty", "--rev", "HEAD~1", "--results", str(tmp_path)],
                       cwd=CB, capture_output=True, text=True)
    assert p.returncode == 2 and "is not HEAD" in p.stderr
    assert not os.listdir(tmp_path)


LID = "20261120T100000Z_bbbbbbb-0a1b2c"


def test_the_run_line_passes_the_launch_id_as_an_argument():
    from bench import launch as LA
    line = LA.run_line("experiments/dense/coyo.yaml", "run", ["a=b"], LID)
    assert f"python -m bench run experiments/dense/coyo.yaml --launch-id {LID} --results ~/res --set a=b" in line
    assert "BENCH_LAUNCH_ID" not in line and "=" + LID not in line
    assert f"python -m bench sweep experiments/sweeps/dense_coyo_io.yaml --launch-id {LID} " in \
        LA.run_line("experiments/sweeps/dense_coyo_io.yaml", "sweep", [], LID)
    with pytest.raises(LA.LaunchError):
        LA.run_line("experiments/dense/coyo.yaml", "run", [], "x; rm -rf ~")


RV_SUMMARY = """run: ...

PROBLEMS (1):
- s r1: pairs: x

Warnings (2, not failures):
- rounds s cuvs: r1 vs r2 DIFFERENT
- s__cuvs__r1: the attribution gpu_view does not add up to the LegClock time (sum 1 s, LegClock 1.02 s, residual 0.02 s; README.md#attribution)
"""


def test_rv_run_verdict_lists_problems_not_warnings(tmp_path):
    from bench import launch
    (tmp_path / "checks.json").write_text(json.dumps({"ok": False, "problems": ["s r1: pairs: x"]}))
    (tmp_path / "summary.md").write_text(RV_SUMMARY)
    v = launch.run_verdict(str(tmp_path))
    assert v == ["checks failed: s r1: pairs: x", "summary: s r1: pairs: x"], v


def test_warnings_alone_are_not_a_failed_run(tmp_path):
    from bench import launch
    (tmp_path / "checks.json").write_text(json.dumps({"ok": True}))
    (tmp_path / "summary.md").write_text("run: ...\n\nWarnings (1, not failures):\n- w\n")
    assert launch.run_verdict(str(tmp_path)) == []


def _sky_node(home, task_paths):
    """What SkyPilot does with these tasks on one cluster: at each submit, in order, copy every
    local file mount source to its node path (adding and overwriting, never deleting, like its
    rsync); a queued job reads the node only later, when it starts."""
    for tp in task_paths:
        for dst, src in yaml.safe_load(open(tp))["file_mounts"].items():
            assert dst.startswith("~/")
            shutil.copytree(src, os.path.join(home, dst[2:]), dirs_exist_ok=True)


def test_launches_queued_on_one_cluster_each_run_their_own_stage(tmp_path, fake_cloud):
    """Two --no-wait launches onto one cluster, with different private paths and different
    code, both submitted before either job starts: each job's run block and run line resolve
    to a node directory holding that launch's own paths file, code and STAGED."""
    env, log = fake_cloud
    res = tmp_path / "res"
    lds, tasks = [], []
    for tag in ("a", "b"):
        p = bench("launch", E.path_of("dense_coyo"), "--allow-dirty", "--no-wait", "--cluster",
                  "bench-shared", "--results", str(res),
                  env={**env, "BENCH_READ": f"s3://example-{tag}/datasets"})
        assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
        ld, = set(glob.glob(str(res / "dense_coyo" / "launch" / "*"))) - set(lds)
        lds.append(ld)
        # the second launch's code differs from the first's
        open(os.path.join(ld, "stage", "bench", "which_launch.txt"), "w").write(tag + "\n")
        tasks.append(os.path.join(ld, "task.yaml"))
    sky = [c for c in calls(log) if c[0] == "sky"]
    assert [c[1] for c in sky] == ["launch", "launch"] and all("--workdir" not in c for c in sky)
    assert [c[6] for c in sky] == tasks
    home = tmp_path / "node_home"
    _sky_node(str(home), tasks)            # both submitted; neither job has started
    for tag, ld, tp in zip(("a", "b"), lds, tasks):
        rec = json.load(open(os.path.join(ld, "launch.json")))
        t = yaml.safe_load(open(tp))
        w = t["run"].splitlines()[1].split(";")[0]
        assert w.startswith("W=~/")
        cd = L.extract_run_line(open(tp).read()).split(" && ")[0]
        assert cd == "cd " + w[2:]                      # the run line runs from the same stage
        # and logs into it: a queued job never writes another launch's log
        assert L.extract_run_line(open(tp).read()).endswith(f"| tee {w[2:]}/run.log")
        node = os.path.join(str(home), w[len("W=~/"):])
        paths = open(os.path.join(node, "experiments", "local_paths.env")).read()
        assert f"s3://example-{tag}/datasets" in paths, paths
        assert open(os.path.join(node, "bench", "which_launch.txt")).read() == tag + "\n"
        assert open(os.path.join(node, "STAGED")).read() == open(os.path.join(ld, "STAGED")).read()
        assert f"code sha256: {rec['code_sha']}" in open(os.path.join(node, "STAGED")).read()
    assert len({yaml.safe_load(open(tp))["run"].splitlines()[1] for tp in tasks}) == 2


def test_a_remote_stage_is_only_ever_a_launch_id_dir():
    assert L.remote_stage(LID) == f"~/stages/{LID}"
    for bad in ("x; rm -rf ~", LID.rsplit("-", 1)[0], LID + "0"):
        with pytest.raises(L.LaunchError):
            L.remote_stage(bad)


def test_launches_in_the_same_second_get_distinct_ids(tmp_path, monkeypatch):
    """different experiments and results roots launched in the same UTC second: distinct ids,
    hence distinct stage directories on a shared node"""
    monkeypatch.setattr(L, "_utc", lambda: "20261206T120000Z")
    ids = []
    for name, root in (("dense_coyo", "r1"), ("dense_pes2o", "r2")):
        assert L.main([E.path_of(name), "--dry-run", "--allow-dirty", "--results",
                       str(tmp_path / root)]) == 0
        ld, = glob.glob(str(tmp_path / root / "*" / "launch" / "*"))
        rec = json.load(open(os.path.join(ld, "launch.json")))
        assert rec["launch_id"] == os.path.basename(ld) and L.LAUNCH_ID_RE.fullmatch(rec["launch_id"])
        assert rec["launch_id"].startswith("20261206T120000Z_")
        ids.append(rec["launch_id"])
    assert ids[0] != ids[1] and L.remote_stage(ids[0]) != L.remote_stage(ids[1])


def test_the_prewarm_step_runs_after_the_build_and_before_any_leg():
    """the job reads the env's shared libraries once after installing into it, before node prep
    and the bench command, so no leg pays the volume's first reads"""
    e = E.load(E.path_of("dense_coyo"))
    run = L.run_block(e, "experiments/dense/coyo.yaml", "run", [], LID).splitlines()
    pw = next(i for i, x in enumerate(run) if "STEP prewarm" in x)
    built = next(i for i, x in enumerate(run) if x.startswith('log "build $('))
    assert built < pw < run.index(L.RUN_BEGIN)
    assert run[pw:pw + len(L.prewarm_lines())] == L.prewarm_lines()


def test_local_queries_runs_the_queries_step_here_and_ships_the_queries_file(tmp_path):
    """prep.local_queries runs the experiment's queries script locally with the node's
    arguments mapped into the stage (its output dir, a staged input), keeps only the file the
    run reads and records every output's sha256; the node lines only link it into place."""
    from bench.prep import steps as P
    stage = tmp_path / "stage"
    (stage / "bench" / "prep").mkdir(parents=True)
    (stage / "data").mkdir()
    (stage / "data" / "in.txt").write_text("abc")
    (stage / "bench" / "prep" / "mk.py").write_text(
        "import os, sys\nsrc, out, n = sys.argv[1:]\nos.makedirs(out, exist_ok=True)\n"
        "open(os.path.join(out, 'q.parquet'), 'w').write(open(src).read() * int(n))\n"
        "open(os.path.join(out, 'gt.parquet'), 'w').write('gt')\n")
    exp = {"modality": "dense", "queries": {"path": "~/data/q.parquet"},
           "prep": {"stage": [{"key": "K", "path": "data/in.txt", "source": "x", "how": "copy"}],
                    "queries": {"script": "bench/prep/mk.py", "args": ["data/in.txt", "~/data", "2"]}}}
    assert P.local_queries(exp, str(stage), True)["dry_run"]
    assert not (stage / P.PREPARED).exists()
    rec = P.local_queries(exp, str(stage), False)
    import hashlib
    assert (stage / P.PREPARED / "q.parquet").read_text() == "abcabc"
    assert not (stage / P.PREPARED / "gt.parquet").exists()          # not read by the run
    assert rec["sha256"] == hashlib.sha256(b"abcabc").hexdigest()
    assert set(rec["outputs"]) == {"q.parquet", "gt.parquet"}
    lines = P.local_queries_node_lines(exp)
    assert 'ln -sfn "$W/data/prepared/q.parquet" "$HOME/data/q.parquet"' in lines[1]
    assert "python" not in " ".join(lines)
    exp["prep"]["queries"]["script"] = "bench/prep/missing.py"
    with pytest.raises(P.PrepError, match="local queries step"):
        P.local_queries(exp, str(tmp_path / "other"), False)
    # a step that hangs is killed and named, not left as a raw TimeoutExpired
    exp["prep"]["queries"]["script"] = "bench/prep/mk.py"
    (stage / "bench" / "prep" / "mk.py").write_text("import time\ntime.sleep(60)\n")
    import unittest.mock
    with unittest.mock.patch.object(P, "LOCAL_QUERIES_TIMEOUT_S", 1):
        with pytest.raises(P.PrepError, match="did not finish within 1 s"):
            P.local_queries(exp, str(stage), False)


def test_a_failed_local_queries_step_removes_the_partial_launch(tmp_path, monkeypatch, capsys):
    """bench launch in the cold-node mode: a queries step that fails at launch leaves no partial
    launch dir (its stage inside it) behind, and says so."""
    from bench.prep import steps as P

    def boom(*a, **k):
        raise P.PrepError("local queries step x exit 1: no creds")
    monkeypatch.setattr(P, "local_queries", boom)
    monkeypatch.setattr(L, "fresh_cluster_check", lambda c, d: "checked (test)")
    sets = [z for s in DUMMIES.get("dense_coyo", []) for z in ("--set", s)]
    assert L.main([E.path_of("dense_coyo"), "--no-prewarm", "--e2e-only", "--cluster",
                   "bench-coldnode", "--allow-dirty", "--results", str(tmp_path / "res"),
                   *sets]) == 2
    assert "removed the partial launch dir" in capsys.readouterr().err
    assert glob.glob(os.path.join(str(tmp_path / "res"), "*", "launch", "*")) == []
