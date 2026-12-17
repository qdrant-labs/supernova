"""protocol.e2e_only: a run of the cold e2e leg alone (no warm rounds), as a cold-node
measurement uses it. The experiment refuses it without an `e2e:` block, the schedule is
empty, the checks check the e2e leg on its own and record that no round-1 comparison was made,
the summary says it is an e2e-only run, and `--env-check after` moves the environment check
behind the legs."""

import json
import os
import re
import shutil
import subprocess
import sys

import pytest

from bench import experiment as E
from bench import runner
from bench import timing
from bench.report import summary as SUM
from bench.verify import check as V

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(CB, "tests", "fixtures", "experiments")
DENSE = os.path.join(FIX, "dense.yaml")       # has an e2e: block
SPARSE = os.path.join(FIX, "sparse.yaml")     # has none


def _load(path, *sets):
    return E.finish(runner._set(E.load_raw(path), list(sets)), path)


# ---------------------------------------------------------------------------------------------
# the experiment
# ---------------------------------------------------------------------------------------------
def test_e2e_only_defaults_to_false_and_is_validated():
    # left out when false, so experiment.json (and its sha256) of an unchanged file is unchanged
    assert "e2e_only" not in _load(DENSE)["protocol"]
    assert "e2e_only" not in _load(DENSE, "protocol.e2e_only=false")["protocol"]
    assert timing.e2e_only(_load(DENSE)) is False
    assert _load(DENSE, "protocol.e2e_only=true")["protocol"]["e2e_only"] is True
    with pytest.raises(E.ExperimentError, match="protocol.e2e_only: true / false"):
        _load(DENSE, "protocol.e2e_only=1")
    with pytest.raises(E.ExperimentError, match=r"protocol: unknown key\(s\) \['e2e_onl'\]"):
        _load(DENSE, "protocol.e2e_onl=true")


def test_e2e_only_is_refused_without_an_e2e_block():
    with pytest.raises(E.ExperimentError, match="protocol.e2e_only.*no `e2e:` block"):
        _load(SPARSE, "protocol.e2e_only=true")


def test_a_sweep_refuses_e2e_only(tmp_path):
    sw = tmp_path / "sw.yaml"
    sw.write_text(f"name: sw\nbase: {DENSE}\nsweep: {{system: novabf}}\n"
                  "protocol: {e2e_only: true}\n")
    with pytest.raises(E.ExperimentError, match="a sweep runs warm rounds only"):
        E.sweep_variants(E.load_raw(str(sw)), str(sw))


# ---------------------------------------------------------------------------------------------
# the runner
# ---------------------------------------------------------------------------------------------
def test_the_schedule_is_empty_and_only_the_e2e_leg_runs(tmp_path):
    exp = _load(DENSE, "protocol.e2e_only=true")
    assert timing.schedule(exp) == [] and timing.schedule(_load(DENSE)) != []
    called = []
    probs = runner.run_legs(exp, str(tmp_path), True,
                            call=lambda argv, **k: called.append(argv[argv.index("leg") + 2:]) or 0)
    assert probs == [] and called == [["--dev", "--system", exp["e2e"]["system"], "--e2e"]]


def test_env_check_after_is_refused_unless_e2e_only(capsys):
    a = type("A", (), {"env_check": "after", "allow_placeholders": False, "dev": False})()
    assert runner._checks_before_run(_load(DENSE), a) == 2
    assert "--env-check after is for e2e-only runs" in capsys.readouterr().err
    assert runner._checks_before_run(_load(DENSE, "protocol.e2e_only=true"), a) == 0


@pytest.mark.parametrize("check_rc", [0, 3])
def test_the_cold_path_runs_the_leg_before_the_check_and_the_provenance(tmp_path, monkeypatch,
                                                                        check_rc):
    """--env-check after: the leg first, then the strict check, then the manifest's provenance
    (which imports pyarrow / boto3); a first manifest.json exists while the leg runs."""
    exp = _load(DENSE, "protocol.e2e_only=true")
    run_dir = runner.new_run_dir(str(tmp_path))
    order = []

    def legs(*a, **k):
        first = json.load(open(os.path.join(run_dir, "manifest.json")))
        order.append(("legs", first["env_check"]["exit"], "incomplete" in first))
        return []
    monkeypatch.setattr(runner, "manifest", lambda *a, **k: order.append("manifest") or
                        {"env_check": a[5], "stack_sha": None})
    monkeypatch.setattr(runner, "run_legs", legs)
    monkeypatch.setattr(runner, "env_check",
                        lambda mode, d: order.append(f"check {mode}") or {"mode": mode, "exit": check_rc})
    monkeypatch.setattr(runner, "leg_cuda_libs", lambda d: {})
    monkeypatch.setattr(runner, "_check_and_summarize", lambda e, d, p: order.append("checks") or 0)
    assert runner.execute(exp, run_dir, ["bench", "run"], [], False, "after", prewarm=False) == 0
    assert order == [("legs", None, True), "check strict", "manifest", "checks"]
    m = json.load(open(os.path.join(run_dir, "manifest.json")))
    assert m["env_check"] == {"mode": "after", "exit": check_rc, "when": "after the legs"}
    assert m["cold"]["prewarm"] is False and m["cold"]["env_check_after"] is True
    assert m["stack_sha"] and "after the legs" in m["stack_sha_source"]
    assert "incomplete" not in m and m["data_identity_when"] == "after the legs (cold path)"
    # the node's state at the leg start, and the code hash (not a stage here: nothing to compare)
    assert set(m["cold"]["node"]) == {"uptime_s", "other_stages", "other_results"}
    assert any("bench leg" in x and "nvidia-smi" in x for x in m["cold"]["before_the_leg"])
    assert m["code_sha_check"]["ok"] is None


def test_a_normal_run_writes_no_cold_block(tmp_path, monkeypatch):
    exp = _load(DENSE)
    run_dir = runner.new_run_dir(str(tmp_path))
    monkeypatch.setattr(runner, "manifest", lambda *a, **k: {"env_check": a[5]})
    monkeypatch.setattr(runner, "env_check", lambda mode, d: {"mode": mode, "exit": 0})
    monkeypatch.setattr(runner, "run_legs", lambda *a, **k: [])
    monkeypatch.setattr(runner, "finish_manifest", lambda d: None)
    monkeypatch.setattr(runner, "_check_and_summarize", lambda e, d, p: 0)
    runner.execute(exp, run_dir, ["bench", "run"], [], False, "strict")
    assert "cold" not in json.load(open(os.path.join(run_dir, "manifest.json")))
    assert "e2e_only" not in json.load(open(os.path.join(run_dir, "experiment.json")))["protocol"]
    # --prewarm no on a normal run: recorded (the summary notes it)
    run_dir = runner.new_run_dir(str(tmp_path))
    runner.execute(exp, run_dir, ["bench", "run"], [], False, "strict", prewarm=False)
    assert json.load(open(os.path.join(run_dir, "manifest.json")))["cold"]["prewarm"] is False


def test_the_code_hash_after_the_legs_is_compared_with_staged(tmp_path, monkeypatch):
    stage = tmp_path / "stages" / "L1"
    (stage / "env").mkdir(parents=True)
    shutil.copy2(os.path.join(CB, "env", "code_sha.py"), stage / "env" / "code_sha.py")
    (stage / "bench").mkdir()
    (stage / "bench" / "a.py").write_text("x = 1\n")
    (stage / "Cargo.lock").write_text("version = 3\n")
    want = subprocess.run([sys.executable, str(stage / "env" / "code_sha.py"), "--base", str(stage),
                           "--json", str(stage / "STAGED_code.json"), str(stage)],
                          capture_output=True, text=True).stdout.strip()
    monkeypatch.setattr(runner, "CB", str(stage))
    monkeypatch.setattr(runner, "staged", lambda: {"code_sha": want})
    (tmp_path / "run").mkdir()
    assert runner.stage_code_check(str(tmp_path / "run"))["ok"] is True
    # a node-side cargo build rewriting a lock file is not a code change
    (stage / "Cargo.lock").write_text("version = 4\n")
    assert runner.stage_code_check(str(tmp_path / "run"))["ok"] is True
    (stage / "bench" / "a.py").write_text("x = 2\n")   # the code changed after staging
    cc = runner.stage_code_check(str(tmp_path / "run"))
    assert cc["ok"] is False and cc["differing_files"] == ["bench/a.py"]
    (stage / "bench" / "a.py").write_text("x = 1\n")
    (stage / "bench" / "new.py").write_text("")          # a file added after staging
    assert runner.stage_code_check(str(tmp_path / "run"))["differing_files"] == ["bench/new.py"]
    (stage / "bench" / "new.py").unlink()
    d = tmp_path / "sum"
    (d / "legs").mkdir(parents=True)
    json.dump(_sexp(), open(d / "experiment.json", "w"))
    json.dump({"code_sha_check": cc}, open(d / "manifest.json", "w"))
    _e2e_rec(str(d))
    assert any("does not match what was staged" in p
               for p in SUM.summarize(str(d), require_checks=False)[1])


@pytest.mark.parametrize("node,bad", [
    ({"uptime_s": 300.0, "other_stages": [], "other_results": []}, False),
    ({"uptime_s": 3 * 3600.0, "other_stages": [], "other_results": []}, True),
    ({"uptime_s": 300.0, "other_stages": ["20261201T000000Z_abc-123456"], "other_results": []}, True),
    ({"uptime_s": 300.0, "other_stages": [], "other_results": ["sparse_x"]}, True)])
def test_a_cold_node_run_on_a_used_node_is_flagged(tmp_path, node, bad):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "legs"))
    json.dump(_sexp(), open(os.path.join(d, "experiment.json"), "w"))
    json.dump({"cold": {"prewarm": False, "node": node}}, open(os.path.join(d, "manifest.json"), "w"))
    _e2e_rec(d)
    problems = SUM.summarize(d, require_checks=False)[1]
    assert any("NOT a fresh node" in p for p in problems) is bad


def test_node_state_lists_what_else_is_on_the_node(tmp_path, monkeypatch):
    res = tmp_path / "res"
    run_dir = res / "exp" / "20261209T000000Z"
    run_dir.mkdir(parents=True)
    (res / "exp" / "older_run").mkdir()
    (res / "other_exp").mkdir()
    (res / "paper_run_mine").mkdir()
    (res / "progress.log").write_text("")
    monkeypatch.setenv("PAPER_RUN_DIR", str(res / "paper_run_mine"))
    monkeypatch.setattr(runner, "staged", lambda: None)
    st = runner.node_state(str(run_dir))
    assert st["other_results"] == ["other_exp", "exp/older_run"] and st["other_stages"] == []
    assert st["uptime_s"] is None or st["uptime_s"] > 0


def test_an_e2e_only_run_without_its_leg_is_a_problem_even_without_checks(tmp_path):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "legs"))
    json.dump(_sexp(), open(os.path.join(d, "experiment.json"), "w"))
    json.dump({}, open(os.path.join(d, "manifest.json"), "w"))
    problems = SUM.summarize(d, require_checks=False)[1]
    assert any("no e2e leg record" in p for p in problems)


def test_the_cold_breakdown_rounds_consistently_and_clamps():
    b = timing.e2e_breakdown({"elapsed_seconds": 10.00004, "setup_seconds": 4.0,
                              "scan_seconds": 6.01}, 5.9, 25.5)
    assert b["total_s"] == 10.0 and b["startup_s"] == 15.5
    assert b["remainder_s"] == 0.0 and b["clamped"] == ["remainder_s"]
    L = {"system": "novabf", "ok": True, "timed_seconds": 5.9, "process_wall_s": 25.5,
         "e2e_manifest_timing": {"elapsed_seconds": 10.00004, "setup_seconds": 4.0,
                                 "scan_seconds": 6.01}}
    cold = SUM.e2e_lines(L, True)
    assert cold[0].startswith("- novabf: ok; COLD TOTAL 25.5000 s (the whole leg process")
    assert "Python start + imports, plus process exit" in cold[1] and "15.5000 s" in cold[1]
    assert any("~0.0000 s" in x for x in cold)
    assert any("nova-bf run_compute (manifest elapsed_seconds): 10.0000 s" in x for x in cold)
    warm = SUM.e2e_lines(L, False)
    assert warm[0].startswith("- novabf: ok; COLD TOTAL 10.0000 s (nova-bf manifest elapsed")


@pytest.mark.parametrize("ec,bad", [({"mode": "after", "exit": 0}, False),
                                    ({"mode": "after", "exit": 3}, True),
                                    ({"mode": "after", "exit": None}, True),   # never ran
                                    ({"mode": "strict", "exit": 0}, False)])
def test_the_summary_reports_a_failed_or_missing_check_after_the_legs(tmp_path, ec, bad):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "legs"))
    json.dump(_sexp(), open(os.path.join(d, "experiment.json"), "w"))
    json.dump({"env_check": ec}, open(os.path.join(d, "manifest.json"), "w"))
    _e2e_rec(d)
    problems = SUM.summarize(d, require_checks=False)[1]
    assert any("after the legs" in p and "not trustworthy" in p for p in problems) is bad


def test_rounds_is_refused_with_e2e_only(tmp_path):
    p = subprocess.run([sys.executable, "-m", "bench", "run", DENSE, "--dev", "--e2e-only",
                        "--rounds", "2", "--results", str(tmp_path)], cwd=CB, capture_output=True,
                       text=True, timeout=300)
    assert p.returncode == 2 and "--rounds with an e2e-only run" in p.stderr
    assert not os.listdir(tmp_path)


def test_bench_run_imports_no_numpy_until_the_checks():
    """`runner.checks_mod` is imported on first use (bench/verify/check.py imports numpy)."""
    code = ("import sys, bench.runner as r; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & {'numpy', 'pyarrow', 'boto3'}))")
    p = subprocess.run([sys.executable, "-c", code], cwd=CB, capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0 and p.stdout.strip() == "[]", p.stdout + p.stderr


# ---------------------------------------------------------------------------------------------
# the checks
# ---------------------------------------------------------------------------------------------
def _ck_exp(e2e_only=True):
    return {"e2e": {"system": "nb"}, "searches": [{"name": "s", "systems": ["nb", "h"],
                                                    "filter_search": None}],
            "protocol": {"rounds": 3, "e2e_only": e2e_only}}


def test_the_e2e_check_records_that_no_round_1_comparison_was_made():
    ok = {"e2e__nb": {"ok": True}}
    assert V.e2e_check(_ck_exp(), ok, "/nowhere") == ("NOT COMPARED", [])
    # a missing or failed e2e leg still fails, as in a full run
    assert V.e2e_check(_ck_exp(), {}, "/nowhere")[0] == "ERROR"
    assert V.e2e_check(_ck_exp(), {"e2e__nb": {"ok": False}}, "/nowhere")[0] == "ERROR"
    # a full run without round 1 is still not compared silently (reported as a skipped leg)
    assert V.e2e_check(_ck_exp(False), ok, "/nowhere") == (None, [])


def test_an_e2e_only_search_reads_the_e2e_leg():
    exp = _ck_exp()
    s = V.e2e_search(exp, exp["searches"][0])
    rec = {"ok": True, "kind": "novabf", "counters": {"results": {"s": "/r.parquet"}},
           "argv": ["nova-bf", "compute", "/c.yaml"]}
    legs = V.usable_legs("/run", s, {"e2e__nb": rec, "s__nb__r1": None}, [])
    assert [(n, r["_result"], k) for n, r, k in legs] == [("nb", "/r.parquet", "novabf")]
    skipped = []
    with pytest.raises(V.CheckError, match="no usable e2e leg"):
        V.usable_legs("/run", s, {}, skipped)
    assert skipped == [{"leg": "e2e__nb", "why": "no readable leg record"}]


# ---------------------------------------------------------------------------------------------
# the summary
# ---------------------------------------------------------------------------------------------
def _e2e_rec(d, system="a", ok=True):
    rec = {"tag": f"e2e__{system}", "system": system, "e2e": True, "kind": "novabf", "ok": ok,
           "failures": [] if ok else ["boom"], "timed_seconds": 12.5, "process_wall_s": 20.25,
           "e2e_manifest_timing": {"elapsed_seconds": 15.0}}
    json.dump(rec, open(os.path.join(d, "legs", rec["tag"] + ".json"), "w"))


def _sexp(e2e_only=True):
    return {"protocol": {"rounds": 3, "e2e_only": e2e_only},
            "searches": [{"name": "s", "systems": ["a", "b"]}],
            "systems": {x: {"preset": "stock", "knobs": {}} for x in ("a", "b")},
            "e2e": {"system": "a"}}


def test_the_summary_of_an_e2e_only_run(tmp_path):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "legs"))
    json.dump(_sexp(), open(os.path.join(d, "experiment.json"), "w"))
    _e2e_rec(d)
    rows, problems, excluded, e2e = SUM.summarize(d, require_checks=False)
    assert rows == [] and problems == [] and excluded == [] and len(e2e) == 1
    md = SUM.write(d, rows, problems, excluded, e2e)
    assert "E2E-ONLY RUN (protocol.e2e_only)" in md
    assert "e2e-only run, no warm rounds):" in md
    assert "- a: ok; COLD TOTAL 15.0000 s" in md and "20.2500 s" in md
    # a full run of the same experiment misses every round of every system
    full = SUM.summarize(d, _sexp(False), require_checks=False)[1]
    assert any("no usable round(s) [1, 2, 3]" in p for p in full)


def test_a_round_leg_in_an_e2e_only_run_is_not_counted(tmp_path):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "legs"))
    _e2e_rec(d)
    json.dump({"tag": "s__a__r1", "search": "s", "system": "a", "round": 1, "e2e": False,
               "kind": "harness", "ok": True, "failures": [], "timed_seconds": 1.0,
               "time_source": "LegClock", "n_files": 4},
              open(os.path.join(d, "legs", "s__a__r1.json"), "w"))
    problems = SUM.summarize(d, _sexp(), require_checks=False)[1]
    assert any("s__a__r1: not a leg of this run" in p and "no warm rounds (e2e-only)" in p
               for p in problems)


def test_a_failed_e2e_leg_is_still_a_problem(tmp_path):
    d = str(tmp_path)
    os.makedirs(os.path.join(d, "legs"))
    _e2e_rec(d, ok=False)
    problems = SUM.summarize(d, _sexp(), require_checks=False)[1]
    assert problems == ["e2e a: excluded: boom"]


# ---------------------------------------------------------------------------------------------
# a real CPU run
# ---------------------------------------------------------------------------------------------
def _cpu_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NOVA_BF_", "NOVABF_", "PAPER_"))}
    env.update(HARNESS_NO_IMDS="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2")
    return env


@pytest.mark.slow
def test_bench_run_e2e_only_on_the_cpu_dense_fixture(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("nova_bf")
    p = subprocess.run([sys.executable, "-m", "bench", "run", DENSE, "--dev", "--e2e-only",
                        "--results", str(tmp_path)], cwd=CB, env=_cpu_env(), capture_output=True,
                       text=True, timeout=900)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    exp = _load(DENSE)
    (run,) = os.listdir(tmp_path / exp["name"])
    d = os.path.join(tmp_path, exp["name"], run)
    sy = exp["e2e"]["system"]
    assert sorted(f for f in os.listdir(os.path.join(d, "legs"))
                  if f.endswith(".json") and not f.endswith(".clock.json")) == [f"e2e__{sy}.json"]
    m = json.load(open(os.path.join(d, "manifest.json")))
    assert m["schedule"] == [] and m["protocol"]["e2e_only"] is True and m["protocol"]["rounds"] == 0
    assert "protocol.e2e_only=true" in m["overrides"]
    rec = json.load(open(os.path.join(d, "legs", f"e2e__{sy}.json")))
    cold = rec["e2e_cold"]
    assert cold["total_s"] == rec["e2e_manifest_timing"]["elapsed_seconds"] > 0
    assert cold["setup_s"] is not None and cold["remainder_s"] is not None
    c = json.load(open(os.path.join(d, "checks.json")))
    # an e2e-only run defaults to the exhaustive check (float64, on the query sample)
    assert c["ok"] is True and c["e2e"] == "NOT COMPARED" and c["rule"]["round"] == "e2e"
    assert c["rule"]["check"] == "exhaustive"
    assert set(c["searches"]) == {s["name"] for s in exp["searches"]}
    for s in c["searches"].values():   # the e2e leg's own result, checked alone
        assert s["check"] == "exhaustive" and list(s["systems"]) == [sy] and s["systems"][sy]["ok"]
    assert any("was not compared with round 1" in w for w in c["warnings"])
    md = open(os.path.join(d, "summary.md")).read()
    assert "E2E-ONLY RUN" in md and f"- {sy}: ok; COLD TOTAL" in md and "PROBLEMS" not in md
    # light, as the experiment can still ask: the single system is said not to be compared
    p = subprocess.run([sys.executable, "-m", "bench", "verify", d, "--mode", "light"], cwd=CB,
                       env=_cpu_env(), capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout + p.stderr
    md = open(os.path.join(d, "summary.md")).read()
    line = next(x for x in md.splitlines() if "(light check):" in x)
    assert f"{sy} not compared (single system)" in line and "ulp gaps" not in line
    # a check after the legs that failed stays a failure through a later `bench verify`
    m["env_check"] = {"mode": "after", "exit": 1, "when": "after the legs"}
    json.dump(m, open(os.path.join(d, "manifest.json"), "w"))
    subprocess.run([sys.executable, "-m", "bench", "verify", d], cwd=CB, env=_cpu_env(),
                   capture_output=True, text=True, timeout=600)
    from bench import launch
    assert any("env/check.py FAILED (exit 1) after the legs" in x for x in launch.run_verdict(d))


FORBIDDEN = re.compile(
    r"/(site-packages|dist-packages)/(torch|triton|nvidia|cuda\w*|pyarrow|numpy|"
    r"faiss\w*|cuvs\w*|cupy\w*|rmm|boto3|botocore|rust_fetch)(/|[-_.]|$)"
    r"|/lib(cuda|cudart|cublas\w*|cusparse\w*|cufft\w*|curand|nvrtc|nccl|cudnn\w*|nvJitLink|"
    r"faiss|cuvs|torch|arrow|parquet)[^/]*\.so"
    # and any CUDA / NVIDIA library of the env itself (libcu*, libnv*; not libcurl)
    rf"|^[^\n]*{re.escape(sys.prefix)}/\S*/lib(cu(?!rl)|nv)[^/]*\.so")
# nova-bf's own engine process (bench/leg.py NOVABF_ADAPTER ... compute): everything before its
# execve (paper_run.sh, bench run, the leg wrapper, /usr/bin/time) must not load the above
# (the python execve itself, not /usr/bin/time's, whose arguments name the same script)
ENGINE_EXECVE = re.compile(r'execve\("(?![^"]*/time")[^"]*", \["[^"]*", "[^"]*bench/systems/novabf\.py", '
                           r'"compute"')


@pytest.mark.slow
def test_nothing_heavy_is_opened_before_the_cold_leg_starts(tmp_path):
    """The cold path, as a node runs it (paper_run.sh --check-after ... bench run --e2e-only
    --env-check after), under strace: no process opens an engine / numeric / CUDA library
    before nova-bf's own engine process starts (the leg wrapper, bench leg, comes before it
    and is checked too). The check after the job (a stub importing numpy) shows the trace
    sees such opens."""
    if not shutil.which("strace"):
        pytest.skip("no strace")
    pytest.importorskip("torch")
    pytest.importorskip("nova_bf")
    act, chk = tmp_path / "act.sh", tmp_path / "chk.py"
    act.write_text(f"export CONDA_PREFIX={sys.prefix}\n"
                   f"export PATH={os.path.dirname(sys.executable)}:$PATH\n")
    chk.write_text("import numpy, sys; sys.exit(0)\n")
    env = _cpu_env()
    env.update(PAPER_ACTIVATE=str(act), PAPER_CHECK_ENV=str(chk),
               PAPER_CODE_ROOTS=os.path.join(CB, "bench"))
    trace = tmp_path / "trace.txt"
    p = subprocess.run(["strace", "-f", "-qq", "-s", "4096", "-e", "trace=openat,open,execve",
                        "-o", str(trace),
                        "bash", os.path.join(CB, "env", "paper_run.sh"), "--run-dir",
                        str(tmp_path / "pr"), "--check-after", "python", "-m", "bench", "run",
                        DENSE, "--dev", "--e2e-only", "--env-check", "after", "--results",
                        str(tmp_path / "res")], cwd=CB, env=env, capture_output=True, text=True,
                       timeout=1800)
    lines = trace.read_text().splitlines()
    wrapper = next((i for i, x in enumerate(lines)
                    if "execve(" in x and '"leg"' in x and '"--e2e"' in x), None)
    leg = next((i for i, x in enumerate(lines) if ENGINE_EXECVE.search(x)), None)
    assert wrapper is not None and leg is not None and wrapper < leg, \
        p.stdout[-2000:] + p.stderr[-2000:]
    opened = lambda x: ("open" in x and "ENOENT" not in x and "= -1" not in x)  # noqa: E731
    before = [x for x in lines[:leg] if opened(x) and FORBIDDEN.search(x)]
    assert before == [], before[:20]
    # the trace does see them after the leg (the leg itself, then the check)
    assert any(opened(x) and FORBIDDEN.search(x) for x in lines[leg:])
    order = (tmp_path / "pr" / "check_order.txt").read_text()
    assert order.startswith("check=after") and "hashed=after the command" in order
