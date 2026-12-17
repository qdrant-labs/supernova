"""env/paper_run.sh and env/check.py."""

import json
import os
import subprocess
import sys

import pytest

from bench import experiment as E


CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("base,textscan", [("filtered_structured", True), ("sparse_fineweb", False)])
def test_paper_run_hashes_textscan_for_a_filtered_sweep_file(tmp_path, base, textscan):
    """A sweep file names no `modality:` itself (its base does): the old grep missed it."""
    repo = os.path.dirname(CB)
    if not os.path.isdir(os.path.join(repo, "crates", "nova-textscan")):
        pytest.skip("no crates/nova-textscan in this checkout")
    sw = tmp_path / "sw.yaml"
    sw.write_text(f"name: sw\nbase: {E.path_of(base)}\n"
                  "sweep: {system: novabf}\nsubset: {files: 1}\n")
    act, chk = tmp_path / "act.sh", tmp_path / "chk.py"
    act.write_text(f"export CONDA_PREFIX={os.path.dirname(os.path.dirname(sys.executable))}\n"
                   f"export PATH={os.path.dirname(sys.executable)}:$PATH\n")
    chk.write_text("import sys; sys.exit(0)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PAPER_")}
    env.update(PAPER_ACTIVATE=str(act), PAPER_CHECK_ENV=str(chk), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(["bash", os.path.join(CB, "env", "paper_run.sh"), "--run-dir", str(tmp_path / "pr"),
                        "true", str(sw)], env=env, cwd=str(tmp_path), capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    roots = json.load(open(tmp_path / "pr" / "code.json"))["roots"]
    want = {os.path.join(repo, "crates", "nova-textscan"), os.path.join(repo, "Cargo.lock"),
            os.path.join(repo, "Cargo.toml")}
    got = {os.path.join(repo, x) if not os.path.isabs(x) else x for x in roots}
    assert (want <= got) is textscan and not (want & got and not textscan), roots


def _stub_paper_run(tmp_path, check_rc):
    """paper_run.sh's env with stub activate / check.py: the check appends `check` to a shared
    log and exits check_rc; a small code root keeps the hashing quick."""
    act, chk, log = tmp_path / "act.sh", tmp_path / "chk.py", tmp_path / "order.log"
    act.write_text(f"export CONDA_PREFIX={os.path.dirname(os.path.dirname(sys.executable))}\n"
                   f"export PATH={os.path.dirname(sys.executable)}:$PATH\n")
    chk.write_text(f"import sys; open({str(log)!r}, 'a').write('check\\n'); sys.exit({check_rc})\n")
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "a.py").write_text("x = 1\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PAPER_")}
    env.update(PAPER_ACTIVATE=str(act), PAPER_CHECK_ENV=str(chk), PYTHONDONTWRITEBYTECODE="1",
               PAPER_CODE_ROOTS=str(tmp_path / "code"))
    return env, log


def _paper_run(tmp_path, env, log, *flags, cmd_rc=0):
    cmd = ["bash", "-c", f"echo cmd >> {log}; exit {cmd_rc}"]
    return subprocess.run(["bash", os.path.join(CB, "env", "paper_run.sh"), "--run-dir",
                           str(tmp_path / "pr"), *flags, *cmd], env=env, cwd=str(tmp_path),
                          capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("check_after", [False, True])
def test_paper_run_checks_before_by_default_and_after_with_check_after(tmp_path, check_after):
    env, log = _stub_paper_run(tmp_path, 0)
    r = _paper_run(tmp_path, env, log, *(["--check-after"] if check_after else []))
    assert r.returncode == 0, r.stderr[-2000:]
    assert log.read_text().split() == (["cmd", "check"] if check_after else ["check", "cmd"])
    launch_env = (tmp_path / "pr" / "launch.env").read_text()
    assert ("check_after=1" in launch_env) is check_after
    # the hashes: exported to the command by default; after it, into check_order.txt, with
    # --check-after
    assert ("PAPER_CODE_SHA=\n" in launch_env) is check_after
    if check_after:
        order = (tmp_path / "pr" / "check_order.txt").read_text()
        assert order.startswith("check=after") and "check_exit=0" in order
        assert "hashed=after the command" in order
    else:   # the default leaves no trace of the option
        assert not (tmp_path / "pr" / "check_order.txt").exists()
        assert "check_after" not in launch_env
    assert (tmp_path / "pr" / "code.json").is_file()


def test_paper_run_refuses_to_run_on_a_failed_check_by_default(tmp_path):
    env, log = _stub_paper_run(tmp_path, 1)
    r = _paper_run(tmp_path, env, log)
    assert r.returncode == 3 and log.read_text().split() == ["check"]   # the command never ran


@pytest.mark.parametrize("cmd_rc,want", [(0, 3), (5, 5)])
def test_paper_run_a_failed_check_after_fails_the_job_and_is_recorded(tmp_path, cmd_rc, want):
    env, log = _stub_paper_run(tmp_path, 1)
    r = _paper_run(tmp_path, env, log, "--check-after", cmd_rc=cmd_rc)
    assert r.returncode == want and log.read_text().split() == ["cmd", "check"]
    order = (tmp_path / "pr" / "check_order.txt").read_text()
    assert "check_exit=1" in order and "results=NOT TRUSTWORTHY" in order
    assert "check.py FAILED after the command" in (tmp_path / "pr" / "launch.log").read_text()
