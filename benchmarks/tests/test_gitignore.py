""".gitignore: nothing under results/ is tracked (only its .gitkeep), nor NODE_GOTCHAS.md."""

import os
import subprocess

import pytest


CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = "results/dense_coyo/20261120T100000Z_abc1234"
LD = "results/dense_coyo/launch/20261120T100000Z_abc1234-a1b2c3"


def tracked(rel: str) -> bool:
    p = subprocess.run(["git", "-C", CB, "check-ignore", "--no-index", "-q", rel])
    if p.returncode not in (0, 1):
        pytest.skip("git check-ignore unavailable")
    return p.returncode == 1     # 1 = not ignored


@pytest.mark.parametrize("rel", [
    f"{RUN}/summary.md", f"{RUN}/summary.csv", f"{RUN}/manifest.json", f"{RUN}/experiment.json",
    f"{RUN}/checks.json", f"{RUN}/launch.json", f"{RUN}/legs/x.json", f"{RUN}/logs/x.log",
    f"{LD}/launch.json", f"{LD}/stage/bench/cli.py", f"{LD}/node/res/x/summary.md",
    "results/sweeps/dense_coyo_io/20261120T100000Z_abc1234/sweep_table.md",
    "results/tune/dense_coyo/20261120T100000Z_abc1234/tune.md",
    "results/anything.txt",
    "NODE_GOTCHAS.md",
])
def test_ignored(rel):
    assert not tracked(rel), rel


def test_results_keeps_its_gitkeep():
    assert tracked("results/.gitkeep")
