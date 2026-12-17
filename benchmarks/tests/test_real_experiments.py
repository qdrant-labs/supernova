"""The real experiment files under experiments/ (the only tests that read them).

Every other test reads the copies in tests/fixtures/experiments/ (tests/conftest.py points
experiment lookups there), so tuning a value in experiments/ never breaks a test. These check
only that the real files are read and validated correctly: each loads, its files exist, and a
TODO placeholder in it is reported. They never check which values the files hold.
"""

import glob
import os

import pytest
import yaml

from bench import experiment as E

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL = os.path.join(CB, "experiments")
REAL_EXPERIMENTS = sorted(p for d in E.EXPERIMENT_FOLDERS
                          for p in glob.glob(os.path.join(REAL, d, "*.yaml")))
REAL_SWEEPS = sorted(glob.glob(os.path.join(REAL, "sweeps", "*.yaml")))


def _ids(paths):
    return [os.path.relpath(p, REAL) for p in paths]


def test_there_are_real_experiments():
    assert REAL_EXPERIMENTS, REAL


@pytest.mark.parametrize("path", REAL_EXPERIMENTS, ids=_ids(REAL_EXPERIMENTS))
def test_every_real_experiment_loads_and_its_files_exist(path):
    e = E.load(path)
    assert e["searches"] and e["systems"]
    for name, sy in e["systems"].items():
        if sy["kind"] == "novabf":
            assert os.path.isfile(sy["knobs"]["config"]), (name, sy["knobs"]["config"])
    if e.get("filter"):
        assert os.path.isfile(e["filter"]["config"]), e["filter"]["config"]


@pytest.mark.parametrize("path", REAL_EXPERIMENTS, ids=_ids(REAL_EXPERIMENTS))
def test_every_todo_in_a_real_experiment_is_reported(path):
    """Whichever values are still TODO: each reported placeholder is a TODO, and a file with
    no TODO value reports none (an io TODO that every system's own io overrides is not used,
    so it may go unreported)."""
    e = E.load(path)
    ph = E.placeholders(e)
    assert all("TODO" in p.split(" = ", 1)[1] for p in ph), ph

    def todos(v, p=""):
        if isinstance(v, dict):
            return [t for k, x in v.items() for t in todos(x, f"{p}.{k}" if p else str(k))]
        if isinstance(v, list):
            return [t for i, x in enumerate(v) for t in todos(x, f"{p}[{i}]")]
        return [p] if isinstance(v, str) and "TODO" in v else []
    # the TODO values written in the file itself
    written = todos(yaml.safe_load(open(path)) or {})
    if any(not (w.startswith("io.") or ".io." in w) for w in written):
        assert ph, written
    if not written and not e.get("_base"):
        assert ph == []


@pytest.mark.parametrize("path", REAL_SWEEPS, ids=_ids(REAL_SWEEPS))
def test_every_real_sweep_file_expands(path):
    e, variants, _ = E.load_sweep(path)
    assert variants and e["subset"]["files"] >= 1


def test_coyo_harness_ring_is_two_slots_per_reader(tmp_path):
    """The one value check on a real file: Coyo's harness systems run 32 readers over 64 ring
    slots (window_per_reader 2) and nova-bf io_workers 32. Drop this test when the Coyo I/O is
    re-tuned."""
    from bench import leg as L
    e = E.load(os.path.join(REAL, "dense", "coyo.yaml"))
    for name, sy in e["systems"].items():
        if sy["kind"] == "novabf":
            assert L.NOVABF_CONFIG_ENV["NOVABF_IO_WORKERS"](e, sy["knobs"], L.leg_io(e, sy)) == 32
        else:
            a = L.harness_args(e, e["searches"][0], sy, str(tmp_path), "t")
            assert (a[a.index("--prefetch") + 1], a[a.index("--workers") + 1]) == ("64", "32"), name
