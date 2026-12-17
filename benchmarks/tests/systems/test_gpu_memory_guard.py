"""The GPU-memory guard switch (--no-gpu-memory-guard, knob gpu_memory_guard): off records the
estimate and runs anyway, on refuses as before, host-RAM guards stay on either way; a library's
GPU out-of-memory is named in the leg record and the checks, and a failed variant leaves a sweep
going and is never picked."""

import argparse
import json
import os
import shutil
from types import SimpleNamespace as NS

import numpy as np
import pytest

from bench import leg as L
from test_cuvs_backend import fake_cuvs  # noqa: F401 (fixture)
from bench.data import sources
from bench.record import schema
from bench.systems import base as SB
from bench.systems import guards
from bench.verify import load as VL

GiB = 1 << 30
TOTAL = 24 * GiB
CB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# what the libraries print for a GPU out-of-memory (the last line of the traceback)
FAISS_OOM = ("RuntimeError: Error in virtual void* faiss::gpu::StandardGpuResourcesImpl::allocMemory("
             "const faiss::gpu::AllocRequest&) at /src/faiss/gpu/StandardGpuResources.cpp:570: "
             "Error: 'err == cudaSuccess' failed: StandardGpuResources: alloc fail type "
             "TemporaryMemoryOverflow dev 0 space Device stream 0x5581 size 1073741824 bytes "
             + "x" * 300 + " (cudaMalloc error out of memory [2])")
OOM_LINES = [
    FAISS_OOM,
    "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.91 GiB. GPU 0 has a total "
    "capacity of 22.06 GiB of which 1.20 GiB is free.",
    "MemoryError: std::bad_alloc: out_of_memory: CUDA error at: /rmm/cuda_memory_resource.hpp:60: "
    "cudaErrorMemoryAllocation out of memory",
    "cupy.cuda.memory.OutOfMemoryError: Out of memory allocating 5,120,000,512 bytes "
    "(allocated so far: 0 bytes).",
    "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`",
]
# FAISS's assertion: one line to stderr, then abort (no traceback, exit 134)
FAISS_ASSERT = ("Faiss assertion 'err__ == cudaSuccess' failed in void faiss::gpu::allocMemorySpace"
                "(faiss::gpu::MemorySpace, void**, size_t, int) at /src/faiss/gpu/utils/"
                "MemorySpace.cpp:61; details: CUDA error 2 out of memory")


class Src:
    """One dense file of ``rows`` x ``d`` float32, as the guards read it."""

    def __init__(self, rows, d):
        self.files = [NS(path="f0")]
        self.f = {"f0": NS(num_rows=rows, dim=d, value_bits=32)}

    def read_footers(self):
        return self.f

    def max_block_bytes(self):
        f = self.f["f0"]
        return f.num_rows * f.dim * 4


def _backend(free, pool=0):
    return NS(_cuda=True, device=0, rmm_pool_bytes=pool,
              torch=NS(cuda=NS(mem_get_info=lambda dev: (free, TOTAL))))


def _args(off, **kw):
    a = dict(modality="dense", widen="device", backend="gpu", temp_mem=None, k=1000,
             h2d_overlap=True, cuvs_sync=None, cuvs_rmm_pool="1GiB", no_gpu_memory_guard=off)
    return NS(**{**a, **kw})


# ---- the guards ---------------------------------------------------------------------------------
def test_verdict_refuses_when_on_and_records_when_off(capsys):
    with pytest.raises(SystemExit, match="too big"):
        guards.gpu_guard_verdict(_args(False), "g", 11, 10, 20, "too big")
    r = guards.gpu_guard_verdict(_args(True), "g", 11, 10, 20, "too big")
    assert r == {"guard": "g", "need_bytes": 11, "free_bytes": 10, "total_bytes": 20,
                 "would_refuse": True, "enforced": False}
    assert "running anyway" in capsys.readouterr().err
    for off in (False, True):   # a fit is recorded the same either way, with no warning
        r = guards.gpu_guard_verdict(_args(off), "g", 10, 10, 20, "too big")
        assert r["would_refuse"] is False and r["enforced"] is (not off)
    assert capsys.readouterr().err == ""
    # args without the attribute (older callers, other tests): the guard is on
    with pytest.raises(SystemExit):
        guards.gpu_guard_verdict(NS(), "g", 11, 10, 20, "too big")


@pytest.mark.parametrize("backend, kw", [("gpu", {}), ("cuvs", {"cuvs_sync": "none"})])
def test_overlap_and_merge_guards_off_run_anyway_and_report(backend, kw):
    src = Src(409_600, 2560)
    free = 5 * GiB    # below two Pes2o blocks
    fns = [guards.overlap_gpu_memory_guard] + (
        [guards.cuvs_device_merge_guard] if backend == "cuvs" else [])
    for fn in fns:
        with pytest.raises(SystemExit, match="the GPU would need"):
            fn(_args(False, backend=backend, **kw), _backend(free), src, 22_723, np.float32)
        r = fn(_args(True, backend=backend, **kw), _backend(free), src, 22_723, np.float32)
        assert r["would_refuse"] is True and r["enforced"] is False
        assert r["free_bytes"] == free and r["need_bytes"] > free
        ok = fn(_args(False, backend=backend, **kw), _backend(r["need_bytes"]), src, 22_723,
                np.float32)
        assert ok["would_refuse"] is False and ok["need_bytes"] == r["need_bytes"]


def test_the_guards_use_the_actual_knob_values():
    """FAISS: the temp_mem asked for, clamped like FAISS clamps it; cuVS: the pool's actual
    size counts as merge headroom."""
    src = Src(409_600, 2560)
    need = lambda **kw: guards.overlap_gpu_memory_guard(   # noqa: E731
        _args(True, **kw), _backend(TOTAL), src, 22_723, np.float32)["need_bytes"]
    assert need(temp_mem=GiB) - need(temp_mem=0) == GiB
    assert need(temp_mem=None) - need(temp_mem=0) == schema.FAISS_MAX_TEMP_MEM
    assert need(temp_mem=16 * GiB) == need(temp_mem=None)
    merge = lambda pool: guards.cuvs_device_merge_guard(   # noqa: E731
        _args(True, backend="cuvs", cuvs_rmm_pool=f"{pool}GiB"), _backend(TOTAL, pool * GiB),
        src, 22_723, np.float32)["need_bytes"]
    assert merge(1) - merge(2) == GiB


def test_host_ram_guards_stay_on_with_the_gpu_guard_off(corpus, monkeypatch):
    fs, files = sources.list_parquet(corpus[0])
    footers = {r.path: sources.read_footer(fs, r.path, "embedding") for r in files}
    d = footers[files[0].path].dim
    monkeypatch.setattr(guards, "mem_available_bytes", lambda path=None: 0)
    a = argparse.Namespace(prefetch=0, k=5, warmup=0, repeats=1, workers=2, backend="gpu",
                           no_gpu_memory_guard=True)
    with pytest.raises(SystemExit, match="host RAM"):
        guards.verify_memory_guard(a, files, footers, d, 8, None)


# ---- the knob and the harness flag ---------------------------------------------------------------
def test_the_knob_is_on_the_gpu_systems_only_and_adds_a_flag_only_when_off():
    for name, spec in SB.SYSTEMS.items():
        has = "gpu_memory_guard" in spec.knobs
        assert has == (spec.kind == "harness" and spec.backend not in SB.HOST_BACKENDS), name
    spec = SB.SYSTEMS["faiss"]
    assert spec.knobs["gpu_memory_guard"].sweepable
    assert SB.harness_knob_args(spec, {}, ["gpu_memory_guard"]) == []
    assert SB.harness_knob_args(spec, {"gpu_memory_guard": "on"}, ["gpu_memory_guard"]) == []
    assert SB.harness_knob_args(spec, {"gpu_memory_guard": "off"}, ["gpu_memory_guard"]) == [
        "--no-gpu-memory-guard"]
    with pytest.raises(SB.SystemError_):
        SB.resolve("x", {"system": "faiss", "gpu_memory_guard": False})   # YAML's bare off


def test_harness_flag():
    from bench.systems import harness_cli as run
    base = ["--regime", "stream", "--corpus", "x", "--csv", "x.csv", "--backend", "cuvs"]
    assert run.parse_args(base).no_gpu_memory_guard is False
    assert run.parse_args(base + ["--no-gpu-memory-guard"]).no_gpu_memory_guard is True


@pytest.mark.parametrize("name", ["dense_pes2o_memory", "dense_coyo_memory"])
def test_memory_sweeps_switch_the_guard_off_in_every_variant(tmp_path, name):
    from bench import experiment as E
    exp, variants, _ = E.load_sweep(os.path.join(CB, "experiments", "sweeps", f"{name}.yaml"))
    assert len(variants) == 11 and all(v["setting"]["gpu_memory_guard"] == "off" for v in variants)
    pools = [v["setting"]["cuvs_rmm_pool"] for v in variants if "cuvs_rmm_pool" in v["setting"]]
    temps = [v["setting"]["temp_mem"] for v in variants if "temp_mem" in v["setting"]]
    assert pools == [f"{g}GiB" for g in (1, 2, 4, 8, 12, 16)]
    assert temps == [0, GiB // 4, GiB // 2, GiB, 3 * GiB // 2]   # up to FAISS's own cap
    s = exp["searches"][0]["name"]
    for v in variants:
        assert "--no-gpu-memory-guard" in L.plan(exp, s, v["variant"], 1, str(tmp_path))["argv"]


# ---- the leg record ------------------------------------------------------------------------------
@pytest.mark.parametrize("line", OOM_LINES)
def test_a_library_gpu_oom_is_recognised(line):
    txt = "Traceback (most recent call last):\n  File \"x.py\", line 1\n" + line + "\n"
    got = L.gpu_oom_error(txt)
    assert got == line[:1000]
    assert L.gpu_oom_error(txt).endswith("out of memory [2])") if line is FAISS_OOM else True


def test_a_faiss_assertion_abort_is_recognised():
    txt = "pass 1 ...\n" + FAISS_ASSERT + "\n\tCommand terminated by signal 6\n"
    assert L.gpu_oom_error(txt) == FAISS_ASSERT


@pytest.mark.parametrize("line", [
    "MemoryError: Unable to allocate 3.91 GiB for an array with shape (409600, 2560)",
    "duckdb.duckdb.OutOfMemoryException: Out of Memory Error: failed to allocate data of size "
    "256.0 MiB (24.9 GiB/25.0 GiB used)",
    "RuntimeError: DefaultCPUAllocator: can't allocate memory: you tried to allocate 1073741824 bytes",
    "RuntimeError: cuvsStreamSet failed (cuvsError_t 0)",
    "--h2d-overlap: the GPU would need about 30.00 GiB beyond the queries",
])
def test_other_failures_are_not_called_gpu_oom(line):
    assert L.gpu_oom_error(line + "\n") is None


def test_only_the_last_error_line_counts():
    """A GPU out-of-memory named earlier in the log (a warning, or an error handled and
    retried) does not label a run that died of something else."""
    warn = "WARNING: retrying the block after CUDA out of memory\n"
    assert L.gpu_oom_error(warn + "ValueError: f0: block is 31-D, queries are 32-D\n") is None
    assert L.gpu_oom_error(OOM_LINES[1] + "\nOSError: f0: no such file\n") is None
    assert L.gpu_oom_error("OSError: f0\n" + OOM_LINES[1] + "\n") == OOM_LINES[1]


def _guard_line(would_refuse):
    return "gpu_memory_guard: " + json.dumps({"mode": "off", "guards": [
        {"guard": "h2d_overlap", "need_bytes": 9 * GiB, "free_bytes": 6 * GiB,
         "total_bytes": TOTAL, "would_refuse": would_refuse, "enforced": False}]})


def test_run_leg_names_an_oom_and_keeps_the_guard_estimate(tmp_path, monkeypatch):
    """A leg whose engine ran out of GPU memory: failed, its failure line says so with the
    library's message and our estimate; the record keeps the estimate. Its round-1 skip reason
    in the checks carries that line (so the sweep table does)."""
    from helpers.protocol_plans import _load
    exp = _load("dense_pes2o", [])
    spec = L.plan(exp, "pes2o", "cuvs", 1, str(tmp_path))
    os.makedirs(os.path.dirname(spec["log"]), exist_ok=True)

    def spawn(spec, base_env=None):
        with open(spec["log"], "w") as f:
            f.write(_guard_line(False) + "\nTraceback (most recent call last):\n"
                    + OOM_LINES[1] + "\n")
        return {"exit_code": 1, "wrapper": [], "started_unix": 0.0, "ended_unix": 1.0,
                "children_maxrss_bytes": None}

    monkeypatch.setattr(L, "spawn", spawn)
    monkeypatch.setattr(L, "gpu_foreign_procs", lambda spec, dev: ([], None))
    rec = L.run_leg(exp, "pes2o", "cuvs", 1, str(tmp_path), spec=spec)
    assert not rec["ok"] and rec["timed_seconds"] is None
    first = rec["failures"][0]
    assert first.startswith("exit status 1 (out of GPU memory: torch.OutOfMemoryError: CUDA out")
    assert "our guard (off): h2d_overlap estimate 9.00 GiB vs 6.00 GiB free (fits)" in first
    assert rec["gpu_memory_guard"]["guards"][0]["need_bytes"] == 9 * GiB
    skipped = []
    assert VL.usable(str(tmp_path), {rec["tag"]: rec}, rec["tag"], {"name": "pes2o"}, skipped) is None
    assert "out of GPU memory" in skipped[0]["why"]


def test_a_leg_without_a_guard_line_has_no_guard_record():
    assert L.gpu_memory_guard("nothing here\n") is None
    assert L.gpu_memory_guard(_guard_line(True) + "\n")["guards"][0]["would_refuse"] is True
    on = _guard_line(True).replace('"mode": "off"', '"mode": "on"')
    assert L.gpu_memory_guard(on + "\n") is None   # only the off mode is recorded


def test_run_leg_with_the_guard_on_writes_no_guard_key(tmp_path, monkeypatch):
    """The default (guard on): the harness prints no guard line, so the record has no key and
    the failure line carries no estimate."""
    from helpers.protocol_plans import _load
    exp = _load("dense_pes2o", [])
    spec = L.plan(exp, "pes2o", "faiss", 1, str(tmp_path))
    os.makedirs(os.path.dirname(spec["log"]), exist_ok=True)

    def spawn(spec, base_env=None):
        with open(spec["log"], "w") as f:
            f.write("Traceback (most recent call last):\n" + FAISS_OOM + "\n")
        return {"exit_code": 1, "wrapper": [], "started_unix": 0.0, "ended_unix": 1.0,
                "children_maxrss_bytes": None}

    monkeypatch.setattr(L, "spawn", spawn)
    monkeypatch.setattr(L, "gpu_foreign_procs", lambda spec, dev: ([], None))
    rec = L.run_leg(exp, "pes2o", "faiss", 1, str(tmp_path), spec=spec)
    assert "gpu_memory_guard" not in rec
    assert "out of GPU memory" in rec["failures"][0] and "our guard" not in rec["failures"][0]


def test_the_checks_reason_masks_private_paths(tmp_path):
    home = os.path.expanduser("~")
    rec = {"tag": "s__cuvs__r1", "ok": False,
           "failures": [f"exit status 1 (OSError: {home}/data/x.parquet missing)"]}
    skipped = []
    VL.usable(str(tmp_path), {rec["tag"]: rec}, rec["tag"], {"name": "s"}, skipped)
    assert home not in skipped[0]["why"] and "~/data/x.parquet" in skipped[0]["why"]


def test_a_failure_text_naming_another_system_does_not_blame_it(tmp_path):
    """A cuVS leg's error mentions faiss::gpu (FAISS's GPU utilities inside cuVS): only the
    variant in the skipped leg's tag fails, not faiss."""
    from bench import runner
    names = ["faiss", "cuvs-cuvs_rmm_pool-16GiB"]
    json.dump({"searches": [{"name": "s", "systems": names}]},
              open(tmp_path / "experiment.json", "w"))
    ok = {"ok": True, "fails": []}
    prob = ("leg s__cuvs-cuvs_rmm_pool-16GiB__r1 not checked: leg failed (summary lists it): "
            "exit status 1 (out of GPU memory: RuntimeError: Error in faiss::gpu::allocMemory "
            "(cudaMalloc error out of memory [2]))")
    json.dump({"ok": False, "problems": [prob],
               "searches": {"s": {"check": "light", "systems": {"faiss": ok}}}},
              open(tmp_path / "checks.json", "w"))
    out = runner.variant_checks(str(tmp_path), names)
    assert out["faiss"] == (True, "")
    assert out["cuvs-cuvs_rmm_pool-16GiB"][0] is False
    assert "out of GPU memory" in out["cuvs-cuvs_rmm_pool-16GiB"][1]


def test_gpu_memory_guard_off_is_refused_outside_a_sweep(tmp_path):
    from bench import experiment as E
    from bench import runner
    base = os.path.join(CB, "experiments", "dense", "pes2o.yaml")
    exp = tmp_path / "x.yaml"
    exp.write_text(f"base: {base}\nname: x\nsystems:\n  faiss: {{gpu_memory_guard: \"off\"}}\n")
    with pytest.raises(E.ExperimentError, match="gpu_memory_guard: off is for `bench sweep` only"):
        E.load(str(exp))
    with pytest.raises(E.ExperimentError, match="for `bench sweep` only"):
        runner._prepare(str(exp), NS(set=[]))
    exp.write_text(f"base: {base}\nname: x\nsystems:\n  faiss: {{gpu_memory_guard: \"on\"}}\n")
    assert E.load(str(exp))["systems"]["faiss"]["knobs"]["gpu_memory_guard"] == "on"
    # a sweep may set it: its variants run with it, and the run dir's experiment has no marker
    sw = tmp_path / "s.yaml"
    sw.write_text(f"base: {base}\nname: s\nsweep:\n  - system: faiss\n"
                  "    grid: {gpu_memory_guard: [\"off\"]}\n")
    e, variants, _ = E.load_sweep(str(sw))
    assert "_sweep" not in e and variants[0]["setting"] == {"gpu_memory_guard": "off"}


def test_pick_never_puts_the_guard_in_the_yaml_change(tmp_path, capsys):
    """A winner run with gpu_memory_guard off: --pick's YAML change has its other knobs, never
    the guard."""
    import csv
    from bench import runner
    res = tmp_path / "res"
    d = res / "sweeps" / "m" / "run"
    d.mkdir(parents=True)
    base = os.path.join(CB, "experiments", "dense", "pes2o.yaml")
    sw = tmp_path / "m.yaml"
    sw.write_text(f"base: {base}\nname: m\nsweep:\n  - system: cuvs\n"
                  "    grid: {cuvs_rmm_pool: [1GiB, 2GiB], gpu_memory_guard: [\"off\"]}\n")
    e, variants, sweep_raw = E_load_sweep(str(sw))
    names = [v["variant"] for v in variants]
    json.dump({"sweep_file": str(sw), "base": e["_base"], "sweep": sweep_raw, "variants": variants},
              open(d / "sweep.json", "w"))
    json.dump(e, open(d / "experiment.json", "w"), default=str)
    json.dump({"ok": True, "problems": [], "searches": {}}, open(d / "checks.json", "w"))
    with open(d / "sweep_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "base_system", "setting", "included",
                                          "median_s", "rounds", "complete", "checks_ok",
                                          "checks_why"])
        w.writeheader()
        for i, n in enumerate(names):
            w.writerow({"variant": n, "base_system": "cuvs", "setting": "{}", "included": False,
                        "median_s": 10.0 + i, "rounds": "", "complete": True, "checks_ok": True,
                        "checks_why": ""})
    capsys.readouterr()
    assert runner.pick(str(d), str(res)) == 0
    out = capsys.readouterr().out
    assert f"cuvs: winner {names[0]}" in out and "cuvs_rmm_pool: 1GiB" in out
    assert "gpu_memory_guard" not in out.split("YAML change", 1)[1]


def E_load_sweep(path):
    from bench import experiment as E
    return E.load_sweep(path)


def test_sparse_and_multivector_gpu_guards_obey_the_switch():
    """--modality sparse (cuVS) and multivector (PyLate) overlap guards: off records and runs,
    on refuses."""
    from bench.systems import pylate_engine
    sp = {"f0": NS(num_rows=100_000, sparse_nnz=50_000_000, sparse_value_bits=32)}
    sa = dict(modality="sparse", widen="device", backend="cuvs", k=1000,
              cuvs_sparse_batches=None)
    mv = {"f0": NS(num_rows=3000, mv_values=3000 * 366 * 1024, mv_value_bits=32)}
    ma = dict(modality="multivector", widen="device", backend="pylate", k=1000,
              pylate_mode="scores-batched", pylate_max_mib=pylate_engine.PYLATE_DEFAULT_MAX_MIB,
              mv_block_mib=pylate_engine.MV_BLOCK_DEFAULT_MIB)
    src = NS(files=[NS(path="f0")])
    for fn, feet, kw in ((guards._sparse_overlap_guard, sp, sa), (guards._mv_overlap_guard, mv, ma)):
        with pytest.raises(SystemExit, match="the GPU would need"):
            fn(NS(**kw, no_gpu_memory_guard=False), src, feet, 1000, GiB, TOTAL)
        r = fn(NS(**kw, no_gpu_memory_guard=True), src, feet, 1000, GiB, TOTAL)
        assert r["would_refuse"] is True and r["enforced"] is False and r["free_bytes"] == GiB


def test_sparse_and_multivector_host_guards_stay_on(monkeypatch):
    monkeypatch.setattr(guards, "mem_available_bytes", lambda path=None: 1)
    need = {"need": 2 * GiB, "in_passes": GiB, "oracle": 0, "rows": 1, "nnz": 1, "held": 4,
            "values": 1}
    monkeypatch.setattr(guards, "sparse_verify_need", lambda *a: need)
    monkeypatch.setattr(guards, "mv_verify_need", lambda *a: need)
    a = NS(no_gpu_memory_guard=True)
    with pytest.raises(SystemExit, match="host RAM"):
        guards.sparse_verify_memory_guard(a, [], {}, None, None)
    with pytest.raises(SystemExit, match="host RAM"):
        guards.mv_verify_memory_guard(a, [], {}, None, None)


# ---- a sweep with one variant out of GPU memory --------------------------------------------------
@pytest.mark.slow
def test_a_variant_out_of_gpu_memory_fails_alone_and_is_never_picked(tmp_path, monkeypatch, capsys):
    """A CPU sweep (nova-bf, cpu off, cpu query-vocab) whose middle variant's engine dies with
    a GPU out-of-memory (injected where the leg spawns its process). That variant fails with
    the reason in its record and the sweep table; the variant after it runs (each leg is its
    own process) and passes; --pick refuses the failed one and picks among the others."""
    pytest.importorskip("torch")
    pytest.importorskip("nova_bf")
    import csv
    from bench import runner
    for k in [k for k in os.environ if k.startswith(("NOVA_BF_", "NOVABF_", "PAPER_"))]:
        monkeypatch.delenv(k)
    monkeypatch.setenv("HARNESS_NO_IMDS", "1")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    bad = "cpu-sparse_project-off"
    real_spawn = L.spawn
    spawned = []

    def spawn(spec, base_env=None):
        spawned.append(spec["system"])
        if spec["system"] != bad:
            return real_spawn(spec, base_env)
        with open(spec["log"], "w") as f:
            f.write("Traceback (most recent call last):\n" + FAISS_OOM + "\n")
        return {"exit_code": 1, "wrapper": [], "started_unix": 0.0, "ended_unix": 1.0,
                "children_maxrss_bytes": None}

    def call(cmd, cwd=None):   # `bench leg` in this process, so the injected spawn applies
        assert cmd[1:4] == ["-m", "bench", "leg"]
        return L.main(cmd[4:])

    real_run_legs = runner.run_legs
    monkeypatch.setattr(L, "spawn", spawn)
    monkeypatch.setattr(runner, "run_legs",
                        lambda exp, run_dir, dev: real_run_legs(exp, run_dir, dev, call=call))
    monkeypatch.chdir(CB)
    res = str(tmp_path / "res")
    sweep = os.path.join(CB, "tests", "fixtures", "experiments", "sweep_sparse.yaml")
    rc = runner.cmd_sweep([sweep, "--dev", "--results", res])
    assert rc == 1
    assert spawned[-1] == "cpu-sparse_project-query-vocab"   # the sweep went on after it
    top = os.path.join(res, "sweeps", "sweep_sparse")
    d = os.path.join(top, os.listdir(top)[0])
    rec = json.load(open(os.path.join(d, "legs", f"sparse__{bad}__r1.json")))
    assert not rec["ok"] and "out of GPU memory: RuntimeError: Error in" in rec["failures"][0]
    ok = json.load(open(os.path.join(d, "legs", "sparse__cpu-sparse_project-query-vocab__r1.json")))
    assert ok["ok"], ok["failures"]
    rows = {r["variant"]: r for r in csv.DictReader(open(os.path.join(d, "sweep_table.csv")))}
    assert rows[bad]["checks_ok"] == "False" and rows[bad]["complete"] == "False"
    assert "out of GPU memory" in rows[bad]["checks_why"]
    assert rows["cpu-sparse_project-query-vocab"]["checks_ok"] == "True"
    capsys.readouterr()
    assert runner.pick(d, res) == 0
    out = capsys.readouterr().out
    assert f"{bad}: REFUSED" in out and "cpu: winner cpu-sparse_project-query-vocab" in out
    shutil.rmtree(res)


# ---- the harness wiring --------------------------------------------------------------------------
def test_harness_main_refuses_or_runs_and_prints_the_estimate(monkeypatch, tmp_path, corpus, capsys):
    """run.main with --h2d-overlap on torch's CPU device, the overlap guard standing in for a GPU
    that is too small: refused by default; with --no-gpu-memory-guard the passes run and the
    estimate is printed for the leg record."""
    pytest.importorskip("torch")
    from bench.systems import harness_cli as run
    from test_h2d import _gpu_factory
    _gpu_factory(monkeypatch, [])
    monkeypatch.setattr(guards, "overlap_gpu_memory_guard", lambda args, *a: guards.gpu_guard_verdict(
        args, "h2d_overlap", 10 * GiB, 5 * GiB, TOTAL, "too big for this GPU"))
    out = tmp_path / "r.csv"
    common = ["--regime", "stream", "--corpus", corpus[0], "--nq", "8", "--backend", "gpu",
              "--csv", str(out), "--warmup", "0", "--repeats", "1", "--prefetch", "2",
              "--workers", "2", "--h2d", "pinned", "--h2d-overlap"]
    with pytest.raises(SystemExit, match="too big for this GPU"):
        run.main(common)
    assert not out.exists()
    capsys.readouterr()
    # on, and it fits: the default run, with no guard line
    monkeypatch.setattr(guards, "overlap_gpu_memory_guard", lambda args, *a: guards.gpu_guard_verdict(
        args, "h2d_overlap", 1, 5 * GiB, TOTAL, "too big for this GPU"))
    run.main(common)
    assert "gpu_memory_guard" not in capsys.readouterr().out
    monkeypatch.setattr(guards, "overlap_gpu_memory_guard", lambda args, *a: guards.gpu_guard_verdict(
        args, "h2d_overlap", 10 * GiB, 5 * GiB, TOTAL, "too big for this GPU"))
    run.main(common + ["--no-gpu-memory-guard"])
    cap = capsys.readouterr()
    rec = L.gpu_memory_guard(cap.out)
    assert rec["mode"] == "off" and rec["guards"][0]["would_refuse"] is True
    assert "running anyway" in cap.err and out.exists()


def test_harness_cuvs_device_merge_records_both_guards(fake_cuvs, monkeypatch, tmp_path, corpus,
                                                       capsys):
    """--backend cuvs (its recipe, device merge) with --h2d-overlap and the guard off: both GPU
    guards ran and both estimates are in the printed record."""
    from bench.systems import harness_cli as run
    from test_cuvs_backend import _cuvs_factory
    from test_h2d import _pinner
    from bench.systems import cuvs_engine
    _cuvs_factory(monkeypatch)
    monkeypatch.setattr(cuvs_engine.base, "host_pinner", lambda backend: _pinner()[0])
    for name in ("overlap_gpu_memory_guard", "cuvs_device_merge_guard"):
        g = "h2d_overlap" if name.startswith("overlap") else "cuvs_device_merge"
        monkeypatch.setattr(guards, name, lambda args, *a, g=g: guards.gpu_guard_verdict(
            args, g, 10 * GiB, 5 * GiB, TOTAL, f"{g} too big"))
    out = tmp_path / "r.csv"
    run.main(["--regime", "stream", "--corpus", corpus[0], "--nq", "8", "--warmup", "0",
              "--repeats", "1", "--csv", str(out), "--backend", "cuvs", "--prefetch", "2",
              "--workers", "2", "--h2d", "pinned", "--h2d-overlap", "--no-gpu-memory-guard"])
    rec = L.gpu_memory_guard(capsys.readouterr().out)
    assert [g["guard"] for g in rec["guards"]] == ["h2d_overlap", "cuvs_device_merge"]
    assert all(g["would_refuse"] for g in rec["guards"]) and out.exists()
