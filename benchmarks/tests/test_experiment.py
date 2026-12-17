"""bench/experiment.py + bench/systems/base.py: the experiment schema."""

import copy
import glob
import os
import subprocess
import sys

import pytest

from bench import experiment as E
from bench import runner
from bench.systems import base as SB
from helpers.experiments import _exp

CB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(CB, "tests", "fixtures", "experiments")
FIX = os.path.join(CB, "tests", "fixtures", "experiments")

MIN = {"name": "x", "modality": "dense", "corpus": {"path": "c", "column": "v"},
       "queries": {"path": "q", "column": "v"}, "search": {"k": 10, "metric": "ip"}, "threads": 4,
       "systems": {"cpu": "stock"}}


def _v(**over):
    d = copy.deepcopy(MIN)
    for k, v in over.items():
        if v is None:
            d.pop(k)
        else:
            d[k] = v
    return E.validate(d)


@pytest.mark.parametrize("path", E.experiment_files())
def test_every_experiment_file_validates(path):
    e = E.load(path)
    assert e["searches"] and e["systems"]
    for sy in e["systems"].values():
        if sy["kind"] == "novabf":
            assert os.path.isfile(sy["knobs"]["config"])


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(EXP, "sweeps", "*.yaml"))))
def test_every_sweep_file_expands(path):
    e, variants, _ = E.load_sweep(path)
    assert variants and e["subset"]["files"] >= 1
    for s in e["searches"]:   # a variant with `searches:` runs only in those
        assert [v["variant"] for v in variants
                if v.get("searches") is None or s["name"] in v["searches"]] == s["systems"]


def test_the_experiments_exist():
    names = {E.load_raw(p)["name"] for p in E.experiment_files()}
    assert names == {"dense_coyo", "dense_pes2o", "sparse_fineweb", "sparse_pubmed",
                     "multivector_pubmed",
                     "dense_pubmed", "filtered_structured", "filtered_text"}


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(EXP, "*", "*.yaml"))))
def test_a_novabf_leg_sets_every_variable_its_config_needs(path, tmp_path):
    """nova-bf's configs take their corpus, queries, output and io values from the leg, with no
    fallback of their own: every runnable experiment's nova-bf leg must set each ${NOVABF_*}
    its config references without a default."""
    import re
    from bench import leg
    try:
        e = E.load(path)
    except E.ExperimentError:
        pytest.skip("not a runnable experiment file")
    if E.placeholders(e):
        pytest.skip("io still TODO: refused before any leg runs")
    names = [n for n, sy in e["systems"].items() if sy["kind"] == "novabf"]
    if not names:
        pytest.skip("no nova-bf system")
    for name in names:
        search = e["searches"][0]["name"]
        spec = leg.plan(e, search, name, 1, str(tmp_path))
        text = open(spec["outputs"]["config"]).read()
        need = set(re.findall(r"\$\{(NOVABF_[A-Z_]+)\}", text))
        assert need <= set(spec["env_add"]), (name, sorted(need - set(spec["env_add"])))


@pytest.mark.parametrize("over,msg", [
    ({"bogus": 1}, "unknown top-level"),
    ({"corpus": {"path": "c", "column": "v", "colum": 1}}, "unknown key"),
    ({"corpus": {"path": "c"}}, "missing"),
    ({"modality": "graph"}, "modality"),
    ({"search": {"k": 0, "metric": "ip"}}, "search.k"),
    ({"search": {"k": 10, "metric": "dot"}}, "metric"),
    ({"systems": {"cpu": {"system": "cpu", "spare_mode": "dot"}}}, "unknown key 'spare_mode'"),
    ({"systems": {"x": {"system": "nope"}}}, "unknown system"),
    ({"systems": {"cpu": "fast"}}, "no preset"),
    ({"systems": {"spare": "batched_dot"}}, "does not run dense"),
    ({"systems": {"cpu": {"system": "cpu", "h2d": "zero"}}}, "not in"),
    ({"systems": {"cpu": {"system": "cpu", "h2d_overlap": "yes"}}}, "true/false"),
    ({"systems": {"novabf": {"system": "novabf"}}}, "needs `config:`"),
    ({"systems": {"a__b": "stock"}}, "bad name"),
    ({"protocol": {"rounds": 0}}, "protocol.rounds"),
    ({"protocol": {"rounds": 3, "warmup": 2}}, "unknown key"),   # the warmup is not a setting
    ({"io": {"files_in_flight": 4, "gets": 512}}, "missing"),
    ({"filter": {"config": "f.yaml"}}, "filtered only"),
])
def test_bad_experiments_are_refused(over, msg):
    with pytest.raises(E.ExperimentError, match=msg):
        _v(**over)


def test_defaults_and_single_search():
    e = _v(search_name="coyo")
    assert e["searches"] == [{"name": "coyo", "systems": ["cpu"], "filter_search": None}]
    assert e["protocol"]["rounds"] == 3 and e["io"] is None and e["queries"]["nq"] is None
    assert e["systems"]["cpu"] == {"name": "cpu", "system": "cpu", "kind": "harness",
                                   "preset": "stock", "knobs": {}, "chosen_from": None}


def test_filtered_needs_searches_and_systems_must_be_used():
    with pytest.raises(E.ExperimentError, match="lists its `searches`"):
        _v(modality="filtered", filter={"config": "f"}, systems={"masked": "stock"})
    with pytest.raises(E.ExperimentError, match="in no search"):
        _v(systems={"cpu": "stock", "cpu2": {"system": "cpu"}},
           searches=[{"name": "a", "systems": ["cpu"]}])


def test_preset_then_entry_knobs():
    r = SB.resolve("cuvs_pool", {"system": "cuvs", "preset": "rmm_pool_8g", "filter_threads": 8})
    assert r["knobs"] == {"cuvs_rmm_pool": "8GiB", "filter_threads": 8}


def test_placeholders_are_found():
    """TODO io values are each reported; set to numbers, none is (the values are set here, so
    the test does not depend on which experiments are tuned yet)."""
    todo = ["io.files_in_flight=TODO", "io.gets=TODO", "io.part_mib=TODO"]
    tuned = ["io.files_in_flight=4", "io.gets=512", "io.part_mib=16"]
    assert E.placeholders(_exp("dense_coyo", todo)) == [
        "io.files_in_flight = 'TODO'", "io.gets = 'TODO'", "io.part_mib = 'TODO'"]
    assert E.placeholders(_exp("dense_coyo", tuned)) == []


def test_base_inheritance_and_sweep_expansion():
    e, variants, raw = E.load_sweep(os.path.join(FIX, "sweep_sparse.yaml"))
    assert e["name"] == "s4_sweep_sparse" and e["subset"] == {"files": 2}
    assert e["protocol"]["rounds"] == 1 and e["corpus"]["column"] == "sparse_embedding"
    assert [v["variant"] for v in variants] == ["novabf", "cpu-sparse_project-off",
                                                 "cpu-sparse_project-query-vocab"]
    assert e["systems"]["cpu-sparse_project-query-vocab"]["knobs"] == {"sparse_project": "query-vocab"}
    assert e["_base"] == [os.path.join(FIX, "sparse.yaml")]


def test_sweep_refuses_non_sweepable_and_unknown_knobs(tmp_path):
    base = os.path.join(FIX, "dense.yaml")
    for grid, msg in [({"h2d": ["pinned"]}, "not sweepable"), ({"nope": [1]}, "no knob"),
                      ({"sparse_project": []}, "non-empty list")]:
        p = tmp_path / "s.yaml"
        import yaml
        p.write_text(yaml.safe_dump({"base": base, "sweep": {"system": "cpu", "grid": grid}}))
        with pytest.raises(E.ExperimentError, match=msg):
            E.load_sweep(str(p))
    p.write_text(yaml.safe_dump({"base": base, "sweep": {"system": "cpu", "grid": {"x": [1]}}}))
    with pytest.raises(E.ExperimentError, match="a sweep file"):
        E.load(str(p))


def test_threads_is_required_and_not_negative():
    with pytest.raises(E.ExperimentError, match="threads: required"):
        _v(threads=None)
    with pytest.raises(E.ExperimentError, match="an integer >= 0"):
        _v(threads=-1)
    assert _v(threads=0)["threads"] == 0


def test_threads_0_means_the_usable_cpu_count_for_every_system():
    from bench import timing
    from bench.data.sources import usable_cpu_count
    n = usable_cpu_count()
    assert timing.omp_threads({"threads": 0}) == n
    assert timing.leg_env({"threads": 0})["OMP_NUM_THREADS"] == str(n)
    assert timing.omp_threads({"threads": 32}) == 32


# ---- copies: pinned + overlapped both ways by default, GPU harness systems only -------------
COPY_FLAGS = ("--h2d", "--h2d-overlap", "--d2h", "--d2h-overlap")


def _copy_args(e, name, tmp_path):
    from bench import leg as L
    a = L.harness_args(e, e["searches"][0], e["systems"][name], str(tmp_path), "t")
    out = []
    for i, x in enumerate(a):
        if x in COPY_FLAGS:
            out += [x] + ([a[i + 1]] if x in ("--h2d", "--d2h") else [])
    return out


def test_copies_default_is_pinned_and_overlapped_for_gpu_systems(tmp_path):
    e = _v(systems={"faiss": "stock", "cpu": "stock"})
    assert e["copies"] == E.COPIES_DEFAULT == {"h2d": "pinned", "h2d_overlap": True,
                                               "d2h": "pinned", "d2h_overlap": True}
    assert _copy_args(e, "faiss", tmp_path) == ["--h2d", "pinned", "--h2d-overlap",
                                                "--d2h", "pinned", "--d2h-overlap"]
    assert _copy_args(e, "cpu", tmp_path) == []   # a CPU reference: no copies at all


def test_copies_file_block_and_variant_knobs_override_the_default(tmp_path):
    e = _v(copies={"d2h_overlap": False},
           systems={"faiss": "stock", "pageable": {"system": "faiss", "h2d": "pageable",
                                                   "h2d_overlap": False}})
    assert e["copies"] == {**E.COPIES_DEFAULT, "d2h_overlap": False}
    # a false bool emits no flag; h2d: pageable is passed as such
    assert _copy_args(e, "faiss", tmp_path) == ["--h2d", "pinned", "--h2d-overlap", "--d2h", "pinned"]
    assert _copy_args(e, "pageable", tmp_path) == ["--h2d", "pageable", "--d2h", "pinned"]


@pytest.mark.parametrize("systems,copies,msg", [
    ({"g": {"system": "faiss", "h2d": "pageable"}}, None, "h2d_overlap: true needs h2d: pinned"),
    ({"faiss": "stock"}, {"d2h": "pageable"}, "d2h_overlap: true needs d2h: pinned"),
    ({"c": {"system": "cpu", "d2h": "pinned"}}, None, "CPU reference has no host<->GPU copies"),
    ({"c": {"system": "cpu", "h2d_overlap": True}}, None, "CPU reference"),
    ({"faiss": "stock"}, {"h2d": "fast"}, "not in"),
    ({"faiss": "stock"}, {"h2d_overlap": "yes"}, "true/false"),
])
def test_copies_that_the_harness_would_refuse_are_refused(systems, copies, msg):
    with pytest.raises(E.ExperimentError, match=msg):
        _v(systems=systems, **({"copies": copies} if copies is not None else {}))


def test_a_cpu_reference_may_say_pageable(tmp_path):
    e = _v(systems={"c": {"system": "cpu", "h2d": "pageable", "h2d_overlap": False}})
    assert _copy_args(e, "c", tmp_path) == ["--h2d", "pageable"]


def test_every_gpu_harness_leg_of_every_experiment_copies_pinned_and_overlapped(tmp_path):
    from bench import leg as L
    for path in E.experiment_files():
        e = E.load(path)
        for name, sy in e["systems"].items():
            if sy["kind"] != "harness":
                continue
            got = _copy_args(e, name, tmp_path)
            if SB.SYSTEMS[sy["system"]].backend in SB.HOST_BACKENDS:
                assert got == [], (path, name)
            else:
                assert got == ["--h2d", "pinned", "--h2d-overlap", "--d2h", "pinned",
                               "--d2h-overlap"], (path, name)
    assert L.HOST_BACKENDS == SB.HOST_BACKENDS


def test_host_backends_match_the_harness_schema():
    from bench.record import schema
    assert SB.HOST_BACKENDS == schema.HOST_BACKENDS


@pytest.mark.parametrize("sets,where", [
    (["systems.cuvs.cuvs_rmm_pool=TODO"], "systems.cuvs.knobs.cuvs_rmm_pool"),
    (["novabf_output=${WRITE}/TODO"], "novabf_output"),
    (["prep.queries_src=s3://TODO/q.parquet"], "prep.queries_src"),
])
def test_todo_placeholders_anywhere_are_found(sets, where):
    """not only in corpus / queries / search / io."""
    ph = E.placeholders(_exp("dense_coyo", sets))
    assert any(p.startswith(where) for p in ph), ph


def test_prep_schema_is_validated():
    with pytest.raises(E.ExperimentError, match="prep"):
        _exp("dense_coyo", ["prep.bogus=1"])
    with pytest.raises(E.ExperimentError, match="stage"):
        _exp("dense_pes2o", ["prep.stage=[{key: K, path: p, source: s, how: copy, rows: 3}]"])


def test_a_sweep_entry_searches_must_name_base_searches(tmp_path):
    from bench import experiment as E
    p = tmp_path / "s.yaml"
    p.write_text(f"name: s\nbase: {E.path_of('filtered_structured')}\n"
                 "io: {files_in_flight: 4, gets: 512, part_mib: 16}\n"
                 "sweep:\n  - {system: faiss_gather, searches: [nope], grid: {io.files_in_flight: [2]}}\n")
    with pytest.raises(E.ExperimentError, match="searches"):
        E.load_sweep(str(p))


def test_exact_scan_is_a_validated_bool_in_the_schema():
    from bench import experiment as E
    raw = E.load_raw(os.path.join(CB, "tests", "fixtures", "experiments", "dense.yaml"))
    e = E.finish(runner._set(raw, ["checks.exact_scan=true"]), "x.yaml")
    assert e["checks"]["exact_scan"] is True
    with pytest.raises(E.ExperimentError, match="exact_scan"):
        E.finish(runner._set(raw, ["checks.exact_scan=7"]), "x.yaml")


@pytest.mark.slow
def test_io_grid_refusals(tmp_path):
    bad = tmp_path / "b.yaml"
    bad.write_text(f"name: b\nbase: {os.path.join(FIX, 'sparse.yaml')}\nsweep:\n  - system: novabf\n"
                   "    grid: {io.read_mode: [arrow]}\nsubset: {files: 2}\n")
    with pytest.raises(E.ExperimentError, match="does not reach nova-bf"):
        E.load_sweep(str(bad))
    bad.write_text(f"name: b\nbase: {os.path.join(FIX, 'sparse.yaml')}\nsweep:\n  - system: cpu\n"
                   "    grid: {io.prefetch: [2]}\nsubset: {files: 2}\n")
    with pytest.raises(E.ExperimentError, match="io keys are"):
        E.load_sweep(str(bad))
    # sweep_io is bench sweep's own key; a run sets a system's io as systems.<name>.io
    p = subprocess.run([sys.executable, "-m", "bench", "run", os.path.join(FIX, "sparse.yaml"), "--dev",
                        "--set", "systems.cpu.sweep_io={files_in_flight: 3}", "--results", str(tmp_path)],
                       cwd=CB, capture_output=True, text=True)
    assert p.returncode == 2 and "set by `bench sweep` only" in p.stderr


def test_a_systems_own_io_overrides_the_experiment_io(tmp_path):
    """systems.<name>.io (an I/O sweep's winner) replaces the experiment's io key by key, for that
    system's legs only; it reaches the harness and nova-bf."""
    from bench import leg as L
    path = os.path.join(FIX, "dense.yaml")
    raw = E.load_raw(path)
    raw["systems"]["cpu"] = {"system": "cpu", "io": {"files_in_flight": 7}}
    raw["systems"]["novabf"]["io"] = {"gets": 128, "part_mib": 8}
    e = E.finish(raw, path)
    assert L.leg_io(e, e["systems"]["cpu"])["files_in_flight"] == 7
    assert L.leg_io(e, e["systems"]["cpu"])["gets"] == 64                 # the experiment's
    nb = L.leg_io(e, e["systems"]["novabf"])
    assert (nb["files_in_flight"], nb["gets"], nb["part_mib"]) == (2, 128, 8)
    cpu = L.plan(e, "dense", "cpu", 1, str(tmp_path))
    assert cpu["argv"][cpu["argv"].index("--prefetch") + 1] == "7"
    nbp = L.plan(e, "dense", "novabf", 1, str(tmp_path))
    assert (nbp["env_add"]["NOVABF_RUST_FETCH_CONC"], nbp["env_add"]["NOVABF_RUST_FETCH_PART_MIB"],
            nbp["env_add"]["NOVABF_IO_WORKERS"]) == ("128", "8", "2")
    raw["systems"]["cpu"]["io"] = {"prefetch": 3}
    with pytest.raises(Exception, match="systems.cpu.io"):
        E.finish(raw, path)


def test_an_io_grid_covers_an_io_todo():
    e = {"io": {"files_in_flight": "TODO", "gets": 4, "part_mib": 1},
         "systems": {"a": {"io": {"files_in_flight": 2}}, "b": {"io": {"files_in_flight": 4}}}}
    assert E.placeholders(e) == []
    e["systems"]["b"] = {}
    assert E.placeholders(e) == ["io.files_in_flight = 'TODO'"]


def test_bench_experiment_get_reads_the_base_chain(tmp_path):
    sw = tmp_path / "sw.yaml"
    sw.write_text(f"name: sw\nbase: {E.path_of('filtered_structured')}\n"
                  "sweep: {system: novabf}\n")
    p = subprocess.run([sys.executable, "-m", "bench.experiment", str(sw), "--get", "modality"],
                       cwd=CB, capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "filtered"
    p = subprocess.run([sys.executable, "-m", "bench.experiment", str(tmp_path / "nope.yaml"), "--get",
                        "modality"], cwd=CB, capture_output=True, text=True)
    assert p.returncode == 1 and p.stdout == ""


def _sweep(tmp_path, systems, grid="{io.files_in_flight: [2, 4, 8]}"):
    p = tmp_path / "s.yaml"
    p.write_text(f"name: s\nbase: {CB}/tests/fixtures/experiments/sparse/fineweb.yaml\n"
                 f"systems:\n  cuvs: {systems}\n"
                 f"sweep:\n  - system: cuvs\n    grid: {grid}\n"
                 "subset: {files: 8}\n")
    return str(p)


@pytest.mark.parametrize("knobs,want,not_want", [
    # p_io_prefetch.py / io_prefetch.yaml
    ("prefetch: 2", ["partly shadowed", "--prefetch is fixed at 2", "only --workers would vary",
                     "set both"], ["all run the same value"]),
    ("workers: 3", ["partly shadowed", "--workers is fixed at 3", "only --prefetch would vary"],
     ["all run the same value"]),
    ("prefetch: 2, workers: 3", ["shadowed by", "knob prefetch=2", "knob workers=3",
                                 "all run the same value"], ["partly"]),
])
def test_p_io_prefetch_the_refusal_says_how_much_is_shadowed(tmp_path, knobs, want, not_want):
    from bench import experiment as E
    with pytest.raises(E.ExperimentError) as ei:
        E.load_sweep(_sweep(tmp_path, "{system: cuvs, preset: stock, " + knobs + "}"))
    msg = str(ei.value)
    for w in want:
        assert w in msg, msg
    for w in not_want:
        assert w not in msg, msg


def test_a_grid_swept_flag_half_shadows_too(tmp_path):
    from bench import experiment as E
    with pytest.raises(E.ExperimentError, match="partly shadowed .*only --prefetch would vary"):
        E.load_sweep(_sweep(tmp_path, "{system: cuvs, preset: stock}",
                            "{io.files_in_flight: [2, 8], workers: [2, 4]}"))


def test_an_unpinned_files_in_flight_sweep_prepares(tmp_path):
    from bench import experiment as E
    _, v, _ = E.load_sweep(_sweep(tmp_path, "{system: cuvs, preset: stock}"))
    assert len(v) == 3


@pytest.mark.parametrize("key", ["oracle_queries=500", "gt=x.npz", "max_score_ulps=8",
                                 "rescore_max_gib=100", "groups={a: b}", "copies_files=4",
                                 "verify_files=4", "check_repeats=2"])
def test_the_old_checks_keys_are_refused(key):
    """the checks before the 2026-11-26 redesign read these; an experiment that still sets one
    is refused, not silently run without it."""
    with pytest.raises(E.ExperimentError, match="checks: unknown key"):
        _exp("dense_coyo", [f"checks.{key}"])


def test_checks_keep_exact_scan_and_expect_inexact():
    e = _exp("dense_coyo", ["checks.exact_scan=true", "checks.expect_inexact=[cpu]"])
    assert e["checks"] == {"exact_scan": True, "expect_inexact": ["cpu"]}
    with pytest.raises(E.ExperimentError, match="checks.exact_scan"):
        _exp("dense_coyo", ["checks.exact_scan=3"])


@pytest.mark.parametrize("v,ok", [("1", True), ("1000", True), ("all", True), ("0", False),
                                  ("-3", False), ("true", False), ("some", False), ("1.5", False)])
def test_checks_queries_is_a_positive_integer_or_all(v, ok):
    if ok:
        assert _exp("dense_coyo", [f"checks.queries={v}"])["checks"]["queries"] in (1, 1000, "all")
    else:
        with pytest.raises(E.ExperimentError, match="checks.queries"):
            _exp("dense_coyo", [f"checks.queries={v}"])


def test_the_pylate_modes_sweep_expects_only_the_zero_padded_variants_inexact():
    """rerank-released (zero-padded, known inexact) is excused; ownpad fixes the padding (exact)
    and scores-batched are judged like any system."""
    from bench.verify import check as V
    # the fixture copy of experiments/sweeps/mv_pylatemodes.yaml
    e, variants, _ = E.load_sweep(os.path.join(FIX, "sweeps", "mv_pylatemodes.yaml"))
    got = {v["variant"]: V.expect_inexact(e, v["variant"]) for v in variants}
    want = lambda n: "pylate_mode-rerank-released-pylate" in n  # noqa: E731
    assert got and all(x == want(n) for n, x in got.items()), got
    assert sum(got.values()) == 2


def test_a_subset_runs_checks_read_only_its_files():
    """the legs of a subset run read the first N files: the checks list, map and rescore those."""
    from bench.verify import load
    e = _exp("dense_pes2o", ["subset.files=32"])
    assert load.search_args(e, e["searches"][0]).max_files == 32
    e = _exp("dense_pes2o")
    assert load.search_args(e, e["searches"][0]).max_files is None


def test_corpus_index_with_max_files_is_the_first_files_by_path(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from bench.verify import load
    for name, n in (("b.parquet", 2), ("a.parquet", 3), ("c.parquet", 4)):
        pq.write_table(pa.table({"v": list(range(n))}), tmp_path / name)
    keys, rows, offsets, _ = load.corpus_index(str(tmp_path), need_ids=False, max_files=2)
    assert [os.path.basename(k) for k in keys] == ["a.parquet", "b.parquet"] and rows.tolist() == [3, 2]
    fs, paths = load.corpus_paths(str(tmp_path), 2, max_files=2)
    assert [os.path.basename(p) for p in paths] == ["a.parquet", "b.parquet"]


def test_a_sweep_adds_no_checks_keys():
    """the old pairs check grouped a sweep's variants (checks.groups); the checks judge each
    system on its own, so a sweep's checks are its base's."""
    e, variants, _ = E.load_sweep(os.path.join(FIX, "sweeps", "dense_coyo_io.yaml"))
    assert "groups" not in e["checks"]


def test_the_checks_list_the_corpus_as_the_harness_legs_do():
    """corpus.recursive false (Pes2o: flat): the checks list only the root's own files, as the
    harness legs without --corpus-recursive do; recursive true lists every level."""
    from bench.verify import load
    e = _exp("dense_pes2o")
    assert load.search_args(e, e["searches"][0]).recursive is False
    e = _exp("dense_coyo")
    assert load.search_args(e, e["searches"][0]).recursive is True


def test_a_window_per_reader_sweep_reaches_harness_systems_only(tmp_path):
    """io.window_per_reader is a sweepable io key; the prefetch knob shadows it, and nova-bf
    never takes it"""
    _, v, _ = E.load_sweep(_sweep(tmp_path, "{system: cuvs, preset: stock}",
                                  "{io.window_per_reader: [1, 2]}"))
    assert [x["setting"] for x in v] == [{"io.window_per_reader": 1}, {"io.window_per_reader": 2}]
    with pytest.raises(E.ExperimentError, match="shadowed by .*knob prefetch=2"):
        E.load_sweep(_sweep(tmp_path, "{system: cuvs, preset: stock, prefetch: 2}",
                            "{io.window_per_reader: [1, 2]}"))


def test_a_read_ahead_sweep_sets_each_variants_leg_env(tmp_path):
    """io.read_ahead is a sweepable io key (bare on / off normalised); a bad value is refused"""
    e, v, _ = E.load_sweep(_sweep(tmp_path, "{system: cuvs, preset: stock}",
                                  "{io.read_ahead: [on, off, auto]}"))
    assert [x["setting"] for x in v] == [{"io.read_ahead": s} for s in ("on", "off", "auto")]
    assert e["systems"]["cuvs-io.read_ahead-on"]["io"] == {"read_ahead": "on"}
    with pytest.raises(E.ExperimentError, match="io.read_ahead"):
        E.load_sweep(_sweep(tmp_path, "{system: cuvs, preset: stock}", "{io.read_ahead: [maybe]}"))


def test_a_mode_sweep_drops_inherited_knobs_its_mode_refuses():
    # a base SPARe line with batched-only knobs; released variants must not inherit them, a
    # batched variant keeps them, and a grid that sets a refused knob itself is left as given
    raw = {"systems": {"spare": {"system": "spare", "preset": "batched_dot", "spare_max_mib": 4096,
                                 "spare_topk_layout": "strided", "no_spare_events": True}},
           "sweep": {"system": "spare", "grid": {"spare_mode": ["dot", "iterative", "dot-released"]}}}
    exp, _ = E.sweep_variants(raw, "x.yaml")
    s = exp["systems"]
    assert {k: s["spare-spare_mode-dot"].get(k) for k in ("spare_max_mib", "spare_topk_layout",
            "no_spare_events")} == {"spare_max_mib": 4096, "spare_topk_layout": "strided",
                                    "no_spare_events": True}
    assert "spare_topk_layout" not in s["spare-spare_mode-iterative"]
    assert s["spare-spare_mode-iterative"]["spare_max_mib"] == 4096
    rel = s["spare-spare_mode-dot-released"]
    assert not {"spare_max_mib", "spare_topk_layout", "no_spare_events"} & set(rel)
    # the mode from the base's preset when the grid does not set it
    raw2 = {"systems": {"spare": {"system": "spare", "preset": "released_dot", "spare_max_mib": 4096}},
            "sweep": {"system": "spare", "grid": {"sparse_project": ["off"]}}}
    assert "spare_max_mib" not in E.sweep_variants(raw2, "x.yaml")[0]["systems"]["spare-sparse_project-off"]
    # a grid-set refused knob is kept (the harness refuses it at leg time)
    raw3 = {"systems": {"spare": {"system": "spare", "preset": "released_dot"}},
            "sweep": {"system": "spare", "grid": {"spare_max_mib": [1024]}}}
    assert E.sweep_variants(raw3, "x.yaml")[0]["systems"]["spare-spare_max_mib-1024"]["spare_max_mib"] == 1024


# ---------------------------------------------------------------------------------------------
# per-search overrides: each system runs each search at its own best measured setting
# ---------------------------------------------------------------------------------------------
def _structured(**systems_over):
    """filtered_structured's raw experiment with its io filled in and some systems changed."""
    path = E.path_of("filtered_structured")
    raw = E.load_raw(path)
    raw["io"] = {**raw["io"], "files_in_flight": 4, "gets": 512, "part_mib": 16}
    here = os.path.dirname(path)
    for k, v in systems_over.items():
        if isinstance(v, dict) and isinstance(v.get("config"), str):
            v = {**v, "config": os.path.normpath(os.path.join(here, v["config"]))}
        raw["systems"][k] = v
    return raw, path


def test_a_per_search_override_reaches_only_that_searchs_legs(tmp_path):
    """io and filter_threads of one search: the harness flags, the recorded knobs and
    chosen_from of that search's legs; the other search keeps the system's own; nova-bf's io
    reaches its ${NOVABF_*} env"""
    from bench import leg as L
    raw, path = _structured(
        cuvs_bitmap={"system": "cuvs", "filter_mode": "bitmap", "filter_threads": 3,
                     "chosen_from": "tune/x/shared",
                     "per_search": {"structured_per_query": {
                         "io": {"files_in_flight": 8, "gets": 1024}, "filter_threads": 2,
                         "chosen_from": "tune/x/a"}}},
        novabf={"system": "novabf", "config": "../novabf/fineweb_filtered_k1000.yaml",
                "per_search": {"structured_fixed": {"io": {"files_in_flight": 6,
                                                          "part_mib": 8}}}})
    e = E.finish(raw, path)
    pq_ = L.plan(e, "structured_per_query", "cuvs_bitmap", 1, str(tmp_path))
    fx = L.plan(e, "structured_fixed", "cuvs_bitmap", 1, str(tmp_path))

    def flag(spec, f):
        return spec["argv"][spec["argv"].index(f) + 1]
    assert (flag(pq_, "--workers"), flag(pq_, "--prefetch"), flag(pq_, "--range-concurrency"),
            flag(pq_, "--filter-threads")) == ("8", "8", "1024", "2")
    assert (flag(fx, "--workers"), flag(fx, "--range-concurrency"),
            flag(fx, "--filter-threads")) == ("4", "512", "3")
    assert pq_["knobs"]["filter_threads"] == 2 and pq_["chosen_from"] == "tune/x/a"
    assert fx["knobs"]["filter_threads"] == 3 and fx["chosen_from"] == "tune/x/shared"
    nb = L.plan(e, "structured_fixed", "novabf", 1, str(tmp_path))
    assert (nb["env_add"]["NOVABF_IO_WORKERS"], nb["env_add"]["NOVABF_RUST_FETCH_CONC"],
            nb["env_add"]["NOVABF_RUST_FETCH_PART_MIB"]) == ("6", "512", "8")
    nb2 = L.plan(e, "structured_per_query", "novabf", 1, str(tmp_path))
    assert nb2["env_add"]["NOVABF_IO_WORKERS"] == "4"
    # the summary's knobs column is per search too
    from bench.report import summary
    assert summary._search_knobs(e, "cuvs_bitmap", "structured_per_query")["filter_threads"] == 2
    assert summary._search_knobs(e, "cuvs_bitmap", "structured_fixed")["filter_threads"] == 3
    # and so is its io column: the io each search's legs ran with
    io_pq = summary._search_io(e, "cuvs_bitmap", "structured_per_query")
    io_fx = summary._search_io(e, "cuvs_bitmap", "structured_fixed")
    assert (io_pq["files_in_flight"], io_pq["gets"], io_pq["part_mib"]) == (8, 1024, 16)
    assert (io_fx["files_in_flight"], io_fx["gets"]) == (4, 512)
    assert summary._search_io(e, "novabf", "structured_fixed")["part_mib"] == 8
    assert "io" in summary.COLS


def test_the_summary_io_column_shows_what_each_leg_used(tmp_path):
    """nova-bf: only the io keys that reach it (no window_per_reader); a harness knob that
    pins a flag in the io value's place: the knob's value"""
    from bench.report import summary
    raw, path = _structured(
        cuvs_gather={"system": "cuvs", "filter_mode": "gather", "prefetch": 3},
        novabf={"system": "novabf", "config": NB_CFG})
    raw["io"]["window_per_reader"] = 2
    e = E.finish(raw, path)
    nb = summary._search_io(e, "novabf", "structured_fixed")
    assert "window_per_reader" not in nb and nb["files_in_flight"] == 4
    g = summary._search_io(e, "cuvs_gather", "structured_fixed")
    # --prefetch is the knob's; --workers still takes files_in_flight; the window is moot
    assert g["prefetch (knob)"] == 3 and g["files_in_flight"] == 4
    assert "window_per_reader" not in g
    assert summary._search_io(e, "cuvs_bitmap", "structured_fixed")["window_per_reader"] == 2


NB_CFG = "../novabf/fineweb_filtered_k1000.yaml"


@pytest.mark.parametrize("entry,msg", [
    ({"system": "cuvs", "filter_mode": "bitmap",
      "per_search": {"nope": {"filter_threads": 2}}}, "no search named 'nope'"),
    ({"system": "cuvs", "filter_mode": "bitmap",
      "per_search": {"structured_per_query": {"workers": 2}}}, r"unknown key\(s\) \['workers'\]"),
    ({"system": "cuvs", "filter_mode": "bitmap",
      "per_search": {"structured_per_query": {}}}, "non-empty mapping"),
    ({"system": "cuvs", "filter_mode": "bitmap",
      "per_search": {"structured_per_query": {"io": {"prefetch": 2}}}},
     "per_search.structured_per_query.io"),
    ({"system": "cuvs", "filter_mode": "bitmap", "workers": 4,
      "per_search": {"structured_per_query": {"io": {"files_in_flight": 8}}}}, "shadowed by"),
    ({"system": "novabf", "config": NB_CFG,
      "per_search": {"structured_fixed": {"filter_threads": 2}}}, "does no filter work"),
    ({"system": "novabf", "config": NB_CFG,
      "per_search": {"structured_fixed": {"io": {"read_mode": "native"}}}},
     "does not reach nova-bf"),
    ({"system": "novabf", "config": NB_CFG,
      "per_search": {"structured_fixed": {"io": {"window_per_reader": 2}}}},
     "harness systems only"),
])
def test_per_search_overrides_are_refused_where_they_do_not_apply(entry, msg):
    name = "cuvs_bitmap" if entry["system"] == "cuvs" else "novabf"
    raw, path = _structured(**{name: entry})
    with pytest.raises(E.ExperimentError, match=msg):
        E.finish(raw, path)


def test_a_per_search_override_for_a_search_the_system_skips_is_refused():
    raw, path = _structured(faiss_gather={"system": "faiss", "filter_mode": "gather",
                                          "per_search": {"structured_per_query":
                                                         {"filter_threads": 2}}})
    with pytest.raises(E.ExperimentError, match="does not run in search 'structured_per_query'"):
        E.finish(raw, path)


def test_filter_threads_per_search_is_for_filtered_experiments_only():
    with pytest.raises(E.ExperimentError, match="no knob 'filter_threads'|filtered experiment"):
        _v(systems={"cpu": {"system": "cpu", "per_search": {"x": {"filter_threads": 2}}}},
           search_name="x")


def test_per_search_io_covers_an_io_todo_only_when_every_leg_has_it():
    e = {"io": {"files_in_flight": "TODO", "gets": 4, "part_mib": 1},
         "searches": [{"name": "s1", "systems": ["a", "b"]}, {"name": "s2", "systems": ["a"]}],
         "systems": {"a": {"per_search": {"s1": {"io": {"files_in_flight": 2}},
                                          "s2": {"io": {"files_in_flight": 3}}}},
                     "b": {"io": {"files_in_flight": 4}}}}
    assert E.placeholders(e) == []
    del e["systems"]["a"]["per_search"]["s2"]
    assert E.placeholders(e) == ["io.files_in_flight = 'TODO'"]


def test_a_sweep_refuses_a_grid_a_per_search_override_shadows(tmp_path):
    """a grid over a key a system sets per search would sweep nothing in that search; a
    variant restricted to some searches keeps only their overrides"""
    import yaml
    raw, path = _structured(cuvs_bitmap={
        "system": "cuvs", "filter_mode": "bitmap",
        "per_search": {"structured_per_query": {"io": {"files_in_flight": 8},
                                                "filter_threads": 2}}})
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump({k: v for k, v in raw.items() if not k.startswith("_")}))
    sw = tmp_path / "sw.yaml"
    for grid, msg in (("{io.files_in_flight: [2, 4]}", "per_search io.files_in_flight"),
                      ("{filter_threads: [1, 2]}", "per_search filter_threads")):
        sw.write_text(f"name: sw\nbase: {base}\nsweep:\n  - system: cuvs_bitmap\n"
                      f"    grid: {grid}\n")
        with pytest.raises(E.ExperimentError, match=msg):
            E.load_sweep(str(sw))
    sw.write_text(f"name: sw\nbase: {base}\nsweep:\n  - system: cuvs_bitmap\n"
                  "    searches: [structured_fixed]\n    grid: {io.gets: [256, 512]}\n"
                  "  - system: novabf\n")
    e, v, _ = E.load_sweep(str(sw))
    assert all("per_search" not in e["systems"][x["variant"]] for x in v)
    # ... and the base's full overrides go with each variant (bench sweep --pick prints them)
    assert all(x["base_per_search"]["structured_per_query"]["filter_threads"] == 2
               for x in v if x["base_system"] == "cuvs_bitmap")
    # a restricted entry may sweep a key the base sets only in searches it does not run in
    for grid in ("{io.files_in_flight: [2, 4]}", "{filter_threads: [1, 2]}"):
        sw.write_text(f"name: sw\nbase: {base}\nsweep:\n  - system: cuvs_bitmap\n"
                      f"    searches: [structured_fixed]\n    grid: {grid}\n"
                      "  - system: novabf\n")
        e, v, _ = E.load_sweep(str(sw))
        assert len([x for x in v if x["base_system"] == "cuvs_bitmap"]) == 2
    sw.write_text(f"name: sw\nbase: {base}\nsweep:\n  - system: cuvs_bitmap\n"
                  "    grid: {io.gets: [256, 512]}\n")
    e, v, _ = E.load_sweep(str(sw))
    assert all(e["systems"][x["variant"]]["per_search"]["structured_per_query"]["filter_threads"]
               == 2 for x in v)
