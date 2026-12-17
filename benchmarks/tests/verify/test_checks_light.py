"""bench/verify/light.py: the light check (checks.mode: light), the systems' reported scores
judged against each other with no corpus read.

The inputs are the shared `bench run --dev` fixture runs (helpers.fixture_runs): dense, sparse
and multivector hold two systems (cpu, novabf); filtered's filtered_text search holds three
(novabf, masked_bitmap, masked_files). Each test plants one mistake in a copy of a run: the
query is disputed for every system that disagrees with the broken one, and the honest systems
still agree with each other.
"""

import json
import os

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("nova_bf")

from bench import experiment as E  # noqa: E402
from bench import runner  # noqa: E402
from bench.report import summary as SUM  # noqa: E402
from bench.verify import check as V  # noqa: E402
from bench.verify import exact as X  # noqa: E402
from bench.verify import light as LT  # noqa: E402
from bench.verify import load as L  # noqa: E402
from helpers.check_runs import _nb_rewrite, _npz_rewrite, _uuid, copy_run  # noqa: E402
from helpers.check_runs import runs  # noqa: F401,E402 (fixture)

pytestmark = pytest.mark.slow

SEARCH = {"dense": "dense", "sparse": "sparse", "multivector": "multivector",
          "filtered": "filtered_text"}


def exp_of(d, **checks):
    exp = json.load(open(os.path.join(d, "experiment.json")))
    exp.setdefault("checks", {}).update(checks)
    return exp


def light(d, tmp_path, **checks):
    return V.run(d, exp_of(d, **checks), mode="light", cache_dir=str(tmp_path / "cache"))


def sysv(doc, search, nm):
    return doc["searches"][search]["systems"][nm]


def corpus_rows(d):
    exp = exp_of(d)
    return L.corpus_index(L.abs_path(exp["corpus"]["path"]), need_ids=False)


def first_npz(d, search, system):
    return np.load(os.path.join(d, "legs", f"{search}__{system}__r1.topk.npz"))


def outside_row(I, q):
    """A real row no list of query ``q`` holds (another query's top row)."""
    have = set(I[q].tolist())
    return next(int(g) for g in I[:, 0] if int(g) not in have and g >= 0)


def full_query(d, search, system, skip=0):
    """A query whose list is full in ``system``'s saved top-k (the ``skip``-th such query)."""
    I = first_npz(d, search, system)["I"]
    return int(np.flatnonzero((I >= 0).all(axis=1))[skip])


# ---------------------------------------------------------------------------------------------
# clean runs pass; the histogram is filled; nothing is read from the corpus
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", ["dense", "filtered", "sparse", "multivector"])
def test_the_fixture_runs_pass_the_light_check(runs, shape, tmp_path):
    doc = light(runs[shape], tmp_path)
    assert doc["ok"], doc["problems"]
    assert doc["rule"]["check"] == "light"
    for s, v in doc["searches"].items():
        assert v["check"] == "light" and all(x["ok"] for x in v["systems"].values())
        ag = v["agreement"]
        assert ag["pairs"] and all(p["queries_disagree"] == 0 for p in ag["pairs"])
        for x in v["systems"].values():
            h = x["ulp_gaps"]
            assert set(h) == {f"<={e}" for e in V.ULP_EDGES} | {f">{V.ULP_EDGES[-1]}", "max"}
            assert sum(c for key, c in h.items() if key != "max") > 0       # filled
            assert np.isfinite(x["max_abs_gap"]) and x["max_abs_gap"] >= 0


@pytest.mark.parametrize("shape", ["dense", "filtered", "sparse", "multivector"])
def test_the_light_check_reads_no_corpus_data(runs, shape, tmp_path, monkeypatch):
    """No float64 scoring, no reference, no filter, no corpus column: any such call raises. The
    corpus listing and footers (row counts) are the only corpus access, for nova-bf's uuids."""
    def boom(*a, **k):
        raise AssertionError("the light check touched the corpus / float64 path")
    for mod, name in ((X, "score_pairs"), (X, "build_reference"), (X, "Filter"), (X, "Corpus"),
                      (L, "filter_setup"), (L, "dense_queries"), (L, "ragged_queries"),
                      (L, "uuid_table"), (L, "cached_uuid_table")):
        monkeypatch.setattr(mod, name, boom)
    root = L.abs_path(exp_of(runs[shape])["corpus"]["path"])
    real_read = pq.read_table

    def read(path, *a, **k):
        if str(path).startswith(root):
            raise AssertionError(f"corpus data read: {path}")
        return real_read(path, *a, **k)
    monkeypatch.setattr(pq, "read_table", read)
    doc = light(runs[shape], tmp_path)
    assert doc["ok"], doc["problems"]


def test_harness_only_reads_no_corpus_at_all(runs, tmp_path, monkeypatch):
    """Without nova-bf the corpus size comes from the harness legs' own counters."""
    d = runs["filtered"]
    exp = exp_of(d)
    exp["searches"] = [dict(s, systems=[x for x in s["systems"] if x != "novabf"])
                       for s in exp["searches"] if s["name"] == "filtered_text"]
    rows = int(corpus_rows(d)[2][-1])
    monkeypatch.setattr(L, "corpus_index", lambda *a, **k: (_ for _ in ()).throw(AssertionError("footers")))
    doc = V.run(d, exp, mode="light", cache_dir=str(tmp_path / "c"))
    v = doc["searches"]["filtered_text"]
    assert all(x["ok"] for x in v["systems"].values()), doc["problems"]
    assert not v["agreement"]["corpus_footers_read"] and v["rows"] == rows


def test_row_uuids_are_nova_bf_ids(runs):
    keys, rows, offsets, _ = corpus_rows(runs["dense"])
    g = np.array([0, 1, int(offsets[1]), int(offsets[-1]) - 1])
    assert LT.row_uuids(keys, offsets, g).to_pylist() == [
        _uuid(keys[int(np.searchsorted(offsets, x, side="right") - 1)],
              int(x - offsets[int(np.searchsorted(offsets, x, side="right") - 1)])) for x in g]


# ---------------------------------------------------------------------------------------------
# planted mistakes
# ---------------------------------------------------------------------------------------------
def drop_top(q):
    """Row 0 of query q removed, the list moved up, a row no system returned appended with a
    plausible score just under the old last one."""
    def fn(I, D):
        new = outside_row(I, q)
        I[q, :-1], D[q, :-1] = I[q, 1:].copy(), D[q, 1:].copy()
        I[q, -1], D[q, -1] = new, D[q, -2] - np.float32(1e-6)
        return I, D
    return fn


def _disputed_by(doc, search, bad, honest, nq=1):
    """``bad`` and every honest system fail exactly ``nq`` disputed queries, each honest one
    disagreeing only with ``bad``."""
    assert not sysv(doc, search, bad)["ok"] and sysv(doc, search, bad)["queries_failed"] == nq
    for h in honest:
        v = sysv(doc, search, h)
        assert not v["ok"] and v["queries_failed"] == nq, (h, v)
        assert v["disagrees_with"][bad] == nq
        assert all(v["disagrees_with"][o] == 0 for o in honest if o != h), (h, v["disagrees_with"])


def test_a_dropped_top_row_disputes_the_query(runs, tmp_path):
    d = copy_run(runs["filtered"], tmp_path / "run")
    q = full_query(d, "filtered_text", "masked_bitmap")
    _npz_rewrite(d, "filtered_text", "masked_bitmap", drop_top(q))
    doc = light(d, tmp_path)
    assert not doc["ok"]
    assert sysv(doc, "filtered_text", "masked_bitmap")["examples"][0]["query"] == q
    _disputed_by(doc, "filtered_text", "masked_bitmap", ["novabf", "masked_files"])


def test_a_two_system_disagreement_flags_both(runs, tmp_path):
    d = copy_run(runs["dense"], tmp_path / "run")
    _npz_rewrite(d, "dense", "cpu", drop_top(4))
    doc = light(d, tmp_path)
    for nm in ("cpu", "novabf"):
        v = sysv(doc, "dense", nm)
        assert not v["ok"] and v["queries_failed"] == 1
        assert "either side may be wrong" in v["fails"][0] and v["examples"]


def test_a_swapped_row_fails(runs, tmp_path):
    """One mid-list row replaced by a row no other system returned, keeping its score."""
    d = copy_run(runs["filtered"], tmp_path / "run")
    q = full_query(d, "filtered_text", "masked_files", 1)

    def fn(I, D):
        I[q, 2] = outside_row(I, q)
        return I, D
    _npz_rewrite(d, "filtered_text", "masked_files", fn)
    doc = light(d, tmp_path)
    _disputed_by(doc, "filtered_text", "masked_files", ["novabf", "masked_bitmap"])


@pytest.mark.parametrize("step,fails", [(1e-3, True), (0.4, False)])
def test_a_reported_score_is_judged_against_the_allowance(runs, tmp_path, step, fails):
    """A common row's score moved by 1e-3 (far outside 2 eps) fails; by 0.4 eps passes."""
    d = copy_run(runs["dense"], tmp_path / "run")
    eps = light(d, tmp_path)["searches"]["dense"]["agreement"]["tolerance"]["eps_max"]
    delta = step if fails else step * eps

    def fn(I, D):
        D[2, 3] = D[2, 3] + np.float32(delta)
        return I, D
    _npz_rewrite(d, "dense", "cpu", fn)
    doc = light(d, tmp_path)
    assert sysv(doc, "dense", "cpu")["ok"] is (not fails), doc["problems"]
    if fails:
        assert sysv(doc, "dense", "cpu")["examples"][0]["rule"].startswith("a row both returned")


def test_a_planted_score_shift_lands_in_its_ulp_bucket(runs, tmp_path):
    """A common row's score moved by 48 float32 ULPs of the query's top score (well inside the
    dense cosine allowance, so it passes) shows in the (32, 64] bucket and in max_abs_gap."""
    d = copy_run(runs["dense"], tmp_path / "run")
    before = sysv(light(d, tmp_path), "dense", "cpu")
    assert before["ulp_gaps"]["<=64"] == 0 and before["ulp_gaps"]["max"] < 16
    z = first_npz(d, "dense", "cpu")
    nb = pq.read_table(L.novabf_result(json.load(open(os.path.join(d, "legs", "dense__novabf__r1.json"))),
                                       {"name": "dense"}), columns=["hit_scores"])
    top = max(np.abs(z["D"][6]).max(), np.abs(np.asarray(nb.column("hit_scores")[6].as_py())).max())
    shift = 48 * float(np.spacing(np.float32(top)))

    def fn(I, D):
        D[6, 1] = np.float32(np.float64(D[6, 1]) + shift)
        return I, D
    _npz_rewrite(d, "dense", "cpu", fn)
    doc = light(d, tmp_path)
    v = sysv(doc, "dense", "cpu")
    assert v["ok"], doc["problems"]
    assert v["ulp_gaps"]["<=64"] == 1 and 32 < v["ulp_gaps"]["max"] <= 64
    assert v["max_abs_gap"] >= 0.9 * shift
    assert doc["searches"]["dense"]["agreement"]["ulp_gaps"]["<=64"] == 1


def test_a_duplicate_id_is_a_list_defect(runs, tmp_path):
    d = copy_run(runs["dense"], tmp_path / "run")

    def fn(I, D):
        I[5, 1] = I[5, 0]
        return I, D
    _npz_rewrite(d, "dense", "cpu", fn)
    v = sysv(light(d, tmp_path), "dense", "cpu")
    assert not v["ok"] and v["defects"]["duplicate_ids"] == 1


def test_an_out_of_range_id_is_a_list_defect(runs, tmp_path):
    d = copy_run(runs["dense"], tmp_path / "run")
    rows = int(corpus_rows(d)[2][-1])

    def fn(I, D):
        I[5, 2] = rows + 5
        return I, D
    _npz_rewrite(d, "dense", "cpu", fn)
    v = sysv(light(d, tmp_path), "dense", "cpu")
    assert not v["ok"] and v["defects"]["out_of_range"] == 1


def test_a_short_list_fails_when_the_others_are_full(runs, tmp_path):
    d = copy_run(runs["filtered"], tmp_path / "run")
    q = full_query(d, "filtered_text", "masked_bitmap", 2)

    def fn(I, D):
        I[q, -1], D[q, -1] = -1, np.finfo(np.float32).min
        return I, D
    _npz_rewrite(d, "filtered_text", "masked_bitmap", fn)
    doc = light(d, tmp_path)
    assert any("short" in x["rule"] for x in sysv(doc, "filtered_text", "masked_bitmap")["examples"])
    _disputed_by(doc, "filtered_text", "masked_bitmap", ["novabf", "masked_files"])


def test_a_wrong_file_offset_fails(runs, tmp_path):
    """Every id of the second corpus file moved by that file's length (one file's offset wrong)."""
    d = copy_run(runs["dense"], tmp_path / "run")
    _, rows, offsets, _ = corpus_rows(d)
    assert len(rows) >= 3

    def fn(I, D):
        inside = (I >= offsets[1]) & (I < offsets[2])
        return np.where(inside, I + rows[1], I), D
    _npz_rewrite(d, "dense", "cpu", fn)
    doc = light(d, tmp_path)
    assert not sysv(doc, "dense", "cpu")["ok"] and sysv(doc, "dense", "cpu")["queries_failed"] > 10


def test_a_nova_bf_row_no_harness_returned_is_compared_by_uuid(runs, tmp_path):
    """nova-bf's top uuid replaced by the uuid of a real row neither list holds: the row gets
    an id of its own and its score beats cpu's last one, so the two disagree."""
    d = copy_run(runs["dense"], tmp_path / "run")
    keys, _, offsets, _ = corpus_rows(d)
    I = first_npz(d, "dense", "cpu")["I"]
    g = int(np.setdiff1d(np.arange(int(offsets[-1])), I.ravel())[0])   # in no cpu list
    f = int(np.searchsorted(offsets, g, side="right") - 1)
    u = _uuid(keys[f], int(g - offsets[f]))

    def nb(ids, sc):
        ids[8][0] = u
        return ids, sc
    _nb_rewrite(d, "dense", nb)
    v = sysv(light(d, tmp_path), "dense", "novabf")
    assert not v["ok"] and any(x.get("uuid") == u for x in v["examples"])


def test_expect_inexact_is_judged_but_never_fails(runs, tmp_path):
    d = copy_run(runs["dense"], tmp_path / "run")
    _npz_rewrite(d, "dense", "cpu", drop_top(4))
    doc = light(d, tmp_path, expect_inexact=["cpu"])
    v = sysv(doc, "dense", "cpu")
    assert doc["ok"], doc["problems"]
    assert not v["ok"] and v["expect_inexact"] and doc["warnings"]
    assert sysv(doc, "dense", "novabf")["ok"]     # an exact system is judged by exact ones only
    # ... and with no other exact system it was not checked: said so, not silently passed
    assert any("novabf: no other exact system" in w for w in doc["warnings"]), doc["warnings"]


def test_a_distance_metric_is_refused(runs, tmp_path):
    """The light rules read a higher score as better: l2 (a distance) is refused, not judged."""
    d = copy_run(runs["dense"], tmp_path / "run")
    exp = exp_of(d)
    exp["search"]["metric"] = "l2"
    doc = V.run(d, exp, mode="light", cache_dir=str(tmp_path / "cache"))
    assert not doc["ok"] and any("not a similarity" in p for p in doc["problems"]), doc["problems"]


def test_light_ulps_is_the_ip_allowance(runs, tmp_path):
    """multivector ip has no corpus-free bound: the allowance is light_ulps ULPs, and a tiny one
    fails the honest fixture (its scores differ by a few ULPs)."""
    d = runs["multivector"]
    v = light(d, tmp_path)["searches"]["multivector"]
    assert v["agreement"]["tolerance"]["kind"] == "ulps"
    assert v["agreement"]["tolerance"]["ulps"] == LT.ULPS_DEFAULT
    assert v["systems"]["cpu"]["ulp_gaps"]["max"] > 0.5
    assert not light(d, tmp_path, light_ulps=0.01)["ok"]


def test_multivector_cosine_uses_the_token_count_bound(runs, tmp_path):
    d = runs["multivector"]
    exp = exp_of(d)
    exp["search"]["metric"] = "cosine"   # only the allowance reads it in the light check
    doc = V.run(d, exp, mode="light", cache_dir=str(tmp_path / "c"))
    tol = doc["searches"]["multivector"]["agreement"]["tolerance"]
    assert tol["kind"] == "float32 bound" and "gamma(T)" in tol["formula"]


# ---------------------------------------------------------------------------------------------
# wiring
# ---------------------------------------------------------------------------------------------
def test_check_mode():
    assert V.check_mode({}) == "light" == V.MODE_DEFAULT
    assert V.check_mode({"checks": {"exact_scan": True}}) == "exhaustive"
    assert V.check_mode({"checks": {"mode": "disputed"}}) == "disputed"
    assert V.check_mode({"checks": {"mode": "exhaustive", "exact_scan": True}}) == "exhaustive"
    assert V.check_mode({"checks": {"mode": "light"}}, exact_scan=True) == "exhaustive"
    assert V.check_mode({}, exact_scan=False) == "disputed"
    assert V.check_mode({"checks": {"exact_scan": True}}, mode="light") == "light"
    with pytest.raises(V.CheckError):
        V.check_mode({"checks": {"mode": "light", "exact_scan": True}})
    with pytest.raises(V.CheckError):
        V.check_mode({"checks": {"mode": "fast"}})


def test_experiment_validates_the_mode():
    raw = E.load_raw(os.path.join(L.CB, "tests", "fixtures", "experiments", "dense.yaml"))
    e = E.finish(runner._set(raw, ["checks.mode=disputed", "checks.light_ulps=32"]), "x.yaml")
    assert e["checks"]["mode"] == "disputed" and e["checks"]["light_ulps"] == 32
    for bad in (["checks.mode=fast"], ["checks.mode=light", "checks.exact_scan=true"],
                ["checks.light_ulps=0"], ["checks.light_ulps=true"]):
        with pytest.raises(E.ExperimentError, match="checks"):
            E.finish(runner._set(raw, bad), "x.yaml")


def test_bench_verify_mode_flags(runs, tmp_path, capsys):
    d = copy_run(runs["sparse"], tmp_path / "run")
    assert V.main([d, "--mode", "light", "--cache", str(tmp_path / "c")]) == 0
    c = json.load(open(os.path.join(d, "checks.json")))
    assert c["rule"]["check"] == "light" and c["searches"]["sparse"]["check"] == "light"
    assert "light check" in capsys.readouterr().out
    assert V.main([d, "--exact-scan", "--cache", str(tmp_path / "c")]) == 0
    assert json.load(open(os.path.join(d, "checks.json")))["rule"]["check"] == "exhaustive"
    with pytest.raises(SystemExit):
        V.main([d, "--exact-scan", "--mode", "light"])
    # the summary shows the light check's numbers like the other modes'
    assert V.main([d, "--cache", str(tmp_path / "c")]) == 0          # the experiment's default
    lines = SUM.score_error_lines(d)
    assert lines and "(light check)" in lines[0] and "ulp gaps max" in lines[0] \
        and "max score difference" in lines[0]


# ---------------------------------------------------------------------------------------------
# the rules on small synthetic inputs fed straight to light.judge
# ---------------------------------------------------------------------------------------------
def _judge(systems, k=5, inexact=()):
    import types
    exp = {"search": {"k": k, "metric": "ip"}, "modality": "dense",
           "checks": {"expect_inexact": list(inexact)}}
    a = types.SimpleNamespace(metric="ip", modality="dense")
    n = len(next(iter(systems.values()))[0])
    inputs = {"n": n, "qn": None, "systems": systems, "mapped": {}, "rows": 1000, "extra_ids": {}}
    return LT.judge(exp, {"name": "s"}, (a, inputs), {})


def _lists(n=10, k=5):
    return ([list(range(q * 10, q * 10 + k)) for q in range(n)],
            [list(np.linspace(1.0, 0.5, k)) for q in range(n)])


def test_an_inexact_systems_huge_score_does_not_widen_the_exact_allowance():
    """Exact A and B disagree by 0.05 on query 3; an inexact C reporting 1e30 there must not make
    that disagreement pass (the ULP scale comes from the exact systems only)."""
    B = _lists()
    B[1][3][1] += 0.05
    C = _lists()
    C[1][3][4] = 1e30
    doc = _judge({"A": _lists(), "B": B, "C": C}, inexact=["C"])
    for nm in ("A", "B"):
        assert not doc["systems"][nm]["ok"] and doc["systems"][nm]["disagrees_with"]["B" if nm == "A" else "A"] == 1


def test_an_exact_systems_examples_come_only_from_exact_partners():
    """A is disputed with exact B on query 5; inexact C disagrees with A on queries 0..5: A's
    examples are its disagreements with B only."""
    B = _lists()
    B[1][5][0] = 0.9
    C = _lists()
    for q in range(6):
        C[1][q][0] = 0.7
    doc = _judge({"A": _lists(), "B": B, "C": C}, inexact=["C"])
    ex = doc["systems"]["A"]["examples"]
    assert ex and {e["other"] for e in ex} == {"B"} and {e["query"] for e in ex} == {5}


def test_a_lone_exact_system_is_marked_not_checked_and_the_sweep_table_says_so(tmp_path):
    """nova-bf with only an inexact partner: ok, but not_checked in its verdict, and
    runner.variant_checks reports it as a warning ("not checked: ..."), never a plain ok."""
    C = _lists()
    C[1][2][0] = 0.7
    doc = _judge({"A": _lists(), "C": C}, inexact=["C"])
    assert doc["systems"]["A"]["ok"] and doc["systems"]["A"]["not_checked"]
    (tmp_path / "checks.json").write_text(json.dumps({"ok": True, "problems": [],
                                                       "searches": {"s": {"systems": doc["systems"]}}}))
    out = runner.variant_checks(str(tmp_path), ["A"])
    assert out["A"][0] is True and out["A"][1].startswith("not checked: s: "), out


def test_a_list_out_of_score_order_fails():
    """A system whose list is reversed on one query (scores rising down the list) fails that
    query; honest near-ties within 2 eps do not."""
    B = _lists()
    B[0][4], B[1][4] = B[0][4][::-1], B[1][4][::-1]
    doc = _judge({"A": _lists(), "B": B, "C": _lists()})
    v = doc["systems"]["B"]
    assert not v["ok"] and v["out_of_order"] == 1 and any("out of score order" in f for f in v["fails"])
    tie = _lists()
    tie[1][2][1] = tie[1][2][0] * (1 + 1e-9)      # a hair above the score before it: a tie
    assert _judge({"A": _lists(), "B": tie})["systems"]["B"]["out_of_order"] == 0


def test_l2_is_refused_when_the_experiment_loads(tmp_path):
    import yaml
    from bench import experiment as E
    p = tmp_path / "e.yaml"
    p.write_text(yaml.safe_dump({"name": "x", "modality": "dense",
                                 "corpus": {"path": "/c", "column": "v"},
                                 "queries": {"path": "/q", "column": "v", "nq": 10},
                                 "search": {"k": 10, "metric": "l2"},
                                 "systems": {"cpu": {"system": "cpu"}}}))
    with pytest.raises(E.ExperimentError, match="search.metric"):
        E.load(str(p))


def test_a_search_with_one_system_marks_it_not_checked(tmp_path):
    """A system alone in its search (e.g. a sweep restricted to one variant) passed only because
    nothing could disagree: not_checked, and a warning in the sweep table, never a plain ok."""
    doc = _judge({"A": _lists()})
    assert doc["systems"]["A"]["ok"] and doc["systems"]["A"]["not_checked"]
    (tmp_path / "checks.json").write_text(json.dumps({"ok": True, "problems": [],
                                                       "searches": {"s": {"systems": doc["systems"]}}}))
    assert runner.variant_checks(str(tmp_path), ["A"])["A"][1].startswith("not checked: ")


def _fp16_doc():
    """B's scores rounded to float16: within the cosine-sized allowance it may pass, but more
    than PRECISION_SHARE of its gaps with every exact partner exceed PRECISION_ULPS: a warning
    on B only (A and C agree with each other), never a failure."""
    n, k = 50, 20
    rng = np.random.default_rng(3)
    ids = [list(range(q * 100, q * 100 + k)) for q in range(n)]
    sc = [sorted(rng.uniform(0.3, 0.6, k).astype(np.float32).tolist(), reverse=True) for _ in range(n)]
    fp16 = [[float(np.float16(x)) for x in row] for row in sc]
    import types
    exp = {"search": {"k": k, "metric": "ip"}, "modality": "dense",
           "checks": {"expect_inexact": [], "light_ulps": 1e6}}          # an allowance wide enough to pass
    a = types.SimpleNamespace(metric="ip", modality="dense")
    systems = {"A": ([list(r) for r in ids], [list(r) for r in sc]), "B": ([list(r) for r in ids], fp16),
               "C": ([list(r) for r in ids], [list(r) for r in sc])}
    doc = LT.judge(exp, {"name": "s"}, (a, {"n": n, "qn": None, "systems": systems, "mapped": {},
                                             "rows": 10 ** 6, "extra_ids": {}}), {})
    assert all(doc["systems"][x]["ok"] for x in "ABC")
    # warned per pair, both systems named: the pairs with B, never the honest pair A, C
    assert len(doc["systems"]["B"]["precision_warning"]) == 2
    assert len(doc["systems"]["A"]["precision_warning"]) == 1 == len(doc["systems"]["C"]["precision_warning"])
    ws = [w for w in doc["light_warnings"] if "reduced-precision" in w]
    assert sorted(w.split(":")[0] for w in ws) == ["A vs B", "B vs C"], ws
    return doc


def test_reduced_precision_scores_get_a_report_only_warning():
    _fp16_doc()


def test_the_precision_warning_reaches_the_sweep_table(tmp_path):
    doc = _fp16_doc()
    (tmp_path / "checks.json").write_text(json.dumps({"ok": True, "problems": [],
                                                       "searches": {"s": {"systems": doc["systems"]}}}))
    out = runner.variant_checks(str(tmp_path), ["A", "B", "C"])
    assert all(out[x][0] is True for x in "ABC")
    assert out["B"][1].startswith("precision: s: ") and "A vs B" in out["B"][1], out
