"""Two-pass scoring and filters (`twopass.filtered_allowed`).

A dense score group whose members ALL carry a filter (fixed or per-query)
scores in one pass by default; `NOVA_BF_TWOPASS_FILTERED=1` allows the
two-pass for it again. Groups with any unfiltered member keep the two-pass
either way.

WHAT THIS FILE PINS
-------------------
1. The plan (`_twopass_group_plan`): a fixed-only, per-query-only or
   fixed+per-query group gets no two-pass group by default and gets one with
   the knob; unfiltered groups and groups mixing filtered and unfiltered
   members keep it with the knob off.
2. The knob parses strictly and the run manifest records it.
3. End to end: a fixed-filter and a per-query filtered run each give the same
   results with the knob on (two-pass engaged) and off (two-pass never
   engaged); a mixed group engages it with the knob off.
4. The file skip: a compacted call agrees with the full group's plan (no
   two-pass on either side), so compaction is not refused to keep a
   two-pass, and the compacted run matches the uncompacted one.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nova_bf import compute as C
from nova_bf import file_skip as FS
from nova_bf import twopass
from nova_bf.config import Filter, FilterCondition, RangeFromQuery, SearchSpec

import test_file_skip as T

ENV = "NOVA_BF_TWOPASS_FILTERED"

PER_QUERY = Filter(must=[FilterCondition(field="num",
                                         range_from_query=RangeFromQuery(gte="lo"))])
FIXED = Filter(must=[FilterCondition(field="cat", match="a")])


@pytest.fixture
def cpu_twopass(monkeypatch):
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.delenv("NOVA_BF_NO_TWOPASS", raising=False)
    monkeypatch.delenv(ENV, raising=False)
    twopass.reset()
    yield
    twopass.reset()


def _plan(filters, metric="dot"):
    """`_twopass_group_plan` for one score group whose members read one Q and
    carry `filters`."""
    n = len(filters)
    Q = torch.randn(32, 16)
    qn = Q.norm(dim=1) if metric == "cosine" else None
    specs = [SimpleNamespace(filter=f) for f in filters]
    return C._twopass_group_plan({(metric, False): list(range(n))}, specs, [Q] * n,
                                 [qn] * n, [None] * n, "cpu", True)


FILTERED_ONLY = {"fixed": [FIXED], "fixed_x2": [FIXED, FIXED],
                 "per_query": [PER_QUERY], "per_query_x2": [PER_QUERY, PER_QUERY],
                 "fixed_and_per_query": [FIXED, PER_QUERY]}


@pytest.mark.parametrize("metric", ["dot", "cosine"])
@pytest.mark.parametrize("filters", list(FILTERED_ONLY.values()), ids=list(FILTERED_ONLY))
def test_a_filtered_only_group_scores_one_pass_unless_allowed(cpu_twopass, monkeypatch,
                                                               metric, filters):
    assert _plan(filters, metric) == {}
    monkeypatch.setenv(ENV, "1")
    assert _plan(filters, metric)


@pytest.mark.parametrize("filters", [[None], [None, None], [None, PER_QUERY],
                                     [None, FIXED], [None, FIXED, PER_QUERY],
                                     [Filter()], [Filter(), FIXED]],
                         ids=["unfiltered", "unfiltered_x2", "mixed_per_query",
                              "mixed_fixed", "mixed_all", "empty_filter",
                              "empty_filter_and_fixed"])
def test_groups_with_an_unfiltered_member_keep_the_two_pass(cpu_twopass, filters):
    assert _plan(filters)


def test_the_knob_parses_strictly(monkeypatch):
    for raw, want in (("1", True), ("true", True), ("ON", True), ("yes", True),
                      ("0", False), ("false", False), ("off", False), ("no", False),
                      ("", False)):
        monkeypatch.setenv(ENV, raw)
        assert twopass.filtered_allowed() is want, raw
    monkeypatch.delenv(ENV)
    assert twopass.filtered_allowed() is False
    monkeypatch.setenv(ENV, "maybe")
    with pytest.raises(ValueError, match=ENV):
        twopass.filtered_allowed()


def test_the_rule_is_logged_once_per_run(cpu_twopass, caplog):
    import logging

    def run():
        with caplog.at_level(logging.INFO, logger=twopass.logger.name):
            caplog.clear()
            for f in (PER_QUERY, FIXED, PER_QUERY):
                _plan([f])
        return [r for r in caplog.records if ENV in r.getMessage()]

    assert len(run()) == 1
    assert len(run()) == 0
    twopass.reset()
    assert len(run()) == 1


def _e2e(tmp_path, monkeypatch, data, tag, searches, *, allow, skip):
    """One CPU run with the two-pass forced to engage wherever it is planned;
    `allow` sets the knob and `skip` the file skip."""
    monkeypatch.setenv(ENV, "1" if allow else "0")
    twopass.reset()
    cdir, qpath, _ = data
    out, st = T._run(monkeypatch, T._cfg(cdir, qpath, tmp_path / tag, searches,
                                         dense_batch_size=32), skip)
    return out, st, twopass.stats()


@pytest.fixture
def e2e_data(tmp_path, monkeypatch):
    T._tp_cpu(monkeypatch)
    dim = 64
    cdir = T._corpus(tmp_path, rows=64, dim=dim)
    qpath = T._queries(tmp_path, n_q=48, dim=dim)
    return cdir, qpath, dim


@pytest.mark.parametrize("metric", ["dot", "cosine"])
@pytest.mark.parametrize("kind", ["per_query", "fixed"])
def test_filtered_results_match_with_and_without_the_two_pass(tmp_path, monkeypatch,
                                                              e2e_data, metric, kind):
    cdir, qpath, dim = e2e_data
    filt = T.FILTERS["must"] if kind == "per_query" else FIXED
    assert filt.is_per_query() == (kind == "per_query")
    searches = [SearchSpec(name="s", vector_type="dense", metric=metric, k=5,
                           filter=filt)]
    on, _, st_on = _e2e(tmp_path, monkeypatch, e2e_data, "on", searches,
                        allow=True, skip=False)
    off, _, st_off = _e2e(tmp_path, monkeypatch, e2e_data, "off", searches,
                          allow=False, skip=False)
    assert st_on["slices_twopass"] > 0, st_on
    assert st_off["slices_twopass"] == 0, st_off
    assert st_on["filtered"] is True and st_off["filtered"] is False
    T._compare(cdir, qpath, off, on, f"{kind}/{metric}", metric, dim=dim)


def test_the_manifest_records_the_rule(tmp_path, monkeypatch, e2e_data):
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=5,
                           filter=T.FILTERS["range"])]
    for allow in (False, True):
        tag = f"m{int(allow)}"
        _, _, st = _e2e(tmp_path, monkeypatch, e2e_data, tag, searches,
                        allow=allow, skip=False)
        assert (st["slices_twopass"] > 0) is allow, st
        (p,) = (tmp_path / tag).glob("_bf_manifest_*_compute.json")
        tp = json.loads(p.read_text())["params"]["kernels"]["twopass"]
        assert tp["filtered"] is allow


@pytest.mark.parametrize("kind", ["per_query", "fixed"])
def test_a_mixed_group_keeps_the_two_pass_end_to_end(tmp_path, monkeypatch, e2e_data,
                                                     kind):
    """An unfiltered member on the same score group keeps the group on the
    two-pass with the knob off."""
    filt = T.FILTERS["must"] if kind == "per_query" else FIXED
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=5,
                           filter=filt),
                SearchSpec(name="all", vector_type="dense", metric="dot", k=5)]
    _, _, st = _e2e(tmp_path, monkeypatch, e2e_data, "mixed", searches,
                    allow=False, skip=False)
    assert st["slices_twopass"] > 0, st


def test_a_compacted_call_agrees_with_the_full_groups_plan(monkeypatch):
    """Two whole-matrix per-query members with interleaved live rows: with the
    knob on the compaction is refused to keep the group's two-pass
    (`two_pass_kept`); with it off neither the full group nor the compacted
    call has two-pass groups, so the group compacts."""
    T._tp_cpu(monkeypatch)
    f1, f2 = T._num_filter("a"), T._num_filter("b")
    specs = [SearchSpec(name="x", vector_type="dense", metric="dot", k=4, filter=f1),
             SearchSpec(name="y", vector_type="dense", metric="dot", k=4, filter=f2)]
    n_q = 64
    live1 = np.zeros(n_q, bool)
    live1[0:20:2] = True
    live2 = np.zeros(n_q, bool)
    live2[1:20:2] = True
    args = T._compact_args(specs, n_q, [None, None], {f1: live1, f2: live2})

    FS.reset(True, 1.0)
    assert C._compact_group(*args) is None
    assert FS.usage()["groups_two_pass_kept"] == 1

    monkeypatch.setenv(ENV, "0")
    FS.reset(True, 1.0)
    cp = C._compact_group(*args)
    assert isinstance(cp, C._Compaction)
    assert cp.config.tp_keys == frozenset()
    groups = C._score_groups(cp.members, specs, [None, None])
    assert C._twopass_group_plan(groups, specs, cp.spec_Q, cp.spec_q_norms, cp.qsel,
                                 "cpu", True) == {}
    assert FS.usage()["groups_two_pass_kept"] == 0


def test_file_skip_compacts_a_per_query_group_and_matches(tmp_path, monkeypatch, e2e_data):
    """With the knob off the compacted run never engages the two-pass and
    gives the uncompacted run's results."""
    cdir, qpath, dim = e2e_data
    searches = [SearchSpec(name="s1", vector_type="dense", metric="dot", k=5,
                           filter=T.FILTERS["must"]),
                SearchSpec(name="s2", vector_type="dense", metric="dot", k=5,
                           filter=T.FILTERS["range"])]
    on, st, tp_on = _e2e(tmp_path, monkeypatch, e2e_data, "skip_on", searches,
                         allow=False, skip=True)
    off, _, tp_off = _e2e(tmp_path, monkeypatch, e2e_data, "skip_off", searches,
                          allow=False, skip=False)
    assert st["groups_compacted"] > 0 and st["groups_two_pass_kept"] == 0, st
    assert tp_on["slices_twopass"] == 0 and tp_off["slices_twopass"] == 0
    T._compare(cdir, qpath, on, off, "skip", "dot", dim=dim)
