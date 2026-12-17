"""Filtered and unfiltered dense searches run as separate batch groups.

When one run holds dense searches with a filter (fixed or per-query) and
dense searches without one, `compute._batch_group_keys` puts them in two
batch groups ("dense" and "dense_filtered"). Each group has its own query
matrix, score groups, two-pass plan, file-skip compaction and union-compacted
corpus batch, exactly as a run holding only that group's searches would; the
corpus file is still read, decoded and filtered once for both.

WHAT THIS FILE PINS
-------------------
1. The grouping rule: one dense group unless both kinds are present; an
   explicit empty filter counts as unfiltered.
2. Outputs: every search's result in the shared run is identical (every
   column, every value) to its result from a run holding only its own family,
   on CPU with the two-pass forced on: per-query text, per-query structured,
   fixed filters, two metrics in each family (shared Gram), `rows` subsets,
   with and without the file-level skip.
3. Plans: the unfiltered family's two-pass groups cover exactly its own
   members and rows; the filtered family gets none by default (and its own,
   over its own rows, with NOVA_BF_TWOPASS_FILTERED=1); the file skip's
   counters in the shared run equal the filtered-only run's.
4. Setup phase: `precompile.plan_from_config` for the shared config plans
   exactly the union of the kernel versions the two separate runs plan.
5. Shared device work: when the filtered family keeps every row of a file,
   both families score the same device slices (one upload and one set of
   corpus norms per slice); a compacted family keeps its own slices; families
   over the same query rows share one query matrix and its norms.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from nova_bf import compute as C
from nova_bf import file_skip as FS
from nova_bf import precompile as pc
from nova_bf import twopass
from nova_bf.config import Filter, FilterCondition, RowSelector, SearchSpec

import test_file_skip as T

TEXT = Filter(must=[FilterCondition(field="txt", match_text_from_query="kw")])
STRUCT = T.FILTERS["must"]
RANGE = T.FILTERS["range"]
FIXED = Filter(must=[FilterCondition(field="cat", match="a")])
ALPHA = RowSelector(column="kw", isin=["alpha"])
BETA = RowSelector(column="kw", isin=["beta"])


def _s(name, metric, flt=None, rows=None):
    return SearchSpec(name=name, vector_type="dense", metric=metric, k=5, filter=flt,
                      rows=rows)


# name: (unfiltered family, filtered family)
CASES = {
    # the shared_all shape: one unfiltered cosine search, text + structured
    "text_struct": ([_s("all", "cosine")],
                    [_s("text", "cosine", TEXT), _s("struct", "cosine", STRUCT)]),
    "fixed": ([_s("all", "dot")], [_s("fixed", "dot", FIXED)]),
    # two metrics in each family: each shares one Gram within itself
    "two_metrics": ([_s("all_cos", "cosine"), _s("all_dot", "dot")],
                    [_s("struct", "cosine", STRUCT), _s("range", "dot", RANGE)]),
    # fixed beside per-query filters in one family
    "fixed_and_struct": ([_s("all", "dot")],
                         [_s("fixed", "dot", FIXED), _s("struct", "dot", STRUCT)]),
    # the filtered_10k shape: text and structured over disjoint query sets,
    # so the structured queries' dead files let the family compact
    "split_rows": ([_s("all", "cosine")],
                   [_s("text", "cosine", TEXT, rows=BETA),
                    _s("struct", "cosine", STRUCT, rows=ALPHA)]),
    # different query subsets per family: each family's matrix holds its own rows
    "rows": ([_s("all", "cosine", rows=ALPHA)],
             [_s("text", "cosine", TEXT, rows=BETA),
              _s("struct", "cosine", STRUCT, rows=BETA)]),
}


@pytest.fixture
def data(tmp_path, monkeypatch):
    T._tp_cpu(monkeypatch)
    # Default rule: groups made only of filtered searches score one pass.
    monkeypatch.delenv("NOVA_BF_TWOPASS_FILTERED", raising=False)
    twopass.reset()
    dim = 64
    cdir = T._corpus(tmp_path, rows=64, dim=dim)
    qpath = T._queries(tmp_path, n_q=48, dim=dim)
    yield cdir, qpath
    twopass.reset()


class _Calls:
    """Records each scoring call's members and two-pass groups."""

    def __init__(self, monkeypatch):
        self.groups = []      # (frozenset members) per `_process_batch_group` call
        self.tp = []          # (members, Q rows) per two-pass group
        real_pbg, real_tpg = C._process_batch_group, C._twopass_groups

        def pbg(batch, member_idxs, *a, **kw):
            self.groups.append(frozenset(member_idxs))
            return real_pbg(batch, member_idxs, *a, **kw)

        def tpg(*a, **kw):
            out = real_tpg(*a, **kw)
            for g in out.values():
                self.tp.append((tuple(g["members"]), int(g["Q"].shape[0])))
            return out

        monkeypatch.setattr(C, "_process_batch_group", pbg)
        monkeypatch.setattr(C, "_twopass_groups", tpg)


def _run(tmp_path, monkeypatch, data, tag, searches, skip):
    cdir, qpath = data
    twopass.reset()
    out, st = T._run(monkeypatch, T._cfg(cdir, qpath, tmp_path / tag, searches,
                                         dense_batch_size=32), skip)
    return out, dict(st), twopass.stats()


def _assert_identical(got, want, label):
    for name, table in want.items():
        assert set(got[name].schema.names) == set(table.schema.names), (label, name)
        for col in table.schema.names:
            assert got[name][col].equals(table[col]), (label, name, col)


def _height(searches, n_q=48):
    """Rows of a family's query matrix: its searches' row union."""
    import numpy as np

    rows = None
    for s in searches:
        if s.rows is None:
            return n_q
        want = ["alpha" if i % 3 else "beta" for i in range(n_q)]
        r = {i for i in range(n_q) if want[i] in s.rows.isin}
        rows = r if rows is None else rows | r
    return len(rows)


# ---------------------------------------------------------------------------
# 1. the grouping rule
# ---------------------------------------------------------------------------

def test_group_keys():
    dense, sparse = _s("d", "dot"), SearchSpec(name="sp", vector_type="sparse",
                                               metric="dot", k=5)
    f = _s("f", "dot", FIXED)
    assert C._batch_group_keys([dense, sparse]) == ["dense", "sparse"]
    assert C._batch_group_keys([f, _s("g", "dot", STRUCT)]) == ["dense", "dense"]
    assert C._batch_group_keys([dense, f, sparse]) == ["dense", C.DENSE_FILTERED_GROUP,
                                                       "sparse"]
    # an explicit empty filter is unfiltered: one family
    assert C._batch_group_keys([dense, _s("e", "dot", Filter())]) == ["dense", "dense"]
    # sparse searches are never split, filtered or not
    sf = SearchSpec(name="sf", vector_type="sparse", metric="dot", k=5, filter=FIXED)
    assert C._batch_group_keys([sparse, sf]) == ["sparse", "sparse"]
    assert C._ordered_groups(["sparse", C.DENSE_FILTERED_GROUP, "dense"],
                             ["dense", "sparse"]) == ["dense", C.DENSE_FILTERED_GROUP,
                                                      "sparse"]


def test_compact_copy_leaves_the_shared_batch_intact():
    import numpy as np

    arr = np.arange(24, dtype=np.float16).reshape(6, 4)
    b = C.DenseCorpusBatch(arr.copy())
    keep = np.array([True, False, True, True, False, True])
    got, rows = b.compact_copy(keep)
    assert rows.tolist() == [0, 2, 3, 5]
    assert np.array_equal(got.arr, arr[rows]) and got.arr.dtype == np.float16
    assert np.array_equal(b.arr, arr) and not b._stale
    assert np.array_equal(b._host(0, 6).numpy(), arr)
    # every row kept: the same rows, no copy
    every, rows = b.compact_copy(np.ones(6, bool))
    assert every.arr is b.arr and every.buffer is b.buffer
    assert rows.tolist() == list(range(6))


# ---------------------------------------------------------------------------
# 2-3. outputs and plans
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("skip", [False, True], ids=["noskip", "skip"])
@pytest.mark.parametrize("case", list(CASES))
def test_shared_run_matches_each_family_alone(tmp_path, monkeypatch, data, case, skip):
    unf, filt = CASES[case]
    n_unf = len(unf)
    dense_out, _, st_dense = _run(tmp_path, monkeypatch, data, "dense", unf, skip)
    filt_out, fs_filt, st_filt = _run(tmp_path, monkeypatch, data, "filt", filt, skip)
    calls = _Calls(monkeypatch)
    shared_out, fs_shared, st_shared = _run(tmp_path, monkeypatch, data, "shared",
                                            unf + filt, skip)

    _assert_identical(shared_out, dense_out, f"{case}/dense")
    _assert_identical(shared_out, filt_out, f"{case}/filtered")

    # every scoring call holds one family only
    unf_ids, filt_ids = set(range(n_unf)), set(range(n_unf, n_unf + len(filt)))
    assert calls.groups
    assert all(g <= unf_ids or g <= filt_ids for g in calls.groups), calls.groups
    # the unfiltered family two-passes over exactly its own rows; the
    # filtered family never does
    assert calls.tp, "the unfiltered family planned no two-pass group"
    for members, rows in calls.tp:
        assert set(members) <= unf_ids, calls.tp
        assert rows == _height(unf), (members, rows)
    assert st_shared["slices_twopass"] == st_dense["slices_twopass"] > 0
    assert st_filt["slices_twopass"] == 0
    # the file skip saw the filtered family exactly as its own run did
    assert fs_shared == fs_filt, (fs_shared, fs_filt)
    if skip and case in ("two_metrics", "split_rows"):
        assert fs_shared["groups_compacted"] > 0, fs_shared


class _Uploads:
    """Counts corpus slice transfers, corpus-norm computations and joint
    (`_drive_dense_groups`) scoring calls."""

    def __init__(self, monkeypatch):
        self.reset()
        real_tr, real_raw = C.DenseCorpusBatch.transfer, C.DenseBatchSlice.col_norms_raw
        real_drive = C._drive_dense_groups

        def transfer(batch, *a, **kw):
            self.transfers += 1
            return real_tr(batch, *a, **kw)

        def col_norms_raw(sl):
            self.norms += "raw" not in sl._corpus
            return real_raw(sl)

        def drive(*a, **kw):
            self.joint += 1
            return real_drive(*a, **kw)

        monkeypatch.setattr(C.DenseCorpusBatch, "transfer", transfer)
        monkeypatch.setattr(C.DenseBatchSlice, "col_norms_raw", col_norms_raw)
        monkeypatch.setattr(C, "_drive_dense_groups", drive)

    def reset(self):
        self.transfers = self.norms = self.joint = 0
        return self


# Families whose filtered side keeps every row (every corpus row matches
# some text query). name: (unfiltered family, filtered family)
EVERY_ROW = {
    "text": ([_s("all", "cosine")], [_s("text", "cosine", TEXT)]),
    # each family shares a Gram over its own query rows: a group must never
    # read the other's Gram cache
    "rows_two_metrics": ([_s("a_c", "cosine", rows=ALPHA), _s("a_d", "dot", rows=ALPHA)],
                         [_s("t_c", "cosine", TEXT, rows=BETA),
                          _s("t_d", "dot", TEXT, rows=BETA)]),
    # the unfiltered family shares a Gram, the filtered one does not: each
    # group scores with its own shared-Gram flag
    "euc": ([_s("all", "euclidean"), _s("all_d", "dot")], [_s("t", "euclidean", TEXT)]),
}


@pytest.mark.parametrize("skip", [False, True], ids=["noskip", "skip"])
@pytest.mark.parametrize("pipelined,filtered_tp", [(False, False), (True, False),
                                                   (True, True)],
                         ids=["serial", "pipelined", "pipelined_both"])
@pytest.mark.parametrize("case", list(EVERY_ROW))
def test_every_row_kept_scores_both_families_on_one_upload(tmp_path, monkeypatch, data,
                                                           case, skip, pipelined,
                                                           filtered_tp):
    """The filtered family's batch is the unfiltered family's own rows: each
    slice is uploaded (and normed) once and both families score it, with each
    family's results those of its own run. `pipelined_both` lets the
    filtered family two-pass too, so both groups launch pass one ahead."""
    monkeypatch.setattr(twopass, "pipeline_pass_one", lambda: pipelined)
    if filtered_tp:
        monkeypatch.setenv("NOVA_BF_TWOPASS_FILTERED", "1")
    unf, filt = EVERY_ROW[case]
    counts, outs, tp = {}, {}, {}
    up = _Uploads(monkeypatch)
    for tag, searches in (("dense", unf), ("filt", filt), ("shared", unf + filt)):
        up.reset()
        outs[tag], _, tp[tag] = _run(tmp_path, monkeypatch, data, tag, searches, skip)
        counts[tag] = vars(up).copy()
    _assert_identical(outs["shared"], outs["dense"], "joint/dense")
    _assert_identical(outs["shared"], outs["filt"], "joint/filtered")
    shared, dense, filtered = counts["shared"], counts["dense"], counts["filt"]
    assert shared["joint"] > 0 and dense["joint"] == filtered["joint"] == 0
    assert dense["transfers"] > 0
    assert shared["transfers"] == dense["transfers"] == filtered["transfers"]
    if case == "text":
        assert shared["norms"] == dense["norms"] == dense["transfers"]
    if filtered_tp and case != "euc":       # euclidean-only never two-passes
        assert tp["filt"]["slices_twopass"] > 0
        assert (tp["shared"]["slices_twopass"]
                == tp["dense"]["slices_twopass"] + tp["filt"]["slices_twopass"])


def test_compacted_family_scores_on_its_own_slices(tmp_path, monkeypatch, data):
    """A fixed filter drops rows of every file: the filtered family keeps its
    own compacted batch and slices."""
    unf, filt = CASES["fixed"]
    up = _Uploads(monkeypatch)
    _run(tmp_path, monkeypatch, data, "shared", unf + filt, False)
    assert up.joint == 0


@pytest.mark.parametrize("case,shared", [("fixed", True), ("two_metrics", True),
                                         ("rows", False)])
def test_families_over_the_same_rows_share_one_query_matrix(tmp_path, monkeypatch, data,
                                                            case, shared):
    """Families asking for the same query rows score one query matrix and
    one set of query norms; families over different rows keep their own."""
    unf, filt = CASES[case]
    seen = {}
    real = C._process_batch_group

    def pbg(batch, member_idxs, specs, spec_Q, spec_q_norms, *a, **kw):
        for m in member_idxs:
            seen.setdefault(m, (spec_Q[m], spec_q_norms[m]))
        return real(batch, member_idxs, specs, spec_Q, spec_q_norms, *a, **kw)

    monkeypatch.setattr(C, "_process_batch_group", pbg)
    _run(tmp_path, monkeypatch, data, "shared", unf + filt, False)
    a, b = seen[0], seen[len(unf)]
    assert (a[0] is b[0]) is shared
    assert (a[1] is b[1]) is shared


def test_filtered_family_two_passes_on_its_own_rows_with_the_knob(tmp_path, monkeypatch,
                                                                  data):
    monkeypatch.setenv("NOVA_BF_TWOPASS_FILTERED", "1")
    unf, filt = CASES["rows"]
    filt_out, _, st_filt = _run(tmp_path, monkeypatch, data, "filt", filt, False)
    dense_out, _, st_dense = _run(tmp_path, monkeypatch, data, "dense", unf, False)
    calls = _Calls(monkeypatch)
    shared_out, _, st_shared = _run(tmp_path, monkeypatch, data, "shared", unf + filt,
                                    False)
    _assert_identical(shared_out, dense_out, "knob/dense")
    _assert_identical(shared_out, filt_out, "knob/filtered")
    assert st_filt["slices_twopass"] > 0
    assert (st_shared["slices_twopass"]
            == st_dense["slices_twopass"] + st_filt["slices_twopass"])
    by_family = {}
    for members, rows in calls.tp:
        fam = "unf" if set(members) <= {0} else "filt"
        assert set(members) <= ({0} if fam == "unf" else {1, 2}), calls.tp
        by_family.setdefault(fam, set()).add(rows)
    assert by_family == {"unf": {_height(unf)}, "filt": {_height(filt)}}


def test_query_row_layout_is_per_family(tmp_path, monkeypatch, data):
    """Each family's matrix gets its own row layout entry; a single-family
    run's entry keeps the vector type's key."""
    import glob
    import json

    unf, filt = CASES["rows"]
    _run(tmp_path, monkeypatch, data, "shared", unf + filt, False)
    _run(tmp_path, monkeypatch, data, "dense", unf, False)

    def layout(tag):
        (p,) = glob.glob(str(tmp_path / tag / "_bf_manifest_*_compute.json"))
        stats = json.load(open(p))
        found = []

        def walk(o):
            if isinstance(o, dict):
                if "query_row_layout" in o:
                    found.append(o["query_row_layout"])
                for v in o.values():
                    walk(v)
        walk(stats)
        return found[0] if found else None

    shared, alone = layout("shared"), layout("dense")
    if shared is None:
        pytest.skip("the manifest does not record the row layout")
    assert set(shared) == {"dense", C.DENSE_FILTERED_GROUP}
    assert set(alone) == {"dense"}
    assert shared["dense"] == alone["dense"]


# ---------------------------------------------------------------------------
# 4. setup phase
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("skip", [False, True], ids=["noskip", "skip"])
@pytest.mark.parametrize("case", list(CASES))
def test_precompile_plans_the_union_of_the_separate_runs(tmp_path, monkeypatch, data,
                                                         case, skip):
    monkeypatch.setenv(FS.ENV, "1" if skip else "0")
    monkeypatch.setenv(FS.CUTOFF_ENV, "1.0")
    cdir, qpath = data
    unf, filt = CASES[case]
    cpu = torch.device("cpu")

    def plan(searches, tag):
        return pc.plan_from_config(T._cfg(cdir, qpath, tmp_path / tag, searches,
                                          dense_batch_size=32), cpu)

    def keys(p):
        return {pc.item_key(it) for it in pc.plan_items(p)}

    shared, dense, filtered = plan(unf + filt, "s"), plan(unf, "d"), plan(filt, "f")
    assert keys(shared) == keys(dense) | keys(filtered)
    # two-pass groups: the unfiltered family's own, at its own height
    as_set = lambda p: {tuple(sorted(g.items())) for g in p.tp_groups}  # noqa: E731
    assert as_set(shared) == as_set(dense) | as_set(filtered)
    assert as_set(dense) and not as_set(filtered)


@pytest.mark.parametrize("skip", [False, True], ids=["noskip", "skip"])
@pytest.mark.parametrize("case", list(CASES))
def test_scan_setup_plan_is_the_union_of_the_separate_runs(tmp_path, monkeypatch, data,
                                                           case, skip):
    """The plan the scan itself makes (`_precompile_plan` with the scan's
    query selectors, layouts and filter state) for the shared run plans
    exactly the kernel versions the two separate scans plan together."""
    plans = []
    monkeypatch.setattr(C, "_setup_phase_runs", lambda device: True)
    monkeypatch.setattr(pc, "prepare", lambda cfg, device, plan=None, plan_error=None:
                        plans.append((plan, plan_error)) or {})
    unf, filt = CASES[case]
    got = {}
    for tag, searches in (("s", unf + filt), ("d", unf), ("f", filt)):
        plans.clear()
        _run(tmp_path, monkeypatch, data, tag, searches, skip)
        ((plan, err),) = plans
        assert err is None, err
        got[tag] = plan
    keys = lambda p: {pc.item_key(it) for it in pc.plan_items(p)}  # noqa: E731
    assert keys(got["s"]) == keys(got["d"]) | keys(got["f"])
    as_set = lambda p: {tuple(sorted(g.items())) for g in p.tp_groups}  # noqa: E731
    assert as_set(got["s"]) == as_set(got["d"]) | as_set(got["f"])
    assert as_set(got["d"]) and not as_set(got["f"])
