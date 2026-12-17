"""File-level dead-query skip (`nova_bf.file_skip`, `compute._compact_group`).

A per-query structured filter often admits no row of a whole corpus file for
many queries. With the skip on, those queries are left out of the file's
scoring: the live ones are gathered into a smaller query batch, scored by the
unchanged path, and their top-k state written back.

WHAT THIS FILE PINS
-------------------
1. The per-file summary and the "could this query match the file" check
   (ranges, value sets, nulls, MatchAny, should = OR, must_not / text /
   unknown = maybe) on their own, including that the check is a superset of
   the exact per-query liveness over random data.
2. End-to-end: results with the skip on equal results with it off (ids
   exactly, scores within the repo's near-tie comparator,
   `twopass_compare.assert_same_results`) on multi-file corpora with
   clustered and with shuffled values, dense dot and cosine, k above some
   queries' hit counts, queries dead everywhere, all queries live, a file
   dead for every query, one-pass and two-pass, several searches sharing a
   group, a mixed text + structured filter, and two ranks with the threshold
   exchange plus merge.
3. Fairness: the files and columns read are identical with the skip on or
   off (the skip only avoids scoring work).
4. Guards: each differential also asserts that the skip actually compacted
   (or did not, where that is the point), so a fixture that stops exercising
   it fails instead of passing vacuously.
"""

from __future__ import annotations

import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

pytest.importorskip("torch")

from nova_bf import compute as C
from nova_bf import file_skip as FS
from nova_bf import twopass
from nova_bf.config import (BruteForceConfig, CorpusConfig, Filter, FilterCondition,
                            OutputConfig, ParamsConfig, QueriesConfig, RangeFromQuery,
                            SearchSpec)
from nova_bf.merge import run_merge

from twopass_compare import assert_same_results, norm_product, tolerance

DIM = 8
CATS = ["a", "b", "c", "d"]


# ==========================================================================
# 1. the summary and the check
# ==========================================================================

def _cm(field="cat", col="q_cat"):
    return FilterCondition(field=field, match_from_query=col)


def _cr(**b):
    return FilterCondition(field="num", range_from_query=RangeFromQuery(**b))


def _state(cond, qvals):
    st, vocab = C._build_gpu_leaf_state(cond, qvals, "cpu")
    return FS.HostLeafState(st), vocab


def _leaf(cond, col_values, vocab, pa_type=None):
    t = pa.table({cond.field: pa.array(col_values, pa_type)})
    return C._corpus_leaf_array(cond, t, vocab, None)


def test_scalar_match_live_is_exact_presence():
    cond = _cm()
    q = np.array(["a", "b", None, "z", "c"], dtype=object)
    st, vocab = _state(cond, {"q_cat": q})
    arr = _leaf(cond, ["a", None, "c", "c", "x"], vocab)
    s = FS.summarize(cond, arr, len(vocab))
    live = FS.cond_live(s, st, 5)
    # null query value (-2) never matches; "z" is in no corpus row
    assert live.tolist() == [True, False, False, False, True]


def test_matchany_live():
    cond = _cm(col="q_cats")
    q = np.empty(4, dtype=object)
    q[:] = [["a", "b"], ["z"], None, []]
    st, vocab = _state(cond, {"q_cats": q})
    arr = _leaf(cond, ["b", None, "y"], vocab)
    s = FS.summarize(cond, arr, st.vocab_size)
    assert FS.cond_live(s, st, 4).tolist() == [True, False, False, False]
    # any listed value present is enough, not all of them
    q2 = np.empty(2, dtype=object)
    q2[:] = [["a", "b"], ["b", "c"]]
    st2, vocab2 = _state(cond, {"q_cats": q2})
    s2 = FS.summarize(cond, _leaf(cond, ["a", "z"], vocab2), st2.vocab_size)
    assert FS.cond_live(s2, st2, 2).tolist() == [True, False]


@pytest.mark.parametrize("bound,qv,want", [
    ("gt", [9.0, 10.0, float("nan"), -1.0], [True, False, False, True]),
    ("gte", [10.0, 10.5, float("nan"), 3.0], [True, False, False, True]),
    ("lt", [3.0, 2.0, float("nan"), 100.0], [True, False, False, True]),
    ("lte", [2.0, 1.5, float("nan"), 2.0], [True, False, False, True]),
])
def test_range_bounds_against_min_max(bound, qv, want):
    cond = _cr(**{bound: "q"})
    st, _ = _state(cond, {"q": np.asarray(qv)})
    # values 2..10 with a null: the null is ignored, never a witness
    arr = _leaf(cond, [2, None, 7, 10], None, pa.int64())
    s = FS.summarize(cond, arr, None)
    assert (s.lo, s.hi) == (2.0, 10.0)
    assert FS.cond_live(s, st, 4).tolist() == want


def test_all_null_column_kills_every_query():
    cond = _cr(gte="q")
    st, _ = _state(cond, {"q": np.asarray([-1e30, 0.0])})
    arr = _leaf(cond, [None, None], None, pa.int64())
    assert FS.cond_live(FS.summarize(cond, arr, None), st, 2).tolist() == [False, False]
    mcond = _cm()
    mst, vocab = _state(mcond, {"q_cat": np.array(["a"], dtype=object)})
    marr = _leaf(mcond, [None, None], vocab, pa.string())
    assert FS.cond_live(FS.summarize(mcond, marr, len(vocab)), mst, 1).tolist() == [False]


def test_should_is_or_and_unknown_member_makes_it_maybe():
    c1, c2 = _cm(), _cr(gte="q")
    s1, vocab = _state(c1, {"q_cat": np.array(["a", "b", "c"], dtype=object)})
    s2, _ = _state(c2, {"q": np.asarray([100.0, 0.0, 100.0])})
    sums = {c1: FS.summarize(c1, _leaf(c1, ["a"], vocab), len(vocab)),
            c2: FS.summarize(c2, _leaf(c2, [5], None, pa.int64()), None)}
    states = {c1: s1, c2: s2}
    got = FS.filter_live((), (c1, c2), sums, states, 3)
    assert got.tolist() == [True, True, False]
    # a should member without a summary (e.g. text) makes the group "maybe"
    c3 = FilterCondition(field="txt", match_text_from_query="kw")
    assert FS.filter_live((), (c1, c3), sums, states, 3) is None
    # must AND should
    assert FS.filter_live((c2,), (c1,), sums, states, 3).tolist() == [False, False, False]
    assert FS.filter_live((c1,), None, sums, states, 3).tolist() == [True, False, False]


def test_must_not_and_text_never_narrow(tmp_path):
    """`_file_live` on a real FilterPlan: must_not and text members are
    ignored (maybe), so a filter made only of them gives no verdict."""
    from nova_bf.filters import evaluate
    t = pa.table({"cat": ["a", "b"], "num": [1, 2], "txt": ["x y", "y"]})
    qv = {"q_cat": np.array(["a", "z"], dtype=object), "kw": np.array(["x", "y"], dtype=object)}
    f_not = Filter(must_not=[_cm()])
    pm = evaluate(f_not, t, qv, combo=True)
    states = {_cm(): _state(_cm(), qv)[0]}
    leaf = {_cm(): _leaf(_cm(), ["a", "b"], _state(_cm(), qv)[1])}
    assert C._file_live(f_not, pm, leaf, states, {}, 2, True, {}) is None
    f_mixed = Filter(must=[_cm(), FilterCondition(field="txt", match_text_from_query="kw")])
    from nova_bf.filters import prepare_text_queries
    pm2 = evaluate(f_mixed, t, qv, None, prepare_text_queries(f_mixed, qv), combo=True)
    # without the vocabulary size the match leaf cannot be judged
    assert C._file_live(f_mixed, pm2, leaf, states, {}, 2, False, {}) is None
    sizes = {_cm(): len(_state(_cm(), qv)[1])}
    got = C._file_live(f_mixed, pm2, leaf, states, sizes, 2, False, {})
    # the text part is "maybe"; the structured must still kills "z"
    assert got.tolist() == [True, False]


def test_check_is_a_superset_of_exact_liveness():
    """Random filters over random files: every query with a passing row
    (per the CPU reference mask) is reported live."""
    from nova_bf.filters import evaluate
    rng = np.random.default_rng(5)
    narrowed = 0
    for trial in range(60):
        n, nq = int(rng.integers(1, 30)), int(rng.integers(1, 12))
        cats = [None if rng.random() < 0.2 else str(rng.choice(CATS)) for _ in range(n)]
        nums = [None if rng.random() < 0.2 else int(rng.integers(0, 50)) for _ in range(n)]
        t = pa.table({"cat": pa.array(cats, pa.string()), "num": pa.array(nums, pa.int64())})
        qcat = np.array([None if rng.random() < 0.2 else str(rng.choice(CATS + ["z"]))
                         for _ in range(nq)], dtype=object)
        qlo = np.where(rng.random(nq) < 0.15, np.nan, rng.integers(-5, 55, nq).astype(float))
        qhi = qlo + rng.integers(0, 30, nq)
        qcats = np.empty(nq, dtype=object)
        qcats[:] = [None if rng.random() < 0.15 else
                    [str(c) for c in rng.choice(CATS + ["z"], int(rng.integers(0, 3)))]
                    for _ in range(nq)]
        qv = {"q_cat": qcat, "lo": qlo, "hi": qhi, "q_cats": qcats}
        conds = [_cm(), _cr(gte="lo", lt="hi"), _cr(gt="lo"), _cr(lte="hi"),
                 _cm(col="q_cats")]
        pick = [conds[i] for i in rng.permutation(5)[: int(rng.integers(1, 4))]]
        split = int(rng.integers(0, len(pick) + 1))
        f = Filter(must=pick[:split], should=pick[split:],
                   must_not=[conds[3]] if rng.random() < 0.3 else [])
        exact = evaluate(f, t, qv, combo=False).unpack().any(axis=1)
        states, vocabs, leaves = {}, {}, {}
        for c in f.all_conditions():
            st, vocab = _state(c, qv)
            states[c] = st
            if vocab is not None:
                vocabs[c] = len(vocab)
            leaves[c] = C._corpus_leaf_array(c, t, vocab, None)
        pm = evaluate(f, t, qv, combo=True)
        # the lazy-combine plan, and the legacy GPU-eligible route (no plan)
        for plan in (pm, None):
            got = C._file_live(f, plan, leaves, states, vocabs, nq, True, {})
            if got is not None:
                assert np.all(got[exact]), (trial, f, exact, got, plan is None)
                narrowed += int((~got).sum())
    # the check really kills queries on this data (not vacuously "all live")
    assert narrowed > 50


def test_buckets():
    assert FS.bucket_heights(5000) == [640, 1264, 1888, 2512, 3136, 3760, 4384]
    assert FS.bucket_for(3000, 5000, 0.75) == 3136
    assert FS.bucket_for(3900, 5000, 0.75) is None        # 4384 > 3750
    assert FS.bucket_for(5000, 5000, 1.0) is None
    assert FS.bucket_for(1, 40, 0.75) == 16
    assert all(h % 16 == 0 for h in FS.bucket_heights(777))


def test_knobs(monkeypatch):
    monkeypatch.setenv(FS.ENV, "0")
    assert not FS.enabled()
    monkeypatch.setenv(FS.ENV, "maybe")
    with pytest.raises(ValueError):
        FS.enabled()
    monkeypatch.delenv(FS.ENV)
    assert FS.enabled()
    monkeypatch.setenv(FS.CUTOFF_ENV, "1.5")
    with pytest.raises(ValueError):
        FS.cutoff()
    monkeypatch.setenv(FS.CUTOFF_ENV, "0.5")
    assert FS.cutoff() == 0.5


# ==========================================================================
# 2. end to end, skip on vs off
# ==========================================================================

def _write(path, vecs, **cols):
    data = {"dense_embedding": pa.array(vecs.tolist(), type=pa.list_(pa.float32()))}
    data.update(cols)
    pq.write_table(pa.table(data), str(path))


def _corpus(tmp_path, *, n_files=6, rows=40, shuffled=False, seed=0, dead_file=False,
            tag="c", dim=DIM):
    """File i holds category CATS[i % 4] and numbers in [100 i, 100 i + 60)
    (clustered), or the same values shuffled across files."""
    rng = np.random.default_rng(seed)
    cats, nums = [], []
    for i in range(n_files):
        for r in range(rows):
            cats.append(None if r % 11 == 5 else CATS[i % 4])
            nums.append(None if r % 13 == 7 else 100 * i + int(rng.integers(0, 60)))
    if dead_file:
        # the last file matches nobody: a category and numbers no query asks for
        for r in range((n_files - 1) * rows, n_files * rows):
            cats[r], nums[r] = "zz", 10 ** 6
    order = rng.permutation(len(cats)) if shuffled else np.arange(len(cats))
    vecs = rng.standard_normal((len(cats), dim)).astype(np.float32)
    cdir = tmp_path / tag
    cdir.mkdir()
    for i in range(n_files):
        sel = order[i * rows:(i + 1) * rows]
        _write(cdir / f"f{i}.parquet", vecs[sel],
               id=pa.array([f"c{j}" for j in sel]),
               cat=pa.array([cats[j] for j in sel], pa.string()),
               num=pa.array([nums[j] for j in sel], pa.int64()),
               txt=pa.array(["alpha beta" if j % 2 else "beta" for j in sel]))
    return cdir


def _queries(tmp_path, n_q=40, seed=1, all_live=False, n_files=6, dim=DIM):
    rng = np.random.default_rng(seed)
    qcat, lo, hi, cats = [], [], [], []
    for q in range(n_q):
        fi = int(rng.integers(0, n_files))
        qcat.append(CATS[fi % 4] if not all_live else None)
        lo.append(float(100 * fi + int(rng.integers(0, 30))))
        hi.append(lo[-1] + float(rng.integers(5, 150)))
        cats.append([CATS[fi % 4], CATS[(fi + 1) % 4]])
    # dead everywhere: a category / range no file holds, and a null bound
    qcat[0], lo[1], hi[1] = "zz", 1e9, 2e9
    lo[2] = float("nan")
    qpath = tmp_path / f"q{seed}.parquet"
    _write(qpath, rng.standard_normal((n_q, dim)).astype(np.float32),
           qid=pa.array([f"q{i}" for i in range(n_q)]),
           q_cat=pa.array(qcat, pa.string()), lo=pa.array(lo), hi=pa.array(hi),
           q_cats=pa.array(cats, pa.list_(pa.string())),
           kw=pa.array(["alpha" if i % 3 else "beta" for i in range(n_q)]))
    return qpath


FILTERS = {
    "must": Filter(must=[_cm(), _cr(gte="lo", lt="hi")]),
    "range": Filter(must=[_cr(gte="lo", lt="hi")]),
    "should": Filter(must=[_cr(gte="lo")], should=[_cm(), _cr(lt="lo")]),
    "any_not": Filter(must=[_cm(col="q_cats")], must_not=[_cr(lt="lo")]),
    "mixed": Filter(must=[_cm(), FilterCondition(field="txt", match_text_from_query="kw")]),
}


def _params(**kw):
    base = dict(dense_batch_size=16, rust_fetch_dense=False, rust_fetch_sparse=False,
                rust_fetch_multivector=False, rust_fetch_columns=False)
    base.update(kw)
    return ParamsConfig(**base)


def _cfg(cdir, qpath, out, searches, **pkw):
    return BruteForceConfig(
        corpus=CorpusConfig(path=str(cdir), id_column="id"),
        queries=QueriesConfig(path=str(qpath), id_column="qid"),
        output=OutputConfig(path=str(out)), params=_params(**pkw), searches=searches)


def _run(monkeypatch, cfg, on: bool, **kw):
    monkeypatch.setenv(FS.ENV, "1" if on else "0")
    monkeypatch.setenv(FS.CUTOFF_ENV, "1.0")
    out = {n: pq.read_table(p) for n, p in C.run_compute(cfg, **kw).items()}
    return out, FS.usage()


def _compare(cdir, qpath, got, want, label, metric, dim=DIM):
    tol = tolerance(dim, 1.0 if metric == "cosine" else norm_product(cdir, qpath))
    for name in want:
        assert_same_results(got[name], want[name], abs_tol=tol, label=f"{label}/{name}")


def _differential(tmp_path, monkeypatch, cdir, qpath, searches, label, expect="compacted",
                  **pkw):
    off, _ = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / f"{label}_off", searches, **pkw),
                  False)
    on, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / f"{label}_on", searches, **pkw),
                  True)
    _compare(cdir, qpath, on, off, label, searches[0].metric)
    if expect == "compacted":
        assert st["groups_compacted"] > 0, st
        assert st["pairs_live"] < st["pairs_total"], st
        assert 0 < st["pairs_skipped"] <= st["pairs_total"] - st["pairs_live"], st
        assert st["rows_padded"] >= 0, st
    elif expect == "none":
        assert st["groups_compacted"] == 0 and st["groups_all_dead"] == 0, st
    # the fixture's filters must bite: some query has fewer hits than k
    k = searches[0].k
    assert any(len(h) < k for h in off[searches[0].name].column("hit_ids").to_pylist())
    return on, off, st


@pytest.mark.parametrize("metric", ["dot", "cosine"])
@pytest.mark.parametrize("fname", ["must", "range", "should", "any_not", "mixed"])
def test_clustered_on_equals_off(tmp_path, monkeypatch, metric, fname):
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path)
    qpath = _queries(tmp_path)
    searches = [SearchSpec(name="s", vector_type="dense", metric=metric, k=30,
                           filter=FILTERS[fname])]
    on, off, st = _differential(tmp_path, monkeypatch, cdir, qpath, searches,
                                f"{fname}_{metric}")
    # queries dead everywhere have no hits either way
    ids = on["s"].column("hit_ids").to_pylist()
    if fname in ("must",):
        assert ids[0] == [] and ids[1] == [] and ids[2] == []


def test_shuffled_corpus_rarely_compacts_and_stays_equal(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path, shuffled=True)
    qpath = _queries(tmp_path)
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=25,
                           filter=FILTERS["must"])]
    _differential(tmp_path, monkeypatch, cdir, qpath, searches, "shuffled", expect=None)


def test_all_live_never_compacts(tmp_path, monkeypatch):
    """Every query has a passing row in every file: nothing to skip."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path)
    qpath = tmp_path / "q_all.parquet"
    rng = np.random.default_rng(3)
    n_q = 12
    _write(qpath, rng.standard_normal((n_q, DIM)).astype(np.float32),
           qid=pa.array([f"q{i}" for i in range(n_q)]),
           lo=pa.array([-1.0] * n_q), hi=pa.array([1e7] * n_q))
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=500,
                           filter=Filter(must=[_cr(gte="lo", lt="hi")]))]
    off, _ = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "off", searches), False)
    on, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "on", searches), True)
    assert on["s"].equals(off["s"])
    assert st["groups_all_live"] == st["groups_checked"] > 0, st
    assert st["pairs_live"] == st["pairs_total"]


def test_file_dead_for_every_query_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path, dead_file=True)
    qpath = _queries(tmp_path)
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=30,
                           filter=FILTERS["must"])]
    on, off, st = _differential(tmp_path, monkeypatch, cdir, qpath, searches, "deadfile")
    assert st["groups_all_dead"] >= 1, st


def test_several_searches_share_a_group(tmp_path, monkeypatch):
    """Two filtered searches over different query subsets plus a uniform one
    in one dense group: the union of their live rows is compacted."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path)
    qpath = tmp_path / "q_multi.parquet"
    rng = np.random.default_rng(9)
    n_q = 48
    lo = [float(100 * (i % 6) + 5) for i in range(n_q)]
    _write(qpath, rng.standard_normal((n_q, DIM)).astype(np.float32),
           qid=pa.array([f"q{i}" for i in range(n_q)]),
           owner=pa.array(["x" if i % 2 else "y" for i in range(n_q)]),
           q_cat=pa.array([CATS[i % 4] for i in range(n_q)], pa.string()),
           lo=pa.array(lo), hi=pa.array([v + 140 for v in lo]))
    searches = [
        SearchSpec(name="sx", vector_type="dense", metric="dot", k=20,
                   filter=FILTERS["must"], rows={"column": "owner", "isin": ["x"]}),
        SearchSpec(name="sy", vector_type="dense", metric="cosine", k=20,
                   filter=FILTERS["range"], rows={"column": "owner", "isin": ["y"]}),
    ]
    off, _ = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "off", searches), False)
    both_live = []
    real = C._compact_group

    def spy(*a, **k):
        cp = real(*a, **k)
        if isinstance(cp, C._Compaction) and len(cp.members) == 2:
            both_live.append(True)
        return cp

    monkeypatch.setattr(C, "_compact_group", spy)
    on, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "on", searches), True)
    tol = tolerance(DIM, norm_product(cdir, qpath))
    for name in off:
        assert_same_results(on[name], off[name], abs_tol=tol, label=name)
    assert st["groups_compacted"] > 0, st
    # fixture: some compacted file has BOTH searches live, so each reads its
    # own block of the shared compacted matrix
    assert both_live, "no compacted file had both searches live"


@pytest.mark.parametrize("mode", ["slice", "tiles"])
@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_two_pass_engaged(tmp_path, monkeypatch, metric, mode):
    """Two-pass on the CPU (forced to engage): the compacted batch runs it on
    its contiguous block, and results still equal the skip-off run."""
    monkeypatch.setattr(twopass, "PAD_QUANTUM", 8)
    monkeypatch.setattr(twopass, "PAD_FLOOR", 8)
    monkeypatch.setattr(twopass, "PAD_SMALL", ())
    monkeypatch.setattr(twopass, "PADDED_MIN_QUERY_ROWS", 1)
    monkeypatch.setattr(twopass, "CPU_TILE", 16)
    monkeypatch.setattr(twopass, "TILE_CROSSOVER", 1.0)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_FORCE_ENGAGE", "1")
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    # the lone search has a filter: allow the two-pass for it
    monkeypatch.setenv("NOVA_BF_TWOPASS_FILTERED", "1")
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    dim = 64
    cdir = _corpus(tmp_path, rows=64, dim=dim)
    qpath = _queries(tmp_path, n_q=48, dim=dim)
    searches = [SearchSpec(name="s", vector_type="dense", metric=metric, k=5,
                           filter=FILTERS["range"])]
    kw = dict(dense_batch_size=32, two_pass_rescore=mode)
    twopass.reset()
    off, _ = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "off", searches, **kw), False)
    twopass.reset()
    engaged_heights = []
    real_prepare = C._twopass_prepare

    def prepare(tp_groups, *a, **k):
        plans = real_prepare(tp_groups, *a, **k)
        for key in plans:
            engaged_heights.append(int(tp_groups[key]["Q"].shape[0]))
        return plans

    monkeypatch.setattr(C, "_twopass_prepare", prepare)
    on, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "on", searches, **kw), True)
    tp = twopass.stats()
    assert tp.get("slices_twopass", 0) > 0, tp
    # two-pass ran on compacted (bucketed) query matrices, not only full ones
    assert any(h < 48 for h in engaged_heights), engaged_heights
    assert st["groups_compacted"] > 0, st
    _compare(cdir, qpath, on, off, f"twopass_{metric}_{mode}", metric, dim=dim)


def test_two_ranks_with_threshold_exchange(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path, n_files=8)
    qpath = _queries(tmp_path, n_files=8)
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=20,
                           filter=FILTERS["must"])]
    merged = {}
    for on in (False, True):
        monkeypatch.setenv(FS.ENV, "1" if on else "0")
        cfg = _cfg(cdir, qpath, tmp_path / f"ranks_{on}", searches, threshold_exchange=True)
        for r in range(2):
            C.run_compute(cfg, num_jobs=2, job_rank=r)
            if on:
                assert FS.usage()["groups_compacted"] > 0
        merged[on] = {n: pq.read_table(p) for n, p in run_merge(cfg).items()}
    _compare(cdir, qpath, merged[True], merged[False], "ranks", "dot")


# ==========================================================================
# 3. fairness: identical reads
# ==========================================================================

def test_files_and_columns_read_are_identical(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path, dead_file=True)
    qpath = _queries(tmp_path)
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=30,
                           filter=FILTERS["must"])]
    seen: list = []
    real = C._read_corpus_file

    def spy(rd, gidx, f, downloads=None):
        seen.append((f.key, tuple(rd.read_cols), tuple(rd.filter_cols)))
        state = real(rd, gidx, f, downloads=downloads)
        # what was decoded: the table's columns and the vector arrays' shapes
        table, arrs = state[2], state[3]
        seen.append((f.key, tuple(sorted(getattr(table, "column_names", []) or [])),
                     tuple(sorted((k, np.shape(v) if not isinstance(v, tuple) else
                                   tuple(np.shape(x) for x in v)) for k, v in arrs.items()))))
        return state

    monkeypatch.setattr(C, "_read_corpus_file", spy)
    reads = {}
    for on in (False, True):
        seen.clear()
        _, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / f"r{on}", searches), on)
        reads[on] = sorted(seen)
        if on:
            assert st["groups_all_dead"] >= 1 and st["groups_compacted"] > 0, st
    assert reads[True] == reads[False]
    assert len(reads[True]) == 2 * 6


# ==========================================================================
# 4. the compaction helper directly
# ==========================================================================

def test_dead_members_state_is_untouched(tmp_path, monkeypatch):
    """Spy on the scatter: rows of queries dead in a file keep their exact
    state tensors' values across that file."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path)
    qpath = _queries(tmp_path)
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=30,
                           filter=FILTERS["must"])]
    checked = []
    real_scatter = C._Compaction.scatter

    def scatter(self, top_key, top_enc, thr):
        before = {m: (top_key[m].clone(), top_enc[m].clone(), thr[m].clone())
                  for m in self.live_idx}
        real_scatter(self, top_key, top_enc, thr)
        for m, li in self.live_idx.items():
            dead = np.setdiff1d(np.arange(top_key[m].shape[0]), li.cpu().numpy())
            assert dead.size
            for a, b in zip((top_key[m], top_enc[m], thr[m]), before[m]):
                assert a[dead].equal(b[dead])
            # and the live rows carry the compacted run's state, thresholds included
            assert top_key[m][li].equal(self.top_key[m])
            assert top_enc[m][li].equal(self.top_enc[m])
            assert thr[m][li].equal(self.thr[m])
            checked.append(m)

    monkeypatch.setattr(C._Compaction, "scatter", scatter)
    _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "o", searches), True)
    assert checked


def test_legacy_gpu_route_on_equals_off(tmp_path, monkeypatch):
    """NOVA_BF_NO_GPU_COMBO: GPU-eligible filters are evaluated from the
    filter itself (no FilterPlan); must_not must still be "maybe"."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    monkeypatch.setenv("NOVA_BF_NO_GPU_COMBO", "1")
    cdir = _corpus(tmp_path)
    qpath = _queries(tmp_path)
    f = Filter(must=[_cm()], must_not=[_cr(lt="hi")])
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=30, filter=f)]
    _differential(tmp_path, monkeypatch, cdir, qpath, searches, "legacy")


# ==========================================================================
# 5. a compacted call scores the way the full group does
# ==========================================================================
#
# Compaction may change only the query matrix's height and row positions:
# never the shared-Gram decision, the two-pass groups, or which kernel
# versions run (the setup phase plans those from the full group).

def _near_corpus(tmp_path, scale, spread, seed, n_files=6, rows=40):
    """Vectors clustered tightly around one large point: euclidean distances
    are then a small difference of large numbers, which makes a change of
    formula or of query-matrix shape visible in the ids."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal(DIM).astype(np.float32) * scale
    cdir = tmp_path / "near"
    cdir.mkdir()
    for i in range(n_files):
        vecs = (base + rng.standard_normal((rows, DIM)).astype(np.float32) * spread)
        _write(cdir / f"f{i}.parquet", vecs.astype(np.float32),
               id=pa.array([f"c{i}_{r}" for r in range(rows)]),
               cat=pa.array([CATS[i % 4]] * rows, pa.string()),
               num=pa.array([100 * i + r for r in range(rows)], pa.int64()),
               txt=pa.array(["beta"] * rows))
    return cdir, base, rng


def test_euclidean_member_keeps_its_formula_when_a_dot_member_is_dead(tmp_path,
                                                                      monkeypatch):
    """dot + euclidean in one group: dropping the dead dot member would leave
    euclidean alone and switch it from the shared-Gram formula to `cdist`
    (different ids at this scale). A group with a euclidean member is never
    compacted; dead files are still skipped whole."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir, base, rng = _near_corpus(tmp_path, 30.0, 1e-2, 7)
    n_q = 32
    qpath = tmp_path / "q.parquet"
    _write(qpath, (base + rng.standard_normal((n_q, DIM)).astype(np.float32) * 1e-2)
           .astype(np.float32),
           qid=pa.array([f"q{i}" for i in range(n_q)]),
           owner=pa.array(["x" if i < 16 else "y" for i in range(n_q)]),
           q_cat=pa.array(["a"] * n_q, pa.string()),
           lo=pa.array([-1.0] * n_q), hi=pa.array([1e9] * n_q))
    searches = [
        SearchSpec(name="a", vector_type="dense", metric="dot", k=10,
                   filter=Filter(must=[_cm()]), rows={"column": "owner", "isin": ["x"]}),
        SearchSpec(name="e", vector_type="dense", metric="euclidean", k=10,
                   filter=Filter(must=[_cr(gte="lo")]), rows={"column": "owner", "isin": ["y"]}),
    ]
    off, _ = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "off", searches), False)
    on, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "on", searches), True)
    tol = tolerance(DIM, norm_product(cdir, qpath))
    for name in off:
        assert_same_results(on[name], off[name], abs_tol=tol, label=name)
    assert st["groups_euclidean"] > 0 and st["groups_compacted"] == 0, st


@pytest.mark.parametrize("scale", [1.0, 30.0])
def test_euclidean_alone_is_never_compacted(tmp_path, monkeypatch, scale):
    """`cdist` depends on the query matrix's height and row positions."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir, base, rng = _near_corpus(tmp_path, scale, 1e-2 if scale > 1 else 1.0, 11)
    n_q = 64
    qpath = tmp_path / "q.parquet"
    _write(qpath, (base + rng.standard_normal((n_q, DIM)).astype(np.float32)
                   * (1e-2 if scale > 1 else 1.0)).astype(np.float32),
           qid=pa.array([f"q{i}" for i in range(n_q)]),
           q_cat=pa.array([CATS[i % 4] for i in range(n_q)], pa.string()))
    searches = [SearchSpec(name="e", vector_type="dense", metric="euclidean", k=10,
                           filter=Filter(must=[_cm()]))]
    off, _ = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "off", searches), False)
    on, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "on", searches), True)
    assert_same_results(on["e"], off["e"], abs_tol=tolerance(DIM, norm_product(cdir, qpath)),
                        label="e")
    assert st["groups_euclidean"] > 0 and st["groups_compacted"] == 0, st
    # the plan adds nothing for a group that is never compacted
    from types import SimpleNamespace
    plan = SimpleNamespace(searches=[], tp_groups=[], leaf_bits=[])
    Q = __import__("torch").zeros(n_q, DIM)
    C._file_skip_plan(plan, searches, [Q])
    assert plan.searches == [] and plan.tp_groups == []


def _interleaved_queries(tmp_path, n_q=48, dim=DIM, seed=9):
    """Owners alternate row by row, so two searches over owners x and y read
    interleaved rows of the shared query matrix (gathered selectors)."""
    rng = np.random.default_rng(seed)
    lo = [float(100 * (i % 6) + 5) for i in range(n_q)]
    qpath = tmp_path / f"qi{seed}.parquet"
    _write(qpath, rng.standard_normal((n_q, dim)).astype(np.float32),
           qid=pa.array([f"q{i}" for i in range(n_q)]),
           owner=pa.array(["x" if i % 2 else "y" for i in range(n_q)]),
           q_cat=pa.array([CATS[i % 4] for i in range(n_q)], pa.string()),
           lo=pa.array(lo), hi=pa.array([v + 140 for v in lo]))
    return qpath


def test_dropping_a_member_keeps_the_shared_gram(tmp_path, monkeypatch):
    """dot + cosine share one Gram. With the dot member dead in a file, the
    cosine member alone must still take the shared-Gram path, not the fused
    corpus-norm top-k the setup phase never planned for it."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path)
    qpath = _interleaved_queries(tmp_path)
    searches = [
        SearchSpec(name="sx", vector_type="dense", metric="dot", k=20,
                   filter=FILTERS["must"], rows={"column": "owner", "isin": ["x"]}),
        SearchSpec(name="sy", vector_type="dense", metric="cosine", k=20,
                   filter=FILTERS["range"], rows={"column": "owner", "isin": ["y"]}),
    ]
    alone, share = [], []
    real = C._compact_group

    def spy(*a, **k):
        cp = real(*a, **k)
        if isinstance(cp, C._Compaction):
            alone.append(len(cp.members) == 1)
        return cp

    real_group = C._process_batch_group

    def group(batch, *a, **k):
        out = real_group(batch, *a, **k)
        share.append(bool(getattr(batch, "share_gram", False)))
        return out

    monkeypatch.setattr(C, "_compact_group", spy)
    monkeypatch.setattr(C, "_process_batch_group", group)
    applied = {}
    outs = {}
    for on in (False, True):
        C._FUSE_CNORM["applied"] = 0
        share.clear()
        outs[on], _ = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / f"o{on}", searches), on)
        applied[on] = C._FUSE_CNORM["applied"]
        assert share and all(share), on
    assert any(alone), "no compacted file had a single live member"
    assert applied[False] == 0 and applied[True] == 0, applied
    tol = tolerance(DIM, norm_product(cdir, qpath))
    for name in outs[False]:
        assert_same_results(outs[True][name], outs[False][name], abs_tol=tol, label=name)


def _tp_cpu(monkeypatch):
    monkeypatch.setattr(twopass, "PAD_QUANTUM", 8)
    monkeypatch.setattr(twopass, "PAD_FLOOR", 8)
    monkeypatch.setattr(twopass, "PAD_SMALL", ())
    monkeypatch.setattr(twopass, "PADDED_MIN_QUERY_ROWS", 1)
    monkeypatch.setattr(twopass, "CPU_TILE", 16)
    monkeypatch.setattr(twopass, "TILE_CROSSOVER", 1.0)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_FORCE_ENGAGE", "1")
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    # The file skip only applies to per-query filters, and groups made only of
    # filtered searches score one-pass by default; allow the two-pass so these
    # tests cover how compaction and the two-pass interact.
    monkeypatch.setenv("NOVA_BF_TWOPASS_FILTERED", "1")
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")


def _compact_args(specs, n_q, qsel, file_live, cut=1.0):
    """`_compact_group`'s arguments for a CPU group sharing one random Q."""
    import torch

    k = 4
    Q = torch.randn(n_q, 64)
    hs = [n_q if q is None else (q.stop - q.start if isinstance(q, slice) else len(q))
          for q in qsel]
    qsel_np = [C._selector_rows(q, h) for q, h in zip(qsel, hs)]
    filts = list(dict.fromkeys(s.filter for s in specs))
    n = len(specs)
    return (list(range(n)), specs, file_live, qsel_np, qsel_np, [Q] * n, [None] * n,
            [torch.zeros(h, k, dtype=torch.int64) for h in hs],
            [torch.zeros(h, k, dtype=torch.int64) for h in hs],
            [torch.zeros(h, dtype=torch.int64) for h in hs],
            [None] * n, [None] * n, list(qsel), list(qsel), {f: None for f in filts},
            {f: {} for f in filts}, {f: n_q for f in filts}, {f: True for f in filts},
            "cpu", cut)


def _num_filter(col):
    return Filter(must=[FilterCondition(field="num", range_from_query=RangeFromQuery(gte=col))])


def test_compaction_that_would_lose_two_pass_is_refused(monkeypatch):
    """Two whole-matrix members whose live rows interleave would read the
    compacted matrix through gathered selectors, which turns the group's
    two-pass off: the group is left whole instead."""
    _tp_cpu(monkeypatch)
    FS.reset(True, 1.0)
    n_q = 64
    f1, f2 = _num_filter("a"), _num_filter("b")
    specs = [SearchSpec(name="x", vector_type="dense", metric="dot", k=4, filter=f1),
             SearchSpec(name="y", vector_type="dense", metric="dot", k=4, filter=f2)]
    live1 = np.zeros(n_q, bool)
    live1[0:20:2] = True
    live2 = np.zeros(n_q, bool)
    live2[1:20:2] = True
    args = _compact_args(specs, n_q, [None, None], {f1: live1, f2: live2})
    assert C._compact_group(*args) is None
    assert FS.usage()["groups_two_pass_kept"] == 1
    # with two-pass off for the run, the same group compacts
    monkeypatch.delenv("NOVA_BF_TWOPASS_ON_CPU")
    assert isinstance(C._compact_group(*args), C._Compaction)
    # the `slice-padded` floor: a compacted height below it would lose the
    # two-pass too
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", "slice-padded")
    monkeypatch.setattr(twopass, "PADDED_MIN_QUERY_ROWS", 48)
    live = np.zeros(n_q, bool)
    live[:10] = True
    one = [specs[0]]
    args = _compact_args(one, n_q, [None], {f1: live})
    assert twopass.padded_mode()
    assert C._compact_group(*args) is None
    monkeypatch.setattr(twopass, "PADDED_MIN_QUERY_ROWS", 16)
    assert isinstance(C._compact_group(*args), C._Compaction)


def test_compaction_never_gains_two_pass(monkeypatch):
    """A member reading scattered rows is not two-pass eligible. Compacted,
    its live rows can become one contiguous block, but the compacted call
    keeps the full group's (empty) two-pass set."""
    _tp_cpu(monkeypatch)
    FS.reset(True, 1.0)
    import torch

    n_q = 64
    f1 = _num_filter("a")
    specs = [SearchSpec(name="x", vector_type="dense", metric="dot", k=4, filter=f1)]
    idx = torch.arange(0, 64, 2)
    live = np.zeros(n_q, bool)           # filter rows are query rows here
    live[0:16:2] = True
    cp = C._compact_group(*_compact_args(specs, n_q, [idx], {f1: live}))
    assert isinstance(cp, C._Compaction)
    assert isinstance(cp.qsel[0], slice)        # eligible on its own ...
    assert cp.config.tp_keys == frozenset()     # ... but not in this call
    # 32 query rows, 8 live: 24 pairs not scored, padded from 8 to 16 rows
    st = FS.usage()
    assert (st["pairs_total"], st["pairs_live"], st["pairs_skipped"], st["rows_padded"]) \
        == (32, 8, 24, 8), st
    # all dead: every pair is left unscored
    assert C._compact_group(*_compact_args(specs, n_q, [idx], {f1: np.zeros(n_q, bool)})) \
        is C._ALL_DEAD
    assert FS.usage()["pairs_skipped"] == 24 + 32


def test_compaction_never_gains_two_pass_end_to_end(tmp_path, monkeypatch):
    """The same in a run: two searches over interleaved owners, with the row
    reordering off (the fallback layout), have gathered selectors and score
    in one pass; with the skip on, still no two-pass."""
    _tp_cpu(monkeypatch)
    monkeypatch.setenv("NOVA_BF_NO_ROW_REORDER", "1")
    dim = 64
    cdir = _corpus(tmp_path, rows=64, dim=dim)
    qpath = _interleaved_queries(tmp_path, dim=dim)
    searches = [
        SearchSpec(name="sx", vector_type="dense", metric="dot", k=5,
                   filter=FILTERS["must"], rows={"column": "owner", "isin": ["x"]}),
        SearchSpec(name="sy", vector_type="dense", metric="dot", k=5,
                   filter=FILTERS["range"], rows={"column": "owner", "isin": ["y"]}),
    ]
    kw = dict(dense_batch_size=32)
    outs, stats = {}, {}
    for on in (False, True):
        twopass.reset()
        outs[on], st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / f"o{on}", searches, **kw),
                            on)
        stats[on] = twopass.stats().get("slices_twopass", 0)
    assert st["groups_compacted"] > 0, st
    assert stats == {False: 0, True: 0}, stats
    _compare(cdir, qpath, outs[True], outs[False], "gain", "dot", dim=dim)


def test_two_pass_hint_is_kept_apart_and_counts_real_rows(tmp_path, monkeypatch):
    """A compacted group's live-fraction hint has its own entry (it must not
    bias the full group's) and is taken over its members' rows, not the
    padding."""
    _tp_cpu(monkeypatch)
    dim = 64
    cdir = _corpus(tmp_path, rows=64, dim=dim)
    qpath = _queries(tmp_path, n_q=48, dim=dim)
    searches = [SearchSpec(name="s", vector_type="dense", metric="dot", k=5,
                           filter=FILTERS["range"])]
    seen = []
    real = C._GroupConfig.mark_hints

    def mark(self, tp_groups, spec_qsel):
        real(self, tp_groups, spec_qsel)
        for g in tp_groups.values():
            seen.append((g["hint_key"], g["key"], g["hint_rows"], int(g["Q"].shape[0])))

    monkeypatch.setattr(C._GroupConfig, "mark_hints", mark)
    twopass.reset()
    _, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "o", searches,
                                   dense_batch_size=32), True)
    assert st["groups_compacted"] > 0 and seen, st
    assert all(hk != k for hk, k, _, _ in seen)
    assert any(rows < h for _, _, rows, h in seen), seen
    assert C._TP_LIVE_HINT.get(seen[0][0]) is not None


def test_cutoff_is_applied_to_live_rows_and_plans_only_usable_heights():
    assert FS.DEFAULT_CUTOFF == 1.0
    hs = FS.bucket_heights(5000)
    # 64 % live passes a 75 % cutoff even though its bucket (3760) is above it
    assert FS.bucket_for(3200, 5000, 0.75) == 3760
    assert FS.bucket_for(3751, 5000, 0.75) is None
    assert FS.usable_heights(5000, 0.75) == hs[:-1]
    assert FS.usable_heights(5000, 1.0) == hs
    assert FS.usable_heights(5000, 0.1) == hs[:1]
    # every usable height is reached by some live count, and no other is
    for n_full, cut in ((5000, 0.1), (5000, 0.3), (5000, 0.75), (5000, 1.0),
                        (4096, 513 / 4096), (4096, 512 / 4096)):
        reached = {FS.bucket_for(n, n_full, cut) for n in range(1, n_full)} - {None}
        assert reached == set(FS.usable_heights(n_full, cut)), (n_full, cut)
    # a cutoff of exactly one row past a bucket reaches the next bucket
    assert FS.usable_heights(4096, 513 / 4096) == [512, 1024]


# --------------------------------------------------------------------------
# kernel versions a compacted scan launches are in the setup phase's plan
# --------------------------------------------------------------------------

def _recorded_run(monkeypatch, cfg):
    """`run_compute` on CPU with the top-k and condition kernels replaced by
    recorders that also compute their outputs (as `test_precompile` does),
    and the setup phase's plan captured. Two-pass heights that ran are
    recorded too."""
    import test_precompile as P
    import torch

    from nova_bf import pq_mask
    from nova_bf import precompile as pc
    from nova_bf import topk_triton as tk

    got_plan, tp_heights = [], []
    with monkeypatch.context() as mp:
        inside = [False]

        def avail(scores, ordinal, k, scale=None, thr=None, enc=None, cscale=None):
            if inside[0]:
                return False
            n_q, n_cols = scores.shape
            return bool(scores.dtype is torch.float32 and scores.is_contiguous()
                        and ordinal.dtype is torch.int64 and ordinal.numel() == n_cols
                        and n_q > 0 and 0 < k <= n_cols <= tk.MAX_BLOCK
                        and (thr is None or thr.is_contiguous())
                        and (scale is None or scale.is_contiguous())
                        and (cscale is None or cscale.is_contiguous())
                        and (enc is None or tk._enc_ok(enc, n_cols, scores.device)))

        rec_tk = P.Running(tk._cutfill, P._cutfill_reference(inside))
        rec_leaf = P.Running(pq_mask._leaf_bits, P._leaf_bits_reference)
        mp.setattr(tk, "_available", avail)
        mp.setattr(tk, "_cutfill", rec_tk)
        mp.setattr(tk, "_BM_UNAVAILABLE", None)
        mp.setattr(pq_mask, "_leaf_bits", rec_leaf)
        mp.setattr(pq_mask, "_kernel_ok", lambda t: pq_mask._leaf_bits is not None)
        mp.setattr(C, "_setup_phase_runs", lambda device: True)

        def prepare(cfg, device, plan=None, plan_error=None):
            assert plan_error is None, plan_error
            got_plan.append(plan)
            return {}

        mp.setattr(pc, "prepare", prepare)
        real_cert = C._tp_cert_key

        def cert(g, sl, device):
            tp_heights.append(int(g["Q"].shape[0]))
            return real_cert(g, sl, device)

        mp.setattr(C, "_tp_cert_key", cert)
        out = {n: pq.read_table(p) for n, p in C.run_compute(cfg).items()}
        st = FS.usage()
    plan = got_plan[0]
    missing = P.recorded_keys(rec_tk) - P.keys(pc._topk_items(plan))
    assert not missing, sorted(missing, key=repr)[:3]
    missing = P.recorded_keys(rec_leaf) - P.keys(pc._leaf_items(plan))
    assert not missing, sorted(missing, key=repr)[:3]
    planned_rows = {int(g["rows"]) for g in plan.tp_groups}
    assert set(tp_heights) <= planned_rows, (sorted(set(tp_heights)), sorted(planned_rows))
    return out, st, rec_tk, set(tp_heights)


@pytest.mark.parametrize("case", ["single", "dot_cos_one_dead", "fallback", "overlap"])
def test_compacted_scan_launches_only_planned_kernels(tmp_path, monkeypatch, case):
    """Under NOVA_BF_STRICT_NO_COMPILE a launch outside the plan fails the
    run, so every top-k and condition-kernel version (and two-pass height) a
    compacted scan uses must be planned: a single search; dot + cosine with
    one member dead in some files; scattered (gathered) selectors; two
    whole-matrix members with overlapping live rows."""
    from nova_bf import pq_mask

    for k in ("NOVA_BF_NO_TOPK_KERNEL", "NOVA_BF_NO_PRUNE", "NOVA_BF_FUSE_CNORM",
              "NOVA_BF_NO_GPU_COMBO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NOVA_BF_PQ_MASK", "packed")
    _tp_cpu(monkeypatch)
    monkeypatch.delenv("NOVA_BF_TWOPASS_FORCE_ENGAGE")
    dim = 64
    cdir = _corpus(tmp_path, rows=64, dim=dim)
    if case == "single":
        qpath = _queries(tmp_path, n_q=48, dim=dim)
        searches = [SearchSpec(name="s", vector_type="dense", metric="cosine", k=5,
                               filter=FILTERS["must"])]
    elif case in ("dot_cos_one_dead", "fallback"):
        if case == "fallback":
            monkeypatch.setenv("NOVA_BF_NO_ROW_REORDER", "1")
        qpath = _interleaved_queries(tmp_path, dim=dim)
        searches = [
            SearchSpec(name="sx", vector_type="dense", metric="dot", k=5,
                       filter=FILTERS["must"], rows={"column": "owner", "isin": ["x"]}),
            SearchSpec(name="sy", vector_type="dense",
                       metric="cosine" if case == "dot_cos_one_dead" else "dot", k=5,
                       filter=FILTERS["range"], rows={"column": "owner", "isin": ["y"]}),
        ]
    else:
        qpath = _queries(tmp_path, n_q=48, dim=dim)
        searches = [
            SearchSpec(name="s1", vector_type="dense", metric="dot", k=5,
                       filter=FILTERS["must"]),
            SearchSpec(name="s2", vector_type="dense", metric="dot", k=5,
                       filter=FILTERS["range"]),
        ]
    monkeypatch.setenv(FS.ENV, "1")
    monkeypatch.setenv(FS.CUTOFF_ENV, "1.0")
    twopass.reset()
    on, st, rec_tk, heights = _recorded_run(
        monkeypatch, _cfg(cdir, qpath, tmp_path / "on", searches, dense_batch_size=32))
    assert pq_mask.mode("cpu") == "packed" and rec_tk.calls
    assert st["groups_compacted"] + st["groups_two_pass_kept"] > 0, st
    if case == "single":
        assert st["groups_compacted"] > 0 and any(h < 48 for h in heights), (st, heights)
    if case == "dot_cos_one_dead":
        assert st["groups_compacted"] > 0, st
    monkeypatch.setenv(FS.ENV, "0")
    off = {n: pq.read_table(p)
           for n, p in C.run_compute(_cfg(cdir, qpath, tmp_path / "off", searches,
                                          dense_batch_size=32)).items()}
    _compare(cdir, qpath, on, off, case, "dot", dim=dim)


def test_full_height_filters_copy_and_narrow_only_their_own_conditions(tmp_path,
                                                                         monkeypatch):
    """A filter over every query row holds the run-wide per-query state (every
    filter's conditions). Its host copy and its narrowed device state must
    hold only its own conditions, and a state shared by several filters is
    copied to the host once."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    cdir = _corpus(tmp_path)
    qpath = _queries(tmp_path)
    fs = [FILTERS["must"], FILTERS["any_not"], FILTERS["should"]]
    searches = [SearchSpec(name=f"s{i}", vector_type="dense", metric="dot", k=5, filter=f)
                for i, f in enumerate(fs)]
    built = [0]
    real_init = FS.HostLeafState.__init__

    def init(self, st):
        built[0] += 1
        real_init(self, st)

    monkeypatch.setattr(FS.HostLeafState, "__init__", init)
    narrowed = []
    real = C._compact_group

    def spy(*a, **k):
        cp = real(*a, **k)
        if isinstance(cp, C._Compaction):
            for f, d in cp.query_gpu_by_filter.items():
                narrowed.append((f, set(d)))
        return cp

    monkeypatch.setattr(C, "_compact_group", spy)
    _, st = _run(monkeypatch, _cfg(cdir, qpath, tmp_path / "o", searches), True)
    per_query = {c for f in fs for c in f.all_conditions()
                 if c.match_from_query is not None or c.range_from_query is not None}
    assert st["groups_compacted"] > 0, st
    assert 0 < built[0] <= len(per_query), (built[0], len(per_query))
    assert narrowed and {f for f, _ in narrowed} >= set(fs)
    for f, conds in narrowed:
        if f in fs:
            assert conds <= set(f.all_conditions()), f
