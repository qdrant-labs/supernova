"""The two per-query filter mask paths (`NOVA_BF_PQ_MASK`) give identical output.

`nosync` builds bool masks, folds slices with no allowed cell as all -inf,
and fills `-inf` into the scores (in place where the score matrix is
private); `packed` builds packed bits and applies them inside the top-K
(here, on CPU, on the portable path at the key level;
`test_pq_mask_interpret.py` runs the Triton kernels). Every written output
file must be identical between them, and both must match `_naive`, an
independent numpy top-k over the fixture's filters written out by hand.

The fixtures are built to hit every case the change touches: slices in which
every cell is excluded for a filter (and, with union compaction, off-byte
slice starts), a tail slice, queries with no allowed row, queries with fewer
than k hits, k above the slice width (the narrow `pack` path), `rows:` query
subsets, several searches sharing one filter, cosine and dot, structured
per-query leaves (range, scalar match, MatchAny) under must/should/must_not,
per-query text, the plan and non-plan GPU routes and the CPU packed route, a
cosine corpus row whose norm overflows to inf, a float16 corpus, pruning on
and off, `tiebreak: id`, partial (multi-job) outputs and the CPU two-pass.
"""

from __future__ import annotations

import glob

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")

from nova_bf import compute as C  # noqa: E402
from nova_bf import pq_mask, twopass  # noqa: E402
from nova_bf.config import (  # noqa: E402
    BruteForceConfig, CorpusConfig, Filter, FilterCondition, OutputConfig,
    ParamsConfig, QueriesConfig, RangeFromQuery, RowSelector, SearchSpec,
)

N, D, NQ = 150, 8, 40
TENANTS = ["A", "B", "C", "D", "E"]
WORDS = ["red", "blue", "green", "red blue", "x", "green red", "blue x"]

F_RANGE = Filter(must=[FilterCondition(field="score",
                                       range_from_query=RangeFromQuery(gte="lo", lt="hi"))])
F_MATCH = Filter(must=[FilterCondition(field="tenant", match_from_query="q_tenant")])
F_ANY = Filter(must=[FilterCondition(field="tenant", match_from_query="q_tenants")],
               must_not=[FilterCondition(field="day",
                                         range_from_query=RangeFromQuery(gt="q_day"))])
F_MIX = Filter(
    must=[FilterCondition(field="score", range_from_query=RangeFromQuery(gte="lo"))],
    should=[FilterCondition(field="tenant", match_from_query="q_tenant"),
            FilterCondition(field="tenant", match_from_query="q_tenants")],
    must_not=[FilterCondition(field="tenant", match="E")])
F_TEXT = Filter(must=[FilterCondition(field="text", match_text_from_query="kw"),
                      FilterCondition(field="score", range_from_query=RangeFromQuery(lt="hi"))])
F_TEXT_ONLY = Filter(must=[FilterCondition(field="text", match_text_from_query="kw")])
# Text with a static leaf and no per-query structured leaf: with the GPU
# combine off it is built on the host as a `PackedRowMask`, and no query
# allows tenant E, so union compaction drops every fifth row.
F_HOST = Filter(must=[FilterCondition(field="text", match_text_from_query="kw")],
                must_not=[FilterCondition(field="tenant", match="E")])


def _dataset(tmp_path, *, corpus_dtype=np.float32, overflow_row=False, n_files=1, dim=D):
    rng = np.random.default_rng(11)
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    X = rng.standard_normal((N, dim)).astype(np.float32)
    # A few exact duplicates: real score ties, decided by the tie-break.
    X[100:104] = X[10:14]
    if overflow_row:
        X[77] = 1e20          # finite values, but the norm overflows to inf
    score = rng.random(N).round(2)
    score[:40] = -1.0         # below every query's bound: slices fully excluded
    tenant = [TENANTS[i % 5] for i in range(N)]
    for i in range(40):
        tenant[i] = "Z"       # no query asks for Z
    day = rng.integers(0, 30, N)
    text = [WORDS[i % len(WORDS)] for i in range(N)]
    pa_type = pa.float16() if corpus_dtype == np.float16 else pa.float32()
    bounds = np.linspace(0, N, n_files + 1).astype(int)
    for fi in range(n_files):
        a, b = bounds[fi], bounds[fi + 1]
        pq.write_table(pa.table({
            "id": [f"d{i:04d}" for i in range(a, b)],
            "dense": pa.array(X[a:b].astype(corpus_dtype).tolist(), pa.list_(pa_type)),
            "score": pa.array(score[a:b]),
            "tenant": tenant[a:b],
            "day": pa.array(day[a:b], pa.int64()),
            "text": text[a:b],
        }), cdir / f"part{fi}.parquet")
    Q = rng.standard_normal((NQ, dim)).astype(np.float32)
    lo = rng.random(NQ).round(2)
    hi = (lo + rng.random(NQ) * 0.6).round(2)
    lo[3] = hi[3] = 0.5       # empty range: no allowed row at all
    hi[5] = lo[5] + 0.02      # very narrow: fewer than k hits
    q_tenant = [TENANTS[i % 5] for i in range(NQ)]
    q_tenant[7] = "nobody"
    q_tenants = [[TENANTS[i % 5], TENANTS[(i + 2) % 5]] for i in range(NQ)]
    q_tenants[4] = []         # MatchAny with an empty list: matches nothing
    q_tenants[9] = ["nobody"]
    kw = [WORDS[(i * 3) % len(WORDS)].split()[0] for i in range(NQ)]
    kw[11] = "absent"
    qpath = tmp_path / "q.parquet"
    pq.write_table(pa.table({
        "qid": [f"q{i}" for i in range(NQ)],
        "dense": pa.array(Q.tolist(), pa.list_(pa.float32())),
        "lo": pa.array(lo), "hi": pa.array(hi),
        "q_tenant": q_tenant,
        "q_tenants": pa.array(q_tenants, pa.list_(pa.string())),
        "q_day": pa.array(rng.integers(0, 30, NQ), pa.int64()),
        "kw": kw,
        "grp": ["t" if i % 3 else "s" for i in range(NQ)],
    }), qpath)
    return str(cdir), str(qpath)


def _searches(baseline: bool, metrics: str = "mixed"):
    """`metrics`: "mixed" (dot and cosine share one Gram per slice), or one
    metric for every search (cosine then takes the fused corpus-norm path)."""
    out = _searches_mixed(baseline)
    if metrics != "mixed":
        out = [s.model_copy(update={"metric": metrics}) for s in out]
    return out


def _searches_mixed(baseline: bool):
    sub_t = RowSelector(column="grp", isin=["t"])
    sub_s = RowSelector(column="grp", isin=["s"])
    out = [
        SearchSpec(name="range_dot", vector_type="dense", metric="dot", k=5, filter=F_RANGE),
        # shares F_RANGE: another metric and a query subset
        SearchSpec(name="range_cos_t", vector_type="dense", metric="cosine", k=6,
                   filter=F_RANGE, rows=sub_t),
        SearchSpec(name="match_cos", vector_type="dense", metric="cosine", k=5, filter=F_MATCH),
        SearchSpec(name="any_dot_s", vector_type="dense", metric="dot", k=7, filter=F_ANY,
                   rows=sub_s),
        SearchSpec(name="mix_cos", vector_type="dense", metric="cosine", k=3, filter=F_MIX),
        # k above the slice width: the narrow path
        SearchSpec(name="mix_wide", vector_type="dense", metric="dot", k=20, filter=F_MIX),
        SearchSpec(name="text_dot", vector_type="dense", metric="dot", k=4, filter=F_TEXT),
        SearchSpec(name="text_only_cos", vector_type="dense", metric="cosine", k=4,
                   filter=F_TEXT_ONLY),
    ]
    if baseline:
        # An unfiltered member keeps every row (no union compaction), so whole
        # slices of the corpus are excluded for the filters above.
        out.append(SearchSpec(name="all", vector_type="dense", metric="dot", k=5))
    return out


def _run(tmp_path, cdir, qpath, tag, mode, monkeypatch, *, baseline=True, batch=16,
         tiebreak="ordinal", num_jobs=None, searches=None, metrics="mixed"):
    monkeypatch.setenv("NOVA_BF_PQ_MASK", mode)
    out = tmp_path / f"out_{tag}_{mode}"
    params = {"dense_batch_size": batch, "io_workers": 1, "threshold_exchange": False,
              "tiebreak": tiebreak}
    cfg = BruteForceConfig(
        corpus=CorpusConfig(path=cdir, id_column="id", dense_column="dense"),
        queries=QueriesConfig(path=qpath, id_column="qid", dense_column="dense"),
        output=OutputConfig(path=str(out)),
        searches=searches if searches is not None else _searches(baseline, metrics),
        params=ParamsConfig(**params),
    )
    kw = {} if num_jobs is None else {"num_jobs": num_jobs, "job_rank": 0}
    paths = C.run_compute(cfg, **kw)
    return {n: pq.read_table(p) for n, p in paths.items()}


def _assert_same(got, want, what):
    assert set(got) == set(want), what
    for name in want:
        a, b = got[name], want[name]
        assert a.schema.names == b.schema.names, (what, name)
        for col in b.schema.names:
            assert a[col].equals(b[col]), (what, name, col,
                                           a[col].to_pylist()[:3], b[col].to_pylist()[:3])


def _naive(cdir, qpath, searches):
    """Independent top-k per search: numpy float64 scores over each query's
    allowed rows (the fixture's filters, written out by hand), best score
    first, the lower corpus row on a tie. Per query: the top-k ids, their
    scores, and every allowed id's score."""
    files = sorted(glob.glob(f"{cdir}/*.parquet"))
    t = pa.concat_tables([pq.read_table(f) for f in files])
    X = np.array(t["dense"].to_pylist(), dtype=np.float64)
    ids = t["id"].to_pylist()
    score = np.array(t["score"].to_pylist())
    tenant = np.array(t["tenant"].to_pylist())
    day = np.array(t["day"].to_pylist())
    toks = [set(s.split()) for s in t["text"].to_pylist()]
    q = pq.read_table(qpath).to_pydict()
    Q = np.array(q["dense"], dtype=np.float64)

    def keep(f, i):
        lo, hi = q["lo"][i], q["hi"][i]
        if f == F_RANGE:
            return (score >= lo) & (score < hi)
        if f == F_MATCH:
            return tenant == q["q_tenant"][i]
        if f == F_ANY:
            return np.isin(tenant, q["q_tenants"][i]) & ~(day > q["q_day"][i])
        if f == F_MIX:
            return ((score >= lo)
                    & ((tenant == q["q_tenant"][i]) | np.isin(tenant, q["q_tenants"][i]))
                    & (tenant != "E"))
        text = np.array([q["kw"][i] in s for s in toks])
        if f == F_TEXT:
            return text & (score < hi)
        if f == F_TEXT_ONLY:
            return text
        if f == F_HOST:
            return text & (tenant != "E")
        assert f is None, f
        return np.ones(len(ids), bool)

    out = {}
    for s in searches:
        got = {}
        for i, qid in enumerate(q["qid"]):
            if s.rows is not None and q[s.rows.column][i] not in s.rows.isin:
                continue
            sc = X @ Q[i]
            if s.metric == "cosine":
                sc = sc / (np.linalg.norm(X, axis=1) * np.linalg.norm(Q[i]))
            allowed = np.flatnonzero(keep(s.filter, i))
            idx = allowed[np.lexsort((allowed, -sc[allowed]))][: s.k]
            got[qid] = ([ids[j] for j in idx], sc[idx],
                        {ids[j]: sc[j] for j in allowed})
        out[s.name] = got
    return out


def _assert_naive(tables, want, what):
    """Output is a correct top-k against `_naive`: as many hits, each an
    allowed row whose float64 score is the expected one at its rank, no row
    twice, and the reported scores to float32 rounding. Ids are compared
    through their scores because duplicate corpus rows score equal in
    float64 but can differ in the last float32 bit with their place in a
    slice, which then decides their order."""
    assert set(tables) == set(want), what
    for name, rows in want.items():
        got = {r["query_id"]: r for r in tables[name].to_pylist()}
        assert set(got) == set(rows), (what, name)
        for qid, (ids, sc, allowed) in rows.items():
            ctx = str((what, name, qid))
            hit = got[qid]["hit_ids"]
            assert len(hit) == len(ids) and len(set(hit)) == len(hit), ctx
            assert all(h in allowed for h in hit), ctx
            np.testing.assert_allclose([allowed[h] for h in hit], sc, rtol=1e-5,
                                       atol=1e-5, err_msg=ctx)
            np.testing.assert_allclose(got[qid]["hit_scores"], sc, rtol=1e-5, atol=1e-5,
                                       err_msg=ctx)


def _hits(tables):
    return sum(len(h) for t in tables.values() for h in t["hit_ids"].to_pylist())


VARIANTS = {
    "plain": {},
    "no_combo": {"NOVA_BF_NO_GPU_COMBO": "1"},
    "unfused": {"NOVA_BF_FUSE_CNORM": "0"},
    "no_prune": {"NOVA_BF_NO_PRUNE": "1"},
}


@pytest.mark.parametrize("metrics", ["mixed", "cosine", "dot"])
@pytest.mark.parametrize("baseline", [True, False])
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_modes_identical(tmp_path, monkeypatch, variant, baseline, metrics):
    for k, v in VARIANTS[variant].items():
        monkeypatch.setenv(k, v)
    cdir, qpath = _dataset(tmp_path)
    want = _run(tmp_path, cdir, qpath, "v", "nosync", monkeypatch, baseline=baseline,
                metrics=metrics)
    assert _hits(want) > 0
    # the fixture really has queries with zero and with fewer than k hits
    rd = want["range_dot"]["hit_ids"].to_pylist()
    assert len(rd[3]) == 0 and any(0 < len(h) < 5 for h in rd)
    _assert_naive(want, _naive(cdir, qpath, _searches(baseline, metrics)),
                  (variant, baseline, metrics, "nosync"))
    got = _run(tmp_path, cdir, qpath, "v", "packed", monkeypatch, baseline=baseline,
               metrics=metrics)
    _assert_same(got, want, (variant, baseline, metrics, "packed"))


@pytest.mark.parametrize("metrics", ["mixed", "cosine"])
@pytest.mark.parametrize("case", ["fp16", "overflow", "id_tiebreak", "partial", "files",
                                  "batch_odd"])
def test_modes_identical_more(tmp_path, monkeypatch, case, metrics):
    kw_ds, kw_run = {}, {"metrics": metrics}
    if case == "fp16":
        kw_ds["corpus_dtype"] = np.float16
    elif case == "overflow":
        kw_ds["overflow_row"] = True
    elif case == "id_tiebreak":
        kw_run["tiebreak"] = "id"
    elif case == "partial":
        kw_run["num_jobs"] = 2
    elif case == "files":
        kw_ds["n_files"] = 3
    elif case == "batch_odd":
        kw_run["batch"] = 13       # slice starts off the byte grid
    cdir, qpath = _dataset(tmp_path, **kw_ds)
    want = _run(tmp_path, cdir, qpath, case, "nosync", monkeypatch, **kw_run)
    assert _hits(want) > 0
    # The overflowing norm is finite in float64, and a partial output holds
    # one rank's share of the corpus: neither has a `_naive` counterpart.
    if case not in ("overflow", "partial"):
        _assert_naive(want, _naive(cdir, qpath, _searches(True, metrics)), (case, "nosync"))
    got = _run(tmp_path, cdir, qpath, case, "packed", monkeypatch, **kw_run)
    _assert_same(got, want, (case, "packed"))


@pytest.mark.parametrize("n_files", [1, 3])
@pytest.mark.parametrize("batch", [13, 21])
@pytest.mark.parametrize("baseline", [True, False])
def test_host_masks_at_off_byte_and_scattered_rows(tmp_path, monkeypatch, baseline, batch,
                                                   n_files):
    """Host-side per-query masks (`PackedRowMask`, GPU combine off) through
    both paths. Slices of 13 or 21 rows, and files of 50 rows, start off the
    byte grid, so a contiguous slice's bits are shifted down by `r0 & 7`;
    without an unfiltered search, union compaction leaves scattered rows,
    whose bits are gathered one by one (`_gather_row_bits`), for members
    with and without a `rows` subset."""
    monkeypatch.setenv("NOVA_BF_NO_GPU_COMBO", "1")
    cdir, qpath = _dataset(tmp_path, n_files=n_files)
    searches = [
        SearchSpec(name="host_dot", vector_type="dense", metric="dot", k=5, filter=F_HOST),
        SearchSpec(name="host_cos_t", vector_type="dense", metric="cosine", k=4,
                   filter=F_HOST, rows=RowSelector(column="grp", isin=["t"])),
        SearchSpec(name="host_dot_s", vector_type="dense", metric="dot", k=3,
                   filter=F_HOST, rows=RowSelector(column="grp", isin=["s"])),
        # k above the slice width: the narrow path
        SearchSpec(name="host_wide", vector_type="dense", metric="dot", k=25,
                   filter=F_HOST),
    ]
    if baseline:
        searches.append(SearchSpec(name="all", vector_type="dense", metric="dot", k=5))
    want = _naive(cdir, qpath, searches)
    res = {}
    for mode in ("nosync", "packed"):
        res[mode] = _run(tmp_path, cdir, qpath, "host", mode, monkeypatch, batch=batch,
                         searches=searches)
        assert _hits(res[mode]) > 0
        _assert_naive(res[mode], want, (baseline, batch, n_files, mode))
    _assert_same(res["packed"], res["nosync"], (baseline, batch, n_files))


def test_overflow_row_takes_the_fused_path_when_packed(tmp_path, monkeypatch):
    """With a corpus norm of inf, nosync scores that slice unfused; packed
    keeps the fused divide (its mask is applied after it) -- same output,
    checked above; here only that the paths really differ."""
    cdir, qpath = _dataset(tmp_path, overflow_row=True)
    counts = {}
    for mode in ("nosync", "packed"):
        C._FUSE_CNORM["applied"] = C._FUSE_CNORM["skipped"] = 0
        _run(tmp_path, cdir, qpath, "ov", mode, monkeypatch, metrics="cosine")
        counts[mode] = dict(C._FUSE_CNORM)
    assert counts["nosync"]["applied"] > 0
    assert counts["packed"]["applied"] > counts["nosync"]["applied"]


@pytest.fixture
def cpu_twopass(monkeypatch):
    """Two-pass on CPU at fixture scale (as in `test_pass_one_pipeline.py`).

    Filtered and unfiltered searches score in separate batch groups, and a
    group whose members all carry a filter is one-pass unless
    `NOVA_BF_TWOPASS_FILTERED` allows it; the tests below are about masks
    meeting the two-pass, so they allow it."""
    monkeypatch.setenv("NOVA_BF_TWOPASS_FILTERED", "1")
    monkeypatch.setattr(twopass, "PAD_QUANTUM", 8)
    monkeypatch.setattr(twopass, "PAD_FLOOR", 8)
    monkeypatch.setattr(twopass, "PAD_SMALL", ())
    monkeypatch.setattr(twopass, "PADDED_MIN_QUERY_ROWS", 1)
    monkeypatch.setattr(twopass, "CPU_TILE", 16)
    monkeypatch.setattr(twopass, "TILE_CROSSOVER", 1.0)
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")


@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_modes_identical_with_twopass(tmp_path, monkeypatch, cpu_twopass, metric):
    """One metric per run: several metrics share one Gram, which keeps the
    two-pass off unless every group engages."""
    cdir, qpath = _dataset(tmp_path, n_files=2, dim=64)
    searches = [
        SearchSpec(name="range_dot", vector_type="dense", metric="dot", k=3, filter=F_RANGE),
        # (no `rows:` subsets here: a scattered subset keeps its score group
        # off the two-pass on CPU, where rows are not reordered)
        SearchSpec(name="match_dot", vector_type="dense", metric="dot", k=3, filter=F_MATCH),
        SearchSpec(name="mix_cos", vector_type="dense", metric="cosine", k=3, filter=F_MIX),
        SearchSpec(name="text_cos", vector_type="dense", metric="cosine", k=2, filter=F_TEXT),
        SearchSpec(name="all", vector_type="dense", metric="dot", k=3),
    ]
    searches = [x.model_copy(update={"metric": metric}) for x in searches]
    results = {}
    # the packed mask must follow the two-pass row compaction (`dst`)
    followed = []
    real = pq_mask.CellBits.index_select
    monkeypatch.setattr(pq_mask.CellBits, "index_select",
                        lambda self, idx: followed.append(1) or real(self, idx))
    for mode in ("nosync", "packed"):
        twopass.reset()
        results[mode] = _run(tmp_path, cdir, qpath, "tp", mode, monkeypatch,
                             searches=searches, batch=40)
        assert twopass._STATS["slices_twopass"] > 0, (mode, {k: v for k, v in twopass._STATS.items() if v})
    assert followed
    _assert_naive(results["nosync"], _naive(cdir, qpath, searches), ("twopass", "nosync"))
    _assert_same(results["packed"], results["nosync"], ("twopass", "packed"))


# --- unit layer ---------------------------------------------------------------


@pytest.mark.parametrize("bad", ["bogus", "legacy"])
def test_mode_switch(monkeypatch, tmp_path, bad):
    assert pq_mask.MODES == ("nosync", "packed")
    for m in pq_mask.MODES:
        monkeypatch.setenv(pq_mask.MODE_ENV, m)
        assert pq_mask.mode() == m and pq_mask.mode("cuda") == m
    monkeypatch.setenv(pq_mask.MODE_ENV, bad)
    with pytest.raises(ValueError, match="NOVA_BF_PQ_MASK must be one of nosync, packed"):
        pq_mask.mode()
    # rejected by run_compute before anything is read
    with pytest.raises(ValueError, match="NOVA_BF_PQ_MASK"):
        C.run_compute(BruteForceConfig(
            corpus=CorpusConfig(path=str(tmp_path / "missing"), id_column="id"),
            queries=QueriesConfig(path=str(tmp_path / "missing.parquet"), id_column="qid"),
            output=OutputConfig(path=str(tmp_path / "out")),
            searches=[SearchSpec(name="s", vector_type="dense", metric="dot", k=1)]))
    monkeypatch.delenv(pq_mask.MODE_ENV)
    # unset: packed only for a CUDA run where the Triton top-K kernel can run
    from nova_bf import topk_triton
    assert pq_mask.mode("cpu") == "nosync" and pq_mask.mode(None) == "nosync"
    assert pq_mask.mode("cuda") == ("packed" if topk_triton.kernel_may_apply() else "nosync")
    monkeypatch.setattr(topk_triton, "kernel_may_apply", lambda: True)
    assert pq_mask.mode("cuda:0") == "packed" and pq_mask.mode("cpu") == "nosync"


def test_effective_mode_after_bitmask_failure(monkeypatch):
    from nova_bf import topk_triton
    pq_mask.reset_usage()
    assert pq_mask.effective("packed") == "packed"
    monkeypatch.setattr(topk_triton, "_BM_UNAVAILABLE", "boom")
    assert pq_mask.effective("packed") == "nosync"
    assert pq_mask.effective("nosync") == "nosync"
    u = pq_mask.usage()
    assert u["packed_to_nosync"] and u["modes"] == ["nosync", "packed"]
    pq_mask.reset_usage()


def test_manifest_records_the_path(tmp_path, monkeypatch):
    import json
    cdir, qpath = _dataset(tmp_path)
    for mode in ("nosync", "packed"):
        _run(tmp_path, cdir, qpath, "man", mode, monkeypatch)
        man = json.loads(next((tmp_path / f"out_man_{mode}").rglob("*manifest*.json"))
                         .read_text())
        u = man["params"]["kernels"]["per_query_mask"]
        assert u["configured"] == mode and u["modes"] == [mode], u
        assert u["packed_to_nosync"] is False
        # forcing `nosync` is what switches the packed path off
        assert u["permitted"] is (mode == "packed"), u


@pytest.mark.parametrize("n", [1, 7, 8, 9, 15, 16, 17, 64, 77])
@pytest.mark.parametrize("off", range(8))
def test_pack_shift_unpack_roundtrip(n, off):
    rng = np.random.default_rng(n * 8 + off)
    full = rng.random((5, off + n)) < 0.5
    P = torch.from_numpy(np.packbits(full, axis=1))
    got = pq_mask.unpack(pq_mask.shift_to_zero(P, off, n), n)
    np.testing.assert_array_equal(got.numpy(), full[:, off:])
    again = pq_mask.pack_cols(torch.from_numpy(full[:, off:].copy()), n)
    np.testing.assert_array_equal(pq_mask.unpack(again, n).numpy(), full[:, off:])


def test_combine_ops():
    a = torch.tensor([[0b11001010]], dtype=torch.uint8)
    b = torch.tensor([[0b10100110]], dtype=torch.uint8)
    assert pq_mask.combine(None, b, "and").item() == b.item()
    assert pq_mask.combine(None, b, "andnot").item() == (~b).item()
    assert pq_mask.combine(a, b, "and").item() == 0b10000010
    assert pq_mask.combine(a, b, "or").item() == 0b11101110
    assert pq_mask.combine(a, b, "andnot").item() == 0b01001000


def test_mask_keys_equals_fill_before_pack():
    from nova_bf.tiebreak import pack

    rng = np.random.default_rng(5)
    s = torch.from_numpy(rng.standard_normal((6, 21)).astype(np.float32))
    s[0, 3] = float("-inf")
    s[1, 4] = float("nan")
    ordv = torch.from_numpy(rng.permutation(1000)[:21].astype(np.int64))
    keep = torch.from_numpy(rng.random((6, 21)) < 0.4)
    keep[2] = False
    scale = torch.from_numpy(rng.random(6).astype(np.float32) + 0.5)
    scale[3], scale[4], scale[5] = 0.0, float("inf"), float("nan")   # odd query norms
    cscale = torch.from_numpy(rng.random(21).astype(np.float32) + 0.5)
    cscale[7] = 0.0
    for sc, cs in ((None, None), (scale, None), (None, cscale), (scale, cscale)):
        want = pack(s.masked_fill(~keep, float("-inf")), ordv, sc, cs)
        got = pq_mask.mask_keys(pack(s, ordv, sc, cs), keep, ordv, sc)
        assert torch.equal(got, want)


@pytest.mark.parametrize("n_cols", [5, 8, 13, 40])
@pytest.mark.parametrize("prune", [False, True])
def test_pack_topk_portable_bmask(n_cols, prune):
    """`pack_topk(bmask=)` on the portable path == fill with -inf first."""
    from nova_bf.tiebreak import pack_topk, sentinel_key

    rng = np.random.default_rng(n_cols)
    k = 4
    s = torch.from_numpy(rng.standard_normal((7, n_cols)).astype(np.float32))
    s[:, 1] = s[:, 2]                      # ties
    s[0, 0] = float("-inf")
    ordv = torch.from_numpy(rng.permutation(10 * n_cols)[:n_cols].astype(np.int64))
    keep = torch.from_numpy(rng.random((7, n_cols)) < 0.5)
    keep[3] = False                        # a row with no allowed cell
    keep[4, :2] = True
    keep[4, 2:] = False                    # fewer than k allowed cells
    bits = pq_mask.CellBits(pq_mask.pack_cols(keep, n_cols), n_cols)
    thr = sentinel_key((7,), "cpu") if prune else None
    w = pack_topk(s.masked_fill(~keep, float("-inf")), ordv, k,
                  thr=None if thr is None else thr.clone())
    g = pack_topk(s, ordv, k, thr=None if thr is None else thr.clone(), bmask=bits)
    for a, b in zip(g, w):
        assert (a is None and b is None) or torch.equal(a, b)


def test_all_excluded_slices_are_folded_not_skipped(tmp_path, monkeypatch):
    """The fixture really has slices whose every cell is excluded for a
    GPU-built filter: both paths fold them (no device read to skip them),
    and `test_modes_identical` shows the output still matches `_naive`."""
    cdir, qpath = _dataset(tmp_path)
    seen: dict = {}
    current = [None]

    class Rec(C._SliceFilters):
        __slots__ = ()

        def select(self, m):
            got = super().select(m)
            cm = got[2]
            if cm is None:
                kind = "skipped" if got[0] is None else "unmasked"
            elif isinstance(cm, pq_mask.CellBits):
                kind = "folded" if not cm.unpack().any() else "masked"
            else:
                assert isinstance(cm, C._Excluded), type(cm)
                kind = "folded" if cm.mask.all() else "masked"
            seen.setdefault(current[0], set()).add(kind)
            return got

    monkeypatch.setattr(C, "_SliceFilters", Rec)
    for mode in ("nosync", "packed"):
        current[0] = mode
        _run(tmp_path, cdir, qpath, "fold", mode, monkeypatch)
    assert "folded" in seen["nosync"] and "folded" in seen["packed"]
    assert "masked" in seen["nosync"] and "masked" in seen["packed"]



@pytest.mark.parametrize("rescore", ["tiles", "slice"])
@pytest.mark.parametrize("subsets", [False, True])
def test_two_pass_hint_unchanged_by_folding(tmp_path, monkeypatch, cpu_twopass, rescore,
                                            subsets):
    """Folded all-excluded members must not feed the two-pass probe: the hint
    decides which slices two-pass, and two-pass rescoring can differ from
    one-pass in the last bits. Hints and two-pass decisions must match a run
    whose all-excluded members are skipped instead of folded, and the output
    must match it too (a threshold below 1 so the hint matters)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "0.6")
    monkeypatch.setenv("NOVA_BF_TWOPASS_TILE_THRESHOLD", "0.6")
    monkeypatch.setenv("NOVA_BF_TWOPASS_RESCORE", rescore)
    cdir, qpath = _dataset(tmp_path, n_files=2, dim=64)
    # Filtered searches score in their own batch group, compacted to the rows
    # some filter can pass. This fixed filter keeps the first 40 rows (tenant
    # Z, which no per-query filter allows) in that batch, so a whole slice is
    # excluded for the per-query members and gets folded.
    keep_z = SearchSpec(name="fixed_z", vector_type="dense", metric="dot", k=3,
                        filter=Filter(must=[FilterCondition(field="tenant", match="Z")]))
    if subsets:
        t = pq.read_table(qpath)
        n = t.num_rows
        t = t.set_column(t.schema.get_field_index("grp"), "grp",
                         pa.array(["s"] * (n // 4) + ["t"] * (n - n // 4)))
        pq.write_table(t, qpath)
        searches = [
            SearchSpec(name="range_dot", vector_type="dense", metric="dot", k=3,
                       filter=F_RANGE, rows=RowSelector(column="grp", isin=["t"])),
            SearchSpec(name="all_s", vector_type="dense", metric="dot", k=3,
                       rows=RowSelector(column="grp", isin=["s"])),
            keep_z.model_copy(update={"rows": RowSelector(column="grp", isin=["s"])}),
        ]
    else:
        searches = [
            SearchSpec(name="range_dot", vector_type="dense", metric="dot", k=3,
                       filter=F_RANGE),
            SearchSpec(name="match_dot", vector_type="dense", metric="dot", k=3,
                       filter=F_MATCH),
            SearchSpec(name="all", vector_type="dense", metric="dot", k=3),
            keep_z,
        ]
    class Skip(C._SliceFilters):
        """The reference: a member whose every cell is excluded is skipped
        (nothing folded), so it cannot reach the probe at all."""
        __slots__ = ()

        def select(self, m):
            got = super().select(m)
            cm = got[2]
            if isinstance(cm, C._Excluded) and bool(cm.mask.all()):
                skipped.append(m)
                return None, None, None
            return got

    skipped: list = []
    real_sf = C._SliceFilters
    probes, stats, res = {}, {}, {}
    for mode in ("skip", "nosync", "packed"):
        twopass.reset()
        seen = []

        class Hint(dict):
            def __setitem__(self, k, v):
                seen.append(v)
                super().__setitem__(k, v)

        monkeypatch.setattr(C, "_TP_LIVE_HINT", Hint())
        monkeypatch.setattr(C, "_SliceFilters", Skip if mode == "skip" else real_sf)
        res[mode] = _run(tmp_path, cdir, qpath, "hint", "nosync" if mode == "skip" else mode,
                         monkeypatch, searches=searches, batch=40)
        probes[mode] = seen
        stats[mode] = {k: twopass._STATS[k] for k in ("slices_twopass", "slices_plain")}
    assert skipped, "the reference skipped no member"
    assert probes["skip"], "no probe ran"
    assert probes["skip"] == probes["nosync"] == probes["packed"], probes
    assert stats["skip"] == stats["nosync"] == stats["packed"], stats
    for mode in ("nosync", "packed"):
        _assert_same(res[mode], res["skip"], ("hint", rescore, subsets, mode))
