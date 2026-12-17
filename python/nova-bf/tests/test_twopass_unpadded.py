"""Unpadded slice-mode pass two (`params.two_pass_rescore: slice`), on CPU.

The pruning bound holds for an fp32 dot product summed in any order, so pass
two may run its GEMM at exactly the live height. Its scores can then differ
from the one-pass ones in the last bits (a different GEMM height can sum in a
different order), so this file holds the three arms to what each promises:

  * `slice-padded` vs one-pass: byte-identical tables (verified heights);
  * `slice` vs one-pass: the same hits up to near-ties, every score within
    `twopass_compare.tolerance` (the per-score summation-order allowance);
  * every pruned row was really dead (`NOVA_BF_TWOPASS_DEAD_AUDIT=1`) and
    every rescored live row was within its bound (the live-row audit);
  * each `slice` pass-two score is exactly `_scores` of its live rows at the
    live height.

`slice` and `tiles` engage at any query count, so small ones (1, 7, 100, 300)
run here; `slice-padded` keeps its query floor (`PADDED_MIN_QUERY_ROWS`),
scaled down by the fixture. The corpus carries exact duplicates and one-ULP
perturbations of earlier rows, so ties and near-ties sit at the running k-th
threshold.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
import pyarrow as pa
import pyarrow.parquet as pq

from nova_bf import twopass
from nova_bf.compute import run_compute
from nova_bf.config import (
    BruteForceConfig,
    CorpusConfig,
    OutputConfig,
    ParamsConfig,
    QueriesConfig,
    SearchSpec,
)
from twopass_compare import assert_same_results, norm_product, tolerance

DIM, K, BATCH = 64, 5, 64


@pytest.fixture(autouse=True)
def _cpu_twopass(monkeypatch):
    """Two-pass forced on for CPU at fixture size. None of these knobs is a
    correctness parameter; the padded ladder is scaled so `slice-padded`
    reaches its padded path at these query heights."""
    for k in ("NOVA_BF_TWOPASS_RESCORE", "NOVA_BF_NO_TWOPASS",
              "NOVA_BF_TWOPASS_NO_VERIFY", "NOVA_BF_PIPELINE_PASS_ONE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("NOVA_BF_TWOPASS_ON_CPU", "1")
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    monkeypatch.setenv("NOVA_BF_TWOPASS_THRESHOLD", "1.0")
    monkeypatch.setenv("NOVA_BF_TWOPASS_FORCE_ENGAGE", "1")
    monkeypatch.setenv("NOVA_BF_TWOPASS_DEAD_AUDIT", "1")
    monkeypatch.setenv("NOVA_BF_POISON_DEAD_ROWS", "1")
    monkeypatch.setattr(twopass, "PAD_QUANTUM", 2)
    monkeypatch.setattr(twopass, "PAD_FLOOR", 2)
    monkeypatch.setattr(twopass, "PAD_SMALL", ())
    monkeypatch.setattr(twopass, "PADDED_MIN_QUERY_ROWS", 1)
    twopass.reset()
    yield
    twopass.reset()


def _write(path, vecs, **cols):
    data = {"dense_embedding": pa.array(vecs.tolist(), type=pa.list_(pa.float32()))}
    data.update({k: pa.array(v) for k, v in cols.items()})
    pq.write_table(pa.table(data), str(path))


def _dataset(tmp_path, n_q, seed=11):
    """Clustered corpus plus adversarial rows, and queries near the clusters.

    Files 1.. repeat rows of file 0 exactly (score ties with an earlier row,
    including the rows that set the k-th threshold) and with one-ULP
    perturbations (scores a rounding apart), so the prune decision and the
    rescored scores are exercised right at the threshold."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((16, DIM)).astype(np.float32)
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    first = None
    g = 0
    for fi in range(8):
        n = 160
        v = centers[rng.integers(0, 16, n)] + 0.5 * rng.standard_normal((n, DIM))
        v = v.astype(np.float16).astype(np.float32)
        if first is None:
            first = v.copy()
        else:
            pick = rng.choice(len(first), size=40, replace=False)
            v[:20] = first[pick[:20]]                              # exact ties
            v[20:40] = np.nextafter(first[pick[20:]],               # 1-ULP apart
                                    np.float32(np.inf)).astype(np.float32)
        _write(cdir / f"f{fi}.parquet", v, id=[f"c{g + r:06d}" for r in range(n)])
        g += n
    q = centers[rng.integers(0, 16, n_q)] + 0.5 * rng.standard_normal((n_q, DIM))
    qpath = tmp_path / "q.parquet"
    half = n_q // 2
    _write(qpath, q.astype(np.float32), qid=[f"q{i}" for i in range(n_q)],
           qset=["a"] * half + ["b"] * (n_q - half))
    return {"cdir": str(cdir), "qpath": str(qpath), "n_q": n_q}


def _run(ds, out, metric, mode, tiebreak="ordinal", single=False):
    out.mkdir(parents=True, exist_ok=True)
    params = dict(io_workers=1, dense_batch_size=BATCH, tiebreak=tiebreak)
    if mode == "off":
        params["two_pass"] = "off"
    else:
        params["two_pass_rescore"] = mode
    searches = [SearchSpec(name="all", metric=metric, k=K)]
    if ds["n_q"] >= 2 and not single:
        # A second member reading a contiguous block of the same matrix: the
        # compact score matrix is then read in row blocks starting mid-way.
        searches.append(SearchSpec(name="half", metric=metric, k=K,
                                   rows={"column": "qset", "isin": ["b"]}))
    cfg = BruteForceConfig(
        corpus=CorpusConfig(path=ds["cdir"], id_column="id"),
        queries=QueriesConfig(path=ds["qpath"], id_column="qid",
                              payload_fields=["qset"]),
        output=OutputConfig(path=str(out)),
        params=ParamsConfig(**params),
        searches=searches,
    )
    twopass.reset()
    paths = run_compute(cfg, num_jobs=1, job_rank=0)
    return {n: pq.read_table(p) for n, p in paths.items()}, twopass.stats()


def _tol(ds, metric):
    return tolerance(DIM, 1.0 if metric == "cosine"
                     else max(1.0, norm_product(ds["cdir"], ds["qpath"])))


def _assert_safe(st, label):
    assert st["audit_violations"] == 0, (label, st)
    assert st["dead_audit_violations"] == 0, (label, st)


def _production_ladder(monkeypatch):
    monkeypatch.setattr(twopass, "PADDED_MIN_QUERY_ROWS", 8192)
    monkeypatch.setattr(twopass, "PAD_QUANTUM", 1024)
    monkeypatch.setattr(twopass, "PAD_FLOOR", 7168)
    monkeypatch.setattr(twopass, "PAD_SMALL", (2048, 4096, 5120))


@pytest.mark.parametrize("metric", ["cosine", "dot"])
@pytest.mark.parametrize("n_q", [1, 7, 100, 300])
def test_unpadded_padded_and_one_pass_agree(tmp_path, monkeypatch, metric, n_q):
    ds = _dataset(tmp_path, n_q)
    off, st_off = _run(ds, tmp_path / "off", metric, "off")
    assert st_off["slices_twopass"] == 0
    sl, st_sl = _run(ds, tmp_path / "slice", metric, "slice")
    if n_q < 100:
        # The padded arm at its production floor and ladder: `slice-padded`
        # scores these query counts in one pass. (The scaled-down ladder is
        # not used here: on CPU a GEMM of a few rows can round a row
        # differently depending on its position, which the sampled
        # `_verify_shape` check does not see at these toy heights.)
        _production_ladder(monkeypatch)
    pad, st_pad = _run(ds, tmp_path / "pad", metric, "slice-padded")

    engaged = [("slice", st_sl)] + ([("slice-padded", st_pad)] if n_q >= 100 else [])
    if n_q < 100:
        assert st_pad["slices_twopass"] == 0, st_pad
    for label, st in engaged:
        _assert_safe(st, label)
        assert st["rescore"] == label and st["slices_tiles"] == 0, st
        # The path really ran and pruned, at every query height.
        assert st["slices_twopass"] > 0, (label, st)
        assert st["rows_live"] < st["rows_full"], (label, st)
        assert st["dead_audit_rows"] > 0, (label, st)

    # Unpadded: every exact GEMM ran on exactly the live rows, unverified.
    assert st_sl["rows_padded"] == st_sl["rows_live"], st_sl
    assert st_sl["verifications"] == 0 and st_sl["verify_skipped"] is False, st_sl
    if n_q > 2:
        # Some slice rescored a strict subset of the rows (0 < M < n_full).
        assert st_sl["gemms"] > 0, st_sl

    tol = _tol(ds, metric)
    for name in off:
        assert pad[name].equals(off[name]), f"slice-padded {name} is not byte-identical"
        assert_same_results(sl[name], off[name], abs_tol=tol,
                            label=f"slice n_q={n_q} {metric}/{name}")


@pytest.mark.parametrize("tiebreak", ["ordinal", "id"])
def test_ties_at_the_threshold_agree_under_both_tiebreaks(tmp_path, tiebreak):
    ds = _dataset(tmp_path, 100, seed=5)
    off, _ = _run(ds, tmp_path / "off", "dot", "off", tiebreak)
    sl, st = _run(ds, tmp_path / "slice", "dot", "slice", tiebreak)
    _assert_safe(st, "slice")
    assert st["slices_twopass"] > 0 and st["gemms"] > 0, st
    for name in off:
        assert_same_results(sl[name], off[name], abs_tol=_tol(ds, "dot"),
                            label=f"{tiebreak}/{name}")


def test_slice_padded_scores_a_short_query_matrix_in_one_pass(tmp_path, monkeypatch):
    """Below its production floor `slice-padded` never runs pass one on a
    100-row query matrix; `slice` does."""
    _production_ladder(monkeypatch)
    ds = _dataset(tmp_path, 100)
    off, _ = _run(ds, tmp_path / "off", "cosine", "off")
    pad, st_pad = _run(ds, tmp_path / "pad", "cosine", "slice-padded")
    assert st_pad["slices_twopass"] == 0 and st_pad["slices_plain"] == 0, st_pad
    assert st_pad["slices_fused"] + st_pad["slices_unfused"] == 0, st_pad
    assert st_pad["groups_refused"] == st_pad["groups_seen"] > 0, st_pad
    for name in off:
        assert pad[name].equals(off[name]), name
    _, st_sl = _run(ds, tmp_path / "slice", "cosine", "slice")
    assert st_sl["slices_twopass"] > 0, st_sl


def test_unpadded_rescoring_matches_one_pass_within_the_allowance():
    """The arithmetic premise, directly: live rows scored by a GEMM of their
    own height are within `tolerance` of the same rows of the full-height
    GEMM, for live counts from one row up, including near-duplicate corpus
    rows."""
    import torch

    from nova_bf.compute import _scores

    g = torch.Generator().manual_seed(3)
    n_full, n_rows = 300, 257
    Q = torch.randn(n_full, DIM, generator=g)
    C = torch.randn(n_rows, DIM, generator=g).half().float()
    C[1::2] = torch.nextafter(C[0::2][: C[1::2].shape[0]], torch.tensor(float("inf")))
    for metric in ("dot", "cosine"):
        qn = Q.norm(dim=1) if metric == "cosine" else None
        full = _scores(Q, C, metric, qn)
        B = 1.0 if metric == "cosine" else float(Q.norm(dim=1).max() * C.norm(dim=1).max())
        tol = tolerance(DIM, B)
        for n_live in (1, 2, 7, 15, 16, 17, 100, 299):
            idx = torch.randperm(n_full, generator=g)[:n_live].sort().values
            got = _scores(Q.index_select(0, idx), C, metric,
                          None if qn is None else qn.index_select(0, idx))
            want = full.index_select(0, idx)
            worst = float((got - want).abs().max())
            assert worst <= tol, (metric, n_live, worst, tol)


@pytest.mark.parametrize("metric", ["cosine", "dot"])
def test_unpadded_pass_two_scores_are_exactly_the_live_row_gemm(
        tmp_path, monkeypatch, metric):
    """Each `slice` plan's scores are bit for bit `_scores` of exactly its
    live rows (same query-norm handling, same `scale_in_packer`), at several
    live heights: no padding row, no reordering, no altered score."""
    import torch

    from nova_bf import compute
    from nova_bf.compute import _scores

    ds = _dataset(tmp_path, 100)
    checked = []
    real = compute._twopass_prepare

    def spy(tp_groups, sl, spec_thr, spec_qsel, *a, **kw):
        plans = real(tp_groups, sl, spec_thr, spec_qsel, *a, **kw)
        for key, plan in plans.items():
            if plan.scores is None or plan.n_live == 0:
                continue
            g = tp_groups[key]
            (m,) = g["members"]                    # one search: dst is idx
            assert spec_qsel[m] is None
            idx = plan.dst[m]
            assert plan.scores.shape[0] == plan.n_live == idx.numel()
            qn = g["q_norms"]
            want = _scores(g["Q"].index_select(0, idx), sl.Cb, g["metric"],
                           None if qn is None else qn.index_select(0, idx),
                           scale_in_packer=g["scale_in_packer"])
            assert torch.equal(plan.scores, want), (
                f"{metric}: pass-two scores at height {plan.n_live} are not the "
                f"live-row GEMM: max diff {float((plan.scores - want).abs().max())}")
            checked.append((plan.n_live, plan.n_full))
        return plans

    monkeypatch.setattr(compute, "_twopass_prepare", spy)
    _, st = _run(ds, tmp_path / "slice", metric, "slice", single=True)
    assert st["gemms"] > 0, st
    heights = {n for n, full in checked if 0 < n < full}
    assert len(heights) >= 3, checked
