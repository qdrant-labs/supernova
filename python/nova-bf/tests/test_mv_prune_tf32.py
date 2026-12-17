"""The float16 multivector prune declines while TF32 matmuls are enabled.

The prune's allowance is proved for an exact path that is true IEEE float32.
TF32 lowers the precision of CUDA float32 matmuls, so with it on the prune must
step aside and leave every score to the ordinary unpruned path, as the dense
two-pass path already does.

The check only matters on CUDA, and these tests run on the CPU. Two ways in:
`tf32_reason` is called directly with a CUDA device string, which reads the
real torch flag without needing a GPU; and the end-to-end tests point the
check at "cuda" (or replace it outright) while pass one is emulated on the
CPU the same way `tests/test_mv_prune_admissibility_cpu.py` does it.

`torch.backends.cuda.matmul.allow_tf32` is process-global, so every test that
touches it restores it.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq

from nova_bf import compute as cm
from nova_bf import multivector_kernels
from nova_bf import mv_fp16
from nova_bf.compute import run_compute
from nova_bf.config import load_config

DIM = 128          # below 64 `eps_dot` returns +inf and nothing is ever pruned


@pytest.fixture
def tf32_flag():
    """Yield a setter for the real TF32 flag; put the original back after."""
    m = torch.backends.cuda.matmul
    before = m.allow_tf32

    def set_flag(on: bool):
        m.allow_tf32 = on

    try:
        yield set_flag
    finally:
        m.allow_tf32 = before
    assert m.allow_tf32 == before


@pytest.fixture
def check_as_cuda(monkeypatch):
    """Run the live TF32 check as if the tensors were on CUDA."""
    real = mv_fp16.tf32_reason
    monkeypatch.setattr(mv_fp16, "tf32_reason", lambda device: real("cuda"))


def _emulated_pass_one(q_half, c_half, document_offsets, *, out=None, **kw):
    """CPU stand-in for `fused_fp16_token_maxima`: float16 inputs, float32
    accumulation, per-document max, `-inf` for an empty document."""
    sim = q_half.float() @ c_half.float().T
    n_docs = int(document_offsets.numel()) - 1
    res = torch.full((q_half.shape[0], n_docs), float("-inf"))
    for j in range(n_docs):
        a, b = int(document_offsets[j]), int(document_offsets[j + 1])
        if b > a:
            res[:, j] = sim[:, a:b].max(dim=1).values
    return res


@pytest.fixture
def emulated(monkeypatch):
    monkeypatch.setattr(multivector_kernels, "fused_fp16_token_maxima",
                        _emulated_pass_one)


def _case(seed=0, n_q=4, n_d=10, tok=3):
    g = torch.Generator().manual_seed(seed)
    q_off = torch.arange(n_q + 1, dtype=torch.int64) * tok
    d_off = torch.arange(n_d + 1, dtype=torch.int64) * tok
    q = torch.nn.functional.normalize(torch.randn(n_q * tok, DIM, generator=g), dim=1)
    c = torch.nn.functional.normalize(torch.randn(n_d * tok, DIM, generator=g), dim=1)
    # Thresholds from the unpruned MaxSim, high enough that most pairs die.
    sim = q @ c.T
    exact = torch.stack([
        torch.stack([sim[i * tok:(i + 1) * tok, j * tok:(j + 1) * tok]
                     .max(dim=1).values.sum() for j in range(n_d)])
        for i in range(n_q)])
    thr = exact.quantile(0.8, dim=1)
    return q, c, q_off, d_off, thr


# --- the check itself ---------------------------------------------------------

def test_the_check_reads_the_live_flag_on_cuda(tf32_flag):
    tf32_flag(False)
    assert mv_fp16.tf32_reason("cuda:0") is None
    tf32_flag(True)
    assert "allow_tf32" in mv_fp16.tf32_reason("cuda:0")
    assert "allow_tf32" in mv_fp16.tf32_reason(torch.device("cuda", 1))
    tf32_flag(False)
    assert mv_fp16.tf32_reason("cuda:0") is None


def test_the_flag_does_not_matter_off_cuda(tf32_flag):
    """TF32 changes nothing on the CPU, the same as the dense guard."""
    tf32_flag(True)
    assert mv_fp16.tf32_reason("cpu") is None
    assert mv_fp16.tf32_reason(torch.device("cpu")) is None


# --- the pruner ---------------------------------------------------------------

def test_with_the_flag_off_the_prune_still_prunes(tf32_flag, check_as_cuda,
                                                  emulated):
    tf32_flag(False)
    q, c, q_off, d_off, thr = _case()
    st = mv_fp16.Fp16State(min_prune_rate=0.0)
    res = st.score(q, c, q_off, d_off, thr)
    assert res is not None, "the prune declined with TF32 off"
    assert bool(res[1].any()), "nothing pruned, so this proves nothing"
    assert st._failed == {}


def test_with_tf32_on_the_pruner_declines(tf32_flag, check_as_cuda, emulated,
                                          caplog):
    tf32_flag(True)
    q, c, q_off, d_off, thr = _case()
    st = mv_fp16.Fp16State(min_prune_rate=0.0)
    with caplog.at_level(logging.WARNING, logger="nova_bf"):
        for _ in range(3):
            assert st.score(q, c, q_off, d_off, thr) is None
        # Another width too: still one warning for the run.
        assert st.score(q[:, :64].contiguous(), c[:, :64].contiguous(),
                        q_off, d_off, thr) is None
    warned = [r for r in caplog.records
              if "float16 multivector prune is off for this run" in r.getMessage()]
    assert len(warned) == 1, [r.getMessage() for r in caplog.records]
    assert "allow_tf32" in warned[0].getMessage()
    assert set(st._failed) == {(DIM, "cpu"), (64, "cpu")}
    assert all("allow_tf32" in r for r in st._failed.values())


def test_tf32_switched_on_after_certification_still_declines(
        tf32_flag, check_as_cuda, emulated):
    """The flag is read at prune time, not cached with the certification."""
    tf32_flag(False)
    q, c, q_off, d_off, thr = _case()
    st = mv_fp16.Fp16State(min_prune_rate=0.0)
    assert st.score(q, c, q_off, d_off, thr) is not None
    assert (DIM, "cpu") in st._certified_dims

    tf32_flag(True)
    assert st.score(q, c, q_off, d_off, thr) is None
    # A caller that skips `Fp16State` and claims certification is refused too.
    assert mv_fp16._pruned_maxsim_scores(q, c, q_off, d_off, thr,
                                         certified=True) is None


# --- end to end ---------------------------------------------------------------

def _mv_array(docs):
    toks = [t for d in docs for t in d]
    inner = pa.ListArray.from_arrays(
        pa.array(list(range(0, len(toks) * DIM + 1, DIM)), type=pa.int32()),
        pa.array(np.concatenate(toks).astype(np.float32), type=pa.float32()))
    outer, n = [0], 0
    for d in docs:
        n += len(d)
        outer.append(n)
    return pa.ListArray.from_arrays(pa.array(outer, type=pa.int32()), inner)


@pytest.fixture
def corpus_and_queries(tmp_path):
    rng = np.random.default_rng(7)

    def unit(n):
        x = rng.standard_normal((n, DIM))
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    cdir = tmp_path / "corpus"
    cdir.mkdir()
    for f in range(4):
        docs = [unit(int(n)) for n in rng.integers(1, 5, size=12)]
        pq.write_table(
            pa.table({"id": pa.array([f"f{f}d{i}" for i in range(len(docs))]),
                      "multivector_embedding": _mv_array(docs)}),
            cdir / f"c{f}.parquet")
    queries = [unit(n) for n in (2, 3, 1, 4)]
    qpath = tmp_path / "q.parquet"
    pq.write_table(
        pa.table({"qid": pa.array([f"q{i}" for i in range(len(queries))]),
                  "multivector_embedding": _mv_array(queries)}),
        qpath)
    return cdir, qpath


def _run(tmp_path, cdir, qpath, prune, tag):
    import json

    out = tmp_path / f"out_{tag}"
    out.mkdir()
    cfg = tmp_path / f"cfg_{tag}.yaml"
    cfg.write_text(f"""
corpus:
  path: {cdir}
  multivector_column: multivector_embedding
  id_column: id
queries:
  path: {qpath}
  multivector_column: multivector_embedding
  id_column: qid
output:
  path: {out}
params:
  io_workers: 1
  multivector_prune: {prune}
  multivector_min_prune_rate: 0.0
searches:
  - name: mv
    k: 2
    metric: dot
    vector_type: multivector
""")
    t = pq.read_table(run_compute(load_config(str(cfg)))["mv"]).to_pydict()
    hits = {q: (tuple(h), tuple(s))
            for q, h, s in zip(t["query_id"], t["hit_ids"], t["hit_scores"])}
    usage = json.loads(next(out.rglob("*manifest*.json")).read_text())[
        "params"]["kernels"].get("multivector_prune")
    return hits, usage


def test_a_tf32_run_matches_the_unpruned_run_and_says_why(
        tmp_path, corpus_and_queries, emulated, monkeypatch):
    """The run resets the real flag to off on a CPU, so "TF32 on" is injected
    by replacing the check; the control run proves the prune would otherwise
    have pruned here."""
    monkeypatch.setenv("NOVA_BF_DEVICE", "cpu")
    monkeypatch.delenv("NOVA_BF_MV_PRUNE_AUDIT", raising=False)
    monkeypatch.delenv("NOVA_BF_NO_PRUNE", raising=False)
    cdir, qpath = corpus_and_queries

    off, _ = _run(tmp_path, cdir, qpath, "off", "off")
    pruned, used = _run(tmp_path, cdir, qpath, "fp16", "pruned")
    assert used["launches"] > 0 and used["pruned"] > 0, used
    # Survivors are rescored in a different summation order, so the pruned
    # run may differ in the last bit; the hits themselves must not.
    assert {q: h for q, (h, _) in pruned.items()} == {
        q: h for q, (h, _) in off.items()}
    for q, (_, s) in pruned.items():
        assert np.allclose(s, off[q][1], rtol=1e-6, atol=0.0)

    reason = "params.allow_tf32 is enabled (test)"
    monkeypatch.setattr(mv_fp16, "tf32_reason", lambda device: reason)
    tf32, used = _run(tmp_path, cdir, qpath, "fp16", "tf32")
    # Bit for bit: every score came from the unpruned path.
    assert tf32 == off
    assert used["calls"] > 0 and used["declined"] == used["calls"], used
    assert used["launches"] == 0 and used["pruned"] == 0
    assert used["uncertified"] == f"dim={DIM} on cpu: {reason}", used
    assert cm._MV_PRUNE["pruned"] == 0
