"""Cosine `_scores` with a slice's cached corpus norms.

The dense slice caches its clamped corpus norms (`col_norms()`); the one-pass
`score()` and the two-pass slice-mode rescoring pass them to `_scores` instead
of recomputing them. These tests check that the scores are bit-identical to
`_scores` computing the norms itself, and that a wrong-length norms tensor is
rejected.
"""
import pytest

torch = pytest.importorskip("torch")

from nova_bf.compute import DenseBatchSlice, _scores  # noqa: E402


def _data(seed=0, n_q=37, n_c=53, d=48):
    g = torch.Generator().manual_seed(seed)
    Q = torch.randn(n_q, d, generator=g)
    C = torch.randn(n_c, d, generator=g) * 3.0
    # A zero row exercises the 1e-12 clamp; a tiny row sits just above it.
    C[5] = 0.0
    C[11] = 1e-20
    return Q, C, Q.norm(dim=1).clamp_min(1e-12)


@pytest.mark.parametrize("scale_in_packer", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cached_norms_are_bit_identical(seed, scale_in_packer):
    Q, C, qn = _data(seed)
    sl = DenseBatchSlice(C.clone())
    want = _scores(Q, C, "cosine", qn, scale_in_packer=scale_in_packer)
    got = _scores(Q, sl.Cb, "cosine", qn, scale_in_packer=scale_in_packer,
                  c_norms=sl.col_norms())
    assert torch.equal(want, got)
    # The zero row scores 0, not NaN.
    assert torch.equal(got[:, 5], torch.zeros_like(got[:, 5]))


@pytest.mark.parametrize("scale_in_packer", [False, True])
@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
def test_slice_score_is_unchanged(metric, scale_in_packer):
    Q, C, qn = _data(3)
    sl = DenseBatchSlice(C.clone())
    q_norms = qn if metric != "dot" else None
    want = _scores(Q, C, metric, q_norms, scale_in_packer=scale_in_packer)
    got = sl.score(Q, metric, q_norms, scale_in_packer=scale_in_packer)
    assert torch.equal(want, got)
    # Calling again reuses the cache and still agrees.
    assert torch.equal(want, sl.score(Q, metric, q_norms,
                                      scale_in_packer=scale_in_packer))


def test_slice_score_cnorm_in_packer_is_unchanged():
    Q, C, qn = _data(4)
    sl = DenseBatchSlice(C.clone())
    want = _scores(Q, C, "cosine", qn, scale_in_packer=True,
                   cnorm_in_packer=True)
    got = sl.score(Q, "cosine", qn, scale_in_packer=True, cnorm_in_packer=True)
    assert torch.equal(want, got)


@pytest.mark.parametrize("bad_len", [52, 54])
def test_wrong_length_norms_are_rejected(bad_len):
    Q, C, qn = _data(5)
    with pytest.raises(ValueError, match="c_norms must have shape"):
        _scores(Q, C, "cosine", qn, c_norms=torch.ones(bad_len))


def test_wrong_rank_norms_are_rejected():
    Q, C, qn = _data(6)
    with pytest.raises(ValueError, match="c_norms must have shape"):
        _scores(Q, C, "cosine", qn, c_norms=torch.ones(1, C.shape[0]))
