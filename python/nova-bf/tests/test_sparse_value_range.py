"""Each sparse file's weight range is computed once by its reader and
stands in for every slice's own (`SparseCorpusBatch.value_range`). The
posting kernel and block skip must take the same paths with it as with the
slice's own range, and a file outside the fast paths (a NaN, a zero or
negative weight, a subnormal) must fall back to the per-slice reduction."""

import numpy as np
import pytest

pytest.importorskip("torch")

from nova_bf import compute  # noqa: E402


def _host_batch(values, n_rows=40, vocab=30, seed=11):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 6, n_rows)
    counts[3] = 0
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    idx = np.concatenate([np.sort(rng.choice(vocab, c, replace=False)) for c in counts]
                         ).astype(np.int32)
    vals = values(rng, int(offsets[-1])).astype(np.float32)
    return compute.SparseCorpusBatch(offsets, idx, vals, None, np.arange(vocab), False)


def _slice_ranges(b):
    out = []
    for r0 in range(0, b.n_rows, 7):
        sl = b.transfer(r0, min(b.n_rows, r0 + 7), "cpu")
        out.append((sl.value_absmax, sl.value_min))
    out.append(tuple(getattr(b.transfer(3, 4, "cpu"), a)       # an empty slice
                     for a in ("value_absmax", "value_min")))
    return out


def _kernel_view(absmax, vmin):
    """What the posting kernel and block skip read off a slice's range."""
    if absmax is None:
        return None
    return (absmax == absmax and absmax != float("inf"), vmin > 0,
            vmin >= compute._MIN_NORMAL_F32)


def test_file_value_range_gives_the_kernel_the_same_answers():
    b = _host_batch(lambda rng, n: rng.random(n) + 0.01)
    own = _slice_ranges(b)
    b.value_range = compute._sparse_value_range(b.values)
    shared = _slice_ranges(b)
    assert shared[-1] == (None, None) == own[-1]
    assert all(s in ((None, None), b.value_range) for s in shared)
    assert [_kernel_view(*r) for r in shared] == [_kernel_view(*r) for r in own]
    # every slice's own range lies inside the file's
    assert all(o[0] <= b.value_range[0] and o[1] >= b.value_range[1]
               for o in own if o[0] is not None)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), 1e-40])
def test_file_value_range_falls_back_for_files_the_fast_paths_reject(bad):
    def values(rng, n):
        v = rng.random(n) + 0.01
        v[n // 2] = bad
        return v

    b = _host_batch(values)
    own = _slice_ranges(b)
    b.value_range = compute._sparse_value_range(b.values)
    assert not compute._usable_value_range(b.value_range)
    got = _slice_ranges(b)
    assert all((g == o) or (g[0] != g[0] and o[0] != o[0]) for g, o in zip(got, own))


def test_file_value_range_survives_compact_and_concat():
    a = _host_batch(lambda rng, n: rng.random(n) + 0.5, seed=1)
    c = _host_batch(lambda rng, n: rng.random(n) + 0.02, seed=2)
    a.value_range = compute._sparse_value_range(a.values)
    c.value_range = compute._sparse_value_range(c.values)
    kept, _ = a.compact(np.arange(a.n_rows) % 2 == 0)
    assert kept.value_range == a.value_range
    both = compute._concat_sparse_batches([a, c])
    assert both.value_range == (max(a.value_range[0], c.value_range[0]),
                                min(a.value_range[1], c.value_range[1]))
    assert compute._concat_sparse_batches([a]).value_range == a.value_range
    c.value_range = None
    assert compute._concat_sparse_batches([a, c]).value_range is None
