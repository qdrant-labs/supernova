"""Host-side liveness for the text bits kernels (`nova_bf.text_bits_triton`),
against brute force on unpacked bits. No kernels run here.

- `TextPart.part_any` is exact (bits past the last row count) and shared
  with narrowings;
- `combo_liveness` marks dead exactly the combinations brute force finds
  all-zero from part liveness alone, and `used_parts` lists the live parts
  the live combinations read.
"""

from __future__ import annotations

import numpy as np
import pytest

from nova_bf import text_bits_triton as tb


def _parts(seed, n_p, nb):
    rng = np.random.default_rng(seed)
    parts = np.zeros((n_p, nb), dtype=np.uint8)
    for p in range(n_p):
        k = int(rng.integers(0, 6))            # a few isolated set bits, often none
        bits = rng.integers(0, 8 * nb, k)
        for b in bits:
            parts[p, b >> 3] |= np.uint8(0x80 >> (b & 7))
    return parts


@pytest.mark.parametrize("seed", range(8))
def test_part_any_exact_and_shared(seed):
    from nova_bf.filters import TextPart

    rng = np.random.default_rng(100 + seed)
    nb = int(rng.choice([1, 7, 63, 64, 65, 200]))
    parts = _parts(seed, 9, nb)
    parts[0] = 0xFF
    n_rows = 8 * nb - int(rng.integers(0, 8))
    cm = TextPart(parts, n_rows, np.zeros((2, 1), np.int64), np.zeros((1, 1), np.int64),
                  np.zeros(2, np.int64), np.array([0, 1, 1]))
    want = np.unpackbits(parts, axis=1).any(axis=1)
    assert cm.part_any().tolist() == want.tolist()
    assert cm[1:].part_any() is cm.part_any()


@pytest.mark.parametrize("seed", range(10))
def test_combo_liveness_and_used_parts(seed):
    rng = np.random.default_rng(seed)
    n_p, n_g, n_c = 12, 7, 15
    live = rng.random(n_p) < 0.5
    live[0], live[1] = True, False                 # ONES live, ZERO dead
    or_idx = rng.integers(0, n_p, (n_g, 3))
    and_idx = rng.integers(0, n_p, (n_c, 2))
    group = rng.integers(0, n_g, n_c)
    got = tb.combo_liveness(live, or_idx, group, and_idx)
    for c in range(n_c):
        want = any(live[p] for p in or_idx[group[c]]) and all(live[p] for p in and_idx[c])
        assert got[c] == want
    used = set(tb.used_parts(live, or_idx, group, and_idx, got).tolist())
    want_used = {int(p) for c in np.flatnonzero(got)
                 for p in list(or_idx[group[c]]) + list(and_idx[c]) if live[p]}
    assert used == want_used


def test_index_tensors_are_int64_whatever_the_input():
    """The kernels form `p * part_stride`, `c * n_and` and `g * n_or` from
    values loaded out of the index tensors, so those must be int64 for the
    products to be int64 (a whole-resident table can pass 2^31 bytes). The
    TextPart owns that: int32 inputs, narrowing, any device key."""
    torch = pytest.importorskip("torch")
    from nova_bf.filters import TextPart

    parts = np.zeros((4, 3), dtype=np.uint8)
    parts[0] = 0xFF
    i32 = np.int32
    cm = TextPart(parts, 24, np.array([[0], [2]], dtype=i32), np.array([[3], [0]], dtype=i32),
                  np.array([0, 1], dtype=i32), np.array([1, 0, 1], dtype=i32))
    for m in (cm, cm[np.array([2, 0])], cm[1:]):
        for a in (m.and_idx, m.or_idx, m.combo_group, m.combo_of_query):
            assert a.dtype == np.int64 and a.flags.c_contiguous
        for t in m.device_index("cpu"):
            assert t.dtype is torch.int64 and t.is_contiguous()
