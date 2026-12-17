"""The text bits kernel (`nova_bf.text_bits_triton`) compiled and run on a
GPU, against the torch chain it replaces: the same cases as
`test_text_bits_interpret.py` on "cuda", production-like sizes (several
program blocks on both grid axes, chunked gather tables), plus window
reloads queued behind
a long kernel (the windowed launches OR into one output and must still see
their own window's bytes). Skipped without CUDA.
"""
from __future__ import annotations

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

import text_bits_cases as K  # noqa: E402
from nova_bf import compute as C  # noqa: E402
from nova_bf import filters as F  # noqa: E402
from nova_bf import text_bits_triton as tb  # noqa: E402

DEV = "cuda"
SLEEP = 50_000_000      # cycles: ~25-50 ms on current GPUs


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for k in ("NOVA_BF_NO_TEXT_BITS_KERNEL", "NOVA_BF_PQ_MASK", "NOVA_BF_NO_GPU_COMBO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(F, "_COMBO_PARTS_GUARD", False)
    if not tb.kernel_ok(DEV):
        pytest.skip(f"text bits kernel unavailable: {tb._UNAVAILABLE}")
    C._close_resident_pools()
    tb.reset_usage()
    yield
    torch.cuda.synchronize()
    C._close_resident_pools()


@pytest.mark.parametrize("W", [None, 1, 2, 5])
@pytest.mark.parametrize("seed", range(30))
def test_synthetic_bits_identical(monkeypatch, seed, W):
    K.check_synthetic(monkeypatch, seed, W, DEV)


@pytest.mark.parametrize("W", [None, 1, 3])
@pytest.mark.parametrize("seed", range(15))
def test_evaluated_bits_identical(monkeypatch, seed, W):
    K.check_evaluated(monkeypatch, seed, W, DEV)


@pytest.mark.parametrize("W", [None, 1, 2, 3, 7, 8, 9, 64, 65, 100])
@pytest.mark.parametrize("seed", range(4))
def test_wide_rules_and_odd_windows(monkeypatch, seed, W):
    K.check_wide(monkeypatch, seed, W, DEV)


@pytest.mark.parametrize("W", [None, 1, 4])
@pytest.mark.parametrize("seed", range(20))
def test_regional_parts_skip_exactly(monkeypatch, seed, W):
    K.check_regional(monkeypatch, seed, W, DEV)


@pytest.mark.parametrize("seed", range(40))
def test_randomized_bits_identical(monkeypatch, seed):
    K.check_randomized(monkeypatch, seed, DEV)
    K.check_randomized(monkeypatch, seed, DEV, dead_parts=0.6)


@pytest.mark.parametrize("seed", range(20))
def test_random_row_lists_with_many_dead_parts(monkeypatch, seed):
    K.check_random_row_lists(monkeypatch, seed, DEV)


@pytest.mark.parametrize("W", [None, 37, 4096])
def test_large_slices_identical(monkeypatch, W):
    """Production-like sizes: many queries and parts, slices of thousands of
    rows at unaligned starts, compacted row lists, several program blocks
    along both grid axes."""
    rng = random.Random(31)
    n = 200_003
    cm = K.synthetic_part(rng, n_rows=n, n_q=300, n_parts=120, all_live=True)
    trs = [slice(r0, min(n, r0 + ln)) for r0, ln in
           ((0, 8192), (5, 8191), (65_539, 30_000), (n - 4097, 4097), (0, n))]
    nrng = np.random.default_rng(3)
    trs += [np.sort(nrng.choice(n, size, replace=False)).astype(np.int64)
            for size in (1, 777, 20_000)]
    K.compare_many(monkeypatch, cm, trs, W, DEV, "large")
    K.compare_many(monkeypatch, cm, trs[-3:], W, DEV, "large chunked", chunk=120 * 333)


def test_window_reloads_wait_for_queued_launches(monkeypatch):
    """One-column windows: each slice reloads the window buffer while the
    previous launches are still queued behind a long kernel."""
    monkeypatch.setattr(C, "_RESIDENT_WINDOW_BYTES", 1)
    rng = random.Random(10)
    cm = K.synthetic_part(rng, n_rows=3000, n_q=9, n_parts=12, all_live=True)
    trs = [slice(r0, r0 + 45) for r0 in range(3, 2950, 47)]
    trs += [np.arange(r0, r0 + 300, 7, dtype=np.int64) for r0 in range(2600, 0, -400)]
    want = [K.reference(monkeypatch, cm, tr, DEV) for tr in trs]
    torch.cuda.synchronize()
    torch.cuda._sleep(SLEEP)
    got = [C._combo_bits_device(cm, tr, DEV) for tr in trs]
    torch.cuda.synchronize()
    for g, w, tr in zip(got, want, trs):
        K.assert_same(g, w, str(tr))
    assert tb.usage()["launches"] > len(trs)


@pytest.mark.parametrize("window", [None, 1])
@pytest.mark.parametrize("with_unfiltered", [False, True])
def test_run_compute_identical_with_kernel_switch(monkeypatch, tmp_path, window,
                                                  with_unfiltered):
    K.check_e2e(monkeypatch, tmp_path, window, with_unfiltered, cpu_topk=False)
