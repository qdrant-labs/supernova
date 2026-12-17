"""The text bits kernel (`nova_bf.text_bits_triton`), executed on CPU in the
Triton interpreter, against the torch chain it replaces.

`compute._combo_bits_device` builds a slice's per-query text filter bits
(`pq_mask.CellBits`) from a lazy `filters.TextPart`. With the kernel on it
launches `_text_bits`; with `NOVA_BF_NO_TEXT_BITS_KERNEL` set it runs the
torch chain (combine, shift, per-query gather). The two must give the same
bytes, padding bits included (`torch.equal`), and the same None ("no row
can match"):

- randomized synthetic TextParts: many parts, combinations with only must
  parts, only should parts, both, or none alive, garbage in the unused bits
  of the last byte, query narrowing;
- TextParts built by `filters.evaluate` from random filters;
- contiguous slices (unaligned starts, single rows, whole file, lengths not
  a multiple of 8) and row-index lists (sorted, unsorted, duplicated,
  empty), with `parts` held whole or in column windows of 1+ bytes;
- a launch failure and an over-wide grid both fall back to the torch chain;
- contiguous slices and row lists both take the kernel by default, with
  no declines;
- the per-file launch lists (`compute._text_bits_host`) belong to one mask:
  narrowings and other files' masks get their own, device copies are
  dropped with the mask's;
- the precompile step covers every version a launch uses;
- `run_compute` end to end with packed per-query masks: identical outputs
  with the kernel on and off, with compaction (row-index lists) and without
  (slices), `parts` whole and windowed.

`TRITON_INTERPRET` must be set before `triton` is imported, so the
interpreted tests run in a SUBPROCESS (see tests/interpret_child.py).
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest

_CHILD = os.environ.get("NOVA_BF_TEXT_BITS_INTERPRET_CHILD") == "1"
_MIN_CHILD_TESTS = 260
_ENV_KEYS = ("NOVA_BF_NO_TEXT_BITS_KERNEL", "NOVA_BF_PQ_MASK", "NOVA_BF_NO_GPU_COMBO",
             "NOVA_BF_NO_TOPK_KERNEL", "NOVA_BF_NO_TOPK_SELECT")


def test_the_interpreted_suite_passes():
    """Re-run this file with `TRITON_INTERPRET=1` set before `import triton`."""
    if _CHILD:
        pytest.skip("this process IS the interpreted child")
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    import interpret_child

    proc = interpret_child.run(__file__, "NOVA_BF_TEXT_BITS_INTERPRET_CHILD",
                               env_drop=_ENV_KEYS)
    assert proc.returncode == 0, (
        f"the interpreted text bits suite failed:\n{proc.stdout}\n{proc.stderr}")
    m = re.search(r"(\d+) passed", proc.stdout)
    assert m, f"the child reported no passing tests:\n{proc.stdout}"
    assert int(m.group(1)) >= _MIN_CHILD_TESTS, (
        f"the interpreted child ran only {m.group(1)} tests:\n{proc.stdout}")


def test_precompile_covers_every_launch_shape():
    """The setup phase plans 4 versions (combine and gather, each single or
    windowed launch: contiguous slices spanning several resident windows
    accumulate in the combine, row lists in the gather), and launches of any
    sizes, offsets, rule widths and tensor alignments map onto them: the
    kernels specialize on no runtime value below 2^31. Runs outside the
    interpreter, where kernels carry their specialization lists."""
    if _CHILD:
        pytest.skip("needs the compiled (not interpreted) kernel object")
    torch = pytest.importorskip("torch")
    from nova_bf import precompile as pc
    from nova_bf import text_bits_triton as tb

    if tb._text_bits is None:
        pytest.skip(f"triton unavailable: {tb._UNAVAILABLE}")
    plan = pc.RunPlan(searches=[], text_bits=True)
    planned = {pc.item_key(it) for it in pc._text_bits_items(plan)}
    assert len(planned) == 4
    assert not pc._text_bits_items(pc.RunPlan(searches=[]))
    buf = torch.zeros(4096, dtype=torch.uint8)
    i64 = torch.zeros(512, dtype=torch.int64)
    i32 = torch.zeros(512, dtype=torch.int32)
    seen = set()
    for accum in (False, True):
        for n_p, nb, n_and, n_or, n_q, n, off, lo in (
                (2, 1, 1, 1, 1, 1, 0, 0), (7, 16, 2, 3, 16, 128, 3, 16),
                (5, 17, 4, 1, 17, 129, 7, 1), (3, 33, 1, 2, 2, 7, 1, 32),
                (3, 16, 1, 1, 2, 8, 0, tb.MAX_RUNTIME_INT - 16)):
            w = (n + 7) // 8
            win = buf[1:1 + n_p * nb].view(n_p, nb)
            grid, args, kw = tb.text_bits_call(
                win, lo, lo + nb, i64[1:1 + 3 * n_and].view(3, n_and),
                i64[:2 * n_or].view(2, n_or), i64[3:5], i64[:n_q], i32[1:1 + n_p],
                i32[:n_q], n_q, buf[3:3 + n_q * w].view(n_q, w), w, lo, lo + nb, off,
                0, w, accum=accum)
            key = pc.item_key(pc.WarmItem("text-bits", tb._text_bits, grid, args, kw))
            assert key in planned, key
            seen.add(key)
            grid, args, kw = tb.gather_bits_call(
                win, lo, lo + nb, i32[1:1 + n_p], n_p, i32[3:3 + n], n,
                buf[5:5 + n_p * w].view(n_p, w), 0, 0, w, accum=accum)
            key = pc.item_key(pc.WarmItem("g", tb._gather_bits, grid, args, kw))
            assert key in planned, key
            seen.add(key)
    assert seen == planned


if _CHILD:
    assert os.environ.get("TRITON_INTERPRET") == "1"

    import triton.runtime.jit as _jit

    _orig_normalize = _jit._normalize_ty

    def _normalize(ty):
        # The modules use `from __future__ import annotations`, so constexpr
        # annotations arrive as strings the interpreter only accepts as
        # exactly "constexpr".
        out = _orig_normalize(ty)
        if isinstance(out, str) and out.rsplit(".", 1)[-1] == "constexpr":
            return "constexpr"
        return out

    _jit._normalize_ty = _normalize

    import random  # noqa: E402

    import torch  # noqa: E402

    import text_bits_cases as K  # noqa: E402  shared with the CUDA suite
    from nova_bf import compute as C  # noqa: E402
    from nova_bf import filters as F  # noqa: E402
    from nova_bf import text_bits_triton as tb  # noqa: E402

    DEV = "cpu"

    @pytest.fixture(autouse=True)
    def _fresh(monkeypatch):
        for k in _ENV_KEYS:
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setattr(F, "_COMBO_PARTS_GUARD", False)
        # a test that switches the kernels off gets them back afterwards
        for name in ("_text_bits", "_gather_bits", "_UNAVAILABLE"):
            monkeypatch.setattr(tb, name, getattr(tb, name))
        assert tb._text_bits is not None and tb.kernel_ok(DEV)
        C._close_resident_pools()
        tb.reset_usage()
        yield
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
        """Wide OR groups and AND lists, slices at every start bit around byte
        and block edges, unsorted / duplicated / reversed row lists, window
        widths around the 64-byte program block."""
        K.check_wide(monkeypatch, seed, W, DEV)

    @pytest.mark.parametrize("W", [None, 1, 4])
    @pytest.mark.parametrize("seed", range(20))
    def test_regional_parts_skip_exactly(monkeypatch, seed, W):
        """Parts set only in one row range each: most are empty per slice
        (launched anyway, giving zero bits); bytes stay identical."""
        K.check_regional(monkeypatch, seed, W, DEV)

    @pytest.mark.parametrize("seed", range(40))
    def test_randomized_bits_identical(monkeypatch, seed):
        """Everything random at once: contiguous slices and row lists around
        byte and block edges, padding garbage, windowed (OR-accumulated)
        launches, chunked gathers, dead combinations."""
        K.check_randomized(monkeypatch, seed, DEV)

    @pytest.mark.parametrize("seed", range(12))
    def test_randomized_with_parts_empty_file_wide(monkeypatch, seed):
        """As above with most parts emptied for the whole file: their
        combinations' queries are left out of the launches and zero-filled."""
        K.check_randomized(monkeypatch, seed, DEV, dead_parts=0.6)

    def test_parts_empty_file_wide_leave_queries_out(monkeypatch):
        assert sum(K.check_randomized(monkeypatch, s, DEV, dead_parts=0.6)
                   for s in range(4)) > 0

    @pytest.mark.parametrize("seed", range(20))
    def test_random_row_lists_with_many_dead_parts(monkeypatch, seed):
        """Random row lists over a file where many parts are empty file-wide
        and most of the rest are empty in a given list."""
        K.check_random_row_lists(monkeypatch, seed, DEV)

    def test_random_row_lists_do_leave_queries_out(monkeypatch):
        assert sum(K.check_random_row_lists(monkeypatch, s, DEV) for s in range(6)) > 0

    def _explicit(and_lists, or_lists, n_rows=64):
        n_c = len(and_lists)
        and_idx = np.full((n_c, max(map(len, and_lists))), K.ONES, dtype=np.int64)
        or_idx = np.full((n_c, max(map(len, or_lists))), K.ZERO, dtype=np.int64)
        for c in range(n_c):
            and_idx[c, :len(and_lists[c])] = and_lists[c]
            or_idx[c, :len(or_lists[c])] = or_lists[c]
        return F.TextPart(K.explicit_parts(n_rows), n_rows, and_idx, or_idx,
                          np.arange(n_c), np.arange(n_c))

    # Queries: 0 must A; 1 must B; 2 should B or C; 3 should B or D; 4 must E;
    # 5 must Z; 6 should Z; 7 should Z or A; 8 must A and Z.
    # A = rows 0-31, B 32-63, C 40-41, D 20-23, E 30-31, Z none (empty in
    # the whole file).
    EXPLICIT = ([[K.A], [K.B], [K.ONES], [K.ONES], [K.E], [K.Z], [K.ONES], [K.ONES],
                 [K.A, K.Z]],
                [[K.ONES], [K.ONES], [K.B, K.Cp], [K.B, K.D], [K.ONES], [K.ONES], [K.Z],
                 [K.Z, K.A], [K.ONES]])

    @pytest.mark.parametrize("W", [None, 1, 2])
    @pytest.mark.parametrize("rows", [
        pytest.param(slice(0, 30), id="slice-head"),
        pytest.param(np.arange(30, dtype=np.int64), id="rows-head"),
        pytest.param(slice(32, 64), id="slice-tail"),
        pytest.param(np.arange(33, 64, 2, dtype=np.int64), id="rows-tail"),
        pytest.param(slice(0, 64), id="slice-all"),
        pytest.param(np.array([3, 35, 31, 21], dtype=np.int64), id="rows-mixed"),
    ])
    def test_explicit_skips(monkeypatch, W, rows):
        """Liveness is per file: the queries needing Z (5, 6, 8) are dead in
        every slice and left out of the launch; the queries with nothing in
        this slice only (e.g. 1 in the head rows) are built, as zero bits."""
        cm = _explicit(*EXPLICIT)
        before = tb.usage()
        (got, want), = K.compare_many(monkeypatch, cm, [rows], W, DEV, "explicit")
        after = tb.usage()
        assert got.dead.tolist() == [5, 6, 8]
        assert after["zero_filled_query_slices"] - before["zero_filled_query_slices"] == 3
        assert after["query_slices"] - before["query_slices"] == 9

    @pytest.mark.parametrize("rows", [slice(0, 30), slice(3, 17),
                                      np.arange(2, 30, 3, dtype=np.int64)])
    def test_all_queries_dead_launches_nothing(monkeypatch, rows):
        """Every combination needs Z, empty in the whole file: the host union
        already says no row can match, so both paths return None and nothing
        is launched."""
        cm = _explicit([[K.A, K.Z], [K.Z], [K.ONES]], [[K.ONES], [K.ONES], [K.Z, K.ZERO]])
        before = tb.usage()
        (got, want), = K.compare_many(monkeypatch, cm, [rows], None, DEV, "all dead")
        assert got is None
        assert tb.usage()["launches"] == before["launches"]

    def test_no_live_query_zero_fills_without_a_launch(monkeypatch):
        """If the union still says "maybe" but every query is dead file-wide
        (the union is a superset for some shapes), the kernel path returns
        all-zero bits for every query without a launch."""
        cm = _explicit([[K.A, K.Z], [K.Z]], [[K.ONES], [K.ONES]])
        monkeypatch.setattr(C, "_combo_rows_live", lambda cm, tr: 30)
        before = tb.usage()
        got = C._combo_bits_device(cm, np.arange(30, dtype=np.int64), DEV)
        assert got is not None and tuple(got.bits.shape) == (2, 4)
        assert not bool(got.bits.any()) and got.dead.tolist() == [0, 1]
        assert tb.usage()["launches"] == before["launches"]
        assert tb.usage()["slices"] == before["slices"] + 1

    @pytest.mark.parametrize("rows", [slice(0, 30), np.arange(2, 30, 3, dtype=np.int64)])
    def test_dead_only_in_the_slice_is_built(monkeypatch, rows):
        """Combinations needing two parts that never share a row (A and B, D
        and B, A and C) allow nothing anywhere, but every part has bits
        somewhere in the file: they are launched, give zero bits, and are not
        reported dead."""
        cm = _explicit([[K.A, K.B], [K.D, K.B], [K.A, K.Cp]], [[K.ONES]] * 3)
        before = tb.usage()
        (got, want), = K.compare_many(monkeypatch, cm, [rows], None, DEV, "slice dead")
        assert got is not None and not bool(got.bits.any())
        assert got.dead.tolist() == []
        assert tb.usage()["launches"] > before["launches"]

    # --- default routing -------------------------------------------------

    def test_contiguous_slices_take_the_kernel_by_default(monkeypatch):
        """With no switch set, contiguous slices and row lists alike are built
        by the kernel (same bytes as the torch chain), with no declines."""
        cm = K.synthetic_part(random.Random(11), n_rows=90, n_q=7, n_parts=9, all_live=True)
        trs = [slice(3, 80), slice(0, 90), slice(17, 18)]
        rows = np.arange(1, 90, 4, dtype=np.int64)
        want = [K.reference(monkeypatch, cm, tr, DEV) for tr in trs + [rows]]
        tb.reset_usage()
        launched = []
        real = tb.launch_combine

        def spy(*a, **kw):
            launched.append(1)
            return real(*a, **kw)
        monkeypatch.setattr(tb, "launch_combine", spy)
        for tr, w in zip(trs, want):
            K.assert_same(C._combo_bits_device(cm, tr, DEV), w, str(tr))
        u = tb.usage()
        assert u["declines"] == {} and u["slices"] == len(trs)
        assert len(launched) >= len(trs)
        K.assert_same(C._combo_bits_device(cm, rows, DEV), want[-1], "rows")
        u = tb.usage()
        assert u["declines"] == {} and u["slices"] == 1 + len(trs)

    # --- per-file launch lists ---------------------------------------------

    def test_launch_lists_belong_to_one_mask(monkeypatch):
        """`_text_bits_host` is cached per mask: a narrowing (other queries,
        maybe fewer combinations) builds its own, sharing only the per-part
        summary; another file's mask has its own; releasing the device
        copies keeps the host lists and re-uploads on the next slice. Slices
        of the three masks interleaved all stay identical to the torch
        chain."""
        rng = random.Random(21)
        a = K.edge_part(rng, 300, 12, 14)
        a.parts[5] = 0                                    # empty file-wide in a only
        b = K.edge_part(random.Random(22), 300, 12, 14)
        sub = a[np.array([0, 3, 4, 9, 11])]
        ha = C._text_bits_host(a)
        assert C._text_bits_host(a) is ha
        hs = C._text_bits_host(sub)
        assert hs is not ha and sub._host is a._host
        assert a._host["part_any"] is sub.part_any()
        assert not a.part_any()[5]
        assert hs.n_live <= 5 and set(hs.dead) <= set(range(5))
        hb = C._text_bits_host(b)
        assert hb is not ha and b._kernel_host is hb
        assert b.part_any() is not a.part_any()
        # the lists are what liveness says, per mask
        for m in (a, sub, b):
            h = C._text_bits_host(m)
            live = m.parts.any(axis=1)
            c_live = np.array([live[m.or_idx[m.combo_group[c]]].any()
                               and live[m.and_idx[c]].all() for c in range(m.n_combos)])
            q_live = c_live[m.combo_of_query]
            assert h.dead.tolist() == np.flatnonzero(~q_live).tolist()
            assert h.n_live == int(q_live.sum())
            assert h.host[:h.n_parts].tolist() == live.astype(int).tolist()
        nrng = np.random.default_rng(5)
        trs = [np.sort(nrng.choice(300, 40, replace=False)).astype(np.int64)
               for _ in range(3)] + [slice(7, 200)]
        for m in (a, sub, b):
            C._resident_release(m)
        want = {id(m): [K.reference(monkeypatch, m, tr, DEV) for tr in trs]
                for m in (a, sub, b)}
        for i, tr in enumerate(trs):
            for m in (a, b, sub):
                got = C._combo_bits_device(m, tr, DEV)
                K.assert_same(got, want[id(m)][i], f"{i}")
                if got is not None:
                    assert got.dead is C._text_bits_host(m).dead
        key = (str(torch.device(DEV)), "text_bits")
        assert key in a._dev and key in sub._dev and key in b._dev
        C._resident_release(a)
        assert key not in a._dev and a._kernel_host is ha
        assert key in b._dev and key in sub._dev           # their own copies stay
        for i, tr in enumerate(trs):
            K.assert_same(C._combo_bits_device(a, tr, DEV), want[id(a)][i], f"again {i}")
        assert key in a._dev

    @pytest.mark.parametrize("W", [None, 1])
    def test_edge_slices_and_rows(monkeypatch, W):
        """Hand-picked: every start bit, single rows, the last row, whole file,
        an empty row list, all rows as a list, one row repeated."""
        rng = random.Random(9)
        cm = K.synthetic_part(rng, n_rows=37, n_q=5, n_parts=9)
        trs = [slice(r0, min(37, r0 + ln)) for r0 in range(0, 16) for ln in (1, 2, 7, 8, 9)]
        trs += [slice(0, 37), slice(36, 37), slice(29, 37), slice(5, 6)]
        trs += [np.array([], dtype=np.int64), np.arange(37, dtype=np.int64),
                np.array([36] * 11, dtype=np.int64), np.array([0], dtype=np.int64)]
        K.compare_many(monkeypatch, cm, trs, W, DEV, "edges")
        K.compare_many(monkeypatch, cm, trs, W, DEV, "edges chunked", chunk=1)

    def test_switch_off_takes_the_torch_chain(monkeypatch):
        cm = K.synthetic_part(random.Random(1), n_rows=40, n_q=4, n_parts=6)
        monkeypatch.setenv(tb.ENV, "1")
        assert not tb.kernel_ok(DEV)
        C._combo_bits_device(cm, slice(0, 40), DEV)
        assert tb.usage()["launches"] == 0 and tb.usage()["permitted"] is False

    def test_launch_failure_falls_back(monkeypatch):
        """A failing launch switches the kernel off for the process; that
        slice and the later ones come from the torch chain, unchanged."""
        cm = K.synthetic_part(random.Random(2), n_rows=50, n_q=6, n_parts=8, all_live=True)
        trs = [slice(3, 41), np.arange(0, 50, 3, dtype=np.int64), slice(0, 50)]
        want = [K.reference(monkeypatch, cm, tr, DEV) for tr in trs]

        class Boom:
            def __getitem__(self, grid):
                def go(*a, **kw):
                    raise RuntimeError("kernel failed")
                return go

        monkeypatch.setattr(tb, "_text_bits", Boom())
        monkeypatch.setattr(tb, "_UNAVAILABLE", None)
        for tr, w in zip(trs, want):
            K.assert_same(C._combo_bits_device(cm, tr, DEV), w, str(tr))
        u = tb.usage()
        assert u["unavailable"].startswith("RuntimeError") and u["declines"] == {"failed": 1}
        assert tb._text_bits is None and not tb.kernel_ok(DEV)

    def test_oom_is_raised_not_swallowed(monkeypatch):
        cm = K.synthetic_part(random.Random(3), n_rows=30, n_q=3, n_parts=5, all_live=True)

        class Oom:
            def __getitem__(self, grid):
                def go(*a, **kw):
                    raise torch.OutOfMemoryError("CUDA out of memory")
                return go

        monkeypatch.setattr(tb, "_text_bits", Oom())
        with pytest.raises(torch.OutOfMemoryError):
            C._combo_bits_device(cm, slice(0, 30), DEV)

    def test_wide_grid_declines(monkeypatch):
        cm = K.synthetic_part(random.Random(4), n_rows=900, n_q=3, n_parts=5, all_live=True)
        want = K.reference(monkeypatch, cm, slice(1, 900), DEV)
        monkeypatch.setattr(tb, "MAX_GRID_Y", 1)          # 64 bytes at most
        K.assert_same(C._combo_bits_device(cm, slice(1, 900), DEV), want, "wide")
        assert tb.usage()["declines"] == {"grid": 1} and tb.usage()["launches"] == 0
        K.compare_many(monkeypatch, cm, [slice(0, 100)], None, DEV, "narrow")

    def test_launch_failure_mid_slice_counts_no_launches(monkeypatch):
        """The second launch of a windowed slice fails: the slice comes from
        the torch chain and its first launch is not counted."""
        cm = K.synthetic_part(random.Random(6), n_rows=80, n_q=4, n_parts=6, all_live=True)
        monkeypatch.setattr(C, "_RESIDENT_WINDOW_BYTES", 6)       # 1 column per window
        want = K.reference(monkeypatch, cm, slice(3, 70), DEV)
        real, calls = tb._text_bits, [0]

        class Flaky:
            def __getitem__(self, grid):
                def go(*a, **kw):
                    calls[0] += 1
                    if calls[0] == 2:
                        raise RuntimeError("second launch failed")
                    return real[grid](*a, **kw)
                return go

        monkeypatch.setattr(tb, "_text_bits", Flaky())
        K.assert_same(C._combo_bits_device(cm, slice(3, 70), DEV), want, "flaky")
        assert calls[0] == 2
        assert tb.usage()["launches"] == 0 and tb.usage()["slices"] == 0

    def test_upload_errors_are_not_swallowed(monkeypatch):
        """Only the launch is guarded: an error uploading a window is not a
        kernel failure and propagates."""
        cm = K.synthetic_part(random.Random(7), n_rows=40, n_q=3, n_parts=5, all_live=True)

        def boom(*a, **kw):
            raise RuntimeError("upload failed")
        monkeypatch.setattr(C, "_resident_window", boom)
        with pytest.raises(RuntimeError, match="upload failed"):
            C._combo_bits_device(cm, slice(0, 40), DEV)
        assert tb.kernel_ok(DEV)

    # --- end to end -------------------------------------------------------

    @pytest.mark.parametrize("window", [None, 1])
    @pytest.mark.parametrize("with_unfiltered", [False, True])
    def test_run_compute_identical_with_kernel_switch(monkeypatch, tmp_path, window,
                                                      with_unfiltered):
        K.check_e2e(monkeypatch, tmp_path, window, with_unfiltered)
