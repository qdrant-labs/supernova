"""The packed per-query mask kernels, executed on CPU in the Triton interpreter.

Two kernels:

* `_cutfill` with a packed filter mask (`topk(bmask=)`): must give exactly
  the keys, ids and live flags of the unmasked kernel on the score matrix
  with the excluded cells filled with -inf -- all-excluded rows, rows with
  fewer than k allowed cells, masks crossing byte boundaries, n_cols not a
  multiple of 8, real -inf and NaN scores, ties, with and without pruning,
  the threshold-select fast path, encoded ids and the cosine norm divides.
  With a non-finite corpus norm the mask must still exclude (it is applied
  after the divides), which the portable path's key-level masking matches.
* `pq_mask._leaf_bits`: each per-query condition (range with every bound
  combination, scalar match, MatchAny) and combining op must give the bits
  of the torch expression it replaces (`compute._gpu_cond_mask`), packed.

Plus one end-to-end comparison through `run_compute` with the Triton top-K
allowed on CPU: `NOVA_BF_PQ_MASK=packed` (mask read by the kernel) against
`nosync` (kernel on the masked copy), and `nosync` against a numpy top-k.

`TRITON_INTERPRET` must be set before `triton` is imported, so the
interpreted tests run in a SUBPROCESS (see tests/interpret_child.py).
"""

from __future__ import annotations

import os
import re

import numpy as np
import pytest

_CHILD = os.environ.get("NOVA_BF_PQ_MASK_INTERPRET_CHILD") == "1"
_MIN_CHILD_TESTS = 250
_ENV_KEYS = ("NOVA_BF_NO_TOPK_KERNEL", "NOVA_BF_NO_TOPK_SELECT", "NOVA_BF_PQ_MASK",
             "NOVA_BF_FUSE_CNORM", "NOVA_BF_NO_PRUNE")


def test_the_interpreted_suite_passes():
    """Re-run this file with `TRITON_INTERPRET=1` set before `import triton`."""
    if _CHILD:
        pytest.skip("this process IS the interpreted child")
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    import interpret_child

    proc = interpret_child.run(__file__, "NOVA_BF_PQ_MASK_INTERPRET_CHILD",
                               env_drop=_ENV_KEYS)
    assert proc.returncode == 0, (
        f"the interpreted packed-mask suite failed:\n{proc.stdout}\n{proc.stderr}")
    m = re.search(r"(\d+) passed", proc.stdout)
    assert m, f"the child reported no passing tests:\n{proc.stdout}"
    assert int(m.group(1)) >= _MIN_CHILD_TESTS, (
        f"the interpreted child ran only {m.group(1)} tests:\n{proc.stdout}")


if _CHILD:
    assert os.environ.get("TRITON_INTERPRET") == "1"

    import triton.runtime.jit as _jit

    _orig_normalize = _jit._normalize_ty

    def _normalize(ty):
        # The modules use `from __future__ import annotations`, so constexpr
        # annotations arrive as strings the interpreter only accepts as
        # exactly "constexpr" (the compiler accepts any "*.constexpr").
        out = _orig_normalize(ty)
        if isinstance(out, str) and out.rsplit(".", 1)[-1] == "constexpr":
            return "constexpr"
        return out

    _jit._normalize_ty = _normalize

    import torch  # noqa: E402

    from nova_bf import compute as C  # noqa: E402
    from nova_bf import pq_mask  # noqa: E402
    from nova_bf import topk_triton as tt  # noqa: E402
    from nova_bf.config import FilterCondition, RangeFromQuery  # noqa: E402
    from nova_bf.tiebreak import pack_topk, sentinel_key  # noqa: E402

    @pytest.fixture(autouse=True)
    def _fresh(monkeypatch):
        for k in _ENV_KEYS:
            monkeypatch.delenv(k, raising=False)
        assert tt._cutfill is not None and pq_mask._leaf_bits is not None

    POS_NAN = float("nan")
    NEG_NAN = float(np.frombuffer(np.uint32(0xFFC00000).tobytes(), np.float32)[0])

    def _case(n_q, n_cols, seed, *, density=0.5):
        rng = np.random.default_rng(seed)
        s = rng.standard_normal((n_q, n_cols)).astype(np.float32)
        if n_cols > 3:
            s[:, 1] = s[:, 3]                       # exact ties
        s[0, 0] = -np.inf
        if n_q > 1 and n_cols > 2:
            s[1, 2] = np.nan
        if n_q > 2 and n_cols > 1:
            s[2, 1] = NEG_NAN
            s[2, 0] = np.inf
        keep = rng.random((n_q, n_cols)) < density
        if n_q > 3:
            keep[3] = False                         # every cell excluded
        if n_q > 4:
            keep[4] = False
            keep[4, -1] = True                      # one allowed cell, the last
        if n_q > 5:
            keep[5] = True
        ordv = torch.from_numpy(rng.permutation(4 * n_cols + 7)[:n_cols].astype(np.int64))
        enc = torch.from_numpy(rng.integers(0, 1 << 40, n_cols).astype(np.int64))
        return torch.from_numpy(s), torch.from_numpy(keep), ordv, enc

    def _bits(keep, pad_bytes=0):
        n_cols = keep.shape[1]
        b = pq_mask.pack_cols(keep, n_cols)
        if pad_bytes:
            # extra garbage bytes past the last column must be ignored
            b = torch.cat([b, torch.full((b.shape[0], pad_bytes), 0xFF, dtype=torch.uint8)], 1)
        else:
            # garbage in the unused bits of the last byte
            tail = (-n_cols) % 8
            if tail:
                b[:, -1] |= (1 << tail) - 1
        return pq_mask.CellBits(b, n_cols)

    def _thr(scores_filled, kind):
        n_q = scores_filled.shape[0]
        if kind is None:
            return None
        if kind == "sentinel":
            return sentinel_key((n_q,), "cpu")
        # a real threshold: the median finite score of each row (some rows dead)
        from nova_bf.tiebreak import pack
        med = torch.nan_to_num(scores_filled, nan=0.0, posinf=0.0, neginf=0.0).median(1).values
        return pack(med[:, None], torch.zeros(1, dtype=torch.int64))[:, 0].contiguous()

    NEUTRAL = -(1 << 63)

    def _padded_rows(want, keep):
        """Rows the mask-reading kernel writes as padding: pruned, live, no
        allowed cell, and every candidate of the filled-matrix kernel at -inf
        (the excluded value survived the query divide as -inf)."""
        from nova_bf.tiebreak import unpack_score

        wk, _, wl = want
        if wl is None:
            return torch.zeros(wk.shape[0], dtype=torch.bool)
        all_neg = (unpack_score(wk) == float("-inf")).all(1)
        return (wl != 0) & ~keep.any(1) & all_neg

    def _same(got, want, keep):
        """Exactly the filled-matrix kernel's keys, ids and live flags, except
        that a padded row (see `_padded_rows`) holds only NEUTRAL_KEY / id 0."""
        gk, gi, gl = got
        wk, wi, wl = want
        if wl is None:
            assert gl is None
            assert torch.equal(gk, wk) and torch.equal(gi, wi)
            return
        assert torch.equal(gl, wl)
        padded = _padded_rows(want, keep)
        assert (gk[padded] == NEUTRAL).all() and (gi[padded] == 0).all()
        rows = ((wl != 0) & ~padded).nonzero(as_tuple=True)[0]
        assert torch.equal(gk[rows], wk[rows]) and torch.equal(gi[rows], wi[rows])

    @pytest.mark.parametrize("n_cols", [1, 5, 8, 9, 13, 16, 33, 64])
    @pytest.mark.parametrize("k", [1, 3])
    @pytest.mark.parametrize("thr_kind", [None, "sentinel", "median"])
    @pytest.mark.parametrize("sel", [True, False])
    def test_bmask_equals_filled_matrix(monkeypatch, n_cols, k, thr_kind, sel):
        if k > n_cols:
            pytest.skip("k above n_cols")
        if not sel:
            monkeypatch.setenv("NOVA_BF_NO_TOPK_SELECT", "1")
        s, keep, ordv, enc = _case(7, n_cols, n_cols * 31 + k)
        filled = s.masked_fill(~keep, float("-inf"))
        thr = _thr(filled, thr_kind)
        for e in (None, enc):
            want = tt.topk(filled, ordv, k, thr=None if thr is None else thr.clone(), enc=e)
            got = tt.topk(s, ordv, k, thr=None if thr is None else thr.clone(), enc=e,
                          bmask=_bits(keep))
            _same(got, want, keep)

    @pytest.mark.parametrize("n_cols", [6, 8, 21, 40])
    @pytest.mark.parametrize("thr_kind", [None, "median"])
    def test_bmask_cosine_divides(n_cols, thr_kind):
        """Query and corpus norm divides: same bits as filling first."""
        rng = np.random.default_rng(n_cols)
        s, keep, ordv, enc = _case(6, n_cols, n_cols + 5)
        scale = torch.from_numpy(rng.random(6).astype(np.float32) + 0.25)
        scale[1] = 0.0                                     # a zero query norm
        scale[2] = float("inf")                            # and non-finite ones
        scale[3] = float("nan")
        cscale = torch.from_numpy(rng.random(n_cols).astype(np.float32) + 0.25)
        filled = s.masked_fill(~keep, float("-inf"))
        thr = _thr(filled / cscale / scale[:, None], thr_kind)
        k = 2
        want = tt.topk(filled, ordv, k, scale=scale, cscale=cscale,
                       thr=None if thr is None else thr.clone(), enc=enc)
        got = tt.topk(s, ordv, k, scale=scale, cscale=cscale,
                      thr=None if thr is None else thr.clone(), enc=enc, bmask=_bits(keep))
        _same(got, want, keep)

    def test_bmask_nonfinite_corpus_norm_still_excludes():
        """A corpus norm of inf: filling before the divide gives NaN (which
        would win a slot); the kernel's mask after the divide keeps the cell
        excluded, as the portable path's key-level mask does."""
        n_cols = 12
        s, keep, ordv, enc = _case(5, n_cols, 3, density=0.3)
        s = torch.nan_to_num(s, nan=0.5, posinf=1.0, neginf=-1.0)
        cscale = torch.ones(n_cols)
        cscale[[2, 7]] = float("inf")
        keep[:, 7] = False
        got = tt.topk(s, ordv, 3, cscale=cscale, bmask=_bits(keep))
        want = pack_topk(s, ordv, 3, cscale=cscale, bmask=_bits(keep))  # portable on CPU
        # unsorted top-k: compare as sorted rows
        gk, order = torch.sort(got[0], 1, descending=True)
        wk, worder = torch.sort(want[0], 1, descending=True)
        assert torch.equal(gk, wk)
        assert torch.equal(got[1].gather(1, order), want[1].gather(1, worder))
        # column 7 (inf norm, excluded everywhere) only ever appears as a -inf
        # filler, never as the NaN a fill-before-divide would have produced
        from nova_bf.tiebreak import unpack_score
        sc = unpack_score(got[0])
        assert (sc[got[1] == 7] == float("-inf")).all()
        assert not torch.isnan(sc).any()

    @pytest.mark.parametrize("pad", [0, 3])
    def test_bmask_row_stride_and_padding(pad):
        """Bits handed as a row slice of a wider buffer / with garbage bytes."""
        n_cols = 19
        s, keep, ordv, _ = _case(6, n_cols, 77)
        bits = _bits(keep, pad_bytes=pad)
        want = tt.topk(s.masked_fill(~keep, float("-inf")), ordv, 4)
        got = tt.topk(s, ordv, 4, bmask=bits)
        _same(got, want, keep)

    # --- rows with no allowed cell --------------------------------------------

    def _no_cell_case(n_q, n_cols, seed):
        """Rows with no allowed cell mixed with ordinary rows, rows with one
        allowed cell, and rows whose only allowed cells are real -inf scores."""
        s, keep, ordv, enc = _case(n_q, n_cols, seed, density=0.4)
        keep[1::3] = False                       # every third row: no allowed cell
        if n_q > 6 and n_cols > 1:
            keep[6] = False
            keep[6, 0] = True                    # one allowed cell, a real -inf
            s[6, 0] = float("-inf")
        return s, keep, ordv, enc

    def _thr_for(kind, filled, scale=None):
        n_q = filled.shape[0]
        if kind == "high":
            # above -inf for every row: a row with no allowed cell is dead
            from nova_bf.tiebreak import pack
            return pack(torch.full((n_q, 1), -1e30), torch.zeros(1, dtype=torch.int64))[:, 0]
        base = filled if scale is None else filled / scale[:, None]
        return _thr(base, kind)

    @pytest.mark.parametrize("n_cols", [3, 8, 13, 40])
    @pytest.mark.parametrize("k", [1, 3, "all"])
    @pytest.mark.parametrize("thr_kind", ["sentinel", "median", "high"])
    @pytest.mark.parametrize("sel", [True, False])
    @pytest.mark.parametrize("pad_bytes", [0, 2])
    def test_no_allowed_cell_rows(monkeypatch, n_cols, k, thr_kind, sel, pad_bytes):
        """Same live flags as the filled-matrix kernel; a live row with no
        allowed cell is padding, a dead one stays dead, everything else is
        unchanged. Garbage bits past `n_cols` (in the last byte, or whole
        bytes past it) must not count as allowed cells."""
        k = n_cols if k == "all" else k
        if k > n_cols:
            pytest.skip("k above n_cols")
        if not sel:
            monkeypatch.setenv("NOVA_BF_NO_TOPK_SELECT", "1")
        s, keep, ordv, enc = _no_cell_case(9, n_cols, n_cols * 7 + k)
        filled = s.masked_fill(~keep, float("-inf"))
        thr = _thr_for(thr_kind, filled)
        for e in (None, enc):
            want = tt.topk(filled, ordv, k, thr=thr.clone(), enc=e)
            got = tt.topk(s, ordv, k, thr=thr.clone(), enc=e,
                          bmask=_bits(keep, pad_bytes=pad_bytes))
            _same(got, want, keep)
            padded = _padded_rows(want, keep)
            if thr_kind == "high":
                assert not bool(want[2][~keep.any(1)].any())   # dead, not padded
            else:
                # the live rows with no allowed cell are exactly the padded ones
                assert torch.equal(padded, ~keep.any(1) & (want[2] != 0))
                if thr_kind == "sentinel":
                    assert torch.equal(padded, ~keep.any(1))

    @pytest.mark.parametrize("n_cols", [5, 16, 21])
    @pytest.mark.parametrize("thr_kind", ["sentinel", "median"])
    def test_no_allowed_cell_query_divide(n_cols, thr_kind):
        """The excluded value after the query divide: -inf for a finite or zero
        norm (padded), NaN for an infinite or NaN norm (normal path, exact)."""
        rng = np.random.default_rng(n_cols)
        s, keep, ordv, enc = _no_cell_case(9, n_cols, n_cols + 11)
        keep[:5] = False
        scale = torch.from_numpy(rng.random(9).astype(np.float32) + 0.25)
        scale[1] = 0.0                       # -inf / 0 = -inf
        scale[2] = float("inf")              # -inf / inf = NaN
        scale[3] = float("nan")
        scale[4] = -0.0                      # -inf / -0 = +inf
        cscale = torch.from_numpy(rng.random(n_cols).astype(np.float32) + 0.25)
        filled = s.masked_fill(~keep, float("-inf"))
        thr = _thr_for(thr_kind, filled / cscale, scale)
        for cs in (None, cscale):
            want = tt.topk(filled, ordv, 2, scale=scale, cscale=cs, thr=thr.clone(), enc=enc)
            got = tt.topk(s, ordv, 2, scale=scale, cscale=cs, thr=thr.clone(), enc=enc,
                          bmask=_bits(keep))
            _same(got, want, keep)
            padded = _padded_rows(want, keep)
            assert not bool(padded[2:5].any())
            if thr_kind == "sentinel":
                assert bool(padded[0]) and bool(padded[1])

    def test_plain_kernel_keeps_all_excluded_rows():
        """Without the packed mask (`nosync` fills the scores instead)
        an all -inf row is still selected in full, not padded."""
        from nova_bf.tiebreak import unpack_score

        s, keep, ordv, _ = _no_cell_case(6, 12, 5)
        filled = s.masked_fill(~keep, float("-inf"))
        keys, _, live = tt.topk(filled, ordv, 3, thr=sentinel_key((6,), "cpu"))
        row = 1                                   # no allowed cell
        assert int(live[row]) == 1
        assert (unpack_score(keys[row]) == float("-inf")).all()
        assert not (keys[row] == NEUTRAL).any()

    def _final(state_k, state_e):
        """What the writer keeps of a running state: entries above -inf, in
        key order, with their ids; plus the NaN count it reports."""
        from nova_bf.tiebreak import unpack_score

        kk, order = torch.sort(state_k, 1, descending=True)
        ee = state_e.gather(1, order)
        sc = unpack_score(kk)
        valid = sc > float("-inf")
        return ([(kk[r][valid[r]].tolist(), ee[r][valid[r]].tolist())
                 for r in range(kk.shape[0])],
                torch.isnan(sc).sum(1).tolist())

    @pytest.mark.parametrize("n_cols", [7, 24])
    @pytest.mark.parametrize("k", [2, 5])
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_padding_folds_to_the_same_results(n_cols, k, seed):
        """Several slices folded through `_merge_topk`, once with the
        filled-matrix kernel and once with the packed mask: the same entries
        are written, the same NaN counts, the same threshold scores and the
        same live flags at every step, although the states differ in which
        -inf entries they hold."""
        from nova_bf.tiebreak import unpack_score

        if k > n_cols:
            pytest.skip("k above n_cols")
        rng = np.random.default_rng(seed * 100 + n_cols + k)
        n_q = 9
        states = []
        for _ in range(2):
            states.append([sentinel_key((n_q, k), "cpu"),
                           torch.zeros((n_q, k), dtype=torch.int64),
                           sentinel_key((n_q,), "cpu")])
        n_padded = 0
        for sl in range(4):
            s, keep, ordv, enc = _no_cell_case(n_q, n_cols, seed * 10 + sl)
            # a query with no allowed cell anywhere, one that gets allowed
            # cells only in the last slice, and one only in the first
            keep[0] = False
            if sl < 3:
                keep[2] = False
            if sl > 0:
                keep[4] = False
            ordv = ordv + sl * (8 * n_cols)       # distinct ordinals per slice
            filled = s.masked_fill(~keep, float("-inf"))
            parts = []
            for which, st in enumerate(states):
                thr = st[2]
                if which == 0:
                    out = tt.topk(filled, ordv, k, thr=thr.clone(), enc=enc)
                else:
                    out = tt.topk(s, ordv, k, thr=thr.clone(), enc=enc, bmask=_bits(keep))
                parts.append(out)
            assert torch.equal(parts[0][2], parts[1][2])
            n_padded += int(_padded_rows(parts[0], keep).sum())
            for st, part in zip(states, parts):
                st[0], st[1] = C._merge_topk(st[0], st[1], [part], k, thr=st[2])
            assert torch.equal(states[0][2] >> 32, states[1][2] >> 32)
            assert _final(*states[0][:2]) == _final(*states[1][:2])
        assert n_padded > 0
        # the query with no allowed cell anywhere writes nothing either way
        assert _final(*states[1][:2])[0][0] == ([], [])
        assert (unpack_score(states[1][0][0]) == float("-inf")).all()

    def test_bmask_contract():
        s, keep, ordv, _ = _case(4, 10, 1)
        with pytest.raises(ValueError, match="packed filter mask"):
            tt.topk(s, ordv, 3, bmask=pq_mask.CellBits(pq_mask.pack_cols(keep[:3], 10), 10))
        with pytest.raises(ValueError, match="packed filter mask"):
            tt.topk(s, ordv, 3, bmask=pq_mask.CellBits(pq_mask.pack_cols(keep, 10)[:, :1], 10))

    def test_bmask_launch_failure_falls_back(monkeypatch):
        """A failing mask-reading variant: off for the process, same answer
        from the portable path, plain kernel untouched."""
        s, keep, ordv, enc = _case(5, 20, 9)
        want = tt.topk(s.masked_fill(~keep, float("-inf")), ordv, 3, enc=enc)
        real = tt._cutfill

        class Wrap:
            def __getitem__(self, grid):
                def run(*a, **kw):
                    if kw.get("HAS_BM"):
                        raise RuntimeError("boom")
                    return real[grid](*a, **kw)
                return run

        monkeypatch.setattr(tt, "_cutfill", Wrap())
        monkeypatch.setattr(tt, "_BM_UNAVAILABLE", None)

        def avail(scores, ordinal, k, scale=None, thr=None, enc=None, cscale=None):
            return True

        monkeypatch.setattr(tt, "_available", avail)
        got = pack_topk(s, ordv, 3, encoded=enc, bmask=_bits(keep))
        assert not tt.bmask_enabled()
        gk, o1 = torch.sort(got[0], 1, descending=True)
        wk, o2 = torch.sort(want[0], 1, descending=True)
        assert torch.equal(gk, wk) and torch.equal(got[1].gather(1, o1), want[1].gather(1, o2))
        # plain kernel still used
        again = pack_topk(s.masked_fill(~keep, float("-inf")), ordv, 3, encoded=enc)
        assert torch.equal(again[0], want[0])

    # --- condition kernel ------------------------------------------------------

    def _ref_bits(cond, leaf_gpu, rows, query_gpu, acc, op):
        leaf = pq_mask.pack_cols(C._gpu_cond_mask(cond, leaf_gpu, rows, query_gpu),
                                 int(rows.numel()))
        return pq_mask.combine(acc, leaf, op)

    def _cmp_bits(got, want, n):
        assert got.shape == want.shape
        assert torch.equal(pq_mask.unpack(got, n), pq_mask.unpack(want, n))

    RANGES = [dict(gt="a"), dict(gte="a"), dict(lt="b"), dict(lte="b"),
              dict(gte="a", lt="b"), dict(gt="a", lte="b"),
              dict(gt="a", gte="a2", lt="b", lte="b2")]

    @pytest.mark.parametrize("n", [3, 8, 9, 64, 300])
    @pytest.mark.parametrize("bounds", range(len(RANGES)))
    @pytest.mark.parametrize("op", ["set", "and", "or", "andnot"])
    def test_range_bits(n, bounds, op):
        rng = np.random.default_rng(n + bounds)
        n_q = 19
        cond = FilterCondition(field="v", range_from_query=RangeFromQuery(**RANGES[bounds]))
        vals = rng.integers(0, 10, n).astype(np.float64)
        vals[::7] = np.nan                                   # corpus nulls
        qstate = {}
        for name in ("gt", "gte", "lt", "lte"):
            if getattr(cond.range_from_query, name) is not None:
                qb = rng.integers(0, 10, n_q).astype(np.float64)
                qb[2] = np.nan                               # a NaN bound
                qstate[name] = torch.from_numpy(qb)
        leaf_gpu = {cond: torch.from_numpy(vals)}
        query_gpu = {cond: qstate}
        rows = torch.from_numpy(rng.permutation(n).astype(np.int64))
        acc = None if op == "set" else pq_mask.pack_cols(
            torch.from_numpy(rng.random((n_q, n)) < 0.5), n)
        want = _ref_bits(cond, leaf_gpu, rows, query_gpu, acc, op)
        got = C._gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, acc, op)
        _cmp_bits(got, want, n)
        assert pq_mask._LAUNCHES > 0

    @pytest.mark.parametrize("n", [5, 8, 17, 260])
    @pytest.mark.parametrize("op", ["set", "and", "andnot"])
    def test_scalar_match_bits(n, op):
        rng = np.random.default_rng(n)
        n_q = 9
        cond = FilterCondition(field="c", match_from_query="q")
        codes = rng.integers(-1, 4, n).astype(np.int64)      # -1: null / not in vocab
        qc = rng.integers(-2, 4, n_q).astype(np.int64)       # -2: null query value
        leaf_gpu = {cond: torch.from_numpy(codes)}
        query_gpu = {cond: ("scalar", torch.from_numpy(qc))}
        rows = torch.arange(n)
        acc = None if op == "set" else pq_mask.pack_cols(
            torch.from_numpy(rng.random((n_q, n)) < 0.7), n)
        _cmp_bits(C._gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, acc, op),
                  _ref_bits(cond, leaf_gpu, rows, query_gpu, acc, op), n)

    @pytest.mark.parametrize("n", [4, 8, 31, 257])
    @pytest.mark.parametrize("n_distinct", [0, 1, 5])
    @pytest.mark.parametrize("op", ["set", "or", "andnot"])
    def test_match_any_bits(n, n_distinct, op):
        rng = np.random.default_rng(n * 7 + n_distinct)
        n_q = 21
        cond = FilterCondition(field="c", match_from_query="q")
        hi = max(n_distinct, 1)
        codes = rng.integers(-1, hi, n).astype(np.int64)
        if n_distinct == 0:
            codes[:] = -1
        memb = torch.from_numpy(rng.random((n_q, n_distinct)) < 0.4)
        leaf_gpu = {cond: torch.from_numpy(codes)}
        query_gpu = {cond: ("list", memb)}
        rows = torch.arange(n)
        acc = None if op == "set" else pq_mask.pack_cols(
            torch.from_numpy(rng.random((n_q, n)) < 0.5), n)
        _cmp_bits(C._gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, acc, op),
                  _ref_bits(cond, leaf_gpu, rows, query_gpu, acc, op), n)

    def test_static_leaf_bits_broadcast():
        cond = FilterCondition(field="t", match="A")
        n = 13
        keep = torch.from_numpy(np.arange(n) % 3 == 0)
        rows = torch.arange(n)
        acc = pq_mask.pack_cols(torch.ones((4, n), dtype=torch.bool), n)
        got = C._gpu_cond_bits(cond, {cond: keep}, rows, {}, acc, "and")
        assert torch.equal(pq_mask.unpack(got, n), keep[None, :].expand(4, n))

    # --- end to end -----------------------------------------------------------

    def _cpu_topk(monkeypatch):
        """Let the Triton top-k run on CPU (interpreted) for every run."""
        def avail(scores, ordinal, k, scale=None, thr=None, enc=None, cscale=None):
            n_q, n_cols = scores.shape
            return bool(scores.ndim == 2 and ordinal.ndim == 1
                        and scores.dtype is torch.float32 and scores.is_contiguous()
                        and ordinal.dtype is torch.int64 and ordinal.numel() == n_cols
                        and n_q > 0 and 0 < k <= n_cols <= tt.MAX_BLOCK
                        and (thr is None or thr.is_contiguous())
                        and (scale is None or scale.is_contiguous())
                        and (cscale is None or cscale.is_contiguous())
                        and (enc is None or tt._enc_ok(enc, n_cols, scores.device)))
        monkeypatch.setattr(tt, "_available", avail)

    @pytest.mark.parametrize("flip", [False, True])
    @pytest.mark.parametrize("metric", ["dot", "cosine"])
    @pytest.mark.parametrize("baseline", [True, False])
    def test_end_to_end_packed_equals_nosync(tmp_path, monkeypatch, metric, baseline, flip):
        """`flip`: the mask-reading variant fails after its first launch, so
        that slice's remaining members fall back (masked copy + plain kernel,
        or key-level masking under the fused corpus divide) and later slices
        take `nosync`; the output must not change and the manifest says so."""
        import json

        import pyarrow as pa
        import pyarrow.parquet as pq

        from nova_bf.config import (BruteForceConfig, CorpusConfig, Filter,
                                    OutputConfig, ParamsConfig, QueriesConfig,
                                    RowSelector, SearchSpec)

        _cpu_topk(monkeypatch)
        rng = np.random.default_rng(4)
        n, d, nq = 45, 4, 10
        cdir = tmp_path / "c"
        cdir.mkdir()
        score = rng.random(n).round(2)
        score[:16] = -1.0                       # one whole slice excluded
        X = rng.standard_normal((n, d)).astype(np.float32)
        tenant = np.array([["A", "B", "C"][i % 3] for i in range(n)])
        pq.write_table(pa.table({
            "id": [f"d{i}" for i in range(n)],
            "dense": pa.array(X.tolist(), pa.list_(pa.float32())),
            "score": pa.array(score),
            "tenant": tenant.tolist(),
        }), cdir / "f.parquet")
        lo = rng.random(nq).round(2)
        lo[2] = 2.0                             # no allowed row
        Q = rng.standard_normal((nq, d)).astype(np.float32)
        qt = [["A", "B", "C"][i % 3] for i in range(nq)]
        grp = ["a" if i % 2 else "b" for i in range(nq)]
        qp = tmp_path / "q.parquet"
        pq.write_table(pa.table({
            "qid": [f"q{i}" for i in range(nq)],
            "dense": pa.array(Q.tolist(), pa.list_(pa.float32())),
            "lo": pa.array(lo),
            "qt": qt,
            "grp": grp,
        }), qp)
        f1 = Filter(must=[FilterCondition(field="score",
                                          range_from_query=RangeFromQuery(gte="lo"))])
        f2 = Filter(must=[FilterCondition(field="score",
                                          range_from_query=RangeFromQuery(gte="lo"))],
                    must_not=[FilterCondition(field="tenant", match_from_query="qt")])
        searches = [
            SearchSpec(name="a", vector_type="dense", metric=metric, k=3, filter=f1),
            SearchSpec(name="b", vector_type="dense", metric=metric, k=2, filter=f2,
                       rows=RowSelector(column="grp", isin=["a"])),
            SearchSpec(name="c", vector_type="dense", metric=metric, k=20, filter=f1),
        ]
        if baseline:
            searches.append(SearchSpec(name="all", vector_type="dense", metric=metric, k=3))

        def run(mode):
            monkeypatch.setenv("NOVA_BF_PQ_MASK", mode)
            out = tmp_path / f"o_{mode}"
            cfg = BruteForceConfig(
                corpus=CorpusConfig(path=str(cdir), id_column="id", dense_column="dense"),
                queries=QueriesConfig(path=str(qp), id_column="qid", dense_column="dense"),
                output=OutputConfig(path=str(out)), searches=searches,
                params=ParamsConfig(dense_batch_size=16, io_workers=1,
                                    threshold_exchange=False))
            return {k: pq.read_table(p) for k, p in C.run_compute(cfg).items()}

        def prune_stats(mode):
            k = json.loads(next((tmp_path / f"o_{mode}").rglob("*manifest*.json"))
                           .read_text())["params"]["kernels"]
            return k["prune"], k["two_pass"] if "two_pass" in k else None

        tt.reset_usage()
        want = run("nosync")
        assert tt.usage()["bitmask_launches"] == 0 and tt.usage()["launches"] > 0
        # `nosync` against an independent numpy top-k (float64 scores, the
        # lower row on a tie).
        Xd, Qd = X.astype(np.float64), Q.astype(np.float64)
        for s in searches:
            rows = want[s.name].to_pylist()
            assert [r["query_id"] for r in rows] == [
                f"q{i}" for i in range(nq) if s.rows is None or grp[i] == "a"]
            for r in rows:
                i = int(r["query_id"][1:])
                sc = Xd @ Qd[i]
                if metric == "cosine":
                    sc = sc / (np.linalg.norm(Xd, axis=1) * np.linalg.norm(Qd[i]))
                keep = np.ones(n, bool) if s.filter is None else score >= lo[i]
                if s.filter == f2:
                    keep &= tenant != qt[i]
                idx = np.flatnonzero(keep)
                idx = idx[np.lexsort((idx, -sc[idx]))][: s.k]
                assert r["hit_ids"] == [f"d{j}" for j in idx], (s.name, i)
                np.testing.assert_allclose(r["hit_scores"], sc[idx], rtol=1e-5, atol=1e-5)
        if flip:
            real = tt._cutfill
            calls = [0]

            class Wrap:
                def __getitem__(self, grid):
                    def go(*a, **kw):
                        if kw.get("HAS_BM"):
                            calls[0] += 1
                            if calls[0] > 1:
                                raise RuntimeError("bitmask variant failed")
                        return real[grid](*a, **kw)
                    return go

            monkeypatch.setattr(tt, "_cutfill", Wrap())
            monkeypatch.setattr(tt, "_BM_UNAVAILABLE", None)
        got = run("packed")
        u = json.loads(next((tmp_path / "o_packed").rglob("*manifest*.json"))
                       .read_text())["params"]["kernels"]["per_query_mask"]
        assert tt.usage()["bitmask_launches"] > 0
        assert u["configured"] == "packed" and u["launches"] > 0
        if flip:
            assert calls[0] > 1 and not tt.bmask_enabled()
            assert u["packed_to_nosync"] and u["modes"] == ["nosync", "packed"], u
        else:
            assert not u["packed_to_nosync"] and u["modes"] == ["packed"], u
        for name in want:
            for col in want[name].schema.names:
                assert got[name][col].equals(want[name][col]), (name, col)
        ref = prune_stats("nosync")
        assert "live_query_slice_rows" in ref[0]
        assert prune_stats("packed") == ref
