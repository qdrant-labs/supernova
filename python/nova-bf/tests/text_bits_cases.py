"""Cases shared by the text bits kernel suites: `test_text_bits_interpret.py`
(CPU, Triton interpreter) and `test_text_bits_cuda.py` (GPU). Each check
builds a slice's packed per-query text bits with the kernel and with the
torch chain (`NOVA_BF_NO_TEXT_BITS_KERNEL`) and requires the same bytes."""

from __future__ import annotations

import json
import random

import numpy as np
import torch

import test_combo_row_mask as T
from nova_bf import compute as C
from nova_bf import filters as F
from nova_bf import text_bits_triton as tb
from nova_bf.filters import TextPart

ONES, ZERO = TextPart.ONES, TextPart.ZERO


def synthetic_part(rng: random.Random, n_rows: int, n_q: int, n_parts: int,
                   all_live: bool = False, garbage_tail: bool | None = None) -> TextPart:
    """A random TextPart: parts of varied density (row 0 the ONES part, row 1
    the ZERO part), OR groups and AND lists of random widths padded the way
    the builder pads them (ZERO in OR groups, ONES in AND lists). Groups and
    lists are drawn from: only must parts (OR group = ONES), only should
    parts (AND list all ONES), both, and (unless `all_live`) dead (OR group
    = ZERO)."""
    nb = (n_rows + 7) // 8
    n_parts = max(2, n_parts)
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    parts = np.zeros((n_parts, nb), dtype=np.uint8)
    for p in range(2, n_parts):
        dens = rng.choice([0.02, 0.2, 0.5, 0.8, 0.97])
        parts[p] = np.packbits(nrng.random(8 * nb) < dens)
    parts[ONES] = 0xFF
    if n_rows & 7:
        tail = F._tail_mask(n_rows)
        parts[:, -1] &= tail
        if garbage_tail if garbage_tail is not None else rng.random() < 0.3:
            # bits past the last row: no path may read them into a query's rows
            parts[:, -1] |= np.uint8(~tail & 0xFF) & nrng.integers(0, 256, n_parts).astype(np.uint8)
    real = list(range(2, n_parts)) or [ONES]
    n_or, n_and = rng.randint(1, 4), rng.randint(1, 4)
    n_g, n_c = rng.randint(1, 4), rng.randint(1, 7)
    or_idx = np.full((n_g, n_or), ZERO, dtype=np.int64)
    for g in range(n_g):
        kind = rng.choice(["should", "should", "must_only"] + ([] if all_live else ["dead"]))
        if kind == "must_only":
            or_idx[g, 0] = ONES
        elif kind == "should":
            k = rng.randint(1, n_or)
            or_idx[g, :k] = [rng.choice(real) for _ in range(k)]
    and_idx = np.full((n_c, n_and), ONES, dtype=np.int64)
    for c in range(n_c):
        if rng.random() < 0.25:
            continue                                  # only should parts
        k = rng.randint(1, n_and)
        and_idx[c, :k] = [rng.choice(real) for _ in range(k)]
    combo_group = np.array([rng.randrange(n_g) for _ in range(n_c)], dtype=np.int64)
    cq = np.array([rng.randrange(n_c) for _ in range(n_q)], dtype=np.int64)
    return TextPart(parts, n_rows, and_idx, or_idx, combo_group, cq)


def reference(monkeypatch, cm, tr, dev):
    """The torch chain's bits for `tr`."""
    with monkeypatch.context() as m:
        m.setenv(tb.ENV, "1")
        return C._combo_bits_device(cm, tr, dev)


def assert_same(got, want, ctx):
    assert (got is None) == (want is None), ctx
    if got is None:
        return
    assert got.n_cols == want.n_cols, ctx
    assert got.bits.dtype == torch.uint8 and tuple(got.bits.shape) == tuple(want.bits.shape), ctx
    assert got.bits.stride(1) == 1, ctx
    assert torch.equal(got.bits.cpu(), want.bits.cpu()), (
        f"{ctx}\nkernel {got.bits.cpu()}\ntorch {want.bits.cpu()}")


def _real_rows_zero(want, n, qs) -> bool:
    """Whether the reference bits of queries `qs` allow none of the first `n`
    cells (padding bits not looked at)."""
    if len(qs) == 0:
        return True
    from nova_bf import pq_mask

    bits = want.bits.cpu()[torch.from_numpy(np.array(qs, dtype=np.int64))]
    return not bool(pq_mask.unpack(bits, n).any())


def brute_rows(cm, tr) -> np.ndarray:
    """`(n_queries, n)` bool: each query's allowed rows among the slice's
    real rows, from unpacked bits and the rule lists alone (no code shared
    with either path, so a host-side shortcut both use is checked too)."""
    bits = np.unpackbits(cm.parts, axis=1).astype(bool)
    cols = (np.arange(tr.start, tr.stop) if isinstance(tr, slice)
            else np.asarray(tr, dtype=np.int64))
    sub = bits[:, cols]                                     # parts x n
    if cm.n_combos == 0:
        return np.zeros((cm.n_queries, len(cols)), dtype=bool)
    g = np.stack([sub[row].any(axis=0) for row in cm.or_idx])
    c = np.stack([g[cm.combo_group[k]] & sub[cm.and_idx[k]].all(axis=0)
                  for k in range(cm.n_combos)])
    return c[cm.combo_of_query]


class LaunchSpy:
    """Wraps the launch builders and checks, at every launch, the invariants
    the kernels rely on but do not check themselves: index tensors int64,
    per-slice uploads int32, every tensor contiguous with unit column
    stride, row strides as passed, the listed queries and gathered parts
    unique, every runtime int below 2^31, and (row lists) every part a
    listed query's combination reads with its PLIVE flag set was gathered
    into the table first, so no unwritten table row is read."""

    def __init__(self, monkeypatch, cm):
        self.cm = cm
        self.used = None
        self.combines = self.gathers = 0
        # The builders run inside the launch guard, which would take a failed
        # check for a kernel failure: failures are kept and raised by `check`.
        self.errors = []
        real_c, real_g = tb.text_bits_call, tb.gather_bits_call

        def spy_c(*a, **kw):
            got = real_c(*a, **kw)
            self._guard(self._combine, got)
            return got

        def spy_g(*a, **kw):
            got = real_g(*a, **kw)
            self._guard(self._gather, got)
            return got
        monkeypatch.setattr(tb, "text_bits_call", spy_c)
        monkeypatch.setattr(tb, "gather_bits_call", spy_g)

    def _guard(self, fn, call):
        try:
            fn(call)
        except AssertionError as exc:
            self.errors.append(exc)
            raise

    def check(self, ctx):
        assert not self.errors, f"{ctx}: launch invariant broken: {self.errors[0]!r}"

    @staticmethod
    def _ints(args):
        for a in args:
            if isinstance(a, int):
                assert 0 <= a <= tb.MAX_RUNTIME_INT, a

    @staticmethod
    def _dense(t, dtype, ndim):
        assert t.dtype is dtype and t.dim() == ndim and t.is_contiguous(), (
            t.dtype, tuple(t.shape), t.stride())

    def _combine(self, call):
        grid, args, kw = call
        (parts, stride, src_lo, src_hi, and_t, n_and, or_t, n_or, group, cq, plive, qlist,
         n_live, out, w, b0, b1, off, j_lo, j_hi) = args
        self._ints(args)
        self.combines += 1
        assert parts.dtype is torch.uint8 and parts.stride(1) == 1 and stride == parts.stride(0)
        assert src_hi - src_lo == parts.shape[1]
        for t in (and_t, or_t):
            self._dense(t, torch.int64, 2)
        assert (and_t.shape[1], or_t.shape[1]) == (n_and, n_or)
        for t in (group, cq):
            self._dense(t, torch.int64, 1)
        for t in (plive, qlist):
            self._dense(t, torch.int32, 1)
        assert plive.numel() == self.cm.parts.shape[0] and qlist.numel() == n_live
        self._dense(out, torch.uint8, 2)
        assert out.stride(0) == w and 0 <= j_lo <= j_hi <= w and 0 <= off < 8
        q = qlist.cpu().numpy()
        assert len(np.unique(q)) == len(q), "a query listed twice"
        if self.used is not None:
            # combine over a gathered table: every live part it reads is in it
            pl = plive.cpu().numpy() != 0
            c = self.cm.combo_of_query[q]
            reads = np.concatenate([self.cm.or_idx[self.cm.combo_group[c]].ravel(),
                                    self.cm.and_idx[c].ravel()])
            reads = np.unique(reads[pl[reads]])
            assert set(reads.tolist()) <= self.used, "reads a part never gathered"
            self.used = None

    def _gather(self, call):
        grid, args, kw = call
        parts, stride, src_lo, src_hi, used, n_used, rows, n, P, p_stride, p_lo, j_lo, j_hi = args
        self._ints(args)
        self.gathers += 1
        assert parts.dtype is torch.uint8 and parts.stride(1) == 1 and stride == parts.stride(0)
        for t in (used, rows):
            self._dense(t, torch.int32, 1)
        assert used.numel() == n_used and rows.numel() == n
        self._dense(P, torch.uint8, 2)
        assert p_stride == P.stride(0) and p_lo <= j_lo <= j_hi <= p_lo + P.shape[1]
        u = used.cpu().numpy()
        assert len(np.unique(u)) == len(u), "a part gathered twice"
        r = rows.cpu().numpy()
        assert (r >= 0).all() and (r < 8 * self.cm.parts.shape[1]).all()
        self.used = set(u.tolist())


def compare_many(monkeypatch, cm, trs, W, dev, ctx, chunk=None):
    """Kernel vs torch chain for each of `trs` on `cm`, `parts` held whole
    (`W` None) or in windows of `W` byte columns. Every slice that has a
    match must have been built by the kernels, and every query the kernel
    path reports as dead must allow no real row. The real rows of both are
    also checked against `brute_rows` (None must mean no allowed row), and
    each launch's arguments against `LaunchSpy`. `chunk`: the gather
    table's byte budget (None: the default)."""
    n_p = cm.parts.shape[0]
    monkeypatch.setattr(C, "_RESIDENT_WINDOW_BYTES", None if W is None else W * n_p)
    if chunk is not None:
        monkeypatch.setattr(C, "_COMBINE_CHUNK_ROWS_BYTES", chunk)
    C._resident_release(cm)               # the window width is fixed per upload
    out = []
    with monkeypatch.context() as mp:
        spy = LaunchSpy(mp, cm)
        for tr in trs:
            want = reference(monkeypatch, cm, tr, dev)
            before = tb.usage()
            got = C._combo_bits_device(cm, tr, dev)
            spy.check(f"{ctx} W={W} rows={tr}")
            assert_same(got, want, f"{ctx} W={W} rows={tr}")
            brute = brute_rows(cm, tr)
            if want is None:
                assert not brute.any(), f"{ctx} rows={tr}: None for a slice with a match"
            else:
                from nova_bf import pq_mask

                assert np.array_equal(pq_mask.unpack(got.bits.cpu(), got.n_cols).numpy(),
                                      brute), f"{ctx} rows={tr}: real rows differ"
                after = tb.usage()
                assert after["slices"] == before["slices"] + 1, f"{ctx}: kernel did not run"
                assert got.dead is not None and np.all(np.diff(got.dead) > 0), ctx
                assert not brute[got.dead].any(), (
                    f"{ctx} rows={tr}: a reported dead query allows a row")
                assert _real_rows_zero(want, want.n_cols, got.dead), ctx
                assert (after["dead_query_slices"] - before["dead_query_slices"]
                        == len(got.dead)), ctx
            out.append((got, want))
    C._resident_release(cm)
    return out


def _slices_and_rows(rng: random.Random, n: int) -> list:
    trs = list(T._slices(rng, n))
    for _ in range(6):
        trs.append(np.array(sorted(rng.sample(range(n), rng.randint(0, n))), dtype=np.int64))
    for _ in range(2):          # unsorted, with duplicates
        trs.append(np.array([rng.randrange(n) for _ in range(rng.randint(1, 2 * n))],
                            dtype=np.int64))
    rng.shuffle(trs)
    return trs


def check_synthetic(monkeypatch, seed, window, dev):
    rng = random.Random(9100 + seed)
    n = rng.choice([1, 7, 8, 9, 23, 64, 65, rng.randint(1, 300)])
    cm = synthetic_part(rng, n, rng.randint(1, 20), rng.randint(2, 14),
                        all_live=rng.random() < 0.5)
    compare_many(monkeypatch, cm, _slices_and_rows(rng, n), window, dev, f"seed={seed}",
                 chunk=rng.choice([None, None, 1, 3, 64]))
    qsel = np.array(sorted(rng.sample(range(cm.n_queries),
                                      rng.randint(1, cm.n_queries))), dtype=np.int64)
    compare_many(monkeypatch, cm[qsel], [slice(0, n), slice(n // 2, n),
                                         np.arange(0, n, 2, dtype=np.int64)],
                 window, dev, f"seed={seed} narrowed")


def check_evaluated(monkeypatch, seed, window, dev):
    rng = random.Random(4200 + seed)
    n = rng.choice([1, 8, 9, 23, rng.randint(1, 180)])
    t = T._table(rng, n)
    qv = T._qv(rng, rng.randint(1, 18), same_combo=rng.random() < 0.1)
    _, cm = T._pair(T._rand_filter(rng), t, qv)
    if isinstance(cm, F.FilterPlan):
        cm = cm.text if cm.text is not None else cm.should_text
    assert isinstance(cm, TextPart)
    compare_many(monkeypatch, cm, _slices_and_rows(rng, n), window, dev, f"seed={seed}")


# --- end to end ---------------------------------------------------------------

def _dataset(tmp_path):
    """Three files of random text, domains and categories; 30 queries."""
    rng = random.Random(77)
    nrng = np.random.default_rng(77)
    cdir = tmp_path / "corpus"
    cdir.mkdir()
    base = 0
    for i, n in enumerate([131, 77, 203]):
        T._write(cdir / f"f{i}.parquet",
                 nrng.standard_normal((n, T.DIM)).astype(np.float32),
                 id=[f"c{base + r}" for r in range(n)],
                 text=[T._rand_text(rng, T.WORDS) for _ in range(n)],
                 url=[T._rand_text(rng, T.DOMS, 1, 3) for _ in range(n)],
                 cat=[rng.choice(["a", "b", None]) for _ in range(n)])
        base += n
    nq = 30
    cols = {"kw": [T._rand_phrase(rng, T.WORDS) for _ in range(nq)],
            "neg": [T._rand_phrase(rng, T.WORDS) for _ in range(nq)],
            "cat_q": [rng.choice(["a", "b"]) for _ in range(nq)]}
    for i in range(3):
        cols[f"d{i}"] = [T._rand_phrase(rng, T.DOMS) for _ in range(nq)]
    qpath = tmp_path / "queries.parquet"
    T._write(qpath, nrng.standard_normal((nq, T.DIM)).astype(np.float32),
             qid=[f"q{i}" for i in range(nq)], **cols)
    return str(cdir), str(qpath)


def _cpu_topk(monkeypatch):
    """Let the Triton top-k (and so the packed-mask path) run on CPU."""
    from nova_bf import topk_triton as tt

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


def check_e2e(monkeypatch, tmp_path, window, with_unfiltered, cpu_topk=True):
    """`run_compute` with packed per-query masks: kernel on == kernel off
    (ids, scores, order), and the manifest says which built the bits."""
    import pyarrow.parquet as pq

    from nova_bf.config import (BruteForceConfig, CorpusConfig, OutputConfig,
                                ParamsConfig, QueriesConfig)

    if cpu_topk:
        _cpu_topk(monkeypatch)
    monkeypatch.setattr(C, "_RESIDENT_WINDOW_BYTES", window)
    monkeypatch.setenv("NOVA_BF_PQ_MASK", "packed")
    cdir, qpath = _dataset(tmp_path)
    searches = T._searches(with_unfiltered)
    # launches per kernel: the gather runs only for row-index lists. Spy on the scan's
    # launch wrappers, not the argument builders: precompile calls the builders for
    # every kernel version before the scan.
    index_flags = []
    real_c, real_g = tb.launch_combine, tb.launch_gather

    def spy_c(*a, **kw):
        index_flags.append(False)
        return real_c(*a, **kw)

    def spy_g(*a, **kw):
        index_flags.append(True)
        return real_g(*a, **kw)
    monkeypatch.setattr(tb, "launch_combine", spy_c)
    monkeypatch.setattr(tb, "launch_gather", spy_g)

    def run(name):
        out = tmp_path / name
        cfg = BruteForceConfig(
            corpus=CorpusConfig(path=cdir, id_column="id"),
            queries=QueriesConfig(path=qpath, id_column="qid"),
            output=OutputConfig(path=str(out)),
            # The pyarrow reader: the native one is not what this test is about.
            params=ParamsConfig(dense_batch_size=37, io_workers=1, threshold_exchange=False,
                                rust_fetch_dense=False, rust_fetch_sparse=False,
                                rust_fetch_columns=False),
            searches=searches)
        res = {n: pq.read_table(p).to_pydict() for n, p in C.run_compute(cfg).items()}
        man = json.loads(next(out.rglob("*manifest*.json")).read_text())
        return res, man["params"]["kernels"]

    monkeypatch.setenv(tb.ENV, "1")
    off, k_off = run("off")
    monkeypatch.delenv(tb.ENV)
    index_flags.clear()
    on, k_on = run("on")
    assert k_off["text_bits_kernel"]["permitted"] is False
    assert k_off["text_bits_kernel"]["slices"] == 0
    assert k_on["text_bits_kernel"]["permitted"] is True
    assert k_on["text_bits_kernel"]["slices"] > 0, k_on["text_bits_kernel"]
    assert k_on["text_bits_kernel"]["declines"] == {}
    assert k_on["per_query_mask"]["modes"] == ["packed"], k_on["per_query_mask"]
    assert k_off["per_query_mask"]["modes"] == ["packed"], k_off["per_query_mask"]
    if with_unfiltered:
        assert not any(index_flags)       # every row scored: contiguous slices
    else:
        assert any(index_flags)           # compaction: row-index lists
    assert set(on) == set(off)
    for name in on:
        assert on[name] == off[name], name


# --- adversarial shapes (wide rules, unaligned slices, odd windows) ----------

def wide_part(rng, n_rows, n_q, n_parts, n_or, n_and) -> TextPart:
    """One combination per query, OR groups up to `n_or` wide (some all
    ONES), AND lists up to `n_and` long, garbage past the last row."""
    nb = (n_rows + 7) // 8
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    parts = np.zeros((n_parts, nb), dtype=np.uint8)
    for p in range(2, n_parts):
        parts[p] = np.packbits(nrng.random(8 * nb) < rng.choice([.1, .5, .9]))
    parts[ONES] = 0xFF
    if n_rows & 7:
        tail = F._tail_mask(n_rows)
        parts[:, -1] &= tail
        parts[:, -1] |= np.uint8(~tail & 0xFF) & nrng.integers(0, 256, n_parts).astype(np.uint8)
    real = list(range(2, n_parts))
    n_c = n_q
    or_idx = np.full((n_c, n_or), ZERO, dtype=np.int64)
    and_idx = np.full((n_c, n_and), ONES, dtype=np.int64)
    for c in range(n_c):
        k = rng.randint(1, n_or)
        or_idx[c, :k] = [rng.choice(real) for _ in range(k)]
        if rng.random() < .1:
            or_idx[c, :] = ONES
        k = rng.randint(0, n_and)
        and_idx[c, :k] = [rng.choice(real) for _ in range(k)]
    cg = np.arange(n_c, dtype=np.int64)
    cq = np.array([rng.randrange(n_c) for _ in range(n_q)], dtype=np.int64)
    return TextPart(parts, n_rows, and_idx, or_idx, cg, cq)


def check_wide(monkeypatch, seed, W, dev):
    rng = random.Random(seed * 31 + 7)
    n = rng.choice([1029, 1500, 1203])
    cm = wide_part(rng, n, rng.choice([17, 33, 40]), 25, rng.randint(1, 9), rng.randint(1, 3))
    trs = []
    for r0 in (0, 1, 3, 7, 8, 9, 15, 500, 513, n - 9, n - 1):
        for ln in (1, 6, 8, 9, 64 * 8 - 3, 64 * 8 + 5, 1100):
            if r0 < n:
                trs.append(slice(r0, min(n, r0 + ln)))
    nr = np.random.default_rng(seed)
    trs.append(np.sort(nr.choice(n, 700, replace=False)).astype(np.int64))
    trs.append(nr.integers(0, n, 900).astype(np.int64))            # unsorted, duplicates
    trs.append(np.concatenate([np.arange(n - 50, n), np.arange(0, 50),
                               np.arange(n - 50, n)]).astype(np.int64))
    trs.append(np.repeat(np.arange(0, n, 97), 3).astype(np.int64))
    trs.append(np.arange(n)[::-1].copy().astype(np.int64))
    trs.append(np.array([n - 1, 0, n - 1, 0, 5, 800, 3], dtype=np.int64))
    compare_many(monkeypatch, cm, trs, W, dev, f"seed={seed}")
    qsel = np.array(sorted(rng.sample(range(cm.n_queries), cm.n_queries // 3 + 1)))
    compare_many(monkeypatch, cm[qsel], trs[:10] + trs[-6:], W, dev, "narrow")


# --- parts empty in most slices (launched anyway, zero bits) -----------------

def regional_part(rng, n_rows, n_q, n_parts) -> TextPart:
    """Parts set only inside one random row range each, so most parts are
    empty in a given slice: combinations die per slice through their AND
    list, through an OR group with no live part, or stay live through some
    of their OR parts."""
    nb = (n_rows + 7) // 8
    parts = np.zeros((n_parts, nb), dtype=np.uint8)
    for p in range(2, n_parts):
        lo = rng.randrange(n_rows)
        hi = min(n_rows, lo + rng.randint(1, max(1, n_rows // 6)))
        bits = np.zeros(8 * nb, dtype=bool)
        bits[lo:hi] = [rng.random() < 0.7 for _ in range(hi - lo)]
        parts[p] = np.packbits(bits)
    parts[ONES] = np.packbits(np.arange(8 * nb) < n_rows)
    real = list(range(2, n_parts))
    n_c = rng.randint(1, n_q)
    n_or, n_and = rng.randint(1, 5), rng.randint(1, 2)
    or_idx = np.full((n_c, n_or), ZERO, dtype=np.int64)
    and_idx = np.full((n_c, n_and), ONES, dtype=np.int64)
    for c in range(n_c):
        if rng.random() < 0.2:
            or_idx[c, 0] = ONES
        else:
            k = rng.randint(1, n_or)
            or_idx[c, :k] = [rng.choice(real) for _ in range(k)]
        k = rng.randint(0, n_and)
        and_idx[c, :k] = [rng.choice(real) for _ in range(k)]
    cg = np.arange(n_c, dtype=np.int64)
    cq = np.array([rng.randrange(n_c) for _ in range(n_q)], dtype=np.int64)
    return TextPart(parts, n_rows, and_idx, or_idx, cg, cq)


def check_regional(monkeypatch, seed, W, dev):
    rng = random.Random(500 + seed)
    n = rng.choice([97, 200, 403])
    cm = regional_part(rng, n, rng.randint(3, 25), rng.randint(6, 30))
    trs = [slice(r0, min(n, r0 + ln)) for r0 in range(0, n, rng.randint(9, 31))
           for ln in (5, 16, 37)]
    for _ in range(6):
        r0 = rng.randrange(n)
        trs.append(np.array(sorted(rng.sample(range(r0, min(n, r0 + 60)),
                                              rng.randint(1, min(n, r0 + 60) - r0))),
                            dtype=np.int64))
    before = tb.usage()["zero_filled_query_slices"]
    compare_many(monkeypatch, cm, trs, W, dev, f"regional seed={seed}",
                 chunk=rng.choice([None, 2]))
    return tb.usage()["zero_filled_query_slices"] - before


def explicit_parts(n_rows=64):
    """Rows: A 0-31, B 32-63, C 40-41, D 20-23, E 30-31 (dense), Z none."""
    nb = (n_rows + 7) // 8

    def rows(lo, hi):
        b = np.zeros(8 * nb, dtype=bool)
        b[lo:hi] = True
        return np.packbits(b)
    parts = np.zeros((8, nb), dtype=np.uint8)
    parts[ONES] = rows(0, n_rows)
    for i, (lo, hi) in enumerate(((0, 32), (32, 64), (40, 42), (20, 24), (30, 32))):
        parts[2 + i] = rows(lo, hi)
    return parts


A, B, Cp, D, E, Z = 2, 3, 4, 5, 6, 7
# Byte stride of the row edges the edge cases place bits and slices around:
# the kernels' output block (BW) and the old host summary block.
_EDGE_BYTES = 64


# --- randomized: every mode at once ------------------------------------------

def edge_part(rng, n_rows, n_q, n_parts) -> TextPart:
    """A mix of part shapes: set only in one row range (so they die per
    slice), sparse single bits placed at byte and 64-byte block edges,
    dense random, plus garbage past the last row half the time. Shared OR
    groups and repeated combinations."""
    nb = (n_rows + 7) // 8
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    parts = np.zeros((n_parts, nb), dtype=np.uint8)
    edges = [r for k in range(nb // _EDGE_BYTES + 1)
             for r in (8 * _EDGE_BYTES * k + d for d in (-9, -8, -1, 0, 1, 7, 8))
             if 0 <= r < n_rows] + [0, n_rows - 1]
    for p in range(2, n_parts):
        kind = rng.choice(["range", "range", "edge", "dense"])
        bits = np.zeros(8 * nb, dtype=bool)
        if kind == "range":
            lo = rng.randrange(n_rows)
            hi = min(n_rows, lo + rng.randint(1, max(1, n_rows // 5)))
            bits[lo:hi] = nrng.random(hi - lo) < rng.choice([0.05, 0.6, 1.0])
        elif kind == "edge":
            for _ in range(rng.randint(1, 3)):
                bits[rng.choice(edges)] = True
        else:
            bits[:n_rows] = nrng.random(n_rows) < rng.choice([0.1, 0.5, 0.9])
        parts[p] = np.packbits(bits)
    parts[ONES] = np.packbits(np.arange(8 * nb) < n_rows)
    if n_rows & 7 and rng.random() < 0.5:
        # bits past the last row (on ONES too): they reach only padding bits
        tail = F._tail_mask(n_rows)
        parts[:, -1] |= np.uint8(~tail & 0xFF) & nrng.integers(0, 256, n_parts).astype(np.uint8)
    real = list(range(2, n_parts))
    n_g, n_c = rng.randint(1, 6), rng.randint(1, 9)
    n_or, n_and = rng.randint(1, 5), rng.randint(1, 3)
    or_idx = np.full((n_g, n_or), ZERO, dtype=np.int64)
    for g in range(n_g):
        if rng.random() < 0.2:
            or_idx[g, 0] = ONES
        else:
            k = rng.randint(1, n_or)
            or_idx[g, :k] = [rng.choice(real) for _ in range(k)]
    and_idx = np.full((n_c, n_and), ONES, dtype=np.int64)
    for c in range(n_c):
        k = rng.randint(0, n_and)
        and_idx[c, :k] = [rng.choice(real) for _ in range(k)]
    cg = np.array([rng.randrange(n_g) for _ in range(n_c)], dtype=np.int64)
    cq = np.array([rng.randrange(n_c) for _ in range(n_q)], dtype=np.int64)
    return TextPart(parts, n_rows, and_idx, or_idx, cg, cq)


def _edge_slices_and_rows(rng, n) -> list:
    blk = 8 * _EDGE_BYTES
    starts = {0, 1, 7, 8, 9, n - 1, n - 8, rng.randrange(n)}
    starts |= {blk * k + d for k in range(1, n // blk + 1) for d in (-9, -1, 0, 3, 8)}
    trs = []
    for r0 in sorted(s for s in starts if 0 <= s < n):
        for ln in rng.sample([1, 5, 8, 9, 63, 64 * 8 - 1, 64 * 8 + 9, n], 3):
            trs.append(slice(r0, min(n, r0 + ln)))
    for _ in range(5):
        # sparse row lists inside one region, and spread over the file
        r0 = rng.randrange(n)
        r1 = min(n, r0 + rng.randint(1, 700))
        trs.append(np.array(sorted(rng.sample(range(r0, r1), rng.randint(1, min(40, r1 - r0)))),
                            dtype=np.int64))
    trs.append(np.array(sorted(rng.sample(range(n), min(n, rng.randint(1, 200)))),
                        dtype=np.int64))
    trs.append(np.array([rng.randrange(n) for _ in range(rng.randint(1, 90))], dtype=np.int64))
    rng.shuffle(trs)
    return trs


def check_randomized(monkeypatch, seed, dev, dead_parts: float = 0.0):
    """Random file size, rule shapes, window width and gather chunk.
    `dead_parts`: the share of real parts emptied for the whole file, so
    combinations die through their AND list or OR group and their queries
    are left out of the launches. Returns how many queries were reported
    dead (per mask, summed)."""
    rng = random.Random(7300 + seed)
    n = rng.choice([9, 77, 511, 513, 1031, rng.randint(1, 1400)])
    cm = edge_part(rng, n, rng.randint(1, 24), rng.randint(3, 20))
    if dead_parts:
        for p in range(2, cm.parts.shape[0]):
            if rng.random() < dead_parts:
                cm.parts[p] = 0
    W = rng.choice([None, None, 1, 2, 7, 64, 65])
    chunk = rng.choice([None, 1, 3, 64])
    trs = _edge_slices_and_rows(rng, n)
    got = compare_many(monkeypatch, cm, trs, W, dev, f"randomized seed={seed}", chunk=chunk)
    n_dead = sum(len(g.dead) for g, _ in got if g is not None)
    qsel = np.array(sorted(rng.sample(range(cm.n_queries), rng.randint(1, cm.n_queries))),
                    dtype=np.int64)
    compare_many(monkeypatch, cm[qsel], trs[:8], W, dev, f"randomized seed={seed} narrowed",
                 chunk=chunk)
    return n_dead


def check_random_row_lists(monkeypatch, seed, dev):
    """Row lists only (what compaction hands the scorer), random over a
    file with many parts empty file-wide (so many queries are left out of
    the launches) and many more empty in a given slice (launched anyway,
    giving zero bits): sorted, unsorted, duplicated, clustered and spread,
    with parts whole or windowed and the gather table chunked. Returns how
    many queries were reported dead."""
    rng = random.Random(8800 + seed)
    nrng = np.random.default_rng(8800 + seed)
    n = rng.choice([64, 517, 2048, rng.randint(1, 3000)])
    cm = regional_part(rng, n, rng.randint(1, 40), rng.randint(4, 40))
    for p in range(2, cm.parts.shape[0]):
        if rng.random() < 0.4:
            cm.parts[p] = 0
    trs = []
    for _ in range(8):
        k = rng.randint(0, min(n, 600))
        trs.append(np.sort(nrng.choice(n, k, replace=False)).astype(np.int64))
    for _ in range(3):
        trs.append(nrng.integers(0, n, rng.randint(1, 400)).astype(np.int64))
    r0 = rng.randrange(n)
    trs.append(np.arange(r0, min(n, r0 + 90), 3, dtype=np.int64))
    W = rng.choice([None, None, 1, 3, 64, 65])
    got = compare_many(monkeypatch, cm, trs, W, dev, f"row lists seed={seed}",
                       chunk=rng.choice([None, 1, 5, 64]))
    return max((len(g.dead) for g, _ in got if g is not None), default=0)
