"""Coalesced groups of one file, and uniform filters that keep every column.

With only uniform (static) filters, each file's compacted batch goes through
the coalescing buffer. When one file alone fills a batch, its group holds that
single file: the concat helpers then hand its arrays through rather than
copying them. Inside a slice, a uniform filter that keeps every column (always
so for a batch compacted to that one filter) selects nothing instead of an
index of every column, so the member reads the scores without a gathered copy.

Both must leave the answer bit-for-bit unchanged. Each case here is run twice:
once as shipped and once with `legacy` patches that restore the copying forms
(a one-element concatenate, and an explicit index of every column), and the
two result tables must be identical, ids and score bits alike. A plain numpy
reference also checks the dense answer itself.

The file layout mixes files below and above the batch size, files where every
row passes and files where none does, so groups of one and of several files
both occur, including a group where an empty file is dropped and one file is
left.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")

import nova_bf.compute as cp
from nova_bf.compute import run_compute
from nova_bf.config import load_config

import mv_tiles

DIM = 8
BATCH = 16
N_Q = 5
VOCAB = 40

# (rows, mode) per file, in corpus order. "mixed" keeps every other row.
# With BATCH=16 the compacted sizes give: f0 buffered then flushed with f1
# (two files), f2 alone, f3 (empty) dropped leaving f4 alone, f5+f6+f7
# together, f8 alone in the tail flush.
FILES = [
    (6, "mixed"),
    (40, "all"),
    (40, "mixed"),
    (10, "none"),
    (34, "all"),
    (8, "mixed"),
    (8, "all"),
    (5, "all"),
    (4, "all"),
]


def _langs(n, mode):
    if mode == "all":
        return ["eng"] * n
    if mode == "none":
        return ["fra"] * n
    return ["eng" if r % 2 == 0 else "fra" for r in range(n)]


def _mv_array(docs):
    counts = [len(d) for d in docs]
    flat = (np.concatenate([d.reshape(-1) for d in docs if len(d)])
            if any(counts) else np.empty(0, np.float32))
    inner = pa.ListArray.from_arrays(
        pa.array(np.arange(0, sum(counts) * DIM + 1, DIM, dtype=np.int32)),
        pa.array(flat.astype(np.float32), type=pa.float32()),
    )
    outer = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    return pa.ListArray.from_arrays(pa.array(outer), inner)


def _sparse_array(rows):
    return pa.array(
        [{"indices": i, "values": v} for i, v in rows],
        type=pa.struct([pa.field("indices", pa.list_(pa.uint32())),
                        pa.field("values", pa.list_(pa.float32()))]),
    )


def _sparse_rows(rng, n):
    out = []
    for _ in range(n):
        idx = np.sort(rng.choice(VOCAB, size=6, replace=False))
        out.append((idx.tolist(), rng.standard_normal(6).astype(np.float32).tolist()))
    return out


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    rng = np.random.default_rng(11)
    tmp = tmp_path_factory.mktemp("coalesce_passthrough")
    cdir = tmp / "corpus"
    cdir.mkdir()
    dense_all, langs_all = [], []
    g = 0
    for fi, (n, mode) in enumerate(FILES):
        dense = rng.standard_normal((n, DIM)).astype(np.float32)
        mv = [rng.standard_normal((int(rng.integers(1, 4)), DIM)).astype(np.float32)
              for _ in range(n)]
        langs = _langs(n, mode)
        pq.write_table(pa.table({
            "dense_embedding": pa.array(dense.tolist(), pa.list_(pa.float32())),
            "sparse_embedding": _sparse_array(_sparse_rows(rng, n)),
            "multivector_embedding": _mv_array(mv),
            "id": pa.array([str(g + r) for r in range(n)]),
            "lang": pa.array(langs),
        }), str(cdir / f"c{fi:02d}.parquet"))
        dense_all.append(dense)
        langs_all.extend(langs)
        g += n
    q_dense = rng.standard_normal((N_Q, DIM)).astype(np.float32)
    q_mv = [rng.standard_normal((int(rng.integers(1, 4)), DIM)).astype(np.float32)
            for _ in range(N_Q)]
    qpath = tmp / "q.parquet"
    pq.write_table(pa.table({
        "dense_embedding": pa.array(q_dense.tolist(), pa.list_(pa.float32())),
        "sparse_embedding": _sparse_array(_sparse_rows(rng, N_Q)),
        "multivector_embedding": _mv_array(q_mv),
        "qid": pa.array([str(i) for i in range(N_Q)]),
    }), str(qpath))
    return dict(tmp=tmp, cdir=cdir, qpath=qpath, corpus=np.concatenate(dense_all),
                q=q_dense, eng=np.array([l == "eng" for l in langs_all]))


# --------------------------------------------------------------- legacy forms


def _legacy_dense(batches):
    return cp.DenseCorpusBatch(np.concatenate([b.arr for b in batches], axis=0))


def _legacy_sparse(batches, real):
    if len(batches) > 1:
        return real(batches)
    b = batches[0]
    return cp.SparseCorpusBatch(
        np.concatenate([b.row_offsets]).astype(np.int64), np.concatenate([b.indices]),
        np.concatenate([b.values]),
        None if b.norms is None else np.concatenate([b.norms]),
        b.vocab, b.need_row_norms, all([b.zero_gate_ok]), b.q_cache,
    )


def _legacy_mv(batches, real):
    if len(batches) > 1:
        return real(batches)
    b = batches[0]
    flat = b.flat_tokens if b.flat_tokens.shape[0] == 0 else np.concatenate([b.flat_tokens])
    return cp.MultiVectorCorpusBatch(np.concatenate([b.doc_offsets]).astype(np.int64), flat)


def _patch_legacy(mp):
    real_sp, real_mv = cp._concat_sparse_batches, cp._concat_multivector_batches
    mp.setattr(cp, "_concat_dense_batches", _legacy_dense)
    mp.setattr(cp, "_concat_sparse_batches", lambda bs: _legacy_sparse(bs, real_sp))
    mp.setattr(cp, "_concat_multivector_batches", lambda bs: _legacy_mv(bs, real_mv))

    class LegacySliceFilters(cp._SliceFilters):
        """Always gathers a uniform filter's columns, even when all pass."""

        def select(self, m):
            f = self._specs[m].filter
            if cp._is_unfiltered(f) or self._per_query(f):
                return super().select(m)
            idx = self._uniform_local(f)
            if idx is None:
                idx = torch.arange(self.n_cols, device=self._rows.device)
            if idx.numel() == 0:
                return None, None, None
            return self._rows[idx], idx, None

    mp.setattr(cp, "_SliceFilters", LegacySliceFilters)


# --------------------------------------------------------------- spies


def _spy(mp, log):
    """Record each coalesced group's size, whether a one-file group reused the
    file's arrays, and how many uniform selections kept every column."""
    for name, attr in (("dense", "arr"), ("sparse", "values"),
                       ("multivector", "flat_tokens")):
        real = getattr(cp, f"_concat_{name}_batches")

        def wrapped(bs, real=real, attr=attr):
            out = real(bs)
            log["groups"].append(len(bs))
            if len(bs) == 1:
                log["reused"].append(getattr(out, attr) is getattr(bs[0], attr))
            return out

        mp.setattr(cp, f"_concat_{name}_batches", wrapped)

    real_cls = cp._SliceFilters

    class Spy(real_cls):
        def select(self, m):
            out = super().select(m)
            f = self._specs[m].filter
            if not cp._is_unfiltered(f) and not self._per_query(f) and out[0] is not None:
                log["uniform_all" if out[1] is None else "uniform_gather"] += 1
            return out

    mp.setattr(cp, "_SliceFilters", Spy)


# --------------------------------------------------------------- runner

STATIC = "    filter:\n      must:\n        - {field: lang, match: eng}\n"


def _run(ds, tag, vt, metric, *, legacy=False, with_unfiltered=False, log=None):
    out = ds["tmp"] / tag
    out.mkdir(exist_ok=True)
    col = f"{vt}_column: {vt}_embedding"
    searches = (f"  - name: s\n    k: 5\n    metric: {metric}\n"
                f"    vector_type: {vt}\n{STATIC}")
    if with_unfiltered:
        searches += f"  - name: u\n    k: 5\n    metric: {metric}\n    vector_type: {vt}\n"
    cfg_text = f"""
corpus: {{path: {ds["cdir"]}, {col}, id_column: id}}
queries: {{path: {ds["qpath"]}, {col}, id_column: qid}}
output: {{path: {out}}}
params: {{io_workers: 2, dense_batch_size: {BATCH}, sparse_batch_size: {BATCH}}}
searches:
{searches}"""
    p = ds["tmp"] / f"{tag}.yaml"
    p.write_text(cfg_text)
    mp = pytest.MonkeyPatch()
    try:
        if vt == "multivector":
            mv_tiles.pin(mp, BATCH, 64)
        if legacy:
            _patch_legacy(mp)
        if log is not None:
            _spy(mp, log)
        paths = run_compute(load_config(str(p)))
    finally:
        mp.undo()
    return {name: pq.read_table(path).to_pydict() for name, path in paths.items()}


def _assert_identical(got, want):
    assert got.keys() == want.keys()
    for name in want:
        g, w = got[name], want[name]
        assert g["query_id"] == w["query_id"]
        assert g["hit_ids"] == w["hit_ids"], name
        for gs, ws in zip(g["hit_scores"], w["hit_scores"]):
            np.testing.assert_array_equal(
                np.asarray(gs, np.float32).view(np.uint32),
                np.asarray(ws, np.float32).view(np.uint32))


def _new_log():
    return {"groups": [], "reused": [], "uniform_all": 0, "uniform_gather": 0}


CASES = [(vt, m) for vt in ("dense", "sparse", "multivector") for m in ("dot", "cosine")]


@pytest.mark.parametrize("vt,metric", CASES, ids=[f"{v}-{m}" for v, m in CASES])
def test_static_filter_matches_the_copying_forms(ds, vt, metric):
    log = _new_log()
    got = _run(ds, f"new_{vt}_{metric}", vt, metric, log=log)
    want = _run(ds, f"old_{vt}_{metric}", vt, metric, legacy=True)
    _assert_identical(got, want)
    # The layout must produce both one-file and several-file groups, the
    # one-file ones must reuse the file's arrays, and the uniform filter must
    # have taken the no-gather form (every compacted column passes it).
    assert 1 in log["groups"] and any(n > 1 for n in log["groups"]), log
    assert log["reused"] and all(log["reused"]), log
    assert log["uniform_all"] > 0 and log["uniform_gather"] == 0, log


@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_static_filter_beside_an_unfiltered_search(ds, metric):
    """With an unfiltered search on the same vector type the batch is the whole
    file (no coalescing), so the uniform filter both gathers (mixed files) and
    keeps every column (all-pass files) within one run."""
    log = _new_log()
    got = _run(ds, f"newu_{metric}", "dense", metric, with_unfiltered=True, log=log)
    want = _run(ds, f"oldu_{metric}", "dense", metric, legacy=True, with_unfiltered=True)
    _assert_identical(got, want)
    assert log["uniform_all"] > 0 and log["uniform_gather"] > 0, log
    assert not log["groups"], log


@pytest.mark.parametrize("metric", ["dot", "cosine"])
def test_dense_static_filter_matches_numpy(ds, metric):
    got = _run(ds, f"ref_{metric}", "dense", metric)["s"]
    C, Q = ds["corpus"].astype(np.float64), ds["q"].astype(np.float64)
    S = Q @ C.T
    if metric == "cosine":
        S /= np.linalg.norm(Q, axis=1)[:, None] * np.linalg.norm(C, axis=1)[None, :]
    S[:, ~ds["eng"]] = -np.inf
    for qi in range(N_Q):
        order = np.argsort(-S[qi], kind="stable")[:5]
        assert got["hit_ids"][qi] == [str(i) for i in order]
        np.testing.assert_allclose(got["hit_scores"][qi], S[qi, order], rtol=1e-5, atol=1e-5)
