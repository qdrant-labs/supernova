"""Light verification for full-scale runs where float64 rescoring is too expensive.

Compares round-1 results using only reported scores, without loading corpus vectors
or evaluating filters. Checks invalid or duplicate IDs, list holes, non-finite
scores, score ordering, and pairwise agreement.

For each query, shared rows must agree within 2 eps, and missing rows must not
exceed the other system's top-k threshold by more than 4 eps. The tolerance uses
the float32 error bound where possible and checks.light_ulps otherwise.

Disagreements fail both systems without assigning blame. Exact systems are
compared only against other exact systems; inexact systems are evaluated
separately against the exact systems. Score gaps are reported in float32 ULPs.

This mode cannot detect shared errors, verify filter compliance, or establish
score correctness. Use disputed or exhaustive mode for float64 verification.
"""

from __future__ import annotations

import time

import numpy as np

from bench.verify import check as C
from bench.verify import exact as X
from bench.verify import load as L

# The allowance for one reported score where no float32 bound applies without corpus data, in
# float32 ULPs at the query's largest |reported score|. Chosen well above the honest
# cross-engine gaps measured on the sanity runs (CHECKS_REDESIGN.md, "Light check") and still
# far tighter than the dense cosine bound at the benchmarks' dimensions.
ULPS_DEFAULT = 128
EXAMPLES = C.EXAMPLES
PAIR_EXAMPLES = 64          # violations kept per pair, to draw a disputed system's examples from
# report-only: a pair of exact systems whose compared gaps above PRECISION_ULPS float32 ULPs (of
# the query's top score; the histogram's last bucket) are more than PRECISION_SHARE of them is
# warned that one of the two looks reduced-precision (TF32 / fp16), which the float32 bound can be
# too wide to fail. Both are named: systems sharing code can hide which one it is.
PRECISION_ULPS = C.ULP_EDGES[-1]
PRECISION_SHARE = 0.01


# ---------------------------------------------------------------------------------------------
# loading: the result files only
# ---------------------------------------------------------------------------------------------
def load(exp, run_dir, search, recs, skipped, cache_dir=None):
    """-> (args, inputs): every usable round-1 leg's (ids, scores) per query, ids as integers.

    Harness ids are global corpus rows. nova-bf names rows by uuid; to put them in the same
    space the uuid of every row a harness system returned is computed from the corpus listing
    and footers (file keys and row counts, no data pages) and the nova-bf uuids are looked up
    in that set. A nova-bf uuid that no harness system returned gets an id of its own past the
    corpus rows (the same uuid the same id in every nova-bf system), so it still counts as a row
    the others did not return; whether it names a real row is not checked. With id_column: id,
    nova-bf names rows by the corpus `id` column, and that one column is read (load.load_round)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    if exp["modality"] not in C.BOUNDS:
        raise C.CheckError(f"modality {exp['modality']!r}: no scorer")
    legs = C.usable_legs(run_dir, search, recs, skipped)
    id_mode = C.prepare_novabf(exp, run_dir, legs, own=True)
    e2 = C.checked_exp(exp, run_dir)
    a = L.search_args(e2, search)
    warnings = [r["_cfg_warn"] for _, r, k in legs if k == "novabf" and r.get("_cfg_warn")]
    nb = [(n, r) for n, r, kd in legs if kd == "novabf"]
    hs = [(n, r) for n, r, kd in legs if kd != "novabf"]
    if nb and id_mode == "corpus":
        inputs = L.load_round(a, legs, id_mode, cache_dir)
        inputs.update(rows=int(inputs["offsets"][-1]), extra_ids={}, footers=True)
        inputs["config_warnings"] = warnings
        return a, inputs
    footers = None
    if nb and hs:
        if not a.recursive:
            L.refuse_flat_with_nested(a.corpus)
        footers = L._cached_index(a.corpus, False, a.max_files, a.recursive)
    rows = None
    if hs:
        counted = {str((r.get("counters") or {}).get("rows")) for _, r in hs}
        if footers is not None:
            rows = int(footers[2][-1])
        elif len(counted) == 1 and next(iter(counted)).isdigit():
            rows = int(next(iter(counted)))   # the rows every harness leg read (its counters)
        else:   # a leg without the count, or legs that disagree: the corpus footers decide
            footers = L._cached_index(a.corpus, False, a.max_files, a.recursive)
            rows = int(footers[2][-1])
    systems, mapped, qn = {}, {}, None
    tables = {}
    for name, rec in nb:
        t = pq.read_table(rec["_result"], columns=["query_id", "hit_ids", "hit_scores"])
        q_ = [str(x) for x in t.column("query_id").to_pylist()]
        if qn is None:
            qn = q_
        elif q_ != qn:
            raise C.CheckError(f"{name}: query order != {nb[0][0]}'s")
        tables[name] = t
    for name, rec in hs:
        systems[name] = L.load_npz(rec["_topk"], rows)   # ids range-checked
    n = len(qn) if qn is not None else len(systems[hs[0][0]][0])
    for name, _ in hs:
        if len(systems[name][0]) != n:
            raise C.CheckError(f"harness {name} has {len(systems[name][0])} result rows, "
                               f"{'nova-bf' if nb else hs[0][0]} {n}: not the same queries")
    extra = {}
    if tables:
        flat = {nm: pc.list_flatten(t.column("hit_ids").combine_chunks()).cast(pa.large_string())
                for nm, t in tables.items()}
        base = rows or 0
        known_g, known_u = np.zeros(0, np.int64), pa.array([], pa.large_string())
        if hs:
            ids = np.concatenate([np.concatenate(systems[nm][0]) if systems[nm][0] else
                                  np.zeros(0, np.int64) for nm, _ in hs])
            known_g = np.unique(ids[ids >= 0])
            known_u = row_uuids(footers[0], footers[2], known_g)
        pos = {nm: L._index_in(f, known_u) for nm, f in flat.items()}
        rest = [f.filter(pc.and_(pc.is_valid(f), pa.array(p < 0))) for (nm, f), p
                in zip(flat.items(), pos.values())]
        others = pc.unique(pa.chunked_array(rest, pa.large_string())) \
            if rest else pa.array([], pa.large_string())
        for nm, f in flat.items():
            g = np.where(pos[nm] >= 0, known_g[np.maximum(pos[nm], 0)] if len(known_g) else -1, -1)
            o = L._index_in(f, others)
            g = np.where((pos[nm] < 0) & (o >= 0), base + o, g)   # null uuid: -1 (a defect)
            _, ids_, sc = L._hits(tables[nm], g)
            systems[nm] = (ids_, sc)
            mapped[nm] = True
        extra = {"base": base, "uuids": others}
    return a, {"n": n, "qn": qn, "systems": systems, "mapped": mapped, "rows": rows,
               "extra_ids": extra, "footers": footers is not None, "config_warnings": warnings}


def row_uuids(keys, offsets, gids):
    """nova-bf's uuid (load.uuid_of) of each global row in ``gids`` (sorted), one large_string
    array in that order: DuckDB's md5 of `key:row`, as load.uuid_table computes it for every
    row of the corpus, here only for the rows asked for."""
    import duckdb
    import pyarrow as pa
    import pyarrow.compute as pc
    gids = np.asarray(gids, np.int64)
    if not len(gids):
        return pa.array([], pa.large_string())
    f = np.searchsorted(np.asarray(offsets), gids, side="right") - 1
    t = pa.table({"g": pa.array(gids), "k": pc.take(pa.array([str(k) for k in keys], pa.string()),
                                                    pa.array(f)),
                  "r": pa.array(gids - np.asarray(offsets)[f])})
    h = "md5(k || ':' || CAST(r AS VARCHAR))"
    u = (f"substr({h}, 1, 8) || '-' || substr({h}, 9, 4) || '-' || substr({h}, 13, 4) || '-' "
         f"|| substr({h}, 17, 4) || '-' || substr({h}, 21, 12)")
    con = duckdb.connect()
    try:
        con.register("t", t)
        out = con.execute(f"SELECT g, {u} AS u FROM t ORDER BY g").arrow()
    finally:
        con.close()
    if hasattr(out, "read_all"):   # a RecordBatchReader (newer duckdb)
        out = out.read_all()
    if not np.array_equal(out.column("g").to_numpy(), gids):
        raise C.CheckError("row_uuids: rows came back out of order")
    return out.column("u").cast(pa.large_string()).combine_chunks()


# ---------------------------------------------------------------------------------------------
# the allowance for one reported score
# ---------------------------------------------------------------------------------------------
def query_dim(path, column) -> int:
    """The width of the queries' vector column, from its first row."""
    import pyarrow.dataset as ds
    t = ds.dataset(path, format="parquet").head(1, columns=[column])
    if not t.num_rows:
        raise C.CheckError(f"{path}: no queries")
    return len(t.column(column)[0])


def allowance(exp, a, n, scale, qn):
    """(eps per query, a description): the allowance for one reported score."""
    ulps = float((exp.get("checks") or {}).get("light_ulps", ULPS_DEFAULT))
    if a.metric == "cosine" and a.modality in ("dense", "filtered"):
        d = query_dim(a.queries, a.qcol)
        return np.full(n, X.gamma(2 * d + 8)), {"kind": "float32 bound", "formula": "gamma(2d+8)", "d": d}
    if a.metric == "cosine" and a.modality == "multivector":
        from bench.data.formats import multivector as F
        qid = L.ragged_query_ids(a.queries)
        if qn is not None and qid is not None and qid != [str(x) for x in qn]:
            raise C.CheckError("--queries order != nova-bf query order")
        q, _ = F.load_queries(a.queries, a.qcol)
        T = np.diff(np.asarray(q.offsets, np.int64))
        if len(T) != n:
            raise C.CheckError(f"--queries has {len(T)} rows, the results {n}")
        g = X.gamma(2 * q.dim + 8)
        return (g + np.array([X.gamma(int(t)) for t in T])) * T, \
            {"kind": "float32 bound", "formula": "(gamma(2d+8) + gamma(T)) T", "d": int(q.dim)}
    sp = np.spacing(np.float32(np.where(np.isfinite(scale) & (scale != 0), np.abs(scale), 1.0)))
    return ulps * sp.astype(np.float64), {"kind": "ulps", "ulps": ulps,
                                          "formula": "light_ulps float32 ULPs at the query's "
                                                     "largest |reported score|"}


# ---------------------------------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------------------------------
class _Sorted:
    """One system's lists as one sorted array of (query, id) keys, with the reported scores
    in the same order, so membership of another system's rows is one searchsorted."""

    def __init__(self, M, S, stride, k, floor):
        n = len(M)
        real = M >= 0
        key = np.arange(n, dtype=np.int64)[:, None] * stride + np.where(real, M, stride - 1)
        o = np.argsort(key, axis=1, kind="stable")
        self.key = np.take_along_axis(key, o, axis=1).ravel()
        self.score = np.take_along_axis(S, o, axis=1).ravel()
        full = real.sum(axis=1) >= k
        low = np.where(real & np.isfinite(S), S, np.inf).min(axis=1) if M.shape[1] else np.full(n, np.inf)
        self.kth = np.where(full, low, floor)       # what a row must beat to be one A dropped


def _compare(A, B, stride, eps, scale, common, na, nb):
    """Rows of B against A's lists: (a) common rows (only when ``common``) and (b) rows A did
    not return. -> dict of per-query disagreement, the violations and the compared gaps. B's
    keys go in sorted, which keeps the lookup's memory access in order."""
    real = (B.key % stride) != stride - 1
    key, rb = B.key[real], B.score[real]
    qs, ids = key // stride, key % stride
    pos = np.clip(np.searchsorted(A.key, key), 0, max(0, len(A.key) - 1))
    found = A.key[pos] == key if len(A.key) else np.zeros(len(key), bool)
    out = {"dis": np.zeros(len(B.kth), bool), "viol": [], "gaps": [], "abs": [], "scales": []}
    e = eps[qs]
    if common:
        f = found
        d = np.abs(rb[f] - A.score[pos[f]])
        bad = ~(d <= 2 * e[f])
        out["dis"][qs[f][bad]] = True
        out["common"] = int(f.sum())
        out["common_off"] = int(bad.sum())
        out["common_worst"] = float(np.nanmax(d / np.maximum(2 * e[f], 1e-300))) if f.any() else 0.0
        out["gaps"].append(C.ulps(d, scale[qs[f]]))
        out["abs"].append(d)
        for i in np.flatnonzero(bad)[:PAIR_EXAMPLES]:
            j = np.flatnonzero(f)[i]
            out["viol"].append({"query": int(qs[j]), "id": int(ids[j]),
                                "rule": "a row both returned: reported scores differ",
                                "reported": {na: float(A.score[pos[j]]), nb: float(rb[j])},
                                "window": float(2 * e[j])})
    u = ~found
    x = rb[u] - A.kth[qs[u]]
    bad = x > 4 * e[u]
    out["dis"][qs[u][bad]] = True
    out["extra"] = int(u.sum())
    out["extra_above"] = int(bad.sum())
    fin = np.isfinite(x)
    out["extra_worst"] = float(np.max(np.where(fin, x / np.maximum(4 * e[u], 1e-300), 0.0), initial=0.0))
    if (bad & ~fin).any():
        out["extra_worst"] = float("inf")          # beat a short list's -inf floor
    pos_gap = fin & (x > 0)
    out["gaps"].append(C.ulps(x[pos_gap], scale[qs[u][pos_gap]]))
    out["abs"].append(x[pos_gap])
    for i in np.flatnonzero(bad)[:PAIR_EXAMPLES]:
        j = np.flatnonzero(u)[i]
        short = not np.isfinite(A.kth[qs[j]])
        out["viol"].append({"query": int(qs[j]), "id": int(ids[j]),
                            "rule": f"a row only {nb} returned " + (f"while {na}'s list is short"
                                    if short else f"beats {na}'s last score"),
                            "reported": {nb: float(rb[j]), f"{na} last": float(A.kth[qs[j]])},
                            "window": float(4 * e[j])})
    return out


def _merge_hist(hs):
    out = {}
    for h in hs:
        for key, v in h.items():
            out[key] = max(out.get(key, 0.0), v) if key == "max" else out.get(key, 0) + v
    return out or C.histogram([])


def judge(exp, search, loaded, sec):
    """The light rules on one search's loaded results (load) -> the search's checks.json part."""
    a, inputs = loaded
    k = int(exp["search"]["k"])
    names = list(inputs["systems"])
    n = inputs["n"]
    mats = {nm: C.matrices(*inputs["systems"][nm], k) for nm in names}
    res = {nm: {"fails": []} for nm in names}
    pre = {}
    t = time.time()
    for nm in names:
        d = C.defects(inputs["systems"][nm][0], k, inputs["mapped"].get(nm, False))
        pre[nm] = d.pop("_bad")
        res[nm]["defects"] = d
        if d["failed"]:
            res[nm]["fails"].append("R1: list defects (duplicate ids, holes / unmapped ids, "
                                    "or out-of-range ids)")
        M, S = mats[nm]
        nf = (M >= 0) & ~np.isfinite(S)
        res[nm]["nonfinite_scores"] = int(nf.sum())
        if nf.any():
            pre[nm] = pre[nm] | nf.any(axis=1)
            res[nm]["fails"].append(f"{int(nf.sum())} returned rows have a non-finite reported score")
    sec["defects"] = time.time() - t
    t = time.time()
    floor = 0.0 if a.modality == "sparse" else -np.inf
    inexact = [nm for nm in names if C.expect_inexact(exp, nm)]
    exact = [nm for nm in names if nm not in inexact] or names
    # the ULP scale from the exact systems only: an inexact system's scores never widen the
    # allowance the exact systems are judged by
    allS = np.concatenate([np.where((mats[nm][0] >= 0) & np.isfinite(mats[nm][1]),
                                    np.abs(mats[nm][1]), 0.0) for nm in exact], axis=1)
    scale = allS.max(axis=1) if allS.shape[1] else np.zeros(n)
    eps, tol = allowance(exp, a, n, scale, inputs["qn"])
    # each list in score order: a reported score may not rise down the list by more than the
    # two scores' rounding (2 eps; ties among honest systems come in any order)
    for nm in names:
        M, S = mats[nm]
        ok_ = (M >= 0) & np.isfinite(S)
        both = ok_[:, 1:] & ok_[:, :-1]
        up = both & (S[:, 1:] > S[:, :-1] + 2 * eps[:, None])
        bad_q = up.any(axis=1)
        res[nm]["out_of_order"] = int(bad_q.sum())
        if bad_q.any():
            pre[nm] = pre[nm] | bad_q
            q = int(np.flatnonzero(bad_q)[0])
            j = int(np.flatnonzero(up[q])[0])
            res[nm]["fails"].append(f"{int(bad_q.sum())} queries list rows out of score order "
                                    f"(e.g. query {q}: rank {j + 1} {float(S[q, j + 1]):.7g} "
                                    f"after {float(S[q, j]):.7g})")
    tol.update(common_window="2 eps", dropped_window="4 eps", eps_max=float(eps.max(initial=0.0)))
    top = max([int(mats[nm][0].max(initial=-1)) for nm in names] + [0])
    stride = top + 2
    srt = {nm: _Sorted(*mats[nm], stride, k, floor) for nm in names}
    pairs, dis, viol, gaps, absd = [], {}, {}, {nm: [] for nm in names}, {nm: 0.0 for nm in names}
    search_gaps, search_abs = [], 0.0
    for i, A in enumerate(names):
        for B in names[i + 1:]:
            ab = _compare(srt[A], srt[B], stride, eps, scale, True, A, B)    # B's rows vs A
            ba = _compare(srt[B], srt[A], stride, eps, scale, False, B, A)   # A's rows vs B
            dis[(A, B)] = dis[(B, A)] = ab["dis"] | ba["dis"]
            # either side of a violation may be the wrong one: listed under both
            for nm, other in ((A, B), (B, A)):
                viol.setdefault(nm, []).extend(dict(v, other=other) for v in ab["viol"] + ba["viol"])
            h = C.histogram(np.concatenate(ab["gaps"] + ba["gaps"]))
            mx = float(max([x.max(initial=0.0) for x in ab["abs"] + ba["abs"]]))
            for nm in (A, B):
                gaps[nm].append(h)
                absd[nm] = max(absd[nm], mx)
            search_gaps.append(h)
            search_abs = max(search_abs, mx)
            pairs.append({"systems": [A, B], "queries_disagree": int(dis[(A, B)].sum()),
                          "common_rows": ab["common"], "common_rows_off": ab["common_off"],
                          "max_common_gap_over_window": ab["common_worst"],
                          "rows_only_in": {B: ab["extra"], A: ba["extra"]},
                          "rows_only_in_above_window": {B: ab["extra_above"], A: ba["extra_above"]},
                          "max_dropped_gap_over_window": max(ab["extra_worst"], ba["extra_worst"]),
                          "ulp_gaps": h})
    extra = inputs.get("extra_ids") or {}
    for nm in names:
        others = [x for x in exact if x != nm]
        disputed = np.zeros(n, bool)
        for x in others:
            disputed |= dis[(nm, x)]
        ex = []
        for x in sorted(viol.get(nm, []), key=lambda v: v["query"]):
            if len(ex) >= EXAMPLES:
                break
            if disputed[x["query"]] and x["other"] in others:
                g = x["id"]
                if extra and g >= extra["base"] and g - extra["base"] < len(extra["uuids"]):
                    x = dict(x, uuid=extra["uuids"][g - extra["base"]].as_py())
                ex.append(x)
        if disputed.any():
            res[nm]["fails"].append(f"{int(disputed.sum())} queries disputed: a disagreement with "
                                    f"another system beyond the float32 allowance (either side "
                                    "may be wrong; checks.mode: disputed decides)")
        res[nm].update({"queries_failed": int((pre[nm] | disputed).sum()), "examples": ex,
                        "disagrees_with": {x: int(dis[(nm, x)].sum()) for x in names if x != nm},
                        "ulp_gaps": _merge_hist(gaps[nm]), "max_abs_gap": absd[nm],
                        "ok": False})
        res[nm]["ok"] = not res[nm]["fails"]
        if nm in inexact:
            res[nm]["expect_inexact"] = True
    sec["agreement"] = time.time() - t
    doc = {"check": "light", "queries": n, "k": k, "rows": inputs["rows"], "files": None,
           "systems": res, "run_problems": [],
           "agreement": {"tolerance": tol, "exact_systems": exact, "pairs": pairs,
                         "ulp_gaps": _merge_hist(search_gaps), "max_abs_gap": search_abs,
                         "corpus_footers_read": bool(inputs.get("footers"))},
           "blind_spot": ("light check: a mistake every system makes together, filter "
                          "compliance and the float64 truth of any reported score are not "
                          "checked (checks.mode: disputed or exhaustive)")}
    if len(names) == 1:
        doc["blind_spot"] = "one system: nothing to compare (checks.mode: exhaustive checks it)"
    # an exact system with nothing exact to compare with (alone in the search, or beside
    # inexact systems only) passed only because nothing could disagree
    lone = [nm for nm in names if nm not in inexact and not [x for x in exact if x != nm]]
    # report-only: reduced-precision scores (gaps far above honest float32 rounding with every
    # exact partner; never a failure)
    over = f">{PRECISION_ULPS}"
    precision = []
    for p in pairs:
        A, B = p["systems"]
        if A not in exact or B not in exact or A in inexact or B in inexact:
            continue
        h = p["ulp_gaps"]
        tot = sum(v for k2, v in h.items() if k2 != "max")
        share = h.get(over, 0) / tot if tot else 0.0
        if share > PRECISION_SHARE:
            msg = (f"{A} vs {B}: {100 * share:.1f} % of compared score gaps exceed {PRECISION_ULPS} "
                   "float32 ULPs of the query's top score; one of the two may report "
                   "reduced-precision scores (TF32 / fp16?)")
            for nm, other in ((A, B), (B, A)):
                res[nm].setdefault("precision_warning", []).append(msg)
            precision.append(msg + " (report-only; checks.mode: exhaustive compares them with float64)")
    for nm in lone:     # passed only because nothing could disagree: said so in its verdict
        res[nm]["not_checked"] = "no other exact system to compare with"
    doc["light_warnings"] = [f"{nm}: no other exact system to compare with, so it was not "
                             "checked (checks.mode: exhaustive checks it)" for nm in lone] + precision
    doc["seconds"] = sec
    return doc


def check_search(exp, run_dir, search, recs, skipped, cache_dir):
    """One search's light document."""
    metric = exp["search"]["metric"]
    if metric not in ("cosine", "ip"):
        raise ValueError(f"light check: metric {metric!r} is not a similarity (higher is better); "
                         "the checks support cosine and ip")
    sec, t = {}, time.time()
    loaded = load(exp, run_dir, search, recs, skipped, cache_dir)
    sec["load"] = time.time() - t
    doc = judge(exp, search, loaded, sec)
    doc["warnings"] = loaded[1]["config_warnings"] + doc.pop("light_warnings")
    return doc

