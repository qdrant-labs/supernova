"""bench.verify.filter_ref: the independent filter reference agrees with the DuckDB filter masks
the checker uses (built through bench.verify.load.filter_setup, as the checker builds them) on
every search shape of the filtered experiments and on targeted edge cases, and the comparison
reports a planted DuckDB mask error."""
import copy
import datetime
import os
import random
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from bench import leg
from bench.data.filters import duckdb_filter as dfm
from bench.verify import filter_ref as R

CB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FINEWEB_CFG = os.path.join(CB, "experiments", "novabf", "fineweb_filtered_k1000.yaml")
REAL_SEARCHES = ("text_per_query", "structured_per_query", "structured_fixed", "text_fixed")

# words with the cases the tokenizer cares about: punctuation inside, mixed case, accents,
# combining marks (U+0301 splits a word, a Devanagari vowel sign does not), CJK, Greek final
# sigma, dotted capital I
WORDS = ["health", "Health", "HEALTH", "physics", "DNA", "sodium", "O'Brien", "foo-bar", "x_y",
         "naïve", "Café", "épée", "東京", "中文字", "हिन्दी", "ΟΔΟΣ", "οδος", "Σίσυφος",
         "İstanbul", "istanbul", "ﬁne", "42", "e-mail", "U.S.A"]
SEPS = [" ", ", ", "-", "_", "!! ", "\n", "/", ".", "　"]
HOSTS = ["example", "news", "wiki", "health", "東京"]
TLDS = ["com", "org", "edu", "gov"]
DUMPS = ["CC-MAIN-2013-20", "CC-MAIN-2013-48", "CC-MAIN-2014-10", "CC-MAIN-2015-06"]
SCORES = [0.5, 0.7044670701026916, 0.9, 0.947731077671051, 1.0]
DATES = ["2013-05-18T05:48:54Z", "2014-01-01T00:00:00Z", "2014-06-30T23:59:59Z",
         "2015-03-01T12:00:00Z", "2013-12-31T23:59:59Z"]


def _maybe(rng, v, p=0.1):
    return None if rng.random() < p else v


def fineweb_corpus(n, seed=0):
    """A corpus with FineWeb's filter columns (text, url, language_score, date, dump), nulls in
    every one, and dates / scores that sit exactly on the queries' bounds."""
    rng = random.Random(seed)

    def text():
        if rng.random() < 0.05:
            return rng.choice(["", "!!!"])
        return "".join(rng.choice(WORDS) + rng.choice(SEPS) for _ in range(rng.randint(1, 8)))

    def url():
        return (f"https://{rng.choice(['www.', ''])}{rng.choice(HOSTS)}.{rng.choice(TLDS)}/"
                f"{rng.choice(WORDS).lower()}?q={rng.randint(0, 9)}")
    return pa.table({
        "text": pa.array([_maybe(rng, text()) for _ in range(n)], pa.large_string()),
        "url": pa.array([_maybe(rng, url()) for _ in range(n)], pa.string()),
        "language_score": pa.array([_maybe(rng, rng.choice(SCORES)) for _ in range(n)], pa.float64()),
        "date": pa.array([_maybe(rng, rng.choice(DATES)) for _ in range(n)], pa.string()),
        "dump": pa.array([_maybe(rng, rng.choice(DUMPS)) for _ in range(n)], pa.string()),
        "dense_embedding": pa.array([[0.0, 1.0]] * n, pa.list_(pa.float32())),
    })


def fineweb_queries(nq, seed=1):
    """Shared-queries-like file: query_set mixes the two filtered sets with others, and query ids
    repeat across sets (selection must be by query_set, in file order)."""
    rng = random.Random(seed)

    def phrase():
        r = rng.random()
        if r < 0.08:
            return None
        if r < 0.14:
            return rng.choice(["", "   ", "?!"])        # no tokens: matches nothing
        ws = [rng.choice(WORDS) for _ in range(rng.randint(1, 3))]
        ws = [w.upper() if rng.random() < 0.3 else w for w in ws]
        return rng.choice(SEPS).join(ws)

    def slot():
        r = rng.random()
        return None if r < 0.15 else "zzznomatchzzz000" if r < 0.35 else rng.choice(TLDS + HOSTS)
    sets = [rng.choice(["filtered_text", "structured", "dense_only"]) for _ in range(nq)]
    tab = {
        "query_id": pa.array([i % (nq // 3 + 1) for i in range(nq)], pa.int64()),
        "query_set": pa.array(sets, pa.string()),
        "keyword_phrase": pa.array([phrase() for _ in range(nq)], pa.string()),
        "ls_gte": pa.array([_maybe(rng, rng.choice(SCORES + [0.0])) for _ in range(nq)], pa.float64()),
        "date_gte": pa.array([_maybe(rng, rng.choice(DATES + ["1970-01-01T00:00:00Z"])) for _ in range(nq)]),
        "date_lt": pa.array([_maybe(rng, rng.choice(DATES + ["2100-01-01T00:00:00Z"])) for _ in range(nq)]),
        "dump_set": pa.array([_maybe(rng, rng.sample(DUMPS + ["zzznomatchzzz"], rng.randint(0, 3)))
                              for _ in range(nq)], pa.list_(pa.string())),
        "dense_embedding": pa.array([[1.0, 0.0]] * nq, pa.list_(pa.float32())),
    }
    for k in range(1, 10):
        tab[f"domain_slot_{k}"] = pa.array([slot() for _ in range(nq)], pa.string())
    return pa.table(tab)


def experiment(tmp_path, cfg_path, corpus_tables, queries):
    """A filtered experiment dict (as bench.experiment.load returns it) over local files."""
    cdir = tmp_path / "corpus"
    cdir.mkdir(exist_ok=True)
    for i, t in enumerate(corpus_tables):
        pq.write_table(t, cdir / f"part-{i:03d}.parquet")
    qp = tmp_path / "queries.parquet"
    pq.write_table(queries, qp)
    exp = {"name": "t", "modality": "filtered",
           "corpus": {"path": str(cdir), "column": "dense_embedding", "recursive": True},
           "queries": {"path": str(qp), "column": "dense_embedding"},
           "search": {"k": 10, "metric": "cosine"}, "filter": {"config": str(cfg_path)},
           "io": {"files_in_flight": 4, "gets": 64, "part_mib": 8}, "systems": {},
           "searches": []}
    # the filter config as a run's legs read it: the ${NOVABF_*} values a leg sets filled in
    run_dir = tempfile.mkdtemp(dir=tmp_path, prefix="run")
    exp["filter"]["config"] = leg.filter_config_path(exp, run_dir)
    return exp


def run_compare(exp, name, files=99, **kw):
    search = {"name": name, "systems": []}
    exp = dict(exp, searches=[search])
    return R.compare_search(exp, search, name, files, log=lambda m: None, **kw)


def write_cfg(tmp_path, searches, cdates=None, qdates=None, name="filter.yaml"):
    p = tmp_path / name
    yaml.safe_dump({"corpus": {"date_fields": cdates or {"date": "rfc3339"}},
                    "queries": {"id_column": "query_id",
                                "date_fields": qdates or {"date_gte": "rfc3339", "date_lt": "rfc3339"}},
                    "searches": searches}, open(p, "w"), allow_unicode=True)
    return p


def assert_same(doc):
    assert doc["ok"], (doc["differing_bits"], doc["padding_bits"], doc["examples"][:3])


# ---------------------------------------------------------------------------------------------
# the four real searches
# ---------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def fineweb(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fw")
    files = [fineweb_corpus(n, seed=s) for s, n in ((0, 1500), (1, 0), (2, 333), (3, 1))]
    return experiment(tmp, FINEWEB_CFG, files, fineweb_queries(300))


@pytest.mark.parametrize("name", REAL_SEARCHES)
def test_real_searches_match_duckdb(fineweb, name):
    doc = run_compare(fineweb, name)
    assert_same(doc)
    assert doc["files"] == 4 and doc["rows"] == 1500 + 0 + 333 + 1
    assert doc["per_query"] == name.endswith("per_query")


def test_real_searches_are_not_trivial(fineweb):
    """The synthetic data exercises the searches: some queries pass rows, some pass none."""
    spec = R.load_spec(fineweb["filter"]["config"], "text_per_query")
    qt = pq.read_table(fineweb["queries"]["path"])
    qs = R.load_queries(spec, qt)
    assert qs.n == sum(v == "filtered_text" for v in qt["query_set"].to_pylist())
    fe = R.FileEval(spec, qs, pq.read_table(os.path.join(fineweb["corpus"]["path"], "part-000.parquet")))
    res = fe.result()
    counts = np.unpackbits(res.combo_masks, axis=1).sum(axis=1)[res.combo_ids]
    assert (counts == 0).any() and (counts > 0).sum() > qs.n // 4


def test_row_selection_is_by_query_set_in_file_order(fineweb):
    spec = R.load_spec(fineweb["filter"]["config"], "structured_per_query")
    qt = pq.read_table(fineweb["queries"]["path"])
    idx = R.select_rows(qt, spec.rows)
    want = [i for i, v in enumerate(qt["query_set"].to_pylist()) if v == "structured"]
    assert idx.tolist() == want
    qs = R.load_queries(spec, qt)
    assert qs.ids == [qt["query_id"][i].as_py() for i in want]


def test_threads_do_not_change_masks(fineweb):
    spec = R.load_spec(fineweb["filter"]["config"], "text_per_query")
    qs = R.load_queries(spec, pq.read_table(fineweb["queries"]["path"]))
    t = pq.read_table(os.path.join(fineweb["corpus"]["path"], "part-000.parquet"))
    old = R.TEXT_BATCH_ROWS
    try:
        R.TEXT_BATCH_ROWS = 97   # many batches, so the per-batch index merge is exercised
        a = R.FileEval(spec, qs, t, threads=4).result()
    finally:
        R.TEXT_BATCH_ROWS = old
    b = R.FileEval(spec, qs, t, threads=1).result()
    assert np.array_equal(a.combo_masks[a.combo_ids], b.combo_masks[b.combo_ids])


# ---------------------------------------------------------------------------------------------
# a planted DuckDB error is reported
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["text_per_query", "structured_fixed"])
def test_planted_duckdb_error_is_reported(fineweb, name, monkeypatch):
    real = dfm.DuckFilter.evaluate
    planted = []

    def flipped(self, table):
        res = real(self, table)
        if table.num_rows > 100 and not planted:
            m = res.static if res.static is not None else res.combo_masks[res.combo_ids[0]]
            m[5] ^= 1 << 3    # row 43 of the first query's mask
            planted.append(table.num_rows)
        return res
    monkeypatch.setattr(dfm.DuckFilter, "evaluate", flipped)
    doc = run_compare(fineweb, name)
    assert planted and not doc["ok"]
    ex = doc["examples"][0]
    assert ex["row"] == 43 and ex["file"] == "part-000.parquet" and ex["duckdb"] != ex["reference"]
    if name == "text_per_query":
        # every query sharing the first query's DuckDB mask sees the flipped bit
        assert doc["differing_bits"] == doc["differing_queries"] >= 1
        assert "query_id" in ex and "keyword_phrase" in ex["query_values"]
        assert set(ex["tokens"]) == {"text", "url"}
    else:
        assert doc["differing_bits"] == 1


def test_planted_padding_bit_is_reported(fineweb, monkeypatch):
    real = dfm.DuckFilter.evaluate

    def padded(self, table):
        res = real(self, table)
        if table.num_rows == 333:
            res.static[-1] |= 0x80   # past row 332
        return res
    monkeypatch.setattr(dfm.DuckFilter, "evaluate", padded)
    doc = run_compare(fineweb, "text_fixed")
    assert doc["padding_bits"] == 1 and doc["differing_bits"] == 0 and not doc["ok"]


def test_cli_exit_code(fineweb, tmp_path, monkeypatch, capsys):
    from bench import experiment as E
    exp = dict(fineweb, searches=[{"name": n, "systems": []} for n in REAL_SEARCHES],
               subset={"files": 2})
    monkeypatch.setattr(E, "load", lambda p: exp)
    out = tmp_path / "rep.json"
    assert R.main(["compare", "x.yaml", "--search", "text_fixed", "--out", str(out)]) == 0
    import json
    rep = json.load(open(out))
    assert rep["ok"] and rep["files"] == 2 and [d["search"] for d in rep["searches"]] == ["text_fixed"]
    real = dfm.DuckFilter.evaluate

    def flipped(self, table):
        res = real(self, table)
        if res.static is not None and table.num_rows:
            res.static[0] ^= 1
        return res
    monkeypatch.setattr(dfm.DuckFilter, "evaluate", flipped)
    assert R.main(["compare", "x.yaml", "--files", "1", "--search", "text_fixed"]) == 1


# ---------------------------------------------------------------------------------------------
# targeted cases
# ---------------------------------------------------------------------------------------------
def _corpus(**cols):
    n = len(next(iter(cols.values())))
    cols.setdefault("dense_embedding", pa.array([[0.0, 1.0]] * n, pa.list_(pa.float32())))
    return pa.table(cols)


def _queries(**cols):
    n = len(next(iter(cols.values())))
    cols.setdefault("query_id", pa.array(range(n), pa.int64()))
    cols.setdefault("dense_embedding", pa.array([[1.0, 0.0]] * n, pa.list_(pa.float32())))
    return pa.table(cols)


def _bits(res, q=None):
    m = res.static if res.static is not None else res.combo_masks[res.combo_ids[q]]
    return np.unpackbits(m, count=res.n_rows, bitorder="little").tolist()


def _ref(cfg, name, corpus, queries=None):
    spec = R.load_spec(cfg, name)
    qs = R.load_queries(spec, queries) if spec.per_query else None
    res = R.FileEval(spec, qs, corpus, threads=2).result()
    held = res.static[None, :] if res.static is not None else res.combo_masks
    if held.shape[-1]:   # bits past the last row stay 0
        assert not (held[:, -1] & (0xFF ^ R.tail_valid(res.n_rows))).any()
    return res


def test_date_bounds_at_exact_equality(tmp_path):
    """gte keeps a row exactly on the bound, lt drops one exactly on it; offsets and naive
    strings read as UTC; a null query bound makes the query pass nothing."""
    corpus = _corpus(date=pa.array(["2014-01-01T00:00:00Z", "2014-01-01T01:00:00+01:00",
                                    "2013-12-31T23:59:59.999999Z", "2014-06-01T00:00:00Z",
                                    "2014-06-01T00:00:00", None, "2014-05-31T23:59:59Z"]))
    queries = _queries(date_gte=pa.array(["2014-01-01T00:00:00Z", None, "2014-01-01T00:00:00Z"]),
                       date_lt=pa.array(["2014-06-01T00:00:00Z", "2014-06-01T00:00:00Z",
                                         "2014-06-01T00:00:00.000001Z"]))
    cfg = write_cfg(tmp_path, [{"name": "d", "filter": {"must": [
        {"field": "date", "range_from_query": {"gte": "date_gte", "lt": "date_lt"}}]}}])
    res = _ref(cfg, "d", corpus, queries)
    assert _bits(res, 0) == [1, 1, 0, 0, 0, 0, 1]
    assert _bits(res, 1) == [0] * 7
    assert _bits(res, 2) == [1, 1, 0, 1, 1, 0, 1]
    assert_same(run_compare(experiment(tmp_path, cfg, [corpus], queries), "d"))


def test_static_date_bound_with_microseconds(tmp_path):
    """A static bound with a fraction of a second is exact to the microsecond in both the
    reference and the DuckDB filter (each converts it with integer arithmetic): a row exactly on
    the bound passes gte and one microsecond before it does not."""
    stamp = "2005-04-18T02:42:41.147961Z"
    corpus = _corpus(date=pa.array([stamp, "2005-04-18T02:42:41.147960Z",
                                    "2005-04-18T02:42:41.147962Z", None]))
    cfg = write_cfg(tmp_path, [{"name": "d", "filter": {"must": [
        {"field": "date", "range": {"gte": stamp}}]}}])
    assert _bits(_ref(cfg, "d", corpus), None) == [1, 0, 1, 0]
    doc = run_compare(experiment(tmp_path, cfg, [corpus], _queries(x=pa.array([1]))), "d")
    assert doc["differing_bits"] == 0, doc


def test_nulls_in_fields_and_parameters(tmp_path):
    corpus = _corpus(text=pa.array(["Health care", None, "health", ""]),
                     url=pa.array(["https://a.health.org/x", "https://b.com", None, "http://c.org"]),
                     language_score=pa.array([0.9, None, float("nan"), 0.95]),
                     dump=pa.array(["D1", "D2", None, "D1"]))
    queries = _queries(keyword_phrase=pa.array(["health", None, "", "health", "health"]),
                       slot1=pa.array(["org", "org", "org", None, None]),
                       slot2=pa.array(["health", None, None, None, "zzz"]),
                       ls_gte=pa.array([0.9, 0.9, None, 0.0, float("nan")]),
                       dump_set=pa.array([["D1"], None, [], ["D1", None, "D2"], ["D1"]],
                                         pa.list_(pa.string())))
    cfg = write_cfg(tmp_path, [
        {"name": "t", "filter": {"must": [{"field": "text", "match_text_from_query": "keyword_phrase"}],
                                 "should": [{"field": "url", "match_text_from_query": "slot1"},
                                            {"field": "url", "match_text_from_query": "slot2"}]}},
        {"name": "s", "filter": {"must": [{"field": "language_score", "range_from_query": {"gte": "ls_gte"}},
                                          {"field": "dump", "match_from_query": "dump_set"}]}},
        {"name": "n", "filter": {"must_not": [{"field": "text", "match_text_from_query": "keyword_phrase"},
                                              {"field": "language_score", "range_from_query": {"gte": "ls_gte"}}]}}])
    t = _ref(cfg, "t", corpus, queries)
    assert [_bits(t, q) for q in range(5)] == [
        [1, 0, 0, 0],   # health + (org | health): row 0's url has both
        [0] * 4,        # null phrase in must: nothing
        [0] * 4,        # token-less phrase in must: nothing
        [0] * 4,        # every should value null: the should group passes nothing
        [0] * 4]        # 'zzz' matches no url
    s = _ref(cfg, "s", corpus, queries)
    assert [_bits(s, q) for q in range(5)] == [
        [1, 0, 0, 1], [0] * 4, [0] * 4, [1, 0, 0, 1], [0] * 4]
    nn = _ref(cfg, "n", corpus, queries)
    # must_not: a null corpus value is never excluded; a null / NaN / token-less query value
    # excludes nothing
    assert _bits(nn, 0) == [0, 1, 0, 0]   # row 0, 2: health; row 3: score 0.95 >= 0.9
    assert _bits(nn, 2) == [1, 1, 1, 1]
    exp = experiment(tmp_path, cfg, [corpus], queries)
    for name in ("t", "s", "n"):
        assert_same(run_compare(exp, name))


def test_tokenizer_cases(tmp_path):
    """Split on the original text, then lowercase each token; non-ASCII word characters."""
    assert R.tokenize("O'Brien foo-bar x_y") == ("o", "brien", "foo", "bar", "x", "y")
    assert R.tokenize("ΟΔΟΣ ΑΣ'Β Σ") == ("οδος", "ας", "β", "σ")
    assert R.tokenize("İstanbul") == ("i̇stanbul",)
    assert R.tokenize("Café हिन्दी 東京、中文") == ("cafe", "हिन", "दी", "東京", "中文")
    assert R.tokenize("  ") == () and R.phrase_tokens("?!") is R.NEVER and R.phrase_tokens(None) is R.NEVER
    corpus = _corpus(text=pa.array(["İSTANBUL and ΟΔΟΣ", "istanbul οδοσ", "東京タワー 東京",
                                    "Café au lait", "naïve—épée", "ﬁne", None]))
    phrases = ["İstanbul", "istanbul", "οδος", "ΟΔΟΣ", "東京", "cafe", "é", "ÉPÉE NAÏVE",
               "fine", "ﬁne", "-", None]
    queries = _queries(keyword_phrase=pa.array(phrases))
    cfg = write_cfg(tmp_path, [{"name": "t", "filter": {"must": [
        {"field": "text", "match_text_from_query": "keyword_phrase"}]}}])
    res = _ref(cfg, "t", corpus, queries)
    got = {p: _bits(res, q) for q, p in enumerate(phrases)}
    assert got["İstanbul"] == [1, 0, 0, 0, 0, 0, 0]
    assert got["istanbul"] == [0, 1, 0, 0, 0, 0, 0]
    assert got["οδος"] == got["ΟΔΟΣ"] == [1, 0, 0, 0, 0, 0, 0]
    assert got["東京"] == [0, 0, 1, 0, 0, 0, 0]
    assert got["ÉPÉE NAÏVE"] == [0, 0, 0, 0, 1, 0, 0]
    assert got["fine"] == [0] * 7 and got["ﬁne"] == [0, 0, 0, 0, 0, 1, 0]
    assert_same(run_compare(experiment(tmp_path, cfg, [corpus], queries), "t"))


def test_no_row_passes_and_every_row_passes(tmp_path):
    corpus = _corpus(language_score=pa.array([0.1, 0.5, 0.9]), dump=pa.array(["a", "b", "c"]))
    queries = _queries(ls_gte=pa.array([2.0, 0.0]), dump_set=pa.array([["a"], ["a", "b", "c"]]))
    cfg = write_cfg(tmp_path, [{"name": "s", "filter": {"must": [
        {"field": "language_score", "range_from_query": {"gte": "ls_gte"}},
        {"field": "dump", "match_from_query": "dump_set"}]}},
        {"name": "all", "filter": {"must_not": [{"field": "dump", "match": "zzz"}]}}])
    res = _ref(cfg, "s", corpus, queries)
    assert _bits(res, 0) == [0, 0, 0] and _bits(res, 1) == [1, 1, 1]
    assert _bits(_ref(cfg, "all", corpus), None) == [1, 1, 1]
    exp = experiment(tmp_path, cfg, [corpus], queries)
    assert_same(run_compare(exp, "s"))
    assert_same(run_compare(exp, "all"))


def test_zero_row_file(fineweb):
    corpus = fineweb_corpus(0)
    for name in REAL_SEARCHES:
        spec = R.load_spec(fineweb["filter"]["config"], name)
        qs = R.load_queries(spec, fineweb_queries(30)) if spec.per_query else None
        res = R.FileEval(spec, qs, corpus).result()
        assert res.n_rows == 0
        assert (res.static if res.static is not None else res.combo_masks).shape[-1] == 0


def test_static_kinds(tmp_path):
    """Static match (scalar, list, int, bool), ranges on int / float fields, all three groups."""
    corpus = _corpus(s=pa.array(["a", "b", None, "c"]), i=pa.array([-3, 0, 4, None], pa.int64()),
                     b=pa.array([True, None, False, True]), f=pa.array([0.5, None, 2.0, -1.0]),
                     text=pa.array(["x", "y", "z", "w"]))
    leaves = [{"field": "s", "match": "a"}, {"field": "s", "match": ["a", "c"]},
              {"field": "i", "match": 0}, {"field": "i", "match": [4, 7]},
              {"field": "b", "match": True}, {"field": "i", "range": {"gt": -3, "lte": 3.5}},
              {"field": "i", "range": {"gte": -2.5}}, {"field": "f", "range": {"gt": 0, "lt": 2}}]
    searches = [{"name": f"{g}{k}", "filter": {g: [leaf]}}
                for g in ("must", "should", "must_not") for k, leaf in enumerate(leaves)]
    cfg = write_cfg(tmp_path, searches)
    exp = experiment(tmp_path, cfg, [corpus], _queries(x=pa.array([1])))
    for s in searches:
        assert_same(run_compare(exp, s["name"]))
    assert _bits(_ref(cfg, "must5", corpus), None) == [0, 1, 0, 0]
    assert _bits(_ref(cfg, "must_not0", corpus), None) == [0, 1, 1, 1]


def test_static_nan_match_disagreement(tmp_path):
    """FINDING (an edge case no paper search uses): a static `match: .nan` on a float field.
    The reference reads NaN as matching nothing (NaN equals nothing, as for the documented
    "null values never match"); the DuckDB filter (like nova-bf's own code) matches the NaN rows.
    The comparison reports exactly those rows."""
    corpus = _corpus(f=pa.array([float("nan"), 0.5, None, float("nan")]))
    cfg = write_cfg(tmp_path, [{"name": "n", "filter": {"must": [{"field": "f", "match": float("nan")}]}}])
    assert _bits(_ref(cfg, "n", corpus), None) == [0, 0, 0, 0]
    doc = run_compare(experiment(tmp_path, cfg, [corpus], _queries(x=pa.array([1]))), "n")
    assert doc["differing_bits"] == 2 and {e["row"] for e in doc["examples"]} == {0}


def test_rfc3339_parser_against_python(tmp_path):
    rng = random.Random(5)
    vals, want = [], []
    for _ in range(400):
        y, mo = rng.randint(1, 9999), rng.randint(1, 12)
        d = rng.randint(1, 28 if mo == 2 else 30)
        h, mi, s, us = rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59), rng.randint(0, 999999)
        z = rng.choice(["Z", "+00:00", "-05:30", "+14:00", ""])
        txt = f"{y:04d}-{mo:02d}-{d:02d}{rng.choice('Tt ')}{h:02d}:{mi:02d}:{s:02d}.{us:06d}{z}"
        dt = datetime.datetime.fromisoformat(txt.replace("Z", "+00:00").replace("t", "T"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        epoch = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
        vals.append(txt)
        want.append((dt - epoch) // datetime.timedelta(microseconds=1))
    vals += ["2014-01-01", "2014-01-01T05", "2014-01-01T05:06"]
    want += [1388534400000000, 1388552400000000, 1388552760000000]
    got, ok = R.parse_rfc3339(pa.array(vals + [None]))
    assert got[:-1].tolist() == want and ok.tolist() == [True] * len(vals) + [False]
    for bad in ["2014-02-30T00:00:00Z", "2014-01-01T24:00:00Z", "01/02/2014", "2014-01-01T00:00:00.1234567Z"]:
        with pytest.raises(ValueError):
            R.parse_rfc3339(pa.array([bad]))


def test_word_table_is_nova_bfs():
    """The harness's copy of the measured word-character table is nova-bf's."""
    tables = pytest.importorskip("nova_bf.tokenizer_tables.qdrant_word_chars")
    assert list(tables.WORD_CHAR_RANGES) == list(R.WORD_CHAR_RANGES)


def test_random_filters_match_duckdb(tmp_path):
    """Random combinations of the real searches' conditions across the three groups."""
    rng = random.Random(11)
    base = yaml.safe_load(open(FINEWEB_CFG))
    pool = [c for s in base["searches"] for g in ("must", "should")
            for c in s["filter"].get(g) or []]
    searches = []
    for k in range(8):
        f = {}
        for g in ("must", "should", "must_not"):
            if rng.random() < 0.6:
                f[g] = copy.deepcopy(rng.sample(pool, rng.randint(1, 3)))
        f = f or {"must": [copy.deepcopy(pool[0])]}
        searches.append({"name": f"r{k}", "filter": f, "rows": {"column": "query_set", "isin": ["filtered_text", "structured"]}})
    cfg = write_cfg(tmp_path, searches)
    exp = experiment(tmp_path, cfg, [fineweb_corpus(700, seed=9), fineweb_corpus(64, seed=4)],
                     fineweb_queries(120, seed=3))
    for s in searches:
        assert_same(run_compare(exp, s["name"]))



@pytest.mark.parametrize("name", REAL_SEARCHES)
def test_reference_padding_is_zero(fineweb, name):
    """The reference's own masks keep the bits past the last row at 0 (as FilterResult does)."""
    spec = R.load_spec(fineweb["filter"]["config"], name)
    qs = R.load_queries(spec, pq.read_table(fineweb["queries"]["path"])) if spec.per_query else None
    for f in ("part-002.parquet", "part-003.parquet"):   # 333 and 1 rows
        res = R.FileEval(spec, qs, pq.read_table(os.path.join(fineweb["corpus"]["path"], f))).result()
        held = res.static[None, :] if res.static is not None else res.combo_masks
        assert not (held[:, -1] & (0xFF ^ R.tail_valid(res.n_rows))).any()


@pytest.mark.parametrize("token,want", [
    ("ΟΔΟΣ", "οδος"), ("ΑΣΣ", "ασς"), ("Σ", "σ"), ("ΣΑ", "σα"), ("Α'Σ", "α'ς"),
    ("İSTANBUL", "i̇stanbul"),
    ("ᲉΣ", "ᲊς"),        # a letter new in Unicode 16 before Σ: still cased
])
def test_special_tokens_lowercase_as_rust(token, want):
    from bench.verify import filter_ref as R
    assert R.lower_tokens(pa.array([token], pa.large_string())).to_pylist() == [want]
