"""Independent reference for benchmark filter masks, implemented with PyArrow and NumPy.

The checker and cuVS/FAISS baselines share the DuckDB filter evaluator, so a bug there
could go undetected. This module independently implements nova-bf's documented filter
semantics and compares the resulting masks against DuckDB, bit for bit, on corpus files.

Supports must/should/must_not groups, static and per-query match/range conditions,
date normalization, text matching, null handling, and query row selection. No evaluation
code is shared with DuckDB or nova-bf; only the measured Qdrant tokenizer character
table is reused.

Masks use little-endian bit order with zero padding. Per-query masks are deduplicated
by distinct combinations of filter values.

Usage (from benchmarks/):
    python -m bench.verify.filter_ref compare EXPERIMENT_YAML [--files N] [--search NAME]

Reports differing (query, row) bits and exits with status 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import json
import math
import os
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from bench.data.filters.text_tables._qdrant_word_chars import WORD_CHAR_RANGES
from bench.data.filters.text_tables._rust_case_props import CASE_IGNORABLE_RANGES, CASED_RANGES

GROUPS = ("must", "should", "must_not")
KINDS = ("match", "range", "match_text", "match_from_query", "range_from_query",
         "match_text_from_query")
RANGE_OPS = ("gt", "gte", "lt", "lte")


class _Never:
    """A per-query value under which a condition holds on no row (null, NaN, an empty list,
    a phrase with no tokens)."""

    def __repr__(self):
        return "NEVER"


NEVER = _Never()
TEXT_BATCH_ROWS = 16384  # rows tokenised per task: bounds the temporary token arrays
CACHE_BYTES = 256 << 20  # packed condition masks kept per file for reuse across queries


# ---------------------------------------------------------------------------------------------
# tokenising
# ---------------------------------------------------------------------------------------------
def _class_body(ranges) -> str:
    return "".join(f"\\x{{{lo:X}}}" if lo == hi else f"\\x{{{lo:X}}}-\\x{{{hi:X}}}"
                   for lo, hi in ranges)


# Anything outside the measured word characters separates tokens. The class is spelled out
# codepoint by codepoint so the Unicode tables bundled with Arrow's regex engine do not matter.
SPLIT_PATTERN = "[^" + _class_body(WORD_CHAR_RANGES) + "]+"
# Tokens whose lowercase needs more than Arrow's per-codepoint map (see the module docstring).
SPECIAL_PATTERN = "[\\x{130}\\x{3A3}]"


def _in_ranges(ranges):
    """A codepoint -> bool test for a table of inclusive (lo, hi) ranges."""
    import bisect
    los = [lo for lo, _ in ranges]

    def test(c: str) -> bool:
        cp = ord(c)
        i = bisect.bisect_right(los, cp) - 1
        return i >= 0 and cp <= ranges[i][1]
    return test


_CASED = _in_ranges(CASED_RANGES)
_IGNORABLE = _in_ranges(CASE_IGNORABLE_RANGES)


def _lower_special(token: str) -> str:
    """One token holding İ or Σ, lowercased as Rust's to_lowercase does: every other character
    by Arrow's utf8_lower (as for every token), İ -> "i" + U+0307 COMBINING DOT ABOVE, and Σ ->
    final ς when a cased character precedes it and none follows it (case-ignorable characters
    skipped on both sides; Unicode's Final_Sigma rule, within the token), else σ. Cased and
    case-ignorable are the measured Rust tables (text_tables/_rust_case_props)."""
    chars = list(token)
    low = pc.utf8_lower(pa.array(chars, pa.string())).to_pylist()
    out = []
    for i, c in enumerate(chars):
        if c == "\u0130":
            out.append("i\u0307")
        elif c == "\u03a3":
            j = i - 1
            while j >= 0 and _IGNORABLE(chars[j]):
                j -= 1
            before = j >= 0 and _CASED(chars[j])
            j = i + 1
            while j < len(chars) and _IGNORABLE(chars[j]):
                j += 1
            after = j < len(chars) and _CASED(chars[j])
            out.append("\u03c2" if before and not after else "\u03c3")
        else:
            out.append(low[i])
    return "".join(out)


def lower_tokens(tokens: pa.Array) -> pa.Array:
    """Lowercase each token on its own: Arrow's utf8_lower, except the rare tokens that hold İ
    or Σ, where those two characters follow Rust's to_lowercase rules (_lower_special)."""
    low = pc.utf8_lower(tokens)
    special = pc.match_substring_regex(tokens, SPECIAL_PATTERN)
    if special.null_count == len(special) or not pc.any(special).as_py():
        return low
    special = special.fill_null(False)
    fixed = [_lower_special(t) for t in pc.filter(tokens, special).to_pylist()]
    return pc.replace_with_mask(low, special, pa.array(fixed, low.type))


def tokenize_array(arr: pa.Array) -> tuple[pa.Array, np.ndarray]:
    """(lowercased tokens of every row, flattened; the row each token came from). A null row
    has no tokens."""
    if pa.types.is_dictionary(arr.type):
        arr = arr.dictionary_decode()
    if not pa.types.is_large_string(arr.type):
        arr = arr.cast(pa.large_string())
    parts = pc.split_pattern_regex(arr, SPLIT_PATTERN)
    flat = pc.list_flatten(parts)
    parent = pc.list_parent_indices(parts)
    keep = pc.not_equal(flat, "")      # a leading / trailing separator leaves an empty piece
    flat, parent = pc.filter(flat, keep), pc.filter(parent, keep)
    return lower_tokens(flat), parent.to_numpy(zero_copy_only=False).astype(np.int64)


def tokenize(text) -> tuple[str, ...] | None:
    """The tokens of one string, in order (None for None)."""
    if text is None:
        return None
    toks, _ = tokenize_array(pa.array([text], pa.large_string()))
    return tuple(toks.to_pylist())


def phrase_tokens(text):
    """A phrase's token set, or NEVER (null or no tokens: it matches no row)."""
    t = tokenize(text)
    return frozenset(t) if t else NEVER


def phrase_tokens_many(values) -> list:
    """phrase_tokens of each value, tokenising the distinct values in one pass."""
    distinct = sorted({v for v in values if v is not None})
    toks, parent = tokenize_array(pa.array(distinct, pa.large_string()))
    sets = [set() for _ in distinct]
    for t, p in zip(toks.to_pylist(), parent.tolist()):
        sets[p].add(t)
    of = {v: (frozenset(s) if s else NEVER) for v, s in zip(distinct, sets)}
    return [NEVER if v is None else of[v] for v in values]


_CASE_RISK = None


def case_risk_chars() -> frozenset:
    """Word characters whose lowercase differs between Arrow's utf8_lower and Python's
    str.lower (Unicode versions differ, and İ / Σ need context): rows holding one are where a
    lowercasing difference would show. For the comparison's examples."""
    global _CASE_RISK
    if _CASE_RISK is None:
        chars = [chr(c) for lo, hi in WORD_CHAR_RANGES for c in range(lo, hi + 1)
                 if not 0xD800 <= c < 0xE000]
        arrow = pc.utf8_lower(pa.array(chars, pa.large_string())).to_pylist()
        _CASE_RISK = frozenset(c for c, a in zip(chars, arrow) if a != c.lower())
    return _CASE_RISK


# ---------------------------------------------------------------------------------------------
# dates
# ---------------------------------------------------------------------------------------------
_RFC3339 = (r"^(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})"
            r"(?:[Tt ](?P<h>\d{2})(?::(?P<mi>\d{2})(?::(?P<s>\d{2})(?:[.,](?P<f>\d+))?)?)?)?"
            r"(?:(?P<z>[Zz])|(?P<sg>[+-])(?P<oh>\d{2})(?::?(?P<om>\d{2}))?)?$")
_EPOCH_MULT = {"epoch_s": 1_000_000, "epoch_ms": 1_000, "epoch_us": 1}


def _days_from_civil(y, m, d):
    """Days since 1970-01-01 of a proleptic Gregorian date (arrays)."""
    y = y - (m <= 2)
    era = np.floor_divide(y, 400)
    yoe = y - era * 400
    doy = (153 * ((m + 9) % 12) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def parse_rfc3339(arr: pa.Array) -> tuple[np.ndarray, np.ndarray]:
    """(int64 epoch microseconds, valid) of a string array; a non-null value that is not a
    valid timestamp raises ValueError."""
    arr = arr.cast(pa.large_string()) if not pa.types.is_large_string(arr.type) else arr
    valid = arr.is_valid().to_numpy(zero_copy_only=False)
    n = len(arr)
    out = np.zeros(n, np.int64)
    if not valid.any():
        return out, valid
    m = pc.extract_regex(arr, _RFC3339)
    bad = valid & ~m.is_valid().to_numpy(zero_copy_only=False)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"not an RFC 3339 timestamp: {arr[i].as_py()!r} ({int(bad.sum())} values)")

    def num(name, default=0):
        f = pc.struct_field(m, name)
        f = pc.if_else(pc.equal(f, ""), str(default), f).fill_null(str(default))
        return f.cast(pa.int64()).to_numpy(zero_copy_only=False)
    frac = pc.struct_field(m, "f").fill_null("")
    if (pc.utf8_length(frac).to_numpy(zero_copy_only=False) > 6).any():
        raise ValueError("RFC 3339 timestamp with more than 6 fraction digits (sub-microsecond)")
    frac = pc.utf8_rpad(frac, 6, "0").cast(pa.int64()).to_numpy(zero_copy_only=False)
    y, mo, d = num("y"), num("mo"), num("d")
    h, mi, s = num("h"), num("mi"), num("s")
    oh, om = num("oh"), num("om")
    sign = np.where(pc.equal(pc.struct_field(m, "sg"), "-").fill_null(False)
                    .to_numpy(zero_copy_only=False), -1, 1)
    leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
    dim = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[np.clip(mo, 1, 12) - 1] \
        + ((mo == 2) & leap)
    ok = (mo >= 1) & (mo <= 12) & (d >= 1) & (d <= dim) & (h <= 23) & (mi <= 59) & (s <= 59) \
        & (oh <= 23) & (om <= 59)
    if (valid & ~ok).any():
        i = int(np.flatnonzero(valid & ~ok)[0])
        raise ValueError(f"RFC 3339 timestamp out of range: {arr[i].as_py()!r}")
    days = _days_from_civil(y, mo, d)
    secs = ((days * 24 + h) * 60 + mi) * 60 + s - sign * (oh * 60 + om) * 60
    out = np.where(valid, secs * 1_000_000 + frac, 0).astype(np.int64)
    return out, valid


def date_values(col: pa.Array, fmt: str) -> tuple[np.ndarray, np.ndarray]:
    """(int64 epoch microseconds, valid) of a declared date column."""
    if pa.types.is_dictionary(col.type):
        col = col.dictionary_decode()
    valid = col.is_valid().to_numpy(zero_copy_only=False)
    if fmt in _EPOCH_MULT:
        if _EPOCH_MULT[fmt] == 1:
            v = col.fill_null(0).cast(pa.int64()).to_numpy(zero_copy_only=False)
        else:
            f = col.fill_null(0).cast(pa.float64()).to_numpy(zero_copy_only=False)
            v = np.round(f * _EPOCH_MULT[fmt]).astype(np.int64)
        return v, valid
    if pa.types.is_timestamp(col.type):
        v = col.cast(pa.timestamp("us", col.type.tz)).cast(pa.int64())
        return v.fill_null(0).to_numpy(zero_copy_only=False), valid
    if fmt == "rfc3339":
        return parse_rfc3339(col)
    ts = pc.strptime(col, format=fmt, unit="us")   # a naive pattern reads as UTC
    return ts.cast(pa.int64()).fill_null(0).to_numpy(zero_copy_only=False), valid


@functools.lru_cache(maxsize=65536)
def date_scalar(v, fmt: str) -> int:
    """One date value (a YAML bound or a query value) -> epoch microseconds (query columns
    repeat a few values, so results are memoised)."""
    if fmt in _EPOCH_MULT or not isinstance(v, str):
        if fmt in _EPOCH_MULT and _EPOCH_MULT[fmt] != 1:
            return int(round(float(v) * _EPOCH_MULT[fmt]))
        return int(v)
    vals, ok = date_values(pa.array([v], pa.large_string()), fmt)
    return int(vals[0])


# ---------------------------------------------------------------------------------------------
# the filter config
# ---------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Cond:
    group: str
    field: str
    kind: str
    value: object     # match: tuple of values; range: ((op, bound), ...); match_text: str;
                      # *_from_query: the query column, or ((op, column), ...) for ranges

    @property
    def per_query(self) -> bool:
        return self.kind.endswith("_from_query")

    @property
    def text(self) -> bool:
        return self.kind in ("match_text", "match_text_from_query")

    def query_columns(self) -> list[str]:
        if self.kind == "range_from_query":
            return [c for _, c in self.value]
        return [self.value] if self.per_query else []


@dataclasses.dataclass
class Spec:
    """One search's filter, as nova-bf's config states it."""
    name: str
    conds: tuple[Cond, ...]
    corpus_dates: dict
    query_dates: dict
    rows: dict | None
    query_id_column: str | None

    @property
    def per_query(self) -> bool:
        return any(c.per_query for c in self.conds)

    @property
    def fields(self) -> list[str]:
        return sorted({c.field for c in self.conds})

    @property
    def query_columns(self) -> list[str]:
        return sorted({q for c in self.conds for q in c.query_columns()})


def _expand_env(text: str) -> str:
    """`${VAR}` / `${VAR:-default}` as nova-bf expands them (an empty variable counts as
    unset)."""
    def repl(m):
        name, sep, default = m.group(1).partition(":-")
        v = os.environ.get(name)
        if v:
            return v
        if sep:
            return default
        raise ValueError(f"environment variable {name!r} in the filter config is not set")
    return re.sub(r"\$\{([^}]+)\}", repl, text)


def _date_fields(raw) -> dict:
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {k: (v or "rfc3339") for k, v in raw.items()}
    return {k: "rfc3339" for k in raw}


def load_spec(config_path: str, search: str) -> Spec:
    """Search ``search`` of a nova-bf config file."""
    import yaml
    cfg = yaml.safe_load(_expand_env(open(config_path).read())) or {}
    found = [s for s in cfg.get("searches") or [] if s.get("name") == search]
    if len(found) != 1:
        raise ValueError(f"{config_path}: no single search named {search!r}")
    s = found[0]
    f = s.get("filter") or {}
    if set(f) - set(GROUPS):
        raise ValueError(f"search {search!r}: unknown filter groups {sorted(set(f) - set(GROUPS))}")
    cdates = _date_fields((cfg.get("corpus") or {}).get("date_fields"))
    conds = []
    for g in GROUPS:
        for raw in f.get(g) or ():
            raw = dict(raw)
            fld = raw.pop("field")
            if len(raw) != 1 or next(iter(raw)) not in KINDS:
                raise ValueError(f"search {search!r} {g}: condition on {fld!r} needs exactly one of {KINDS}")
            kind, val = next(iter(raw.items()))
            if kind == "match":
                val = tuple(val) if isinstance(val, (list, tuple)) else (val,)
                if not val:
                    raise ValueError(f"search {search!r}: `match: []` on {fld!r}")
            elif kind in ("range", "range_from_query"):
                if not val or set(val) - set(RANGE_OPS):
                    raise ValueError(f"search {search!r}: range on {fld!r} needs bounds in {RANGE_OPS}")
                val = tuple((op, val[op]) for op in RANGE_OPS if val.get(op) is not None)
                if kind == "range" and fld in cdates:
                    val = tuple((op, date_scalar(b, cdates[fld])) for op, b in val)
            elif kind == "match_text":
                if not tokenize(str(val)):
                    raise ValueError(f"search {search!r}: match_text {val!r} has no words")
                val = str(val)
            conds.append(Cond(g, fld, kind, val))
    return Spec(search, tuple(conds), cdates,
                _date_fields((cfg.get("queries") or {}).get("date_fields")), s.get("rows"),
                (cfg.get("queries") or {}).get("id_column"))


# ---------------------------------------------------------------------------------------------
# the queries
# ---------------------------------------------------------------------------------------------
def select_rows(qtable: pa.Table, rows: dict | None) -> np.ndarray | None:
    """Query-row indices kept by `rows: {column, isin}`, in file order (None: every row)."""
    if not rows:
        return None
    col = qtable.column(rows["column"])
    s = pc.cast(col, pa.string()) if not pa.types.is_string(col.type) else col
    s = s.fill_null("None")
    keep = pc.is_in(s, value_set=pa.array([str(v) for v in rows["isin"]], pa.string()))
    idx = np.flatnonzero(keep.to_numpy(zero_copy_only=False))
    if not len(idx):
        raise ValueError(f"rows selector {rows}: no query row matches")
    return idx


def _is_nan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


@dataclasses.dataclass
class Queries:
    """The selected queries' filter values, one hashable key per query and per-query condition
    (NEVER: the condition holds on no row for that query), and the queries grouped by their
    whole key."""
    n: int
    ids: list
    raw: dict               # query column -> python values of the selected queries
    keys: list              # per query: tuple over the spec's per-query conditions
    combos: dict            # key -> np.ndarray of query indices

    def combo_ids(self) -> tuple[list, np.ndarray]:
        order = list(self.combos)
        ids = np.empty(self.n, np.int64)
        for j, k in enumerate(order):
            ids[self.combos[k]] = j
        return order, ids


def _match_key(vals, date_fmt):
    """match_from_query value -> frozenset of values, or NEVER."""
    if vals is None or _is_nan(vals):
        return NEVER
    vals = list(vals) if isinstance(vals, (list, tuple)) else [vals]
    vals = [v for v in vals if v is not None and not _is_nan(v)]
    if date_fmt:
        vals = [date_scalar(v, date_fmt) for v in vals]
    return frozenset(vals) if vals else NEVER


def _range_key(bounds, date_fmts):
    """range_from_query bounds -> ((op, float), ...), or NEVER when one is null / NaN."""
    out = []
    for op, col, v in bounds:
        if v is None or _is_nan(v):
            return NEVER
        fmt = date_fmts.get(col)
        out.append((op, float(date_scalar(v, fmt) if fmt else v)))
    return tuple(out)


def load_queries(spec: Spec, qtable: pa.Table) -> Queries:
    """The query side of ``spec`` from the queries table (its `rows` selection applied)."""
    idx = select_rows(qtable, spec.rows)
    if idx is not None:
        qtable = qtable.take(pa.array(idx))
    n = qtable.num_rows
    idcol = spec.query_id_column if spec.query_id_column in qtable.column_names else None
    ids = qtable.column(idcol).to_pylist() if idcol else list(range(n))
    raw = {c: qtable.column(c).to_pylist() for c in spec.query_columns}
    pq_conds = [c for c in spec.conds if c.per_query]
    cols = []
    for c in pq_conds:
        if c.kind == "match_text_from_query":
            cols.append(phrase_tokens_many(raw[c.value]))
        elif c.kind == "match_from_query":
            fmt = spec.corpus_dates.get(c.field)
            if bool(fmt) != (c.value in spec.query_dates):
                raise ValueError(f"match_from_query {c.field!r} / {c.value!r}: a date on one side only")
            cols.append([_match_key(v, spec.query_dates.get(c.value)) for v in raw[c.value]])
        else:
            cols.append([_range_key([(op, col, raw[col][q]) for op, col in c.value], spec.query_dates)
                         for q in range(n)])
    keys = [tuple(col[q] for col in cols) for q in range(n)]
    combos: dict = {}
    for q, k in enumerate(keys):
        combos.setdefault(k, []).append(q)
    combos = {k: np.asarray(v, np.int64) for k, v in combos.items()}
    return Queries(n, ids, raw, keys, combos)


# ---------------------------------------------------------------------------------------------
# one corpus file
# ---------------------------------------------------------------------------------------------
def nbytes(n: int) -> int:
    return (n + 7) // 8


def pack(mask: np.ndarray) -> np.ndarray:
    return np.packbits(mask, bitorder="little")


def tail_valid(n: int) -> int:
    r = n & 7
    return 0xFF if r == 0 else (1 << r) - 1


@dataclasses.dataclass
class RefResult:
    """One file's masks, laid out as the DuckDB filter's FilterResult."""
    n_rows: int
    static: np.ndarray | None = None
    combo_ids: np.ndarray | None = None
    combo_masks: np.ndarray | None = None
    combo_keys: list | None = None
    stats: dict = dataclasses.field(default_factory=dict)

    @property
    def per_query(self) -> bool:
        return self.static is None


class _LRU:
    """Packed masks keyed by (condition, value), dropped oldest-first past a byte budget."""

    def __init__(self, max_bytes):
        self.d, self.bytes, self.max = collections.OrderedDict(), 0, max_bytes

    def get(self, k):
        v = self.d.get(k)
        if v is not None:
            self.d.move_to_end(k)
        return v

    def put(self, k, v):
        self.d[k] = v
        self.bytes += v.nbytes
        while self.bytes > self.max and len(self.d) > 1:
            _, old = self.d.popitem(last=False)
            self.bytes -= old.nbytes


class FileEval:
    """The reference's evaluation of one corpus file (a pyarrow table holding the filter
    fields). Column values, text indexes and condition masks are built on first use."""

    def __init__(self, spec: Spec, queries: Queries | None, table: pa.Table, threads=None,
                 cache_bytes=CACHE_BYTES):
        self.spec, self.q, self.table = spec, queries, table
        self.n = table.num_rows
        self.nb = nbytes(self.n)
        self.threads = threads or min(16, os.cpu_count() or 1)
        self.cache = _LRU(cache_bytes)
        self._cols: dict = {}
        self._index: dict = {}
        self.stats = collections.defaultdict(float)
        self.zero = np.zeros(self.nb, np.uint8)
        self.ones = np.full(self.nb, 0xFF, np.uint8)
        if self.nb:
            self.ones[-1] = tail_valid(self.n)

    # --- columns --------------------------------------------------------------------------
    def column(self, field):
        """(values as numpy, valid). Date fields: epoch microseconds; NaN counts as invalid."""
        if field not in self._cols:
            col = self.table.column(field).combine_chunks()
            if pa.types.is_dictionary(col.type):
                col = col.dictionary_decode()
            fmt = self.spec.corpus_dates.get(field)
            if fmt:
                v, ok = date_values(col, fmt)
            elif pa.types.is_floating(col.type):
                v = col.cast(pa.float64()).fill_null(np.nan).to_numpy(zero_copy_only=False)
                ok = ~np.isnan(v)
            elif pa.types.is_integer(col.type) or pa.types.is_boolean(col.type):
                ok = col.is_valid().to_numpy(zero_copy_only=False)
                v = col.fill_null(False if pa.types.is_boolean(col.type) else 0) \
                    .to_numpy(zero_copy_only=False)
            else:
                ok = col.is_valid().to_numpy(zero_copy_only=False)
                v = col
            self._cols[field] = (v, ok)
        return self._cols[field]

    # --- text -----------------------------------------------------------------------------
    def _words(self, field):
        """Every token any phrase on ``field`` asks for (static and per-query)."""
        words = set()
        for i, c in enumerate(self.spec.conds):
            if c.field != field or not c.text:
                continue
            if c.kind == "match_text":
                words |= set(tokenize(c.value))
            elif self.q is not None:
                j = self._pq_pos(i)
                for k in self.q.combos:
                    if k[j] is not NEVER:
                        words |= k[j]
        return sorted(words)

    def text_index(self, field):
        """{word: sorted int64 rows holding it} for the words the filter asks for on ``field``:
        the field tokenised once, in row batches on a thread pool."""
        if field in self._index:
            return self._index[field]
        t0 = time.perf_counter()
        words = self._words(field)
        col = self.table.column(field)
        word_set = pa.array(words, pa.large_string())

        def batch(start):
            ta = time.perf_counter()
            arr = col.slice(start, TEXT_BATCH_ROWS).combine_chunks()
            low, parent = tokenize_array(arr)
            tb = time.perf_counter()
            wid = pc.index_in(low, value_set=word_set)
            hit = wid.is_valid()
            w = pc.filter(wid, hit).to_numpy(zero_copy_only=False).astype(np.int64)
            r = parent[hit.to_numpy(zero_copy_only=False)] + start
            keys = np.unique(w * self.n + r)    # one entry per (word, row)
            return keys, tb - ta, time.perf_counter() - tb, len(low)
        starts = range(0, self.n, TEXT_BATCH_ROWS)
        with ThreadPoolExecutor(self.threads) as ex:
            out = list(ex.map(batch, starts)) if words else []
        keys = np.concatenate([o[0] for o in out]) if out else np.zeros(0, np.int64)
        self.stats["tokenise_cpu_s"] += sum(o[1] for o in out)
        self.stats["index_cpu_s"] += sum(o[2] for o in out)
        self.stats["tokens"] += sum(o[3] for o in out)
        keys.sort()    # by word, then row
        w = keys // max(self.n, 1)
        bounds = np.searchsorted(w, np.arange(len(words) + 1))
        idx = {word: keys[bounds[i]:bounds[i + 1]] - i * self.n for i, word in enumerate(words)}
        self._index[field] = idx
        self.stats["text_index_s"] += time.perf_counter() - t0
        return idx

    def phrase_mask(self, field, toks) -> np.ndarray:
        """Rows holding every token of the phrase (a set of tokens)."""
        idx = self.text_index(field)
        lists = sorted((idx.get(t, np.zeros(0, np.int64)) for t in toks), key=len)
        rows = lists[0]
        for other in lists[1:]:
            if not len(rows):
                break
            rows = np.intersect1d(rows, other, assume_unique=True)
        m = np.zeros(self.n, bool)
        m[rows] = True
        return pack(m)

    # --- one condition --------------------------------------------------------------------
    def _pq_pos(self, i):
        """Position of condition i among the spec's per-query conditions (its slot in a key)."""
        return sum(1 for c in self.spec.conds[:i] if c.per_query)

    def cond_mask(self, i, param=None) -> np.ndarray:
        """Packed rows where condition i holds (``param``: its per-query value)."""
        c = self.spec.conds[i]
        if param is NEVER:
            return self.zero
        key = (i, param)
        got = self.cache.get(key)
        if got is not None:
            return got
        if c.kind == "match_text":
            m = self.phrase_mask(c.field, frozenset(tokenize(c.value)))
        elif c.kind == "match_text_from_query":
            m = self.phrase_mask(c.field, param)
        else:
            m = pack(self._structured(c, param))
        self.cache.put(key, m)
        return m

    def _structured(self, c: Cond, param) -> np.ndarray:
        v, ok = self.column(c.field)
        if c.kind in ("match", "match_from_query"):
            vals = c.value if c.kind == "match" else tuple(param)
            if c.kind == "match" and c.field in self.spec.corpus_dates:
                vals = tuple(date_scalar(x, self.spec.corpus_dates[c.field]) for x in vals)
            vals = [x for x in vals if x is not None and not _is_nan(x)]
            if not vals:
                return np.zeros(self.n, bool)
            if isinstance(v, np.ndarray):
                if v.dtype == bool:
                    if not all(isinstance(x, bool) for x in vals):
                        raise ValueError(f"match on bool field {c.field!r} with {vals!r}")
                elif any(isinstance(x, (bool, str)) for x in vals):
                    raise ValueError(f"match on numeric field {c.field!r} with {vals!r}")
                elif np.issubdtype(v.dtype, np.integer):
                    # exact: a non-integral value equals no integer, and one outside the
                    # column type's range equals no row
                    lo, hi = np.iinfo(v.dtype).min, np.iinfo(v.dtype).max
                    vals = [int(x) for x in vals if not isinstance(x, float) or x.is_integer()]
                    vals = [x for x in vals if lo <= x <= hi]
                    if not vals:
                        return np.zeros(self.n, bool)
                return np.isin(v, np.asarray(vals, dtype=v.dtype)) & ok
            if not all(isinstance(x, str) for x in vals):
                raise ValueError(f"match on string field {c.field!r} with {vals!r}")
            hit = pc.is_in(v, value_set=pa.array(vals, v.type)).fill_null(False)
            return hit.to_numpy(zero_copy_only=False) & ok
        if not isinstance(v, np.ndarray):
            raise ValueError(f"range on non-numeric field {c.field!r}")
        m = ok.copy()
        if c.kind == "range" and np.issubdtype(v.dtype, np.integer):
            # an integer field against a float bound compares exactly: x >= b iff x >= ceil(b)
            for op, b in c.value:
                b = float(b)
                if math.isnan(b):
                    return np.zeros(self.n, bool)
                if math.isinf(b):
                    lower = op in ("gt", "gte")
                    if (b > 0) == lower:
                        return np.zeros(self.n, bool)
                    continue
                t = {"gte": math.ceil(b), "gt": math.floor(b) + 1,
                     "lte": math.floor(b), "lt": math.ceil(b) - 1}[op]
                lo, hi = np.iinfo(v.dtype).min, np.iinfo(v.dtype).max
                if op in ("gt", "gte"):
                    if t > hi:
                        return np.zeros(self.n, bool)
                    if t > lo:
                        m &= v >= v.dtype.type(t)
                else:
                    if t < lo:
                        return np.zeros(self.n, bool)
                    if t < hi:
                        m &= v <= v.dtype.type(t)
            return m
        f = v.astype(np.float64, copy=False)
        bounds = c.value if c.kind == "range" else param
        for op, b in bounds:
            b = float(b)
            m &= {"gt": np.greater, "gte": np.greater_equal, "lt": np.less,
                  "lte": np.less_equal}[op](f, b)
        return m

    # --- the whole filter -----------------------------------------------------------------
    def combine(self, key) -> np.ndarray:
        """The packed mask of one combination of per-query values (() for a static filter)."""
        params, j = [], 0
        for c in self.spec.conds:
            params.append(key[j] if c.per_query else None)
            j += c.per_query
        out = self.ones.copy()
        should = [i for i, c in enumerate(self.spec.conds) if c.group == "should"]
        for i, c in enumerate(self.spec.conds):
            if c.group == "must":
                out &= self.cond_mask(i, params[i])
                if not out.any():
                    return out
        if should:
            any_ = self.zero.copy()
            for i in should:
                any_ |= self.cond_mask(i, params[i])
            out &= any_
        for i, c in enumerate(self.spec.conds):
            if c.group == "must_not":
                out &= ~self.cond_mask(i, params[i]) & self.ones
        return out

    def iter_combos(self):
        """(combination index, key, query indices, packed mask) for each combination."""
        for j, (k, qs) in enumerate(self.q.combos.items()):
            t0 = time.perf_counter()
            m = self.combine(k)
            self.stats["masks_s"] += time.perf_counter() - t0
            yield j, k, qs, m

    def result(self) -> RefResult:
        t0 = time.perf_counter()
        if not self.spec.per_query:
            m = self.combine(())
            self.stats["masks_s"] += time.perf_counter() - t0
            return RefResult(self.n, static=m, stats=dict(self.stats))
        order, ids = self.q.combo_ids()
        masks = np.zeros((len(order), self.nb), np.uint8)
        for j, _, _, m in self.iter_combos():
            masks[j] = m
        return RefResult(self.n, combo_ids=ids, combo_masks=masks, combo_keys=order,
                         stats=dict(self.stats))


def evaluate(spec: Spec, queries: Queries | None, table: pa.Table, threads=None) -> RefResult:
    """The reference masks of one corpus file."""
    return FileEval(spec, queries if spec.per_query else None, table, threads).result()


# ---------------------------------------------------------------------------------------------
# comparing with the DuckDB filter's result
# ---------------------------------------------------------------------------------------------
def _bits(packed: np.ndarray, n: int) -> np.ndarray:
    return np.flatnonzero(np.unpackbits(packed, count=n, bitorder="little"))


def _example(fe: FileEval, q: int | None, row: int, duck_bit: int, ref_bit: int) -> dict:
    spec, out = fe.spec, {"row": int(row), "duckdb": int(duck_bit), "reference": int(ref_bit)}
    if q is not None:
        out["query"] = int(q)
    if q is not None and fe.q is not None:
        out["query_id"] = fe.q.ids[q]
        out["query_values"] = {c: fe.q.raw[c][q] for c in spec.query_columns}
    vals, toks = {}, {}
    risk = case_risk_chars()
    for fld in spec.fields:
        v = fe.table.column(fld)[row].as_py()
        if isinstance(v, str) and len(v) > 300:
            vals[fld] = v[:300] + f"... ({len(v)} chars)"
        else:
            vals[fld] = v
        if any(c.field == fld and c.text for c in spec.conds):
            row_toks = set(tokenize(v) or ())
            asked = set()
            for i, c in enumerate(spec.conds):
                if c.field != fld or not c.text:
                    continue
                p = frozenset(tokenize(c.value)) if c.kind == "match_text" else \
                    (fe.q.keys[q][fe._pq_pos(i)] if q is not None and fe.q is not None else NEVER)
                if p is not NEVER:
                    asked |= p
            toks[fld] = {"asked": sorted(asked), "row_has": sorted(asked & row_toks),
                         "case_risk_chars": sorted({ch for ch in (v or "") if ch in risk})}
    out["fields"] = vals
    if toks:
        out["tokens"] = toks
    return out


def compare_file(fe: FileEval, duck, max_examples=5) -> dict:
    """Compare the reference with one file's DuckDB FilterResult ``duck``: the number of
    differing (query, row) bits, padding bits set in DuckDB's masks, and examples."""
    n, nb = fe.n, fe.nb
    out = {"rows": n, "differing_bits": 0, "differing_queries": 0, "padding_bits": 0,
           "examples": [], "kind_mismatch": False}
    t0 = time.perf_counter()
    pad = 0xFF ^ tail_valid(n)
    if fe.spec.per_query != duck.per_query:
        out["kind_mismatch"] = True
    if nb and pad:   # bits past the last row must be 0: a bitmap engine reads the bytes as-is
        held = duck.combo_masks if duck.per_query else duck.static[None, :]
        out["padding_bits"] = int(np.unpackbits(held[:, -1] & pad).sum())
    if not fe.spec.per_query:
        ref = fe.combine(())
        fe.stats["masks_s"] += time.perf_counter() - t0
        if duck.per_query:   # compare every query's mask against the static one
            got = duck.combo_masks[duck.combo_ids]
        else:
            got = duck.static[None, :]
        x = got ^ ref[None, :]
        if nb:
            x[:, -1] &= tail_valid(n)
        out["differing_bits"] = int(np.unpackbits(x).sum())
        out["differing_queries"] = int(x.any(axis=1).sum()) if duck.per_query else int(x.any())
        for qi in np.flatnonzero(x.any(axis=1))[:max_examples]:
            r = int(_bits(x[qi], n)[0])
            q = int(qi) if duck.per_query else None
            out["examples"].append(_example(fe, q, r, (got[qi, r >> 3] >> (r & 7)) & 1,
                                            (ref[r >> 3] >> (r & 7)) & 1))
        out["compare_s"] = time.perf_counter() - t0 - fe.stats.get("masks_s", 0.0)
        return out
    duck_ids = duck.combo_ids if duck.per_query else None
    for _, _, qs, ref in fe.iter_combos():
        if duck_ids is None:
            pairs = {-1: qs}
        else:
            d = duck_ids[qs]
            pairs = {int(u): qs[d == u] for u in np.unique(d)}
        for u, sub in pairs.items():
            got = duck.static if u < 0 else duck.combo_masks[u]
            x = got ^ ref
            if nb:
                x[-1] &= tail_valid(n)
            if not x.any():
                continue
            rows = _bits(x, n)
            out["differing_bits"] += len(rows) * len(sub)
            out["differing_queries"] += len(sub)
            for q in sub:
                if len(out["examples"]) >= max_examples:
                    break
                r = int(rows[0])
                out["examples"].append(_example(fe, int(q), r, (got[r >> 3] >> (r & 7)) & 1,
                                                (ref[r >> 3] >> (r & 7)) & 1))
    out["compare_s"] = time.perf_counter() - t0 - fe.stats.get("masks_s", 0.0)
    return out


# ---------------------------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------------------------
def _filtered_searches(exp, only=None):
    out = []
    for s in exp.get("searches") or []:
        fname = s.get("filter_search") or s["name"]
        if only and only not in (s["name"], fname):
            continue
        out.append((s, fname))
    if only and not out:
        raise SystemExit(f"no search {only!r} in the experiment")
    return out


def compare_search(exp, search, fname, files, queries_path=None, corpus=None, threads=None,
                   max_examples=10, log=print) -> dict:
    """One search: the DuckDB masks as the checker builds them vs the reference, over the
    first ``files`` corpus files."""
    import pyarrow.parquet as pq
    import pyarrow.fs as pafs

    from bench.verify import load as L

    tm = collections.defaultdict(float)
    cfg = exp["filter"]["config"]
    spec = load_spec(cfg, fname)
    a = L.search_args(exp, search)
    if queries_path:
        a = dataclasses.replace(a, queries=queries_path)
    if corpus:
        a = dataclasses.replace(a, corpus=corpus)
    t = time.perf_counter()
    qs = None
    if spec.per_query:
        need = set(spec.query_columns) | ({spec.rows["column"]} if spec.rows else set())
        if spec.query_id_column:
            names = pq.ParquetFile(a.queries).schema_arrow.names
            if spec.query_id_column in names:
                need.add(spec.query_id_column)
        qs = load_queries(spec, pq.read_table(a.queries, columns=sorted(need)))
        n_q = qs.n
    elif spec.rows:
        n_q = len(select_rows(pq.read_table(a.queries, columns=[spec.rows["column"]]), spec.rows))
    else:
        n_q = pq.ParquetFile(a.queries).metadata.num_rows
    tm["queries_s"] = time.perf_counter() - t
    t = time.perf_counter()
    job, duck = L.filter_setup(exp, search, a, n_q)   # the checker's own filter (DuckDB)
    tm["duckdb_setup_s"] = time.perf_counter() - t
    fs, root = pafs.FileSystem.from_uri(a.corpus)
    paths = [i.path for i in L._corpus_files(fs, root, a.recursive)][:files]
    cols = sorted(set(job.fields) | set(spec.fields))
    doc = {"search": search["name"], "filter_search": fname, "per_query": spec.per_query,
           "queries": n_q, "files": len(paths), "rows": 0, "differing_bits": 0,
           "differing_queries": 0, "padding_bits": 0, "kind_mismatch": False,
           "ref_combos": len(qs.combos) if qs else 1, "examples": [], "per_file": []}
    for p in paths:
        t = time.perf_counter()
        table = pq.read_table(p, columns=cols, filesystem=fs)
        tm["read_s"] += time.perf_counter() - t
        t = time.perf_counter()
        dres = duck.evaluate(table.select(job.fields))
        tm["duckdb_s"] += time.perf_counter() - t
        fe = FileEval(spec, qs, table, threads)
        t = time.perf_counter()
        r = compare_file(fe, dres, max_examples)
        wall = time.perf_counter() - t
        tm["ref_tokenise_cpu_s"] += fe.stats.get("tokenise_cpu_s", 0.0)
        tm["ref_index_cpu_s"] += fe.stats.get("index_cpu_s", 0.0)
        tm["ref_text_index_s"] += fe.stats.get("text_index_s", 0.0)
        tm["ref_masks_s"] += fe.stats.get("masks_s", 0.0) - fe.stats.get("text_index_s", 0.0)
        tm["ref_and_compare_s"] += wall
        doc["rows"] += r["rows"]
        for k in ("differing_bits", "differing_queries", "padding_bits"):
            doc[k] += r[k]
        doc["kind_mismatch"] |= r["kind_mismatch"]
        for e in r["examples"]:
            if len(doc["examples"]) < max_examples:
                doc["examples"].append(dict(e, file=os.path.basename(p)))
        doc["per_file"].append({"file": os.path.basename(p), "rows": r["rows"],
                                "differing_bits": r["differing_bits"],
                                "duckdb_combos": 1 if not dres.per_query else len(dres.combo_masks)})
        log(f"  {search['name']}: {os.path.basename(p)} rows={r['rows']} "
            f"differing_bits={r['differing_bits']} ({wall:.1f} s)")
    doc["timings"] = {k: round(v, 3) for k, v in tm.items()}
    doc["ok"] = not (doc["differing_bits"] or doc["padding_bits"] or doc["kind_mismatch"])
    return doc


def cmd_compare(argv) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.verify.filter_ref compare",
                                 description="the DuckDB filter masks vs the independent "
                                             "reference, bit for bit; exit 1 on any difference")
    ap.add_argument("experiment", help="a filtered experiment YAML")
    ap.add_argument("--files", type=int, default=None,
                    help="the first N corpus files by sorted path (default: subset.files)")
    ap.add_argument("--search", default=None, help="only this search (default: every one)")
    ap.add_argument("--queries", default=None, help="queries parquet (default: the experiment's)")
    ap.add_argument("--corpus", default=None, help="corpus root (default: the experiment's)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--examples", type=int, default=10)
    ap.add_argument("--out", default=None, help="also write the report as JSON here")
    args = ap.parse_args(argv)
    from bench import experiment as E
    exp = E.load(args.experiment)
    if exp.get("modality") != "filtered":
        raise SystemExit(f"{args.experiment}: not a filtered experiment")
    files = args.files or (exp.get("subset") or {}).get("files")
    if not files:
        raise SystemExit("--files N is required when the experiment sets no subset.files")
    from bench import leg
    docs = []
    with tempfile.TemporaryDirectory() as tmp:
        # the filter config as the legs read it: the ${NOVABF_*} variables a nova-bf leg sets
        # filled in (this process has no leg environment)
        exp = dict(exp, filter=dict(exp["filter"], config=leg.filter_config_path(exp, tmp)))
        for search, fname in _filtered_searches(exp, args.search):
            print(f"{search['name']}: comparing over {files} file(s)", file=sys.stderr,
                  flush=True)
            docs.append(compare_search(exp, search, fname, int(files), args.queries, args.corpus,
                                       args.threads, args.examples,
                                       log=lambda m: print(m, file=sys.stderr, flush=True)))
    report = {"experiment": exp.get("name"), "files": int(files), "searches": docs,
              "ok": all(d["ok"] for d in docs)}
    text = json.dumps(report, indent=1, default=str, ensure_ascii=False)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text)
    for d in docs:
        print(f"{d['search']}: queries={d['queries']} files={d['files']} rows={d['rows']} "
              f"differing_bits={d['differing_bits']} padding_bits={d['padding_bits']} "
              f"{'OK' if d['ok'] else 'DIFFERENT'}", file=sys.stderr)
    return 0 if report["ok"] else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] != ["compare"]:
        print("usage: python -m bench.verify.filter_ref compare EXPERIMENT_YAML [--files N] "
              "[--search NAME]", file=sys.stderr)
        return 2
    return cmd_compare(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
