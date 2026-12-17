"""A per-query match leaf on a string column, encoded by Arrow.

`compute._corpus_leaf_array` turns a `match_from_query` leaf's corpus column
into int64 vocabulary codes (-1 for a null or a value no query uses). For
string columns that is now done by `compute._encode_strings_arrow` with
Arrow's `index_in`; `_reference_codes` below is the NumPy path it replaced,
kept here verbatim so the two can be compared on any column.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

from nova_bf import compute as C
from nova_bf import filters as filters_mod
from nova_bf.config import FilterCondition

COND = FilterCondition(field="c", match_from_query="q")

# ASCII, accents, CJK, an astral-plane emoji, NULs (inside and trailing),
# whitespace, and values that differ only in a trailing character.
ALPHABET = ["a", "b", "A", "é", "é", "漢", "😀", "\x00", " ", "-", "Z"]
SPECIAL = ["", "a", "a ", "a\x00", "\x00", "é", "é", "CC-MAIN-2013-20",
           "CC-MAIN-2013-2", "😀", "漢字"]


def _reference_codes(vocab, column):
    """The NumPy path `_corpus_leaf_array` took for every match leaf before."""
    col = filters_mod._decode_dictionary(column)
    nulls = col.is_null().to_numpy(zero_copy_only=False) if col.null_count else None
    vals = filters_mod.corpus_values(col)
    codes = C._encode_against_vocab(vocab, vals)
    if nulls is not None:
        codes[nulls] = -1
    return codes


def _vocab_from_queries(qlist):
    """The vocabulary `_build_gpu_leaf_state` builds for a scalar leaf."""
    qvals = C._to_query_array(qlist)
    not_null = C._not_null_mask(qvals)
    if not not_null.any():
        return np.empty(0, dtype=qvals.dtype)
    return np.unique(qvals[not_null])


def _random_strings(rng, n, null_frac=0.1):
    out = []
    for _ in range(n):
        r = rng.random()
        if r < null_frac:
            out.append(None)
        elif r < null_frac + 0.3:
            out.append(SPECIAL[rng.integers(len(SPECIAL))])
        else:
            ln = int(rng.integers(0, 4))
            out.append("".join(ALPHABET[i] for i in rng.integers(0, len(ALPHABET), ln)))
    return out


def _layouts(values, rng):
    """The same values as string / large_string / dictionary / chunked
    (with an empty chunk) / sliced columns."""
    s = pa.array(values, pa.string())
    yield "string", pa.chunked_array([s])
    yield "large_string", pa.chunked_array([pa.array(values, pa.large_string())])
    yield "dict", pa.chunked_array([s.dictionary_encode()])
    yield "dict_large_int8", pa.chunked_array(
        [pa.array(values, pa.large_string()).dictionary_encode().cast(
            pa.dictionary(pa.int8(), pa.large_string()))]
        if len(set(values)) < 120 else [pa.array(values, pa.large_string())])
    if len(values) > 2:
        cut = int(rng.integers(1, len(values)))
        yield "chunked", pa.chunked_array(
            [s.slice(0, cut), pa.array([], pa.string()), s.slice(cut)])
        padded = pa.array(["pad"] + values + ["pad"], pa.string())
        yield "sliced", pa.chunked_array([padded.slice(1, len(values))])
    yield "plain_array", s


def _check(vocab, column):
    want = _reference_codes(vocab, column)
    table = pa.table({"c": column})
    got = C._corpus_leaf_array(COND, table, vocab)
    assert got.dtype == np.int64 and want.dtype == np.int64
    assert np.array_equal(got, want), (vocab, column, got, want)
    # the Arrow path was the one that ran
    col = filters_mod._decode_dictionary(table["c"])
    assert C._encode_strings_arrow(vocab, col) is not None


@pytest.mark.parametrize("seed", range(40))
def test_random_columns_match_the_numpy_path(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 300))
    values = _random_strings(rng, n, null_frac=float(rng.choice([0.0, 0.1, 0.5])))
    # queries: a mix of values present in the corpus and absent ones, with
    # a null query value in some seeds (object vocabulary) and none in others
    present = [v for v in values if v is not None]
    q = list(rng.choice(present, size=min(len(present), 8))) if present else []
    q = [str(v) for v in q] + _random_strings(rng, 6, null_frac=0.0)
    if seed % 3 == 0:
        q.append(None)
    vocab = _vocab_from_queries(q)
    for _name, column in _layouts(values, rng):
        _check(vocab, column)


@pytest.mark.parametrize("qlist", [
    SPECIAL,
    SPECIAL + [None],                        # object vocabulary
    ["a\x00"],                               # NumPy drops the trailing NUL
    ["a\x00", None],                         # an object vocabulary keeps it
    ["é"], ["é"], ["", None],
    [None],                                  # empty vocabulary
    [],
])
def test_edge_vocabularies(qlist):
    values = SPECIAL + [None, None] + SPECIAL[::-1]
    vocab = _vocab_from_queries(qlist)
    for _name, column in _layouts(values, np.random.default_rng(0)):
        _check(vocab, column)


def test_all_null_and_empty_columns():
    vocab = _vocab_from_queries(["a", "b"])
    _check(vocab, pa.chunked_array([pa.array([None, None, None], pa.string())]))
    _check(vocab, pa.chunked_array([], pa.string()))
    _check(vocab, pa.chunked_array([pa.array([], pa.large_string())]))
    # a dictionary whose VALUES hold a null, referenced by a row
    d = pa.DictionaryArray.from_arrays(pa.array([0, 1, 2, 1, None], pa.int32()),
                                       pa.array(["a", None, "zz"]))
    _check(vocab, pa.chunked_array([d]))


def test_vocab_positions_are_used():
    """Codes are positions in the sorted vocabulary, not in corpus order."""
    vocab = _vocab_from_queries(["c", "a", "b"])
    got = C._corpus_leaf_array(COND, pa.table({"c": ["b", "x", None, "a", "c"]}), vocab)
    assert got.tolist() == [1, -1, -1, 0, 2]


@pytest.mark.parametrize("column, vocab", [
    (pa.array([1, 2, None], pa.int64()), np.array([1, 2])),           # int column
    (pa.array(["a", "b"]), np.array([1, 2])),                         # numeric vocab
    (pa.array(["a", "b"]), np.array(["a", 1], dtype=object)),         # mixed object vocab
    (pa.array([b"a", b"b"], pa.binary()), np.array(["a"])),           # binary column
])
def test_other_types_take_the_numpy_path(column, vocab):
    col = filters_mod._decode_dictionary(pa.chunked_array([column]))
    assert C._encode_strings_arrow(vocab, col) is None


def test_integer_leaf_is_unchanged():
    vocab = np.array([3, 7, 9], dtype=np.int64)
    column = pa.chunked_array([pa.array([7, None, 3, 4, 9], pa.int64())])
    got = C._corpus_leaf_array(COND, pa.table({"c": column}), vocab)
    assert got.tolist() == [1, -1, 0, -1, 2]
    assert np.array_equal(got, _reference_codes(vocab, column))
