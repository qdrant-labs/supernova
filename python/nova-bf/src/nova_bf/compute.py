"""Compute exact per-query top-K results over streamed corpus data.

Each worker streams its assigned corpus files, scores GPU-memory-bounded
batches, and maintains a running top-K. Candidates are tracked by file
and row indices; corpus IDs are resolved only for final winners.

A run can execute multiple dense, sparse, multi-vector, filtered, and
unfiltered SearchSpecs. Compatible searches share corpus decoding, GPU
data, and score computations while maintaining independent rankings.

Dense dot, cosine, and Euclidean searches can share a Q @ C^T product.
Sparse dot and cosine searches can similarly share their sparse product.

Uniform filters remove rows before scoring when no unfiltered search
needs them. Compatible filtered searches score the union of matching rows
and select their own subsets.

Per-query filters mask scores before top-K selection. FilterPlan combines
precomputed text bitmaps, static row masks, and structured predicates on
the GPU for each slice.

SearchSpec.rows selects each search's queries from the shared query set.
"""

from __future__ import annotations

import atexit
import logging
import operator
import os
import re
import time

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from queue import Empty, Queue
import threading
from threading import Event, Lock, Semaphore, Thread

import numpy as np

from tqdm import tqdm

from nova_bf import filters as filters_mod
from nova_bf import manifest as run_manifest
from nova_bf import mv_fp16
from nova_bf import profiling
from nova_bf import thresholds as _thresholds
from nova_bf import pq_mask, text_bits_triton, topk_triton
from nova_bf import twopass
from nova_bf import file_skip
from nova_bf import file_stats
from nova_bf.config import BruteForceConfig, Filter, FilterCondition, SearchSpec
from nova_bf.filters import (
    TextPart,
    FilterPlan,
    PackedRowMask,
    _condition_mask,
    _match_any_membership,
    _static_first,
    evaluate,
    prepare_text_queries,
)
from nova_bf.dates import convert_table_date_columns, normalize_date_fields
from nova_bf.ids import make_point_id, point_ids_array
from nova_bf.io import (
    ParquetFile, Store, configure_rust_fetch, dense_to_2d, multivector_to_ragged, rust_fetch_dense_enabled,
    rust_fetch_columns_enabled, rust_fetch_decode_stats, rust_fetch_fetch_stats,
    rust_fetch_settings,
    rust_fetch_sparse_enabled, rust_fetch_multivector_enabled, rust_fetch_overlap_enabled, rust_fetch_overlap_setting,
    Background, FileDownloads,
    READ_AHEAD_AUTO_MAX_COLUMN_BYTES, columns_compressed_bytes, native_landed,
    sparse_to_coo_parts, check_finite,
)
from nova_bf.results import (
    build_result_table,
    config_identity,
    partial_dir,
    provenance,
    result_name,
    run_identity,
    vector_dtype,
    warn_if_short,
)
from nova_bf.timing_hooks import NO_HOOKS
from nova_bf.tiebreak import (
    MAX_ROWS_PER_WORKER,
    NEUTRAL_KEY,
    SENTINEL_KEY,
    _is_oom,
    build_ordinals,
    id_order_scalar,
    id_order_array,
    live_rows,
    pack,
    pack_topk,
    sentinel_key,
    unpack_score,
)

logger = logging.getLogger(__name__)

# How many id columns the `tiebreak="id"` startup pass fetches at once.
ID_PASS_WORKERS = max(1, int(os.environ.get("NOVA_BF_ID_PASS_WORKERS", "32")))

# Whether that pass fetches its id column with ranged-GET (whole-file download)
# instead of parquet column projection. OFF by default.
ID_PASS_RANGED_GET = os.environ.get(
    "NOVA_BF_ID_PASS_RANGED_GET", "0"
).strip().lower() in ("1", "true", "yes", "on")

PREFETCH_QUEUE_SIZE = 4
# Limit how many top-K entries are decoded/sorted at once to bound peak GPU
# memory during final result decoding (~384 MiB of temporary storage).
DECODE_CHUNK_SLOTS = 1 << 24
# Maximum rows per corpus file; used to keep encoded row IDs collision-free.
MAX_ROWS_PER_FILE = 100_000_000

# Fraction of FREE CUDA memory a multivector batch's whole token matrix may
# occupy for the batch to be transferred to the device ONCE and sliced as
# zero-copy views (see _process_batch_group), instead of one H2D per slice.
# Conservative: the per-slice score matrix P (bounded by multivector_budget_mib),
# metric copies, and the running top-k state share the same pool.
_MV_RESIDENT_FREE_FRACTION = 0.5


def filter_corpus_files(
    files: list[ParquetFile], include: str | None, exclude: str | None
) -> list[ParquetFile]:
    """Keep only corpus files whose path matches `include` (if set) and does not
    match `exclude` (if set) — both are `re.search`-ed against the full path.
    `path` globs recursively, so this is how you skip unintended siblings (a
    `prepared/` folder, a staging dir) that share the prefix."""
    kept = files
    if include is not None:
        rx = re.compile(include)
        kept = [f for f in kept if rx.search(f.read_path)]
    if exclude is not None:
        rx = re.compile(exclude)
        kept = [f for f in kept if not rx.search(f.read_path)]
    dropped = len(files) - len(kept)
    if dropped:
        logger.info(
            "corpus filter: kept %d of %d files (dropped %d via include/exclude)",
            len(kept), len(files), dropped,
        )
    if files and not kept:
        logger.warning("corpus include/exclude removed ALL %d files — check the patterns", len(files))
    return kept


def _next_in_order(want_gidx: int, pending: dict[int, tuple], fetch) -> tuple:
    """Returns the `(gidx, ...)` item for `want_gidx`, buffering (in
    `pending`) any item `fetch()` delivers out of turn until it's needed.
    `fetch()` returns the next available item in ARRIVAL order, which may
    not be `want_gidx`'s turn yet — used so items produced by an unordered
    pool of worker threads can still be consumed in a fixed, deterministic
    order. `run_compute`'s consumer loop uses this to fold corpus files into
    the running top-K merge in ascending `gidx` order regardless of which
    reader thread's file arrives first — the merge is commutative in the
    SCORES it produces, but not in which of several EXACTLY tied candidates
    a run picks, so without this, that pick varied nondeterministically run
    to run for the identical corpus and queries."""
    if want_gidx in pending:
        return pending.pop(want_gidx)
    while True:
        item = fetch()
        if item[0] == want_gidx:
            return item
        pending[item[0]] = item


def _resolve_rank(num_jobs: int | None, job_rank: int | None) -> int | None:
    if num_jobs is None:
        return None
    if job_rank is None:
        env = os.environ.get("SKYPILOT_JOB_RANK")
        if env is None:
            raise ValueError(
                "job_rank must be provided (or SKYPILOT_JOB_RANK set) when num_jobs is set"
            )
        job_rank = int(env)
    if not 0 <= job_rank < num_jobs:
        raise ValueError(f"job_rank must be in [0, {num_jobs - 1}], got {job_rank}")
    return job_rank


# Messages of a device fault raised as a plain RuntimeError (torch before
# `torch.AcceleratorError` existed, ~2.8; torch is unpinned).
_DEVICE_FAULT_MARKERS = ("device-side assert", "illegal memory access",
                         "illegal instruction", "misaligned address",
                         "unspecified launch failure", "Triton Error [CUDA]",
                         "cuDNN error", "CUDNN_STATUS_EXECUTION_FAILED")
# Allocation failures are recoverable (the degrade case) whatever type they
# arrive as: on torch >= 2.8 a failed cudaMalloc / pinned-host allocation
# outside the caching allocator is a `torch.AcceleratorError` too.
_ALLOC_FAILURE_MARKERS = ("out of memory", "alloc_failed")


# Longest the end of a scan waits for a background threshold snapshot
# (`thresholds.SnapshotPublisher`) still in flight.
_THR_SNAPSHOT_DRAIN_S = 60.0
# Rows per chunk when building threshold snapshots and own top-m lists.
_THR_CHUNK_ROWS = 8192
# Background snapshot failures in a row after which the rest of the run
# publishes on the scan thread.
_THR_ASYNC_MAX_FAILURES = 3


def _snapshot_in_background(device) -> bool:
    """Whether threshold snapshots are copied off the scan thread: on CUDA,
    where the device-to-host copy would otherwise stall the scan. On CPU
    there is no copy to hide, so the publish stays on the scan thread."""
    return str(device).startswith("cuda")


def _is_device_fault(exc: BaseException) -> bool:
    """A sticky CUDA/device fault (`torch.AcceleratorError`, or a plain
    RuntimeError saying "CUDA error: ..." / naming a device fault on an
    older torch) -- never `torch.OutOfMemoryError`, which subclasses
    RuntimeError but is a recoverable allocation failure."""
    import torch

    oom = getattr(torch, "OutOfMemoryError", None)
    if oom is not None and isinstance(exc, oom):
        return False
    msg = str(exc)
    # Before the AcceleratorError check: an allocation failure raised as one
    # is still recoverable.
    if any(m in msg.lower() for m in _ALLOC_FAILURE_MARKERS):
        return False
    accel = getattr(torch, "AcceleratorError", None)
    if accel is not None and isinstance(exc, accel):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    return msg.lstrip().startswith("CUDA error") or any(m in msg for m in _DEVICE_FAULT_MARKERS)


def _to_query_array(values: list) -> np.ndarray:
    """A per-query filter column's values -> a numpy array. Plain scalars
    (equality/range/text values) get numpy's own dtype inference (float64
    for numbers, object/unicode for strings) so `filters.py`'s broadcast
    comparisons work natively. A per-query MatchAny column (each row a
    list of acceptable values) instead gets an explicit `dtype=object`
    array with each list assigned as one element — `np.array([[...], [...]])`
    would otherwise try to interpret same-length inner lists as a 2D array,
    which is never what a per-query list-of-alternatives means.

    Scans every value (not just the first) to decide which encoding applies:
    a MatchAny column can legitimately have `None` (that query matches
    nothing, same as a null scalar) for some query and a real list for
    another, and checking only `values[0]` would
    misclassify the whole column whenever THAT one row happens to be null —
    `np.array([None, [...], [...]])` raises `ValueError` (inhomogeneous
    shape) rather than producing the object array `filters.py` expects."""
    if any(isinstance(v, (list, tuple)) for v in values):
        arr = np.empty(len(values), dtype=object)
        arr[:] = values
        return arr
    return np.array(values)


def _query_meta_pydict(table, cols: list[str], vector_col: str) -> dict[str, list]:
    """Convert query metadata to Python without materializing the vector column.

    Vectors are decoded separately from Arrow buffers; converting them through
    `to_pydict()` would unnecessarily box every scalar as a Python object.
    """
    return table.select([c for c in cols if c != vector_col]).to_pydict()


def load_queries(
    store: Store, qcfg, filter_cols: list[str] = (), rows: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str], dict[str, list], dict[str, np.ndarray]]:
    """`rows` (sorted file-row indices, see `SearchSpec.rows`) restricts the
    returned MATRIX to those queries. ids/payload/filter_vals stay FULL length
    either way, and per-query filter masks are built over each FILTER's row union"""
    cols = [qcfg.dense_column]
    if qcfg.id_column:
        cols.append(qcfg.id_column)
    cols += [c for c in qcfg.payload_fields if c not in cols]
    cols += [c for c in filter_cols if c not in cols]

    embs: list[np.ndarray] = []
    ids: list[str] = []
    payload: dict[str, list] = {c: [] for c in qcfg.payload_fields}
    filter_vals: dict[str, list] = {c: [] for c in filter_cols}
    q_date_fmts = normalize_date_fields(qcfg.date_fields)
    for f in store.list_parquets():
        table = store.read_columns(f.read_path, cols)
        d = _query_meta_pydict(table, cols, qcfg.dense_column)

        # Convert declared date fields only for query/filter evaluation; payload
        # values in `d` retain their original representation.
        conv = convert_table_date_columns(table, q_date_fmts)
            
        # Queries are kept float32 for scoring/packing, regardless of storage dtype.
        embs.append(dense_to_2d(conv[qcfg.dense_column]).astype(np.float32, copy=False))
        check_finite(embs[-1], f"queries file {f.key}", qcfg.dense_column)
        n = len(conv)
        if qcfg.id_column:
            ids += [str(x) for x in d[qcfg.id_column]]
        else:
            ids += [make_point_id(f.key, r) for r in range(n)]
        for c in qcfg.payload_fields:
            payload[c] += d[c]
        for c in filter_cols:
            filter_vals[c] += conv[c].to_pylist()
    Q = np.concatenate(embs, axis=0) if embs else np.zeros((0, 0), np.float32)
    if rows is not None:
        Q = Q[rows]
    return Q, ids, payload, {c: _to_query_array(v) for c, v in filter_vals.items()}


def _build_query_vocab(indices: np.ndarray) -> np.ndarray:
    """Sorted distinct token ids used by the query set. A corpus token id
    absent from this vocab can never match any query's nonzero support, so
    dropping it later (see `_vocab_lookup`) is exact, not lossy.

    Deliberately NOT a dense `remap[token_id] -> compact_col` array: real
    hashed sparse schemes (e.g. fastembed's BM25) scatter token ids across the
    full uint32 range, so a dense array sized by `max(token_id)` can demand
    tens of GB for a handful of distinct tokens. `_vocab_lookup` does the same
    mapping via `np.searchsorted` against this sorted array instead."""
    return np.unique(indices)


# LUT values are vocabulary positions, so int32 is sufficient and preserves -1 
# as the missing sentinel. This halves both the LUT and `_vocab_lookup` results; 
# int64 callers widen on assignment without a separate intermediate.
_VOCAB_LUT_DTYPE = np.int32
_VOCAB_LUT_ITEMSIZE = 4

# Maximum size of ONE `_vocab_lookup` id-indexed LUT. Its size depends on the
# largest id, not vocabulary length, so sparse/hashed id spaces can be huge.
# Past this a table stops being worth building at all and binary search wins.
_VOCAB_LUT_MAX_BYTES = 256 << 20

# Total that `run_compute` will spend PREBUILDING per-query filter vocabulary
# tables (see `gpu_vocab_luts`) before falling back to per-file table building.
_VOCAB_LUT_PREBUILD_BYTES = 256 << 20


def _vocab_lut_nbytes(vocab: np.ndarray) -> int:
    """Return the bytes needed for a vocab LUT, or 0 if a LUT is unsupported.
    """
    if len(vocab) == 0 or not np.issubdtype(vocab.dtype, np.integer):
        return 0
    if int(vocab[0]) < 0:  # sorted ascending, so this is the smallest
        return 0
    return (int(vocab[-1]) + 2) * _VOCAB_LUT_ITEMSIZE


def _lut_vocab_ok(vocab: np.ndarray) -> bool:
    """The vocabulary half of `_lut_applies` — depends only on `vocab`, so it
    is what `_build_vocab_lut` can decide once for a whole run."""
    n = _vocab_lut_nbytes(vocab)
    return 0 < n <= _VOCAB_LUT_MAX_BYTES


def _lut_ids_ok(ids: np.ndarray) -> bool:
    """The ids half of `_lut_applies` — must be re-checked per call, since a
    prebuilt LUT says nothing about the ids it will be indexed with."""
    if not np.issubdtype(ids.dtype, np.integer):
        return False
    return (np.issubdtype(ids.dtype, np.unsignedinteger)
            or len(ids) == 0
            or int(ids.min()) >= 0)


def _lut_applies(vocab: np.ndarray, ids: np.ndarray) -> bool:
    """Whether an id-indexed LUT is valid and within budget.

    Requires integer, non-negative ids and a bounded maximum vocabulary id.
    """
    return _lut_vocab_ok(vocab) and _lut_ids_ok(ids)


class _VocabLut:
    """An id-indexed LUT bound to the vocabulary it was built from.

    Storing the vocabulary allows exact compatibility checks; table size alone
    cannot detect different vocabularies with the same maximum token ID.
    """

    __slots__ = ("table", "vocab")

    def __init__(self, table: np.ndarray, vocab: np.ndarray):
        self.table = table
        self.vocab = vocab

    @property
    def nbytes(self) -> int:
        """The table's footprint — what the LUT budget is accounted in."""
        return self.table.nbytes


def _lut_table_for(lut: "_VocabLut", vocab: np.ndarray) -> np.ndarray:
    """`lut`'s table, after proving it was built for `vocab`.

    Identity first: one `_VocabLut` is built per vocabulary per run and both are
    carried in the same dict, so the common path is a pointer comparison. A
    different object falls back to a full content compare — exact, and reached
    only if a caller rebuilt an equal vocabulary, which production does not do.
    """
    if lut.vocab is vocab:
        return lut.table
    # `np.array_equal` compares shape before contents, so it needs no length
    # pre-check of its own.
    if np.array_equal(lut.vocab, vocab):
        return lut.table
    raise ValueError(
        f"vocab LUT was built for a different vocabulary: "
        f"{len(lut.vocab)} entries ending at "
        f"{lut.vocab[-1] if len(lut.vocab) else '-'} versus {len(vocab)} "
        f"ending at {vocab[-1] if len(vocab) else '-'}. Using it would remap "
        f"every token to the wrong column."
    )


def _build_vocab_lut(vocab: np.ndarray) -> "_VocabLut | None":
    """Build the id-indexed LUT for `vocab`, or return `None` when unsupported.

    The LUT is run-wide and reused by `_vocab_lookup`; rebuilding it per corpus
    file can otherwise add substantial allocation and initialization overhead.

    Returns a `_VocabLut`, not a bare array: see that class for why the table
    and its vocabulary must not be separable.
    """
    if len(vocab) == 0 or not _lut_vocab_ok(vocab):
        return None
    top = int(vocab[-1])
    # Final slot maps ids above the vocabulary to -1.
    lut = np.full(top + 2, -1, dtype=_VOCAB_LUT_DTYPE)
    lut[vocab] = np.arange(len(vocab), dtype=_VOCAB_LUT_DTYPE)
    return _VocabLut(lut, vocab)


def _vocab_lookup(vocab: np.ndarray, ids: np.ndarray, lut=None) -> np.ndarray:
    """Map `ids` to positions in sorted `vocab`, or -1 if absent.

    Uses a direct lookup table for suitable non-negative integer ids and
    `searchsorted` otherwise. The LUT path is much faster for large sparse
    remaps; the search path also supports strings and other id types.

    `lut` is an optional prebuilt `_VocabLut` from `_build_vocab_lut(vocab)`.
    Passing one skips the per-call build; omitting it keeps the original
    behaviour. A LUT built for a different vocabulary RAISES — see
    `_lut_table_for`.
    """
    if len(vocab) == 0:
        return np.full(len(ids), -1, dtype=_VOCAB_LUT_DTYPE)

    # A LUT built for another vocabulary would silently mis-map token IDs.
    table = None if lut is None else _lut_table_for(lut, vocab)
    if _lut_ids_ok(ids) and (table is not None or _lut_vocab_ok(vocab)):
        if table is None:
            table = _build_vocab_lut(vocab).table

        # Clip oversized IDs to the LUT's final -1 sentinel without an nnz-sized
        # temporary; negative IDs are excluded by `_lut_ids_ok`.
        return np.take(table, ids, mode="clip")

    pos = np.minimum(np.searchsorted(vocab, ids), len(vocab) - 1)
    return np.where(vocab[pos] == ids, pos, -1).astype(_VOCAB_LUT_DTYPE)


# Chunk CSR reductions on row boundaries to bound nnz-sized widened temporaries
# (int64 counts / float64 squares). Rows are never split, so reduction order
# and results remain unchanged.
_CSR_CHUNK_NNZ = 4 << 20


def _csr_row_chunks(row_offsets: np.ndarray):
    """Yield `(r0, r1, lo, hi)` row/nonzero bounds covering the whole CSR, each
    holding at most `_CSR_CHUNK_NNZ` nonzeros (except a single row that is
    itself bigger, which is never split)."""
    n_rows = len(row_offsets) - 1
    r = 0
    while r < n_rows:
        lo = int(row_offsets[r])
        r2 = int(np.searchsorted(row_offsets, lo + _CSR_CHUNK_NNZ, side="right")) - 1
        r2 = min(n_rows, max(r + 1, r2))
        yield r, r2, lo, int(row_offsets[r2])
        r = r2


def _csr_segment_reduce(row_offsets: np.ndarray, widen, out: np.ndarray) -> None:
    """Sum widened nonzeros per CSR row in bounded row-aligned chunks.

    Empty rows are excluded from `reduceat` because repeated offsets do not
    represent empty segments; they are filled with zero explicitly.
    """
    lengths = np.diff(row_offsets)
    for r0, r1, lo, hi in _csr_row_chunks(row_offsets):
        out[r0:r1] = 0
        if hi <= lo:
            continue
        block = widen(lo, hi)
        nz = np.flatnonzero(lengths[r0:r1])
        if len(nz) == 0:
            continue
        starts = (row_offsets[r0:r1][nz] - lo).astype(np.intp, copy=False)
        out[r0 + nz] = np.add.reduceat(block, starts)


def _csr_row_counts(row_offsets: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Per-row count of `True` in the nonzero-aligned mask `keep`."""
    out = np.empty(len(row_offsets) - 1, dtype=np.int64)
    _csr_segment_reduce(row_offsets, lambda lo, hi: keep[lo:hi].astype(np.int64), out)
    return out


def _csr_rows_sorted_unique(row_offsets: np.ndarray, indices: np.ndarray) -> bool:
    """Whether column indices are strictly increasing within every CSR row.

    Compare adjacent indices globally, then ignore comparisons that cross row
    boundaries. Strict increase also rejects duplicate columns within a row.
    """
    nnz = len(indices)
    if nnz <= 1:
        return True
    step = indices[1:] > indices[:-1]
    starts = row_offsets[1:-1]                      # interior row starts
    starts = starts[(starts >= 1) & (starts < nnz)]
    step[starts.astype(np.intp) - 1] = True
    return bool(step.all())


def _coalesce_by_row_col(
    row_ids: np.ndarray, col_ids: np.ndarray, values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge duplicate (row, col) pairs by SUMMING their values, returning
    arrays sorted by row then col with every (row, col) pair appearing at
    most once.

    A repeated sparse index within one row (e.g. a hash collision in a real
    hashed sparse embedder) must contribute the SUM of its values, not just
    the last one seen — the two properties this guarantees (sorted-by-row,
    distinct-per-row columns) are also exactly torch's CSR tensor invariants,
    so this is the one place both the "sum duplicates" correctness and the
    "valid CSR" requirement are satisfied together, instead of only sorting
    (which leaves duplicate columns per row — still invalid CSR, since
    `check_invariants=True` rejects it, and relies on undefined/backend-
    specific behavior to sum them at matmul time).

    `np.lexsort`'s LAST key is primary: `(col_ids, row_ids)` sorts by row
    first, then col within each row — the reverse of the argument order.

    Both properties are usually already TRUE on arrival — a sparse embedder
    that emits each row's token ids ascending and deduped (which the gte
    scheme does, and `_vocab_lookup` preserves, being monotone) has nothing
    here to fix — so the arrival case is tested for directly. It has to be
    tested for rather than assumed: the sort and the sum are what make a
    hash-colliding embedder correct, and this is the only place that happens.

    When the fast path is taken the INPUT ARRAYS THEMSELVES are returned, not
    copies (no caller mutates the result; `_remap_sparse_file` and
    `_sparse_file_norms` both only read it). That is also bit-identical to
    what the slow path would have returned, not merely equal: with no
    duplicates every group receives exactly one value, and float32 -> float64
    -> float32 round-trips exactly, so `np.add.at`'s float64 accumulator gives
    back the input value unchanged.
    """
    if len(row_ids) == 0:
        return row_ids, col_ids, values
    # Strictly increasing in (row, col) lexicographic order <=> sorted by row
    # then col AND no (row, col) pair repeated. One test, both invariants.
    if np.all(
        (row_ids[1:] > row_ids[:-1])
        | ((row_ids[1:] == row_ids[:-1]) & (col_ids[1:] > col_ids[:-1]))
    ):
        return row_ids, col_ids, values
    perm = np.lexsort((col_ids, row_ids))
    row_ids, col_ids, values = row_ids[perm], col_ids[perm], values[perm]
    is_new = np.empty(len(row_ids), dtype=bool)
    is_new[0] = True
    is_new[1:] = (row_ids[1:] != row_ids[:-1]) | (col_ids[1:] != col_ids[:-1])
    group = np.cumsum(is_new) - 1
    merged = np.zeros(int(group[-1]) + 1, dtype=np.float64)
    np.add.at(merged, group, values.astype(np.float64))
    return row_ids[is_new], col_ids[is_new], merged.astype(values.dtype)


def _sparse_rows_to_dense(row_offsets: np.ndarray, indices: np.ndarray, values: np.ndarray, vocab: np.ndarray) -> np.ndarray:
    """CSR parts (indices already all within `vocab`) -> dense (n_rows, len(vocab)).

    Uses `np.add.at` (accumulate), not a plain fancy-index assignment, so a row
    with a repeated token id sums its contributions instead of silently
    keeping only the last one written — matching the corpus side, where the
    same repeated-index case is summed via `_coalesce_by_row_col`.

    Uses `np.searchsorted` directly rather than `_vocab_lookup`: `vocab` is
    built from this exact `indices` array (`_build_query_vocab`), so every
    element is provably present — the -1-for-absent branch can never fire
    here, only in `_sparse_batch_to_csr`'s corpus-side lookup."""
    n_rows = len(row_offsets) - 1
    row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(row_offsets))
    cols = np.searchsorted(vocab, indices)
    Q = np.zeros((n_rows, len(vocab)), dtype=np.float32)
    np.add.at(Q, (row_ids, cols), values)
    return Q


def load_queries_sparse(
    store: Store, qcfg, filter_cols: list[str] = (), rows: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, list], dict[str, np.ndarray]]:
    """Sparse analog of `load_queries`: reads the struct<indices,values> column
    from every query file, then densifies once over the query set's own
    vocabulary (see `_build_query_vocab`) — queries are few enough that a dense
    (n_q, vocab_size) matrix is cheap, same as loading Q fully upfront today."""
    cols = [qcfg.sparse_column]
    if qcfg.id_column:
        cols.append(qcfg.id_column)
    cols += [c for c in qcfg.payload_fields if c not in cols]
    cols += [c for c in filter_cols if c not in cols]

    counts_parts: list[np.ndarray] = []
    indices_parts: list[np.ndarray] = []
    values_parts: list[np.ndarray] = []
    ids: list[str] = []
    payload: dict[str, list] = {c: [] for c in qcfg.payload_fields}
    filter_vals: dict[str, list] = {c: [] for c in filter_cols}
    q_date_fmts = normalize_date_fields(qcfg.date_fields)
    for f in store.list_parquets():
        table = store.read_columns(f.read_path, cols)
        # ORIGINAL values — payload/id keep their source form. The VECTOR column
        # is excluded: only id/payload/filter values are ever read out of `d`,
        # and boxing a vector column into Python objects costs time and memory
        # proportional to its every scalar (see `load_queries_multivector`).
        d = _query_meta_pydict(table, cols, qcfg.sparse_column)
        # Date columns -> epoch µs for filter arrays only (payload keeps strings).
        conv = convert_table_date_columns(table, q_date_fmts)
        row_offsets, idx, val = sparse_to_coo_parts(
            conv[qcfg.sparse_column], source=f"queries file {f.key} (queries.sparse_column `{qcfg.sparse_column}`)")
        check_finite(val, f"queries file {f.key}", f"{qcfg.sparse_column}.values",
                     row_offsets=row_offsets)
        counts_parts.append(np.diff(row_offsets))
        indices_parts.append(idx)
        values_parts.append(val)
        n = len(row_offsets) - 1
        if qcfg.id_column:
            ids += [str(x) for x in d[qcfg.id_column]]
        else:
            ids += [make_point_id(f.key, r) for r in range(n)]
        for c in qcfg.payload_fields:
            payload[c] += d[c]
        for c in filter_cols:
            filter_vals[c] += conv[c].to_pylist()

    indices = np.concatenate(indices_parts) if indices_parts else np.zeros(0, np.int64)
    values = np.concatenate(values_parts) if values_parts else np.zeros(0, np.float32)
    counts = np.concatenate(counts_parts) if counts_parts else np.zeros(0, np.int64)
    n_q = len(counts)
    row_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)

    if rows is not None:
        # Compact to the subset BEFORE the vocab build and the densify.
        # Narrowing the vocab (only the subset's own token ids) is exact:
        # a token no surviving query uses can never contribute to any score.
        keep = np.zeros(n_q, dtype=bool)
        keep[rows] = True
        row_offsets, indices, values, _, _ = _compact_sparse_rows(
            row_offsets, indices, values, None, keep
        )
    vocab = _build_query_vocab(indices)
    Q = _sparse_rows_to_dense(row_offsets, indices, values, vocab)
    return Q, vocab, ids, payload, {c: _to_query_array(v) for c, v in filter_vals.items()}


def _compact_sparse_rows(
    row_offsets: np.ndarray, indices: np.ndarray, values: np.ndarray,
    norms: np.ndarray | None, keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Row-level filter compaction for sparse CSR parts — the nnz-granular
    analog of the dense path's `arr = arr[orig_rows]`. `keep` is a per-row mask
    (from `filters.evaluate`); dropped rows' nonzeros are dropped too, but
    surviving rows' TRUE file-row numbers are preserved via `orig_rows`, same
    invariant the dense path relies on for id resolution."""
    orig_rows = np.nonzero(keep)[0]
    nnz_keep = np.repeat(keep, np.diff(row_offsets))
    new_indices = indices[nnz_keep]
    new_values = values[nnz_keep]
    new_row_offsets = np.concatenate(([0], np.cumsum(np.diff(row_offsets)[orig_rows]))).astype(np.int64)
    new_norms = norms[orig_rows] if norms is not None else None
    return new_row_offsets, new_indices, new_values, new_norms, orig_rows


def load_queries_multivector(
    store: Store, qcfg, filter_cols: list[str] = (),
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, list], dict[str, np.ndarray]]:
    """Multivector analog of `load_queries`/`load_queries_sparse`: reads the
    `list<list<float32>>` column from every query file and stacks all queries'
    token vectors into one flat `(total_query_tokens, D)` matrix plus a
    length-`n_q+1` token-offset array (`doc_offsets` semantics, query side).
    Queries are few, so holding every query token on the GPU at once is cheap;
    the query axis is tiled at SCORE time (derived from `multivector_budget_mib`), not
    here. Returns `(flat_tokens, q_offsets, ids, payload, filter_vals)`."""
    cols = [qcfg.multivector_column]
    if qcfg.id_column:
        cols.append(qcfg.id_column)
    cols += [c for c in qcfg.payload_fields if c not in cols]
    cols += [c for c in filter_cols if c not in cols]

    tokens_parts: list[np.ndarray] = []
    counts_parts: list[np.ndarray] = []  # tokens per query, per file
    dim = 0
    ids: list[str] = []
    payload: dict[str, list] = {c: [] for c in qcfg.payload_fields}
    filter_vals: dict[str, list] = {c: [] for c in filter_cols}
    q_date_fmts = normalize_date_fields(qcfg.date_fields)
    for f in store.list_parquets():
        table = store.read_columns(f.read_path, cols)
        # ORIGINAL values — payload/id keep their source form. Excluding the
        # vector column is what keeps this cheap.
        d = _query_meta_pydict(table, cols, qcfg.multivector_column)
        conv = convert_table_date_columns(table, q_date_fmts)
        # Decode the multivector column from the ORIGINAL table (date conversion
        # only ever touches declared date columns, never a vector column — but
        # reading it straight from `table` removes any doubt); `conv` feeds only
        # the filter fields, which may be date-normalized.
        doc_offsets, flat = multivector_to_ragged(table[qcfg.multivector_column])
        check_finite(flat, f"queries file {f.key}", qcfg.multivector_column,
                     row_offsets=doc_offsets)
        if flat.shape[1] > 0:
            if dim and flat.shape[1] != dim:
                raise ValueError(
                    f"queries.{qcfg.multivector_column} token dim mismatch: file "
                    f"{f.key!r} has D={flat.shape[1]} but an earlier file had D={dim} "
                    "— every query file must share one token dimension"
                )
            dim = flat.shape[1]
        tokens_parts.append(flat)
        counts_parts.append(np.diff(doc_offsets))
        n = len(doc_offsets) - 1
        if qcfg.id_column:
            col_ids = d[qcfg.id_column]
            if any(x is None for x in col_ids):
                raise ValueError(
                    f"queries.id_column {qcfg.id_column!r} has null value(s) in {f.key!r} "
                    "— query ids must be present (a null would become the string 'None')"
                )
            ids += [str(x) for x in col_ids]
        else:
            ids += [make_point_id(f.key, r) for r in range(n)]
        for c in qcfg.payload_fields:
            payload[c] += d[c]
        for c in filter_cols:
            filter_vals[c] += conv[c].to_pylist()

    # A file whose queries are all zero-token decodes to a (0, 0) `flat`; drop
    # those empty shards before concat so the width is the real token dim, and
    # fall back to a (0, dim) empty matrix if EVERY query is zero-token. Zero-
    # token queries are NOT lost — their zero counts stay in `counts_parts`, so
    # they keep their (zero-width) slot in `q_offsets` (and score -inf).
    nonempty = [t for t in tokens_parts if t.shape[0] > 0]
    flat_tokens = (
        np.concatenate(nonempty, axis=0) if nonempty else np.zeros((0, dim), np.float32)
    )
    counts = np.concatenate(counts_parts) if counts_parts else np.zeros(0, np.int64)
    q_offsets = np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))
    # Alignment invariants (cheap; a violation means a decode/loader bug upstream,
    # which would otherwise misattribute one query's vectors to another's id).
    n_q = len(q_offsets) - 1
    assert len(ids) == n_q, f"query id count {len(ids)} != query count {n_q}"
    assert int(q_offsets[-1]) == flat_tokens.shape[0], (
        f"query offsets end at {int(q_offsets[-1])} but token matrix has "
        f"{flat_tokens.shape[0]} rows"
    )
    return flat_tokens, q_offsets, ids, payload, {c: _to_query_array(v) for c, v in filter_vals.items()}


def _compact_multivector_rows(
    doc_offsets: np.ndarray, flat_tokens: np.ndarray, keep: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-level filter compaction for ragged multivector parts — the
    token-granular analog of `_compact_sparse_rows`. Whole per-doc token spans
    are gathered by offset; dropped docs' tokens are dropped too, but surviving
    docs' TRUE file-row numbers are preserved via `orig_rows` (the same
    invariant `make_point_id`/`id_column` resolution rely on). Returns
    `(new_doc_offsets, new_flat_tokens, orig_rows)`."""
    orig_rows = np.nonzero(keep)[0]
    tok_keep = np.repeat(keep, np.diff(doc_offsets))
    new_flat = flat_tokens[tok_keep]
    new_doc_offsets = np.concatenate(([0], np.cumsum(np.diff(doc_offsets)[orig_rows]))).astype(np.int64)
    return new_doc_offsets, new_flat, orig_rows


def _remap_sparse_file(
    row_offsets: np.ndarray, indices: np.ndarray, values: np.ndarray, vocab: np.ndarray,
    lut=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remap a file's CSR columns into the query vocabulary.

    Drops out-of-vocabulary entries and preserves CSR directly when the mapped
    rows remain sorted and unique. Otherwise falls back to COO coalescing to
    sort columns and sum duplicates.
    """
    n_rows = len(row_offsets) - 1
    idx = _vocab_lookup(vocab, indices, lut)
    keep_nnz = idx >= 0
    if keep_nnz.all():
        new_offsets, new_idx, new_val = row_offsets, idx, values
    else:
        counts = _csr_row_counts(row_offsets, keep_nnz)
        new_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        new_idx, new_val = idx[keep_nnz], values[keep_nnz]
    if _csr_rows_sorted_unique(new_offsets, new_idx):
        return new_offsets, new_idx, new_val

    # Unsorted/duplicate columns require coalescing; duplicates are summed.
    row_ids = np.repeat(
        np.arange(n_rows, dtype=np.int64), np.diff(new_offsets)
    )
    row_ids, m_idx, m_val = _coalesce_by_row_col(row_ids, new_idx, new_val)
    counts = np.bincount(row_ids, minlength=n_rows)
    return np.concatenate(([0], np.cumsum(counts))).astype(np.int64), m_idx, m_val


# Remap sparse files into the query vocabulary using the native extension,
# falling back to _remap_sparse_file when unsupported. The native path
# releases the GIL, writes directly into pooled buffers when available,
# and checks for non-finite values, rows needing coalescing, and weight
# ranges. Both paths produce identical arrays.
#
# NOVA_BF_NO_SPARSE_NATIVE_REMAP disables the native path for debugging.
_NATIVE_REMAP_LOCK = threading.Lock()
_NATIVE_REMAP_STATS: dict = {"files": 0, "fallback": {}}

# Whether this scan has warned about missing native remap support.
_NATIVE_REMAP_WARNED: list = []

# Per-scan sparse entry counts before and after vocabulary remapping.
_REMAP_NNZ: dict = {"files": 0, "nnz_in": 0, "nnz_kept": 0}

# Cache rust_fetch import results once per scan to avoid repeated imports
# and partially initialized modules across reader threads.
_RUST_FETCH_MOD: list = []


def _rust_fetch_module():
    """The `rust_fetch` module, or None when it does not import; the import
    is tried only on the first call after `_native_remap_reset`."""
    with _NATIVE_REMAP_LOCK:
        if not _RUST_FETCH_MOD:
            try:
                import rust_fetch
            except Exception:  # noqa: BLE001 - the extension is optional
                rust_fetch = None
            _RUST_FETCH_MOD.append(rust_fetch)
        return _RUST_FETCH_MOD[0]


def _native_remap_reset() -> None:
    """Per-scan reset. Called on the scan's own thread before any reader
    starts, so the import decision below is made there, once."""
    with _NATIVE_REMAP_LOCK:
        _NATIVE_REMAP_STATS.update({"files": 0, "fallback": {}})
        _REMAP_NNZ.update({"files": 0, "nnz_in": 0, "nnz_kept": 0})
        _NATIVE_REMAP_WARNED.clear()
        _RUST_FETCH_MOD.clear()
    _rust_fetch_module()


def _note_remap_nnz(key, nnz_in: int, nnz_kept: int) -> None:
    """Record how many of one file's sparse entries the remap kept."""
    with _NATIVE_REMAP_LOCK:
        _REMAP_NNZ["files"] += 1
        _REMAP_NNZ["nnz_in"] += nnz_in
        _REMAP_NNZ["nnz_kept"] += nnz_kept
    logger.info("sparse-remap file=%s nnz_in=%d nnz_kept=%d kept=%.4f",
                key, nnz_in, nnz_kept, nnz_kept / nnz_in if nnz_in else 1.0)


def _remap_nnz_usage() -> dict:
    with _NATIVE_REMAP_LOCK:
        out = dict(_REMAP_NNZ)
    out["kept_fraction"] = (round(out["nnz_kept"] / out["nnz_in"], 6)
                            if out["nnz_in"] else None)
    return out


def _native_remap_usage() -> dict:
    with _NATIVE_REMAP_LOCK:
        return {"files": _NATIVE_REMAP_STATS["files"],
                "fallback": dict(_NATIVE_REMAP_STATS["fallback"])}


def _native_remap_declined(reason: str) -> None:
    with _NATIVE_REMAP_LOCK:
        fb = _NATIVE_REMAP_STATS["fallback"]
        fb[reason] = fb.get(reason, 0) + 1


def _native_remap_fn():
    """The extension's remap entry points `(count, remap)`, or None when the
    extension is not installed or does not have both (the remap needs the
    count to size its outputs)."""
    rust_fetch = _rust_fetch_module()
    if rust_fetch is None:
        return None
    count = getattr(rust_fetch, "remap_sparse_count", None)
    remap = getattr(rust_fetch, "remap_sparse_into", None)
    return None if count is None or remap is None else (count, remap)


def _rust_fetch_importable() -> bool:
    return _rust_fetch_module() is not None


def _warn_stale_remap_extension() -> None:
    """Warn once per run that the installed extension predates the native
    remap. Worded so that benchmark log checks count it as a fallback."""
    with _NATIVE_REMAP_LOCK:
        if _NATIVE_REMAP_WARNED:
            return
        _NATIVE_REMAP_WARNED.append(True)
    logger.warning(
        "the installed rust_fetch extension has no remap_sparse_count / "
        "remap_sparse_into (an older build than this nova-bf): sparse files "
        "fell back to the slower Python remap for the rest of the run. Rebuild "
        "it with `make bf`.")


def _native_remap_reason(row_offsets, indices, values, vocab, lut) -> str | None:
    """Why the native remap cannot take this file, or None."""
    if os.environ.get("NOVA_BF_NO_SPARSE_NATIVE_REMAP"):
        return "NOVA_BF_NO_SPARSE_NATIVE_REMAP"
    if lut is None or len(vocab) == 0:
        return "no lookup table"
    if indices.dtype not in (np.dtype(np.uint32), np.dtype(np.int32)):
        return f"token id type {indices.dtype}"
    if values.dtype != np.dtype(np.float32):
        return f"value type {values.dtype}"
    if row_offsets.dtype != np.dtype(np.int64):
        return f"offset type {row_offsets.dtype}"
    if not (row_offsets.flags.c_contiguous and indices.flags.c_contiguous
            and values.flags.c_contiguous):
        return "arrays not contiguous"
    if _native_remap_fn() is None:
        if not _rust_fetch_importable():
            return "no rust_fetch extension"
        _warn_stale_remap_extension()
        return "extension lacks the remap"
    return None


def _native_remap_refused(exc) -> None:
    """Count an argument the extension refused, keyed without its numbers so
    that one reason is one entry."""
    _native_remap_declined(
        "refused: " + "".join("N" if c.isdigit() else c for c in str(exc)))


def _native_remap_count(indices, table) -> int | None:
    """How many entries the native remap keeps for `indices` against the LUT
    `table` (the size to give its outputs), or None when the extension refuses
    them. The caller must check _native_remap_reason first."""
    count_fn, _ = _native_remap_fn()
    try:
        return int(count_fn(indices.view(np.uint8), table))
    except ValueError as exc:
        _native_remap_refused(exc)
        return None


def _native_remap_into(row_offsets, indices, values, table, out_offsets, out_idx,
                       out_val, nnz_kept):
    """Run the native remap into caller-provided outputs: `out_offsets` int64
    of rows + 1, `out_idx` / `out_val` of at least `nnz_kept` entries (from
    _native_remap_count) of the table's dtype / float32. Their memory may be
    anywhere (a pool buffer, a caller's packed block).

    Returns `(nnz, finite, range)` when the rows came out sorted and unique,
    else None: the extension refused the arguments or the rows need
    coalescing (both counted as fallbacks), and the outputs then hold
    unspecified data. `range` as in _remap_sparse_native."""
    _, fn = _native_remap_fn()
    try:
        nnz, sorted_unique, finite, vmin, vmax = fn(
            row_offsets, indices.view(np.uint8), values.view(np.uint8), table,
            out_offsets, out_idx.view(np.uint8), out_val.view(np.uint8),
            indices.dtype == np.dtype(np.int32))
    except ValueError as exc:
        _native_remap_refused(exc)
        return None
    if not sorted_unique:
        _native_remap_declined("rows need coalescing")
        return None
    if nnz != nnz_kept:
        raise RuntimeError(f"native sparse remap kept {nnz} entries, counted {nnz_kept}")
    return nnz, bool(finite), (None if nnz == 0 else (float(max(vmax, -vmin)), float(vmin)))


def _remap_sparse_native(row_offsets, indices, values, vocab, lut, pool=None):
    """Remap a decoded sparse file using the native extension.

    Returns (result, pool_declined). If the pool declined a buffer request,
    the caller must not retry it.

    result is None if native remapping is unsupported or rows require
    coalescing, in which case the caller falls back to _remap_sparse_file.
    Otherwise, it contains:
        offsets, indices, values  remapped CSR arrays
        finite                   whether all input values are finite
        range                    minimum and maximum retained weights
        buffer, pool_offsets     buffer metadata, if pooled

    The caller must check _native_remap_reason first.
    """
    from nova_bf import sparse_host_pool

    table = _lut_table_for(lut, vocab)
    n_rows = len(row_offsets) - 1
    # Count the entries the remap keeps first, so the outputs (a pool buffer
    # or arrays of their own) hold exactly those rather than the whole file.
    nnz_kept = _native_remap_count(indices, table)
    if nnz_kept is None:
        return None, False
    new_offsets = np.empty(n_rows + 1, dtype=np.int64)
    held = sparse_host_pool.reserve(pool, n_rows, nnz_kept, table.dtype, values.dtype)
    pool_declined = pool is not None and held is None
    if held is not None:
        buf, pool_offsets, out_idx, out_val = held
    else:
        buf = pool_offsets = None
        out_idx = np.empty(nnz_kept, dtype=table.dtype)
        out_val = np.empty(nnz_kept, dtype=np.float32)
    try:
        r = _native_remap_into(row_offsets, indices, values, table, new_offsets,
                               out_idx, out_val, nnz_kept)
        if r is None:
            if buf is not None:
                buf.release()
            return None, pool_declined
        nnz, finite, rng = r
        out = {"offsets": new_offsets, "indices": out_idx, "values": out_val,
               "finite": finite, "buffer": buf, "pool_offsets": pool_offsets,
               "range": rng}
        if buf is not None:
            np.copyto(pool_offsets, new_offsets, casting="unsafe")
    except BaseException:
        if buf is not None and not buf.released:
            buf.release()
        raise
    # A file with a non-finite value is an error the caller raises, so only
    # a finite file counts as remapped (and, in the pool, as pooled).
    if finite:
        if buf is not None:
            sparse_host_pool.note_direct(n_rows, nnz, table.dtype, values.dtype)
        with _NATIVE_REMAP_LOCK:
            _NATIVE_REMAP_STATS["files"] += 1
    return out, pool_declined


class _PinnedStagingRing:
    """Use two reusable pinned host buffers per array type for asynchronous
    GPU transfers. Wait for each buffer's previous copy before reusing it.

    Buffers grow as needed and are reused across slices. Arrays exceeding
    MAX_ELEMS use pageable memory instead to limit pinned memory usage.
    NOVA_BF_NO_SPARSE_PINNED disables pinned staging."""

    # Per array: 16M elements = 64 MiB at 4 bytes, 128 MiB at 8.
    MAX_ELEMS = 16 << 20

    def __init__(self):
        import threading

        self._slots = [dict(), dict()]
        self._events = [None, None]
        self._next = 0
        self._lock = threading.Lock()

    def fits(self, arrays: dict) -> bool:
        return all(int(np.asarray(a).size) <= self.MAX_ELEMS for a in arrays.values())

    def upload(self, arrays: dict, device: str) -> dict:
        """Copy host numpy arrays to `device` through one pinned slot; returns
        the device tensors. The copies, and the event that guards the slot,
        are ordered on `device`'s current stream."""
        import torch

        with self._lock, torch.cuda.device(torch.device(device)):
            i = self._next
            self._next = 1 - i
            ev = self._events[i]
            if ev is not None:
                ev.synchronize()      # that slot's copy (two slices ago) is done
            slot = self._slots[i]
            out = {}
            for name, arr in arrays.items():
                src = torch.from_numpy(np.ascontiguousarray(arr))
                buf = slot.get(name)
                if buf is None or buf.dtype != src.dtype or buf.numel() < src.numel():
                    cap = max(1, int(src.numel() * 1.25))
                    buf = torch.empty(cap, dtype=src.dtype, pin_memory=True)
                    slot[name] = buf
                stage = buf[: src.numel()]
                stage.copy_(src)
                out[name] = stage.to(device, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            self._events[i] = ev
            return out


_SPARSE_STAGING: _PinnedStagingRing | None = None


def _sparse_staging(device: str) -> _PinnedStagingRing | None:
    global _SPARSE_STAGING
    if not str(device).startswith("cuda") or os.environ.get("NOVA_BF_NO_SPARSE_PINNED"):
        return None
    if _SPARSE_STAGING is None:
        _SPARSE_STAGING = _PinnedStagingRing()
    return _SPARSE_STAGING


def _sparse_batch_to_csr(
    row_offsets: np.ndarray, indices: np.ndarray, values: np.ndarray,
    r0: int, r1: int, vocab: np.ndarray, device: str,
):
    """Build one CSR row slice from an already-remapped sparse file.

    `_remap_sparse_file` has already mapped, sorted, and deduplicated columns,
    so this path only slices and transfers. It remains metric-agnostic; cosine
    normalization is applied after scoring.
    """
    import torch

    lo, hi = int(row_offsets[r0]), int(row_offsets[r1])
    idx_dtype = indices.dtype if indices.dtype in (np.dtype(np.int32), np.dtype(np.int64)) else np.dtype(np.int64)
    if idx_dtype == np.int32 and hi - lo > np.iinfo(np.int32).max:
        raise ValueError(
            f"sparse slice has {hi - lo} nonzeros, which does not fit the int32 "
            f"CSR offsets torch requires alongside int32 column ids"
        )
    crow = (row_offsets[r0 : r1 + 1] - lo).astype(idx_dtype, copy=False)
    indices = indices.astype(idx_dtype, copy=False)
    staging = _sparse_staging(device)
    parts = {"crow": crow, "col": indices[lo:hi], "val": values[lo:hi]}
    if staging is not None and staging.fits(parts):
        d = staging.upload(parts, device)
        return torch.sparse_csr_tensor(d["crow"], d["col"], d["val"],
                                       size=(r1 - r0, len(vocab)), check_invariants=False)
    Cb = torch.sparse_csr_tensor(
        torch.from_numpy(crow),
        torch.from_numpy(indices[lo:hi]),
        torch.from_numpy(values[lo:hi]),
        size=(r1 - r0, len(vocab)), check_invariants=False,
    )
    return Cb.to(device, non_blocking=True)


def _sparse_scores(Q, Cb, q_cache=None):
    """Raw `(n_q, n_rows)` sparse dot-product scores for one corpus slice.

    Uses `Q_csr @ dense(Cb).T` when possible; large corpus slices are chunked to
    bound dense memory. `sparse_chunk: false` uses the contiguous-transpose fallback.
    Metric transforms are applied by the caller.
    """
    import torch

    cache = q_cache or _SparseQueryCache()
    # Decided once per run, not per slice — see `_SparseQueryCache.batch_size`.
    fits, per = _sparse_dense_op_fits(Cb, Q.element_size(), cache)
    if fits:
        _SPARSE_BRANCHES["scored_swapped"] += 1
        # Produces the `(n_q, n_rows)` layout downstream consumers expect.
        return torch.matmul(cache.values(Q), _dense_slice_t(Cb, Cb.values()))

    # Default: chunk corpus rows and stay on the dense GEMM path. Besides bounding
    # memory, this avoids CUDA CSR transpose SpMM, whose atomic reductions introduce
    # run-to-run score jitter. `sparse_chunk: false` restores the old fallback.
    if cache.sparse_chunk:
        _SPARSE_BRANCHES["scored_chunked"] += 1

        # Always use the chunk iterator; tail slices may fit in one chunk but should
        # still take the same scoring path as the rest of the file.
        q_csr = cache.values(Q)
        parts = [torch.matmul(q_csr, _dense_slice_t(sub, sub.values()))
                 for sub in _iter_csr_row_chunks(Cb, per, Cb.values())]

        # Avoid an unnecessary copy when only one chunk was produced.
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)

    # `sparse_chunk: false` fallback. Build the contiguous query transpose per
    # slice rather than caching another large float32 copy.
    _SPARSE_BRANCHES["scored_fallback"] += 1
    return torch.matmul(Cb, Q.t().contiguous()).T

# Tracks whether corpus-norm fusion actually ran; useful for benchmark gating.
_FUSE_CNORM = {"applied": 0, "skipped": 0}


def fuse_cnorm_stats() -> dict:
    return dict(_FUSE_CNORM)


def fuse_cnorm() -> bool:
    """Whether cosine's corpus-norm divide is fused into top-K packing.

    Enabled by default. When enabled, `_scores` returns the raw Gram and
    `pack`/`pack_topk` applies `cscale` during top-K instead of materializing
    a separate normalized score matrix.

    Set `NOVA_BF_FUSE_CNORM=0` (or false/no/off) to disable.
    """
    # Parse the value explicitly: bool("0") is True.
    v = os.environ.get("NOVA_BF_FUSE_CNORM")
    if v is None:
        return True
    return v.strip().lower() not in ("0", "false", "no", "off")

def _scores(Q, C, metric: str, q_norms=None, scale_in_packer: bool = False,
            cnorm_in_packer: bool = False, c_norms=None):
    """Score queries `Q` against corpus rows `C` (larger = nearer).

    `c_norms`, cosine only: the corpus row L2 norms of this same `C`, already
    clamped at `1e-12` (a `DenseBatchSlice.col_norms()`), on C's device. A
    caller that owns a slice passes its cached norms so every consumer of a
    slice divides by the one corpus norm. When absent, the norms are computed
    here from `C`, with the same result.
    """
    if c_norms is not None and tuple(c_norms.shape) != (int(C.shape[0]),):
        raise ValueError(
            f"c_norms must have shape ({int(C.shape[0])},), one norm per "
            f"corpus row; got {tuple(c_norms.shape)}"
        )
    if metric == "cosine":
        # Normalize after GEMM to avoid rounding from pre-normalizing C and to
        # match DenseBatchSlice's shared-Gram path.
        if cnorm_in_packer:
            # Preserve the unfused order: corpus divide, then query divide.
            # Deferring only the corpus divide would reverse them and can
            # change low bits that affect tie ordering.
            if q_norms is not None and not scale_in_packer:
                raise ValueError(
                    "cnorm_in_packer requires scale_in_packer when q_norms is "
                    "given: corpus normalization must precede query normalization"
                )
            return Q @ C.T
        
        if c_norms is None:
            c_norms = C.norm(dim=1).clamp_min(1e-12)
        raw = (Q @ C.T).div_(c_norms[None, :])
        if scale_in_packer:
            # The packer already scaled the scores, so no need to
            # scale here
            return raw
        return raw.div_(q_norms[:, None])
    if metric == "dot":
        return Q @ C.T
    # euclidean: negate distance so larger = nearer (topk picks nearest).
    import torch

    return -torch.cdist(Q, C)


def _sparse_file_norms(row_offsets: np.ndarray, indices: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Compute each CSR row's L2 norm before query-vocab truncation.

    Duplicate columns are summed before squaring. Already sorted/unique rows
    use row-aligned chunks to bound float64 temporaries without splitting rows;
    otherwise the data is coalesced first.
    """
    n_rows = len(row_offsets) - 1
    if not _csr_rows_sorted_unique(row_offsets, indices):
        row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(row_offsets))
        m_rows, _, m_vals = _coalesce_by_row_col(row_ids, indices, values)
        sumsq = np.bincount(m_rows, weights=m_vals.astype(np.float64) ** 2, minlength=n_rows)
        return np.sqrt(sumsq).astype(np.float32)

    sumsq = np.zeros(n_rows, dtype=np.float64)
    lengths = np.diff(row_offsets)
    for r0, r1, lo, hi in _csr_row_chunks(row_offsets):
        if hi <= lo:
            continue
        sq = values[lo:hi].astype(np.float64)
        np.multiply(sq, sq, out=sq)
        rid = np.repeat(np.arange(r1 - r0, dtype=np.int64), lengths[r0:r1])
        sumsq[r0:r1] = np.bincount(rid, weights=sq, minlength=r1 - r0)
    return np.sqrt(sumsq).astype(np.float32)


# Rows gathered per step by `compact_rows_in_place`, as bytes of the per-thread
# scratch block they pass through.
_COMPACT_BLOCK_BYTES = 16 << 20
_COMPACT_SCRATCH = threading.local()


def compact_rows_in_place(arr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Move rows `rows` (strictly increasing) of the 2-D array `arr` to its
    front, in order, and return that prefix `arr[:len(rows)]`.

    Row j moves to position j <= rows[j], so walking forward never overwrites
    a row still to be moved. Rows go through a small reused scratch block (a
    block's sources may overlap its own destination), so nothing the size of
    the file is allocated. The rows before the first dropped one stay where
    they are."""
    n = len(rows)
    if n == 0:
        return arr[:0]
    # The gather below clamps instead of raising, so check the range here
    # (rows are increasing: the last one is the largest).
    if rows[0] < 0 or rows[-1] >= arr.shape[0]:
        raise IndexError(f"compaction rows span [{int(rows[0])}, {int(rows[-1])}] "
                         f"but the array has {arr.shape[0]} rows")
    moved = rows != np.arange(n, dtype=rows.dtype)
    start = int(np.argmax(moved))
    if not moved[start]:
        return arr[:n]  # every kept row is already in place
    row_bytes = max(1, arr.shape[1] * arr.dtype.itemsize)
    step = max(1, _COMPACT_BLOCK_BYTES // row_bytes)
    scratch = getattr(_COMPACT_SCRATCH, "buf", None)
    if scratch is None or scratch.nbytes < min(step, n) * row_bytes:
        scratch = _COMPACT_SCRATCH.buf = np.empty(min(step, n) * row_bytes, np.uint8)
    for i0 in range(start, n, step):
        i1 = min(n, i0 + step)
        tmp = scratch[: (i1 - i0) * row_bytes].view(arr.dtype).reshape(i1 - i0, arr.shape[1])
        # mode="clip": no bounds pass over `out` (the rows are in range).
        np.take(arr, rows[i0:i1], axis=0, out=tmp, mode="clip")
        arr[i0:i1] = tmp
    return arr[:n]


class DenseCorpusBatch:
    """Decoded dense vectors for one file, shaped (n_rows, dim).

    Shares the SparseCorpusBatch interface so the scan loop does not need
    to distinguish vector types.

    buffer: Optional pooled host buffer. GPU copies are tracked to prevent
    reuse before transfers complete. The scan owns and releases the buffer.

    share_gram: Set by _process_batch_group based on the number of distinct
    scoring metrics and passed to each DenseBatchSlice, keeping the transfer
    interface consistent across vector types.
    """

    def __init__(self, arr: np.ndarray, buffer=None):
        self.arr = arr
        self.buffer = buffer
        self.share_gram = False
        # Configured by `_process_batch_group` only when a CUDA batch has enough
        # slices to overlap transfer with scoring. Keeping this on the batch
        # preserves `transfer(r0, r1, device)` as the single observable seam.
        self._transfer_mode = 0
        self._copy_stream = None
        self._prefetched = {}
        # Set once `compact` has moved rows within the array.
        self._stale = False

    @property
    def exact_fp16(self) -> bool:
        """Whether this file was stored as float16.

        Stored float16 values widen exactly to float32, so converting them back
        to float16 introduces no corpus-side input rounding in the two-pass
        bound. Other storage dtypes conservatively pay the conversion bound.
        """
        return self.arr.dtype == np.float16

    @property
    def n_rows(self) -> int:
        return self.arr.shape[0]

    @property
    def nbytes(self) -> int:
        return int(self.arr.nbytes)

    @property
    def pinned(self) -> bool:
        """Whether the rows sit in page-locked memory (a pinned pool buffer)."""
        return self.buffer is not None and self.buffer.pinned

    def compact(self, keep: np.ndarray) -> tuple["DenseCorpusBatch", np.ndarray]:
        """`keep` is a per-row mask; returns the compacted batch plus each
        surviving row's TRUE file-row number (`orig_rows`) — both
        `make_point_id` and an `id_column` lookup are keyed on that true row,
        not on position in the compacted array.

        In place: the kept rows move to the front of this batch's own array
        (`compact_rows_in_place`), in file order, and the compacted batch is
        a view of that prefix in the same buffer. This batch's rows are then
        stale, and it refuses to transfer any. Dtype-preserving: the host
        array stays in the parquet's stored width all the way to `transfer`."""
        orig_rows = np.flatnonzero(keep)
        arr = compact_rows_in_place(self.arr, orig_rows)
        self._stale = True
        return DenseCorpusBatch(arr, self.buffer), orig_rows

    def compact_copy(self, keep: np.ndarray, pool=None) -> tuple["DenseCorpusBatch", np.ndarray]:
        """Compact selected rows without modifying the original batch.

        If all rows are kept, the new batch shares the original rows and buffer.
        Otherwise, gather the selected rows into a pooled buffer when available,
        or a standalone array. Pooled buffers are released by the scan, and
        CUDA events prevent reuse until both batches' transfers complete.
        """
        from nova_bf.host_pool import HostPoolError

        orig_rows = np.flatnonzero(keep)
        if len(orig_rows) == self.n_rows:
            return DenseCorpusBatch(self.arr, self.buffer), orig_rows
        shape = (len(orig_rows), *self.arr.shape[1:])
        if pool is not None and len(orig_rows):
            try:
                buf = pool.acquire(int(np.prod(shape)) * self.arr.dtype.itemsize)
            except HostPoolError as exc:
                logger.debug("dense host pool: compacted rows copied to pageable "
                             "memory: %s", exc)
            else:
                try:
                    out = buf.array(shape, self.arr.dtype)
                    np.take(self.arr, orig_rows, axis=0, out=out)
                except BaseException:
                    buf.release()
                    raise
                return DenseCorpusBatch(out, buf), orig_rows
        return DenseCorpusBatch(np.ascontiguousarray(self.arr[orig_rows])), orig_rows

    def rows_shared_with(self, other) -> bool:
        """Whether this batch holds exactly `other`'s rows in the same memory
        (itself, or `compact_copy` keeping every row), so the two can score
        the same device slices."""
        return isinstance(other, DenseCorpusBatch) and (
            other is self or (self.arr is other.arr and not self._stale))

    def detached(self) -> "DenseCorpusBatch":
        """This batch's rows copied out of its pool buffer into memory of its
        own, for a batch kept beyond its file (the coalesce buffer)."""
        return DenseCorpusBatch(np.array(self.arr, copy=True))

    def configure_transfer(self, mode: int) -> None:
        """Enable copy-stream transfers (`prefetch`) for this batch's slice loop."""
        self._transfer_mode = mode

    def _host(self, r0: int, r1: int):
        """Rows r0:r1 as a CPU tensor over the batch's own memory."""
        import torch

        if self.buffer is not None and self.buffer.released:
            raise RuntimeError("dense batch read after its host buffer was released")
        if self._stale:
            raise RuntimeError("dense batch read after it was compacted in place")
        return torch.from_numpy(self.arr[r0:r1])

    def transfer(self, r0: int, r1: int, device: str) -> "DenseBatchSlice":
        """Transfer one dense row slice and present it to scoring as float32.

        The H2D copy preserves the stored dtype; widening happens on the device
        so narrow corpus storage reduces transfer bandwidth without changing scoring.
        """
        import torch

        ready = None
        prepared = self._prefetched.pop((r0, r1), None)
        if prepared is not None:
            Cb, ready = prepared
        elif self._transfer_mode:
            Cb, ready = self._copy(self.prepare_prefetch(r0, r1, device))
        else:
            host = self._host(r0, r1)
            Cb = host.to(device, non_blocking=True)
            if self.buffer is not None and Cb.is_cuda:
                # From page-locked memory this copy is asynchronous: the
                # buffer is reused only after it has run.
                done = torch.cuda.Event()
                done.record(torch.cuda.current_stream(Cb.device))
                self.buffer.record_read(done)
            if Cb.dtype is not torch.float32:
                Cb = Cb.to(torch.float32)
            elif self.buffer is not None and Cb.data_ptr() == host.data_ptr():
                # On the CPU `.to` returns the pool's own memory; score from
                # a copy so nothing can see the buffer after its reuse.
                Cb = Cb.clone()
        assert Cb.dtype is torch.float32, (
            f"dense slices must reach the scoring path as float32, got {Cb.dtype}"
        )
        return DenseBatchSlice(
            Cb, self.share_gram, exact_fp16=self.exact_fp16, ready=ready
        )

    def prefetch(self, r0: int, r1: int, device: str) -> None:
        """Enqueue one slice's copy on the copy stream; `transfer` later
        publishes its device slice.

        Keeping publication in `transfer` preserves the instrumentation seam:
        a transfer observer sees the slice immediately before scoring even
        though its data movement started one slice earlier.
        """
        self._prefetched[(r0, r1)] = self._copy(self.prepare_prefetch(r0, r1, device))

    def prepare_prefetch(self, r0: int, r1: int, device: str) -> "_DensePrefetchPlan":
        """Allocate one slice's device memory on the calling (GPU-feeding)
        thread, before the previous slice is scored, so an out-of-memory
        error raises here, before that slice's temporaries exist. The fp32
        widen target is allocated here too.

        Also resolves an unindexed `cuda` device to this thread's current
        device.
        """
        import torch

        key = (r0, r1)
        if key in self._prefetched:
            raise RuntimeError(f"dense slice {key} was prefetched twice")
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(dev):
            if self._copy_stream is None:
                # Per device, not per batch: see `_device_streams`.
                self._copy_stream = _dense_copy_stream(dev)
            # Allocated on the copy stream, matching inline `host.to(device)`.
            # Only the copy stream uses `dst`. `out` is handed to compute,
            # which records its stream on it in `wait_on`.
            with torch.cuda.stream(self._copy_stream):
                shape = (r1 - r0, self.arr.shape[1])
                dtype = torch.from_numpy(self.arr[:0]).dtype
                dst = torch.empty(shape, dtype=dtype, device=dev)
                out = (
                    dst if dst.dtype is torch.float32
                    else torch.empty(shape, dtype=torch.float32, device=dev)
                )
        return _DensePrefetchPlan(r0, r1, dev, dst, out)

    def _copy(self, plan: "_DensePrefetchPlan"):
        """Enqueue a prepared slice's H2D copy (straight from the batch's
        memory) and its widen on the copy stream; returns the float32 slice
        and the event that marks both done."""
        import torch

        with torch.cuda.device(plan.device):
            host = self._host(plan.r0, plan.r1)
            with torch.cuda.stream(self._copy_stream):
                plan.dst.copy_(host, non_blocking=True)
                # Widen after H2D on the same stream to avoid races.
                if plan.out is not plan.dst:
                    plan.out.copy_(plan.dst)
                ready = torch.cuda.Event()
                ready.record(self._copy_stream)
            if self.buffer is not None:
                self.buffer.record_read(ready)
        if self.pinned:
            _DENSE_TRANSFER_STATS["pinned_slices"] += 1
        _DENSE_TRANSFER_STATS["copy_stream_slices"] += 1
        Cb = plan.out
        # Release plan references; the allocator tracks dst's stream use.
        plan.dst = plan.out = None
        return Cb, ready


@dataclass
class _DensePrefetchPlan:
    """Device memory for one prefetched dense slice, allocated by
    `DenseCorpusBatch.prepare_prefetch` on the GPU-feeding thread."""

    r0: int
    r1: int
    device: object  # torch.device, always indexed for CUDA
    dst: object     # stored-dtype H2D destination
    out: object     # float32 slice handed to scoring (`dst` when already fp32)


@dataclass
class DenseBatchSlice:
    """One on-device slice of a dense corpus batch.

    When two or more DISTINCT metrics score this slice (`share_gram` — see
    `_process_batch_group`), all of them are derived
    from ONE raw Gram matrix `Q @ Cbᵀ` instead of each running its own GEMM:

        dot        the Gram itself, returned WITHOUT a copy
        cosine     Gram / ‖c‖ / ‖q‖              (per-row, then per-query scalar)
        euclidean  −sqrt(‖q‖² + ‖c‖² − 2·Gram)   (clamped at 0)

    The two formulations are mathematically equivalent and differ in float32 only because
    normalization and accumulation happen in a different order — measured ~1 ulp
    apart, with NO consistent accuracy advantage either way.

    Cost: one extra `(n_q, rows)` matrix at peak — the Gram stays alive across
    the member loop while each derived metric is built, where the unshared path
    holds only the current metric's matrix. Bounded by `params.dense_batch_size`,
    and the same trade `SparseBatchSlice` already documents for its own raw
    cache. A batch scored by a SINGLE metric keeps the unshared `_scores` path
    untouched, so the common case pays neither the extra matrix nor any change
    in output.

    The Gram is a lazy cache read only by `score`, i.e. by members scored in
    one pass. A two-pass plan (`_twopass_prepare`) scores its narrowed rows
    with `_scores` directly and never builds or reads it, so the two coexist:
    dot and cosine derived here are bit-identical to `_scores` (same GEMM,
    then the same divides in the same order).
    """

    Cb: object  # torch.Tensor, (n_rows, dim)
    share_gram: bool = False
    # Carried from the FILE, not recomputed here: whether the corpus values are
    # exactly fp16-representable.
    exact_fp16: bool = False
    # Copy-stream completion event. A consumer must wait on it before reading
    # `Cb`; absent on the pageable path.
    ready: object = None
    _raw: object = None       # lazy Q @ Cbᵀ — only ever built when share_gram
    # Lazy per-row corpus quantities, independent of the queries and so shared
    # by every view of this slice (`for_group`): "c" L2 norms (cosine),
    # "raw" the same UNCLAMPED (the guards), "sq" squared norms (euclidean).
    _corpus: dict = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return self.Cb.shape[0]

    def for_group(self, share_gram: bool) -> "DenseBatchSlice":
        """This slice as another batch group scores it: the same device rows
        and corpus norms, with that group's own shared-Gram flag and its own
        Gram cache (the Gram depends on the group's queries)."""
        return DenseBatchSlice(self.Cb, share_gram, exact_fp16=self.exact_fp16,
                               ready=self.ready, _corpus=self._corpus)

    def wait_on(self, stream) -> None:
        """Make `stream` wait for this slice and own its device allocation."""
        if self.ready is not None:
            stream.wait_event(self.ready)
            # `Cb` was allocated on the copy stream. Tell the caching allocator
            # that the compute stream continues to use it after the copy ends.
            self.Cb.record_stream(stream)

    def col_norms(self):
        """Return corpus L2 norms with the `1e-12` normalization clamp.

        Shared by cosine scoring and the two-pass column scaling.
        """
        got = self._corpus.get("c")
        if got is None:
            got = self._corpus["c"] = self.col_norms_raw().clamp_min(1e-12)
        return got

    def col_norms_raw(self):
        """Return corpus L2 norms before the normalization clamp.

        Two-pass guards use these so the clamp cannot hide near-zero rows.
        """
        got = self._corpus.get("raw")
        if got is None:
            got = self._corpus["raw"] = self.Cb.norm(dim=1)
        return got

    def score(self, Q, metric: str, q_norms=None, scale_in_packer: bool = False,
              cnorm_in_packer: bool = False):
        if not self.share_gram:
            # Cosine divides by this slice's cached corpus norms, the same
            # ones the two-pass and the packer use. With `cnorm_in_packer`
            # the packer divides instead, so none are passed.
            c_norms = (self.col_norms()
                       if metric == "cosine" and not cnorm_in_packer else None)
            return _scores(Q, self.Cb, metric, q_norms,
                           scale_in_packer=scale_in_packer,
                           cnorm_in_packer=cnorm_in_packer,
                           c_norms=c_norms)

        if cnorm_in_packer:
            raise ValueError("cnorm_in_packer is not supported on the "
                             "shared-Gram path; gate on `share_gram`")
        if self._raw is None:
            self._raw = Q @ self.Cb.T
        raw = self._raw
        if metric == "dot":
            # The Gram IS the dot score matrix — no copy. Callers never mutate
            # what `score()` hands back in place (`_process_batch_group` uses
            # `masked_fill`/column indexing, both of which allocate), so this
            # stays safe to alias for the other metrics below.
            return raw
        if metric == "cosine":
            # clamp matches F.normalize's eps, so a zero corpus row scores
            # 0 rather than NaN — identical convention to `_scores`.
            c_norms = self.col_norms()
            # `raw` is shared with dot/euclidean scoring, so normalize out of place first,
            # then in place on the resulting copy.
            #
            # Cosine divides by corpus norms per column and query norms per row. The
            # column-wise divide affects candidate ordering and must happen before
            # selection; the row-wise divide can be fused into the packer.
            out = raw.div(c_norms[None, :])
            return out if scale_in_packer else out.div_(q_norms[:, None])
        # euclidean: negate the distance so larger = nearer (topk picks
        # nearest), matching `_scores`. Accumulated into ONE new tensor
        # (`raw.mul(-2)` then two broadcast adds in place) rather than the
        # naive `q_sq + c_sq - 2*raw`, which would hold two temporaries of the
        # full (n_q, rows) size at once.
        c_sq = self._corpus.get("sq")
        if c_sq is None:
            c_sq = self._corpus["sq"] = self.Cb.pow(2).sum(1)
        # `run_compute` supplies `q_norms` for euclidean specs precisely so this
        # is a reuse rather than a recompute; the fallback keeps `score()`
        # callable standalone (tests, any future direct caller).
        q_sq = q_norms.pow(2) if q_norms is not None else Q.pow(2).sum(1)
        d2 = raw.mul(-2.0)
        d2 += c_sq[None, :]
        d2 += q_sq[:, None]
        return d2.clamp_min_(0).sqrt_().neg_()


def _sparse_value_range(values: np.ndarray) -> tuple[float, float] | None:
    """Return (max absolute weight, min weight), or None for an empty file.

    Computed once per file in the reader thread to avoid per-slice reductions
    in the scan thread.
    """
    if values.size == 0:
        return None
    vmax, vmin = values.max(), values.min()
    return float(np.maximum(vmax, -vmin)), float(vmin)


# Smallest normal float32: below it the block-skip margins do not hold.
_MIN_NORMAL_F32 = float(np.finfo(np.float32).tiny)


def _usable_value_range(rng) -> bool:
    """Whether the file-wide weight range can replace per-slice reductions.

    Finite, strictly positive, normal weights allow every slice to use
    the file-wide range. Otherwise, compute each slice's range separately.

    The file-wide maximum makes the overflow guard more conservative:
    near the FP32 limit, it may reject slices that would otherwise pass.
    """
    if rng is None:
        return False
    vmax, vmin = rng
    return vmax == vmax and vmax != float("inf") and vmin >= _MIN_NORMAL_F32


class SparseCorpusBatch:
    """Decoded sparse corpus CSR parts for one file — ALREADY remapped into
    the query vocabulary, per-row sorted and deduped (`_remap_sparse_file`,
    done once per file in the reader threads; `.transfer()` is pure slicing)
    — plus each row's true (untruncated, PRE-remap) L2 norm (`norms`, `None`
    unless some spec needs cosine — see `_sparse_file_norms`). `nbytes`
    consequently reflects the post-OOV-drop nnz, which only feeds the
    coalesce-group size heuristic. `vocab`/`need_row_norms` are fixed
    RUN-WIDE (see `run_compute`'s `need_sparse_norms`) and carried through
    `.compact()` unchanged, so `.transfer()` needs no extra args beyond the
    `(r0, r1, device)` every corpus batch takes. This means a batch/filter-group made
    up entirely of `dot` searches still moves `row_norms` to the GPU whenever
    ANY search in the run needs cosine — a negligible extra transfer (one
    float per row in the batch) that a `dot` search's own `.score()` never
    reads, so it costs a little bandwidth, never correctness."""

    def __init__(
        self, row_offsets, indices, values, norms, vocab: np.ndarray, need_row_norms: bool,
        zero_gate_ok: bool = False, q_cache=None,
    ):
        self.row_offsets = row_offsets
        self.indices = indices
        self.values = values
        self.norms = norms
        self.vocab = vocab
        self.need_row_norms = need_row_norms
        # Whether this file's slices may use the cheap `raw == 0` no-overlap
        # gate (see `_zero_gate_file_ok`), and the run-wide `_SparseQueryCache`
        # for the signed fallback — both fixed per file / per run, carried
        # through `.compact()`/`_concat_sparse_batches` like `vocab`.
        self.zero_gate_ok = zero_gate_ok
        self.q_cache = q_cache
        # Optional file-wide weight range (max |weight|, min weight),
        # reused by transfer() to avoid per-slice reductions.
        self.value_range: tuple[float, float] | None = None

        # Optional pooled buffer and packed row offsets. Indices and values
        # are views of the buffer; row_offsets remains reader-owned.
        self.buffer = None
        self.pool_offsets: np.ndarray | None = None

        # GPU transfer stream (None: no transfers; False: multiple streams).
        self._read_stream = None

    def attach_buffer(self, buffer, pool_offsets: np.ndarray) -> None:
        self.buffer, self.pool_offsets = buffer, pool_offsets

    def detached(self) -> "SparseCorpusBatch":
        """This batch with arrays of its own, for a batch kept beyond its
        file's pool buffer."""
        out = SparseCorpusBatch(
            self.row_offsets, np.array(self.indices, copy=True),
            np.array(self.values, copy=True), self.norms, self.vocab,
            self.need_row_norms, self.zero_gate_ok, self.q_cache,
        )
        out.value_range = self.value_range
        return out

    @property
    def n_rows(self) -> int:
        return len(self.row_offsets) - 1

    @property
    def nbytes(self) -> int:
        # on-disk width (uint32 index + float32 value per nnz), not the
        # in-memory int64 index array torch requires — keeps this comparable
        # to the dense path's wire-byte estimate.
        return len(self.indices) * 8

    def compact(self, keep: np.ndarray) -> tuple["SparseCorpusBatch", np.ndarray]:
        row_offsets, indices, values, norms, orig_rows = _compact_sparse_rows(
            self.row_offsets, self.indices, self.values, self.norms, keep
        )
        if self.buffer is not None:
            # The compacted batch must not see the pool buffer, which goes
            # back to the pool independently of it.
            if np.may_share_memory(indices, self.indices):
                indices = np.array(indices, copy=True)
            if np.may_share_memory(values, self.values):
                values = np.array(values, copy=True)
        out = SparseCorpusBatch(
            row_offsets, indices, values, norms, self.vocab, self.need_row_norms,
            self.zero_gate_ok, self.q_cache,
        )
        out.value_range = self.value_range      # still bounds the kept rows
        return out, orig_rows

    def _pooled_csr(self, r0: int, r1: int, device: str):
        """Transfer a CSR row slice directly from its pooled host buffer to
        device, rebasing row offsets on the device without extra host copies.

        CUDA events prevent buffer reuse until all transfers complete.
        """
        import torch

        if self.buffer.released:
            raise RuntimeError("sparse batch read after its host buffer was released")
        lo, hi = int(self.row_offsets[r0]), int(self.row_offsets[r1])
        crow = torch.from_numpy(self.pool_offsets[r0 : r1 + 1]).to(device, non_blocking=True)
        col = torch.from_numpy(self.indices[lo:hi]).to(device, non_blocking=True)
        val = torch.from_numpy(self.values[lo:hi]).to(device, non_blocking=True)
        if crow.is_cuda:
            # From page-locked memory these copies are asynchronous (a pool
            # kept pageable by NOVA_BF_NO_SPARSE_PINNED copies synchronously);
            # the event covers them either way.
            stream = torch.cuda.current_stream(crow.device)
            done = torch.cuda.Event()
            done.record(stream)
            if self._read_stream == stream:
                # Same stream as every earlier slice: the latest event
                # covers them all.
                self.buffer.record_latest_read(done)
            elif self._read_stream is None:
                self.buffer.record_read(done)
                self._read_stream = stream
            else:
                self.buffer.record_read(done)
                self._read_stream = False     # mixed streams: keep every event
            crow = crow.sub_(lo) if lo else crow
        else:
            # On the CPU `.to` returns the pool's own memory: score from
            # copies, so nothing can see the buffer after its reuse.
            crow, col, val = crow - lo, col.clone(), val.clone()
        return torch.sparse_csr_tensor(crow, col, val, size=(r1 - r0, len(self.vocab)),
                                       check_invariants=False)

    def transfer(self, r0: int, r1: int, device: str) -> "SparseBatchSlice":
        import torch

        from nova_bf import sparse_host_pool

        if self.buffer is not None:
            Cb = self._pooled_csr(r0, r1, device)
        else:
            Cb = _sparse_batch_to_csr(self.row_offsets, self.indices, self.values, r0, r1, self.vocab, device)
        sparse_host_pool.note_slice(self.buffer is not None)
        row_norms = (
            torch.from_numpy(self.norms[r0:r1]).to(device, non_blocking=True)
            if self.need_row_norms else None
        )
        # Host-side weight range for the posting-list kernel (its overflow
        # check and the dense hot-token path's positivity requirement), so
        # neither needs a device reduction and sync. NaN propagates. Skipped
        # when the run never uses the kernel.
        vmax = vmin = None
        if self.q_cache is None or self.q_cache.kernel != "cusparse":
            lo, hi = int(self.row_offsets[r0]), int(self.row_offsets[r1])
            if hi > lo and _usable_value_range(self.value_range):
                vmax, vmin = self.value_range
            elif hi > lo:
                v = self.values[lo:hi]
                vmax, vmin = v.max(), v.min()
                vmax, vmin = float(np.maximum(vmax, -vmin)), float(vmin)
        return SparseBatchSlice(Cb, row_norms, self.zero_gate_ok, self.q_cache,
                                value_absmax=vmax, value_min=vmin)


# The zero-score no-overlap gate (`raw == 0` in `SparseBatchSlice.score`) is
# only valid when no product of a query value and a corpus value can flush to
# 0.0 in f32 (GPU denormal flush-to-zero would otherwise fake a structural
# miss): require min_positive(Q) * min_positive(C_file) above this. Real
# embedder weights (~1e-4..10) clear it by >20 orders of magnitude.
_ZERO_GATE_MIN_PRODUCT = 1e-30


# Max dense `(vocab, slice_rows)` corpus operand for swapped sparse scoring.
# Override with `NOVA_BF_SPARSE_SWAP_MAX` to force/avoid the fallback path.
# Read once so the branch cannot change mid-run
_SPARSE_SWAP_MAX_DENSE_BYTES = int(
    os.environ.get("NOVA_BF_SPARSE_SWAP_MAX", 512 << 20)
)


# How many times a prune THRESHOLD was actually applied, for the manifest:
# once per (slice, search) -- each member of a batch group counts on its own,
# so two searches over 14 slices give 28. A threshold that is still the
# all-sentinel warm-up value counts too: "applied" means passed to the packer,
# not that it removed anything.
# `NOVA_BF_NO_PRUNE` records what was permitted; this records what happened.
# Unlike the two Triton kernels, prune cannot decline at runtime -- but it can
# be permitted and never applied (no search reaches the pre-top-K path), and the
# switch alone could not tell those apart.
_PRUNE_APPLIED = {"count": 0}
# Where the GPU-feeding loop waits, in seconds since the process started: on
# the GPU (`sync_wait`: backpressure and end-of-batch drains). Read per file
# by the `per-file-extra` line.
_FEED_WAITS = {"sync_wait": 0.0}


def feed_wait_counters() -> dict:
    """A copy of `_FEED_WAITS`, for per-file logging."""
    return dict(_FEED_WAITS)


# Dense H2D: the resolved mode (`NOVA_BF_PINNED`), slices copied from
# page-locked memory, and slices copied on the copy stream (`prefetch`).
_DENSE_TRANSFER_STATS = {
    "mode": 2,
    "pinned_slices": 0,
    "copy_stream_slices": 0,
}


def _dense_transfer_mode() -> int:
    """Resolve dense H2D mode: pageable (0) or overlapped (2)."""
    raw = os.environ.get("NOVA_BF_PINNED", "2")
    try:
        mode = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"NOVA_BF_PINNED must be 0 (pageable) or 2 (overlapped), got {raw!r}"
        ) from exc
    if mode not in (0, 2):
        raise ValueError(
            f"NOVA_BF_PINNED must be 0 (pageable) or 2 (overlapped), got {raw!r}"
        )
    return mode


def dense_transfer_usage() -> dict:
    """Return the resolved dense-transfer policy and what actually ran."""
    return dict(_DENSE_TRANSFER_STATS)


def _reset_prune_instrumentation() -> None:
    _PRUNE_APPLIED["count"] = 0
    _LIVE_STATS.clear()
    twopass.reset()
    _reset_twopass_hints()
    _reset_certify_outcome()
    _DENSE_TRANSFER_STATS.update({
        "mode": _dense_transfer_mode(),
        "pinned_slices": 0,
        "copy_stream_slices": 0,
    })
    _close_resident_pools()


# Track how many query/slice rows survive pruning, overall and per search.
# `live` stays on-device and is read back once per file; `rows` is host-known.
# A group compacted by the file-level skip contributes its scored (live)
# query rows only, so `rows` is the compacted count, not the full height.
_LIVE_STATS: dict[int, dict] = {}


def _live_stats_add(m: int, live, n_rows: int) -> None:
    """Fold one member's per-slice liveness into its running counters."""
    st = _LIVE_STATS.get(m)
    if st is None:
        st = _LIVE_STATS[m] = {"live": None, "rows": 0, "slices": 0}
    import torch

    st["rows"] += n_rows
    st["slices"] += 1
    # `live` is uint8; sum into int64 explicitly — a uint8 accumulator would
    # wrap after 255 live rows and silently under-report.
    got = live.sum(dtype=torch.int64)
    st["live"] = got if st["live"] is None else st["live"] + got


def live_fractions() -> dict[int, dict]:
    """Read the accumulated counters back to the host, once per file.

    Returns `{member: {"live": int, "rows": int, "slices": int}}`. The device
    read is the only synchronization this instrumentation costs.
    """
    out = {}
    for m, st in _LIVE_STATS.items():
        out[m] = {
            "live": int(st["live"].item()) if st["live"] is not None else 0,
            "rows": st["rows"],
            "slices": st["slices"],
        }
    return out


# Which sparse code paths a run actually took for the manifest
_SPARSE_BRANCHES = {
    "scored_swapped": 0,      # dense corpus operand fit the budget
    "scored_chunked": 0,      # too big to fit whole; chunked dense (sparse_chunk: true, default)
    "scored_fallback": 0,     # too big to fit whole; CSR transpose path (sparse_chunk: false)
    "gate_zero": 0,           # cheap `raw == 0` no-overlap gate
    "gate_structural": 0,     # signed/stored-zero data: indicator spmm
    "scored_posting": 0,      # posting-list Triton kernel (scores + structural gate in one pass)
}


def _reset_sparse_branches() -> None:
    for key in _SPARSE_BRANCHES:
        _SPARSE_BRANCHES[key] = 0

# Row-block height for `_SparseQueryCache._csr`, as bytes of the transient
# `(rows, vocab)` bool it materializes per block. 64 MiB keeps the spike far
# below the dense `Q` it is derived from at any realistic vocabulary.
_CSR_BLOCK_BYTES = 64 << 20


def _cgroup_cpu_quota() -> int | None:
    """Return the CPU count allowed by the cgroup quota, or `None` if unlimited.

    This is separate from CPU affinity: quotas limit CPU time, not which CPUs
    the process can run on. Supports cgroup v2 and v1.
    """
    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max") as fh:
            quota, period = fh.read().split()[:2]
        if quota != "max":
            q, per = int(quota), int(period)
            if q > 0 and per > 0:
                return max(1, -(-q // per))  # ceil: a 1.5-cpu quota allows 2
    except Exception:  # noqa: BLE001 — absent, unreadable, or an odd layout
        pass
    try:  # cgroup v1
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fh:
            q = int(fh.read().strip())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fh:
            per = int(fh.read().strip())
        if q > 0 and per > 0:
            return max(1, -(-q // per))
    except Exception:  # noqa: BLE001
        pass
    return None


def _usable_cpu_count() -> int:
    """Return the CPUs this process can actually use.

    Unlike `os.cpu_count()`, this respects CPU affinity and cgroup quotas,
    avoiding oversubscribed thread pools in containers.

    Best-effort: failed probes are ignored.
    """
    n = os.cpu_count() or 1
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):  # not Linux, or not permitted
        pass
    quota = _cgroup_cpu_quota()
    if quota:
        n = min(n, quota)
    return max(1, n)


def _zero_gate_file_ok(values: np.ndarray, q_nonneg: bool, q_min_pos: float) -> bool:
    """Per corpus file: may `SparseBatchSlice.score` use the cheap
    `raw == 0` no-overlap gate for this file's slices?  True iff the query
    side is non-negative, this file's values are STRICTLY positive, and the
    smallest possible cross-product stays comfortably normal (see
    `_ZERO_GATE_MIN_PRODUCT`). Strictness matters twice over: a negative
    value allows cancellation zeros (real candidates), and a STORED-ZERO
    entry is a structural overlap that contributes 0 to the dot, so
    `raw == 0` would wrongly gate it — both fall back to the structural
    indicator path. `values` are the file's raw pre-coalesce entries —
    coalescing only ever SUMS same-sign values, so raw strict positivity
    implies scored positivity, and the raw min is a lower bound on the
    scored min (conservative).

    Zero-score documents (a known, deliberately unhandled difference from
    Qdrant): a document that shares a token with the query is a candidate even
    when its score comes out exactly 0.0 (a stored 0.0 weight, signed weights
    cancelling, or an underflowed product), so it can fill the bottom of a
    query's top-k at score 0.0. A query token whose weight is 0.0 does not
    count as an overlap, though, because the query is densified. Qdrant drops
    every exactly-0.0 candidate in unfiltered sparse search but keeps them under
    any filter, so neither rule matches it everywhere. This only shows up when
    a query has fewer than k positive-scoring documents AND a document's only
    overlap scores 0.0, which real non-negative SPLADE-style data essentially
    never produces (it needs stored zeros, e.g. from zero padding or weights
    rounded to 0 by low-precision storage), so it is left as is."""
    if not q_nonneg:
        return False
    if len(values) == 0:
        return True  # no entries -> nothing can overlap; the gate is vacuous
    vmin = float(values.min())
    if vmin <= 0.0:
        return False
    return q_min_pos * vmin > _ZERO_GATE_MIN_PRODUCT


def _dense_corpus_rows_per_chunk(Cb, element_size: int) -> int:
    """How many corpus rows may be densified as `(vocab, rows)` at once.

    ONE budget, shared by `_sparse_scores` and `SparseBatchSlice.
    _structural_no_overlap`, so the two can never disagree — scoring refusing
    the allocation while the overlap gate makes it anyway was a real hazard on
    signed data.
    """
    vocab = Cb.shape[1]
    return max(1, _SPARSE_SWAP_MAX_DENSE_BYTES // max(1, vocab * element_size))


def _sparse_dense_op_fits(Cb, element_size: int, cache) -> tuple[bool, int]:
    """Whether the run's dense corpus operand fits the swap-memory budget.

    Uses the configured batch size so all slices, including tails, make the
    same branch decision. Returns both the fit result and rows-per-chunk.
    """
    per = _dense_corpus_rows_per_chunk(Cb, element_size)
    target_rows = (cache.batch_size if cache else None) or Cb.shape[0]
    return per >= target_rows, per


def _dense_slice_t(Cb, values, row_ids=None):
    """Densify a coalesced CSR slice as `(vocab, n_rows)`.

    `values` controls the scattered entries. Callers that reuse the same sparsity
    pattern may pass precomputed `row_ids` to avoid repeating row expansion.
    """
    import torch

    col = Cb.col_indices()
    if row_ids is None:
        row_ids = torch.repeat_interleave(
            torch.arange(Cb.shape[0], device=col.device), Cb.crow_indices().diff()
        )
    out = torch.zeros((Cb.shape[1], Cb.shape[0]), dtype=values.dtype, device=values.device)
    out[col, row_ids] = values
    return out


def _iter_csr_row_chunk_bounds(Cb, per: int):
    """Yield CSR structure for each `per`-row chunk.

    Structure is separated from values so callers can reuse the same chunk
    boundaries for multiple value arrays. Carries `hi` forward to avoid an
    extra GPU->host sync per chunk. A zero-row input still yields one chunk.
    """
    n_rows = Cb.shape[0]
    crow, col = Cb.crow_indices(), Cb.col_indices()
    if n_rows == 0:
        yield crow[:1], col[:0], 0, 0, 0
        return
    lo = 0
    for r0 in range(0, n_rows, per):
        r1 = min(r0 + per, n_rows)
        hi = int(crow[r1])
        yield (crow[r0 : r1 + 1] - crow[r0]).contiguous(), col[lo:hi], lo, hi, r1 - r0
        lo = hi


def _csr_chunk_tensor(crow_chunk, col_chunk, values, lo, hi, rows, vocab):
    """Build one CSR chunk from precomputed row bounds.

    Centralizes chunk construction so callers can reuse the same structure with
    different value arrays.
    """
    import torch

    return torch.sparse_csr_tensor(
        crow_chunk, col_chunk, values[lo:hi],
        size=(rows, vocab), check_invariants=False,
    )


def _iter_csr_row_chunks(Cb, per: int, values):
    """Yield `per`-row CSR sub-tensors of `Cb`, covering it end to end, with
    `values` scattered into each.

    `values` supplies each chunk's stored entries — pass `Cb.values()` for
    real scores (`_sparse_scores`) or a ones tensor for a structural overlap
    indicator (`SparseBatchSlice._structural_no_overlap`), the two places
    that chunk a corpus slice's rows and need only ONE values array per
    chunk. Shared so the CSR row-range slicing itself — get right once —
    cannot drift between them; see `_iter_csr_row_chunk_bounds` for the
    structure-only form this wraps, used instead when a chunk boundary needs
    to produce more than one values array at once."""
    vocab = Cb.shape[1]
    for crow_chunk, col_chunk, lo, hi, rows in _iter_csr_row_chunk_bounds(Cb, per):
        yield _csr_chunk_tensor(crow_chunk, col_chunk, values, lo, hi, rows, vocab)


def _chunked_sparse_score_and_gate(Q, Cb, cache, per: int):
    """Yield `per`-row CSR chunks using the supplied stored values.

    Wraps `_iter_csr_row_chunk_bounds` for callers that need one values array
    per chunk.
    """
    import torch

    vocab = Cb.shape[1]
    q_csr, q_ind = cache.values(Q), cache.indicator(Q)
    vals = Cb.values()
    ones = torch.ones(vals.numel(), dtype=Q.dtype, device=Q.device)
    score_parts, gate_parts = [], []
    for crow_chunk, col_chunk, lo, hi, rows in _iter_csr_row_chunk_bounds(Cb, per):
        vals_sub = _csr_chunk_tensor(crow_chunk, col_chunk, vals, lo, hi, rows, vocab)
        ind_sub = _csr_chunk_tensor(crow_chunk, col_chunk, ones, lo, hi, rows, vocab)
        row_ids = torch.repeat_interleave(
            torch.arange(rows, device=col_chunk.device), crow_chunk.diff()
        )
        score_parts.append(
            torch.matmul(q_csr, _dense_slice_t(vals_sub, vals_sub.values(), row_ids)))
        gate_parts.append(
            torch.matmul(q_ind, _dense_slice_t(ind_sub, ind_sub.values(), row_ids)) == 0)
    raw = score_parts[0] if len(score_parts) == 1 else torch.cat(score_parts, dim=1)
    no_overlap = gate_parts[0] if len(gate_parts) == 1 else torch.cat(gate_parts, dim=1)
    return raw, no_overlap


class _SparseQueryCache:
    """Lazily cached representations of the run-wide sparse query matrix.

    Assumes every sparse spec shares the same `Q`; `rows` subsets are applied
    after scoring. If specs can ever receive different query tensors, this cache
    must be keyed by `Q`.

    Caches:
      values:    CSR query values for swapped sparse scoring.
      indicator: CSR query structure with ones for overlap checks.

    Both are SPARSE — they cost nnz, not `n_q * vocab`. Nothing dense-shaped
    belongs here: a cached `(vocab, n_q)` float32 doubles the biggest resident
    tensor on the GPU, which is what OOM'd the dot+cosine fineweb run (see the
    note on `Q_gpu_by_vt` in `run_compute`). The fallback path's contiguous
    `Q.T` used to live here and was removed for exactly that reason — see
    `_sparse_scores`.
    """

    def __init__(self, batch_size: int | None = None, sparse_chunk: bool = True):
        self._values = None
        self._indicator = None
        self.batch_size = batch_size
        # Default to the production chunked sparse path; callers can explicitly opt out.
        self.sparse_chunk = sparse_chunk
        # `params.sparse_kernel`: "auto" uses the posting-list kernel wherever it
        # can run (CUDA + Triton), "posting" requires it, "cusparse" never uses it.
        # The class default is "cusparse" so code that builds slices directly
        # (tests, harnesses) keeps the established path; `run_compute` applies
        # the config's choice (default "auto").
        self.kernel = "cusparse"

    def _csr(self, Q, vals_from_pattern):
        """Build CSR from `Q`'s nonzero pattern in row blocks.

        Blocking avoids materializing the full `(n_q, vocab)` boolean mask, bounding
        temporary memory by block height while producing identical CSR output.
        """
        import torch

        n_q, vocab = Q.shape
        rows_per = max(1, _CSR_BLOCK_BYTES // max(1, vocab))
        crow = torch.zeros(n_q + 1, dtype=torch.int64, device=Q.device)
        cols, vals = [], []
        base = 0
        for r0 in range(0, n_q, rows_per):
            r1 = min(r0 + rows_per, n_q)
            blk = Q[r0:r1]
            nz = blk != 0
            # Blocks preserve row-major order, so concatenation remains valid CSR order.
            counts = nz.sum(1)
            torch.cumsum(counts, 0, out=crow[r0 + 1 : r1 + 1])
            crow[r0 + 1 : r1 + 1] += base
            base = int(crow[r1])
            r, c = nz.nonzero(as_tuple=True)
            cols.append(c)
            vals.append(vals_from_pattern(blk, r, c))
            del nz, counts, r, c, blk
        return torch.sparse_csr_tensor(
            crow,
            torch.cat(cols) if cols else torch.zeros(0, dtype=torch.int64,
                                                     device=Q.device),
            torch.cat(vals) if vals else torch.zeros(0, dtype=Q.dtype,
                                                     device=Q.device),
            size=(n_q, vocab), check_invariants=False,
        )

    def values(self, Q):
        if self._values is None:
            self._values = self._csr(Q, lambda Q, r, c: Q[r, c])
        return self._values

    def indicator(self, Q):
        if self._indicator is None:
            import torch

            self._indicator = self._csr(
                Q, lambda Q, r, c: torch.ones(c.numel(), dtype=Q.dtype, device=Q.device)
            )
        return self._indicator


@dataclass
class SparseBatchSlice:
    """One on-device slice of a sparse corpus batch.

    `score()` marks every `(query, row)` cell with NO shared nonzero dimension
    as `-inf` rather than letting it surface as a real `0.0` hit. Sparse
    retrieval engines (Qdrant's inverted index included) can only ever return
    documents that share at least one token with the query — a zero-overlap
    document isn't "score zero", it's not a candidate at all. Without this,
    any query whose (post-filter) overlap set is smaller than k gets its
    top-K padded with arbitrary tie-ordered 0.0-score rows, which then
    pollute recall numbers computed against this ground truth. `-inf` rides
    the exact machinery that already exists for filtered-out cells: sunk by
    `_merge_topk`, truncated by the `valid = sc > -inf` write path, tallied
    by `warn_if_short`.

    The gate is SEMANTICALLY structural (shared nonzero dims), never
    `score == 0.0` in general — a signed sparse embedding can produce a
    genuine 0.0 from overlapping dimensions that cancel, and that row is a
    real candidate. Two implementations, selected per file by
    `zero_gate_ok` (see `_zero_gate_file_ok`):
    - Non-negative data (ReLU'd embedders like mGTE): cancellation is
      impossible, so `raw == 0` IS the structural gate — free, no extra
      matmul, underflow fenced by `_ZERO_GATE_MIN_PRODUCT`.
    - Signed data: an indicator spmm — the run-wide query-pattern CSR
      (`_SparseQueryCache.indicator`, built once) against this slice's densified
      indicator, counting shared dims exactly as before.

    The scoring spmm itself runs ONCE per slice regardless of how many
    metrics score it: `_masked_raw` caches the dot-scale, `-inf`-masked
    product, and `cosine` is derived from it by two scalar divisions (per
    corpus row, per query) — `-inf / positive == -inf`, so the gate survives
    the derivation. At ~200 nnz/row × 100k queries the second spmm was ~a
    third of all GPU work in the fineweb sparse GT run; the divisions are
    bandwidth-trivial. Trade-off: a cosine-ONLY run now briefly holds two
    (n_q, n_rows) matrices (the cached raw + the derived copy) where it
    previously held one — bounded by `sparse_batch_size`, and dwarfed by
    the spmm saved in the mixed-metric configs this cache exists for."""

    Cb: object  # torch.Tensor, sparse CSR (n_rows, vocab)
    row_norms: object  # torch.Tensor | None
    zero_gate_ok: bool = False  # may `raw == 0` stand in for the structural gate?
    q_cache: object = None  # run-wide _SparseQueryCache; lazy local if None
    # Host-computed max |weight| and min weight of this slice (None: unknown;
    # the posting-list kernel then reduces on the device or skips the hot path)
    value_absmax: float | None = None
    value_min: float | None = None
    _masked_raw: object = None  # lazy dot-scale masked (n_q, n_rows) — see docstring
    # Block-max skipping (prototype, `params.sparse_block_skip`): a packed
    # threshold key per raw query row, set by `_process_batch_group` only
    # when `_sparse_skip_readers` proves every reader of this slice's raw
    # matrix is an unscaled dot search: the per-raw-row MINIMUM of the
    # readers' effective thresholds (own state raised to any exchanged
    # cross-worker threshold, `_thr`; see `_skip_threshold`). With it, `_masked_raw` may hold
    # -inf (or, elided, nothing) for cells proven below every reader's
    # threshold, so it is NOT a general raw matrix any more.
    skip_thr: object = None
    # The slice's `sparse_block_skip.SkipMask` when skipping ran. If it is
    # `elided`, dead cells of `_masked_raw` are UNWRITTEN until
    # `skip_mask.materialize()`; a reader may read the raw without
    # materializing only through a mask-aware top-k (every skip reader checks).
    skip_mask: object = None
    _raw_served: bool = False

    @property
    def n_rows(self) -> int:
        return self.Cb.shape[0]

    def _structural_no_overlap(self, Q):
        """Return where query and corpus sparse patterns have no shared entries.

        Densifies the corpus-side indicator; oversized slices are row-chunked to
        stay within the same memory budget used by `_sparse_scores`.
        """
        import torch

        q_ind = (self.q_cache or _SparseQueryCache()).indicator(Q)

        # Use the run-wide sparse batch size
        fits, per = _sparse_dense_op_fits(self.Cb, Q.element_size(), self.q_cache)
        ones = torch.ones(self.Cb.values().numel(), dtype=Q.dtype, device=Q.device)
        if fits:
            return torch.matmul(q_ind, _dense_slice_t(self.Cb, ones)) == 0

        # Chunk corpus rows to bound the dense indicator size.
        parts = [torch.matmul(q_ind, _dense_slice_t(sub, sub.values())) == 0
                 for sub in _iter_csr_row_chunks(self.Cb, per, ones)]
        return torch.cat(parts, dim=1)

    def _posting_raw(self, Q, cache):
        """Return dot-product scores with excluded entries masked to -inf.
        Fall back to cuSPARSE if the posting-list kernel is unavailable or
        fails. Raise instead if the posting-list kernel is explicitly required."""
        if cache.kernel == "cusparse":
            return None
        from nova_bf import sparse_posting_triton
        from nova_bf.twopass import is_oom

        oom = False
        try:
            q_csr = cache.values(Q)
            why = sparse_posting_triton.decline_reason(q_csr, self.Cb, self.value_absmax)
            if why is not None:
                if cache.kernel == "posting":
                    raise RuntimeError(
                        f"params.sparse_kernel='posting' but the posting-list "
                        f"kernel cannot run: {why}")
                return None
            if self.skip_thr is None:
                raw = sparse_posting_triton.scores(q_csr, self.Cb, cmin=self.value_min)
            else:
                raw, self.skip_mask = sparse_posting_triton.scores(
                    q_csr, self.Cb, cmin=self.value_min, skip_thr=self.skip_thr,
                    return_skip=True)
            sparse_posting_triton.note_kernel_slice()
            return raw
        except Exception as exc:
            if cache.kernel == "posting":
                raise
            if is_oom(exc):
                # Not a kernel fault: this slice goes to the cuSPARSE path
                # (its densified operand is chunked under a byte budget); the
                # cache is emptied below, once the failed attempt's tensors
                # (held by this traceback) are released.
                oom = True
            else:
                # Off for the rest of the run (idempotent: `scores` has
                # already disabled it for a mismatch, a failed check or a
                # failed launch; this also covers any other failure).
                sparse_posting_triton.kernel_disable(f"{type(exc).__name__}: {exc}")
                sparse_posting_triton.note_decline("kernel failure")
        if oom:
            import torch

            sparse_posting_triton.note_oom()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return None

    def score(self, Q, metric: str, q_norms=None, scale_in_packer: bool = False):
        if self._masked_raw is None:
            cache = self.q_cache = self.q_cache or _SparseQueryCache()
            raw = self._posting_raw(Q, cache)
            if raw is not None:
                _SPARSE_BRANCHES["scored_posting"] += 1
                self._masked_raw = raw
        if self._masked_raw is None:
            _SPARSE_BRANCHES["gate_zero" if self.zero_gate_ok
                             else "gate_structural"] += 1

            # Resolve one cache for the whole score call so query CSR work is shared.
            cache = self.q_cache = self.q_cache or _SparseQueryCache()

            # Match the same dense/chunked dispatch used by the scoring helpers.
            fits, per = _sparse_dense_op_fits(self.Cb, Q.element_size(), cache)
            if not self.zero_gate_ok and not fits and cache.sparse_chunk:
                # Signed sparse data needs scores and structural overlap over the
                # same chunks, so compute them together to avoid duplicate work.
                raw, no_overlap = _chunked_sparse_score_and_gate(Q, self.Cb, cache, per)
                _SPARSE_BRANCHES["scored_chunked"] += 1
            else:
                raw = _sparse_scores(Q, self.Cb, cache)
                no_overlap = (raw == 0) if self.zero_gate_ok else self._structural_no_overlap(Q)
            self._masked_raw = raw.masked_fill_(no_overlap, float("-inf"))
        if self.skip_mask is not None and (self._raw_served or metric != "dot"):
            # Defensive: only the first dot read may see unwritten dead cells.
            self.skip_mask.materialize()
        self._raw_served = True
        if metric == "dot":
            return self._masked_raw

        # Cosine uses a new tensor so the cached dot scores remain unchanged.
        return self._masked_raw.div(self.row_norms.clamp_min(1e-12)[None, :]).div_(q_norms[:, None])


# Set the first time `_concat_dense_batches` widens a mixed-dtype group, so the
# notice is logged once per process rather than once per coalesced group.
_MIXED_DENSE_DTYPE_LOGGED = False


def _concat_dense_batches(batches: list[DenseCorpusBatch]) -> DenseCorpusBatch:
    """Concatenate dense corpus batches while preserving/promoting storage dtype.

    Mixed float16/float32 batches promote to float32; this does not affect
    scoring because all slices are converted to float32 before scoring.
    """
    global _MIXED_DENSE_DTYPE_LOGGED

    if len(batches) == 1:
        # Nothing to join: reuse the file's array instead of copying it on
        # the host (with its pool buffer, so copies from it are recorded
        # there). One dtype means no widening either.
        return DenseCorpusBatch(np.ascontiguousarray(batches[0].arr), batches[0].buffer)
    dtypes = [b.arr.dtype for b in batches]
    common = np.result_type(*dtypes) if dtypes else np.dtype(np.float32)
    if len(set(dtypes)) > 1:
        if not _MIXED_DENSE_DTYPE_LOGGED:
            _MIXED_DENSE_DTYPE_LOGGED = True
            logger.info(
                "corpus files disagree on the stored dense vector width (%s); "
                "coalesced batches are widened to %s — widening is exact, so "
                "scores are unaffected",
                ", ".join(sorted({str(d) for d in dtypes})), common,
            )
        batches = [
            b if b.arr.dtype == common
            else DenseCorpusBatch(b.arr.astype(common, copy=False))
            for b in batches
        ]
    return DenseCorpusBatch(np.concatenate([b.arr for b in batches], axis=0))


def _concat_sparse_batches(batches: list[SparseCorpusBatch]) -> SparseCorpusBatch:
    """Concatenate several files' (already union-compacted) `SparseCorpusBatch`
    rows into one combined CSR — the sparse analog of `_concat_dense_batches`.
    `indices`/`values`/`norms` are simple per-nnz/per-row concatenations, but
    `row_offsets` (CSR's cumulative nnz-per-row counts) can't just be
    concatenated as-is — every batch after the first restarts counting from
    0, so naive concatenation would produce a non-monotonic, garbage offset
    array. Each subsequent batch's offsets get shifted by the running total
    nnz seen so far, and its own leading `0` entry is dropped (it would
    exactly duplicate the previous batch's final, already-accumulated
    offset). `vocab`/`need_row_norms` are fixed run-wide (see
    `SparseCorpusBatch`'s own docstring), so the first batch's copy is
    authoritative for all of them."""
    if len(batches) == 1:
        # Nothing to join: reuse the file's arrays instead of copying them.
        b = batches[0]
        out = SparseCorpusBatch(
            b.row_offsets.astype(np.int64, copy=False), np.ascontiguousarray(b.indices),
            np.ascontiguousarray(b.values),
            None if b.norms is None else np.ascontiguousarray(b.norms),
            b.vocab, b.need_row_norms, bool(b.zero_gate_ok), b.q_cache,
        )
        out.value_range = b.value_range
        if b.buffer is not None:
            out.attach_buffer(b.buffer, b.pool_offsets)
        return out
    indices = np.concatenate([b.indices for b in batches])
    values = np.concatenate([b.values for b in batches])
    norms = np.concatenate([b.norms for b in batches]) if batches[0].norms is not None else None
    offsets_parts = [batches[0].row_offsets]
    running_nnz = int(batches[0].row_offsets[-1])
    for b in batches[1:]:
        offsets_parts.append(b.row_offsets[1:] + running_nnz)
        running_nnz += int(b.row_offsets[-1])
    row_offsets = np.concatenate(offsets_parts).astype(np.int64)
    out = SparseCorpusBatch(
        row_offsets, indices, values, norms, batches[0].vocab, batches[0].need_row_norms,
        # A coalesced group may mix files: the cheap gate needs EVERY part
        # to qualify; the indicator holder is run-wide, any part's copy works.
        all(b.zero_gate_ok for b in batches), batches[0].q_cache,
    )
    # The joined range bounds every part; parts with no values add nothing,
    # and a part with values but no range leaves the join without one.
    ranges = [b.value_range for b in batches if len(b.values)]
    if ranges and all(r is not None for r in ranges):
        out.value_range = (max(r[0] for r in ranges), min(r[1] for r in ranges))
    return out


@dataclass
class MultiVectorQuery:
    """The query side of a multivector (MaxSim) search, held on-device: every
    query's token vectors stacked into one `(total_query_tokens, D)` matrix
    (`flat`) plus a length-`n_q+1` token-offset array (`offsets`), so query `q`'s
    tokens are `flat[offsets[q]:offsets[q+1]]`. This is what a spec's `Q` is for
    a multivector search — passed through `_process_batch_group` unchanged to
    `MultiVectorBatchSlice.score`. Both implementations (torch and the hybrid
    Triton reducer) tile the query axis by whole queries (`query_block`) to
    bound their per-slice intermediate. `n_q` is stored explicitly because a
    trailing run of zero-token queries is unrecoverable from `flat`.

    `offsets` (device) drives the on-device ragged boundaries; `offsets_cpu`
    (the same values, host numpy) drives the Python block-loop slicing so
    `int(offsets[qs])` never forces a per-block CUDA→CPU sync (see `score`)."""

    flat: object       # torch.Tensor (total_query_tokens, D)
    offsets: object    # torch.Tensor (n_q + 1,) int64, ON DEVICE — for reductions
    offsets_cpu: object  # np.ndarray (n_q + 1,) int64 — for host block-loop slicing (no sync)
    n_q: int
    query_block: int | None  # queries per query-axis tile (None = all at once)
    kernel: str = "torch"  # torch reference, fused Triton, or compatible auto-selection

    @cached_property
    def max_block_tokens(self) -> int:
        """Largest actual token count in any whole-query score block."""
        block = self.query_block or self.n_q
        if self.n_q == 0:
            return 0
        return max(
            int(self.offsets_cpu[min(start + block, self.n_q)])
            - int(self.offsets_cpu[start])
            for start in range(0, self.n_q, block)
        )

    @cached_property
    def flat_normalized(self):
        """Per-token L2-normalized copy of `flat`, built once per run.

        Cosine scoring previously re-ran `F.normalize` on the query block
        inside every (slice x block) iteration — identical output every time,
        since `F.normalize` is strictly row-wise. Caching trades one extra
        Q-sized tensor (never materialized on a dot-only run — this property
        is lazy) for eliminating that per-slice recompute; row-slicing this
        cached copy is bit-identical to normalizing the slice."""
        import torch.nn.functional as F

        return F.normalize(self.flat, dim=1)


def _segment_max_over_cols(P, col_group, n_groups: int):
    """`P` is `(rows, n_cols)`; `col_group` maps each column to a group id in
    `[0, n_groups)`. Returns `(rows, n_groups)` where entry `(r, g)` is the MAX
    of `P[r, cols-in-group-g]`, or `-inf` for a group with no columns (a
    zero-token doc — its `-inf` propagates through the later sum, marking it a
    non-candidate exactly like the sparse no-overlap gate). Ragged segment-max
    via `scatter_reduce_(amax)`, which runs on CPU and GPU alike."""
    import torch

    out = torch.full((P.shape[0], n_groups), float("-inf"), dtype=P.dtype, device=P.device)
    idx = col_group.unsqueeze(0).expand(P.shape[0], -1)
    out.scatter_reduce_(1, idx, P, reduce="amax", include_self=True)
    return out


class MultiVectorCorpusBatch:
    """Decoded multivector corpus tokens for one file, ragged: `flat_tokens`
    is `(total_tokens, D)` and `doc_offsets` (length `n_rows+1`) delimits each
    doc's token span. Exposes the same `.n_rows`/`.nbytes`/`.compact`/
    `.transfer` surface as `Dense`/`SparseCorpusBatch` so `run_compute`'s
    per-file loop never branches on vector_type. Query-axis tiling
    (`query_block`) lives on the query object (`MultiVectorQuery`), NOT here —
    a corpus batch has no business knowing how the query set is tiled."""

    def __init__(self, doc_offsets: np.ndarray, flat_tokens: np.ndarray):
        self.doc_offsets = doc_offsets
        self.flat_tokens = flat_tokens

    @property
    def n_rows(self) -> int:
        return len(self.doc_offsets) - 1

    @property
    def nbytes(self) -> int:
        return int(self.flat_tokens.nbytes)

    def compact(self, keep: np.ndarray) -> tuple["MultiVectorCorpusBatch", np.ndarray]:
        doc_offsets, flat_tokens, orig_rows = _compact_multivector_rows(
            self.doc_offsets, self.flat_tokens, keep
        )
        return MultiVectorCorpusBatch(doc_offsets, flat_tokens), orig_rows

    def transfer(
        self, r0: int, r1: int, device: str, *, pin_memory: bool = False
    ) -> "MultiVectorBatchSlice":
        import torch

        t0, t1 = int(self.doc_offsets[r0]), int(self.doc_offsets[r1])
        # doc_offsets for this slice, rebased so the slice's first token is 0.
        local_off_cpu = torch.from_numpy(
            (self.doc_offsets[r0 : r1 + 1] - t0).astype(np.int64, copy=False)
        )
        flat_cpu = torch.from_numpy(self.flat_tokens[t0:t1])
        if pin_memory:
            local_off_cpu = local_off_cpu.pin_memory()
            flat_cpu = flat_cpu.pin_memory()
        local_off = local_off_cpu.to(device, non_blocking=True)
        flat = flat_cpu.to(device, non_blocking=True)
        return MultiVectorBatchSlice(flat, local_off)


@dataclass
class MultiVectorBatchSlice:
    """One on-device slice of a multivector corpus batch. `score()` computes
    the MaxSim score matrix `(n_q, n_rows)` — the SAME shape every other
    slice type returns, so `_merge_topk`, the shared loop, and merge all work
    unchanged.

    MaxSim(q, d) = sum over q's tokens of (max over d's tokens of q_tok . d_tok).
    The established torch path computes per-query-axis tiles and materializes
    `(block_query_tokens × slice_doc_tokens)` product `P`, then performs two
    ragged reductions. The hybrid `triton_reduce` path retains that cuBLAS
    product but fuses both reductions into one kernel. A zero-token query or document 
    is `-inf`in every implementation.

    `dot` (Qdrant's default) uses the raw tokens; `cosine` L2-normalizes every
    token (query and corpus) FIRST — genuinely a separate matmul, not a
    scalar rescale of the dot result, because normalizing changes each token's
    per-token argmax. The scoring runs once per distinct metric via
    `_process_batch_group`'s `score_cache`, so a dot-only run never pays the
    cosine normalization."""

    flat: object       # torch.Tensor (slice_total_tokens, D)
    doc_offsets: object  # torch.Tensor (n_rows + 1,) int64, rebased to 0

    @property
    def n_rows(self) -> int:
        return self.doc_offsets.shape[0] - 1

    def record_stream(self, stream) -> None:
        """Keep transfer-stream allocations alive through their consumer."""
        self.flat.record_stream(stream)
        self.doc_offsets.record_stream(stream)

    def score(self, Q: "MultiVectorQuery", metric: str, q_norms=None,
              scale_in_packer: bool = False):
        # `q_norms` is unused: it's the per-query cosine scalar the dense/sparse
        # slices take, but multivector cosine normalizes each TOKEN (not a
        # per-query rescale), so there's no scalar to apply. The parameter stays
        # for the uniform `slice.score(Q, metric, q_norms)` interface the shared
        # loop calls across every vector_type.
        import torch
        import torch.nn.functional as F

        if metric not in ("dot", "cosine"):
            raise ValueError(
                f"multivector metric must be 'dot' or 'cosine', got {metric!r}"
            )
        dev = self.flat.device
        n_rows = self.n_rows
        n_q = Q.n_q
        if n_rows == 0 or self.flat.shape[0] == 0:
            # No corpus tokens in this slice — every doc is a non-candidate.
            return torch.full(
                (n_q, n_rows), float("-inf"), dtype=self.flat.dtype, device=dev
            )
        if Q.flat.shape[0] == 0:
            # Every query is zero-token — all remain non-candidates.
            return torch.full(
                (n_q, n_rows), float("-inf"), dtype=self.flat.dtype, device=dev
            )
        if Q.flat.shape[0] and Q.flat.shape[1] != self.flat.shape[1]:
            raise ValueError(
                f"multivector token dim mismatch: query D={Q.flat.shape[1]} vs "
                f"corpus D={self.flat.shape[1]} — the query and corpus multivector "
                "columns must share one token dimension"
            )

        C = F.normalize(self.flat, dim=1) if metric == "cosine" else self.flat
        triton_compatible = (
            dev.type == "cuda"
            and Q.flat.device == dev
            and self.flat.dtype == torch.float32
            and Q.flat.dtype == torch.float32
            and self.flat.shape[1] > 0
        )
        selected_kernel = Q.kernel
        if selected_kernel != "torch":
            if triton_compatible:
                try:
                    from nova_bf.multivector_kernels import (
                        fused_ragged_maxsim_reduce,
                        offsets_fit_int32,
                    )
                except ImportError as exc:
                    if selected_kernel == "triton_reduce":
                        raise RuntimeError(
                            f"params.multivector_kernel={selected_kernel!r} requires Triton; "
                            "install a CUDA PyTorch distribution that includes it"
                        ) from exc
                    selected_kernel = "torch"
                else:
                    if selected_kernel == "auto":
                        selected_kernel = "triton_reduce"
            elif selected_kernel == "triton_reduce":
                raise RuntimeError(
                    f"params.multivector_kernel={selected_kernel!r} requires same-device CUDA "
                    "float32 query/document tokens with a positive token dimension"
                )
            else:
                selected_kernel = "torch"

        out = torch.full(
            (n_q, n_rows), float("-inf"), dtype=self.flat.dtype, device=dev
        )
        # Only the torch reference needs a token->doc map; the hybrid Triton
        # reducer consumes the contiguous offsets directly.
        col_doc = None
        if selected_kernel != "triton_reduce":
            col_doc = torch.repeat_interleave(
                torch.arange(n_rows, device=dev), self.doc_offsets.diff()
            )
        qoff = Q.offsets            # device — feeds the on-device reductions below
        qoff_cpu = Q.offsets_cpu    # host — feeds the Python block-loop bounds (no CUDA sync)
        # Row-slicing the run-wide normalized cache is bit-identical to
        # normalizing each block (F.normalize is strictly row-wise) and skips
        # a per-(slice x block) recompute.
        q_source = Q.flat_normalized if metric == "cosine" else Q.flat
        block = Q.query_block or n_q
        for qs in range(0, n_q, block):
            qe = min(qs + block, n_q)
            t0, t1 = int(qoff_cpu[qs]), int(qoff_cpu[qe])  # host read: no per-block device sync
            if t1 == t0:
                continue  # every query in this block is zero-token -> left -inf (see below)
            Qb = q_source[t0:t1]
            P = Qb @ C.T                                   # (block_q_tokens, slice_doc_tokens)
            # Triton uses int32 pointer offsets, so oversized blocks could wrap. 
            # Fall back only for that block; ragged token counts mean others may still fit.
            if selected_kernel == "triton_reduce" and offsets_fit_int32(
                P.shape[0], P.shape[1], qe - qs, n_rows, out.stride(0)
            ):
                # Written straight into this block's rows of `out` (the kernel
                # takes a row stride) — no separate device-to-device copy.
                fused_ragged_maxsim_reduce(
                    P,
                    qoff,
                    self.doc_offsets,
                    query_start=qs,
                    query_token_base=t0,
                    n_queries=qe - qs,
                    out=out[qs:qe],
                )
                continue
            if col_doc is None:
                # Only reachable on the decline above: the kernel path skips
                # building this map, so materialize it now and keep it for any
                # later block that also declines.
                logger.warning(
                    "multivector: a %s similarity tile overflows the fused "
                    "reducer's int32 pointer arithmetic; using the torch "
                    "reference for this query block. Lowering "
                    "params.multivector_budget_mib shrinks query tiles and "
                    "slices; a single document over the budget always takes "
                    "this path.",
                    tuple(P.shape),
                )
                col_doc = torch.repeat_interleave(
                    torch.arange(n_rows, device=dev), self.doc_offsets.diff()
                )
            M = _segment_max_over_cols(P, col_doc, n_rows)  # (block_q_tokens, n_rows)
            # Segment-SUM over each query's tokens, written STRAIGHT into this
            # block's output rows (zeroed first): `index_add_` into the `out`
            # view avoids a separate `(block_queries × n_rows)` temporary — at
            # scale (n_q=100k, a large corpus batch) that temporary equals the
            # output-slice size, a multi-GB transient on the GPU. A non-candidate
            # doc's `-inf` in `M` sums to `-inf`, surviving as a non-candidate.
            counts = qoff[qs + 1 : qe + 1] - qoff[qs:qe]   # tokens per query in this block
            row_q = torch.repeat_interleave(torch.arange(qe - qs, device=dev), counts)
            dest = out[qs:qe]
            dest.zero_()
            dest.index_add_(0, row_q, M)
            # A ZERO-TOKEN query has no tokens to score, so it retrieves nothing:
            # mark it a non-candidate (-inf) EVERYWHERE — identical to a whole
            # zero-token block (the `continue` above) and to the sparse
            # zero-support gate. Without this, a zero-token query sharing a block
            # with a non-empty one would keep the `dest.zero_()` value (0.0
            # against every doc) and its top-K would fill with arbitrary tied
            # 0.0-score rows — AND the result would depend on how `query_block`
            # happens to tile the query axis (a pure performance knob), breaking
            # tiling-invariance. Qdrant rejects zero-token multivector queries
            # outright; nova-bf instead returns them cleanly as "no hits".
            # Unconditional (no `.any()` guard): when no query is zero-token the
            # mask is all-False and this is a no-op scatter — cheaper than the
            # `bool(...)` guard, which would force a device->host sync every
            # query block on the GPU.
            dest[counts == 0] = float("-inf")
        return out


def _concat_multivector_batches(batches: list["MultiVectorCorpusBatch"]) -> "MultiVectorCorpusBatch":
    """Concatenate several files' (already union-compacted) multivector batches
    into one — the ragged analog of `_concat_sparse_batches`. `flat_tokens` is a
    plain per-token concatenation; `doc_offsets` are shifted by the running
    token total and their duplicate leading `0` dropped, exactly as CSR
    row_offsets are."""
    # Skip zero-ROW token arrays before concatenating: an all-zero-token corpus
    # shard decodes to a width-0 `(0, 0)` `flat_tokens` (the decoder can't infer
    # D with no tokens — see `multivector_to_ragged`), which would otherwise make
    # `np.concatenate(..., axis=1-mismatch)` throw against real `(m, D)` shards.
    # A zero-row array contributes no tokens anyway; its docs still exist as rows
    # and ride along via `doc_offsets` below (they score `-inf`, non-candidates).
    # This mirrors `load_queries_multivector`'s own `nonempty` guard on the query
    # side. If EVERY part is empty the group has no tokens at all, so the width is
    # irrelevant (`MultiVectorBatchSlice.score` short-circuits on 0 tokens).
    if len(batches) == 1:
        # Nothing to join: reuse the file's arrays instead of copying them.
        b = batches[0]
        return MultiVectorCorpusBatch(b.doc_offsets.astype(np.int64, copy=False),
                                      np.ascontiguousarray(b.flat_tokens))
    flat_parts = [b.flat_tokens for b in batches if b.flat_tokens.shape[0] > 0]
    flat = np.concatenate(flat_parts, axis=0) if flat_parts else batches[0].flat_tokens
    offsets_parts = [batches[0].doc_offsets]
    running = int(batches[0].doc_offsets[-1])
    for b in batches[1:]:
        offsets_parts.append(b.doc_offsets[1:] + running)
        running += int(b.doc_offsets[-1])
    doc_offsets = np.concatenate(offsets_parts).astype(np.int64)
    return MultiVectorCorpusBatch(doc_offsets, flat)


def _subset_for(cache: dict, ordinals, sel_cols):
    """Return `ordinals[sel_cols]`, cached by the selected-column tensor.

    Keying on `sel_cols` lets filtered members reuse the same ordinal subset;
    identity is rechecked to guard against Python object-id reuse.
    """
    got = cache.get(id(sel_cols))
    if got is not None and got[0] is sel_cols:
        return got[1]
    sub = ordinals[sel_cols]
    cache[id(sel_cols)] = (sel_cols, sub)
    return sub


def _seed_ascending_rank(cache: dict, ordinals) -> None:
    """Enter the rank of strictly ascending `ordinals` in a `_rank_for` cache.

    The rank of strictly ascending ordinals is 0, 1, 2, ..., so this is the
    vector `rank_of` would return, made without its device sort."""
    import torch

    cache[id(ordinals)] = (ordinals, torch.arange(
        ordinals.numel(), dtype=torch.int32, device=ordinals.device))


def _rank_for(cache: dict, ordinals):
    """Return `rank_of(ordinals)`, cached by tensor identity.

    The cache retains the tensor and rechecks identity so Python `id()` reuse
    cannot return a rank computed for a different ordinal vector.
    """
    got = cache.get(id(ordinals))
    if got is not None and got[0] is ordinals:
        return got[1]
    rank = topk_triton.rank_of(ordinals)
    cache[id(ordinals)] = (ordinals, rank)
    return rank


def _merge_topk(top_key, top_enc, parts: list[tuple], k: int, thr=None):
    """Merge candidate parts into the running packed-key top-k state.

    parts contains (keys, encoded, live) triples accumulated in corpus order.
    Keys are packed (score, ordinal) int64 values, providing score order and
    deterministic tie-breaking.

    With `thr`, rows that cannot improve the state are pruned and never read.
    Dead cells in partially-live rows are neutralized below both real keys and
    state sentinels. `thr` is updated in place.

    Results are independent of part boundaries and flush timing. Callers must
    use the returned state tensors, since some paths update in place and others
    return new tensors.
    """
    import torch

    from nova_bf import merge_triton

    live_any = None
    if thr is None:
        # Unpruned flushes cannot contain parts with dead/uninitialized rows.
        # A real raise, not `assert`: `python -O` drops asserts, and what this
        # guards is silently wrong ground truth rather than a crash.
        if any(l is not None for _, _, l in parts):
            raise RuntimeError(
                "pruned parts reached an unpruned flush — dead rows would be read"
            )
    else:
        # Fold a row if any part marks it live; no mask means all rows are live.
        live_any = None
        for p, _, l in parts:
            if l is None:
                live_any = torch.ones(p.shape[0], dtype=torch.uint8, device=p.device)
                break
        if live_any is None:
            live_any = parts[0][2]
            for _, _, l in parts[1:]:
                live_any = live_any | l

    # Check whether the Triton fold is viable before preparing its inputs.
    #  This is especially important for large query counts, where the temporary
    # copies can be substantial.
    pending_width = sum(int(p.shape[1]) for p, _, _ in parts)
    if merge_triton.enabled(top_key) and k + pending_width <= merge_triton.MAX_BLOCK:
        # Multiple parts only occur for narrow slices; combine them before folding
        # with the full running state.
        if len(parts) > 1:
            if thr is not None:
                # If another part keeps a row live, neutralize dead rows here so
                # the fold never reads uninitialized keys.
                for p, _, l in parts:
                    if l is not None:
                        p.masked_fill_(
                            ((live_any != 0) & (l == 0)).unsqueeze(1), NEUTRAL_KEY
                        )
            pk = torch.cat([p for p, _, _ in parts], dim=1)
            pe = torch.cat(
                [e if e.ndim == 2 else e.unsqueeze(0).expand(p.shape[0], -1) for p, e, _ in parts],
                dim=1,
            )
        else:
            pk, pe = parts[0][0], parts[0][1]
        # The Triton kernel requires contiguous inputs. Sparse scoring can produce
        # transposed/non-contiguous tensors, so materialize them here rather than
        # forcing the more expensive portable merge.
        if not pk.is_contiguous():
            pk = pk.contiguous()
        if not pe.is_contiguous():
            pe = pe.contiguous()
        if merge_triton.available(top_key, top_enc, pk, pe, k, live_any, thr):
            try:
                return merge_triton.fold(top_key, top_enc, pk, pe, k, live_any, thr)
            except Exception as exc:
                # Retry only failures known to occur before Triton enqueues work; otherwise
                # the state may already be mutated and re-folding would duplicate candidates.
                if _is_oom(exc):
                    raise
                if not merge_triton.is_pre_enqueue(exc):
                    raise
                merge_triton.disable(exc)

        # Reuse the combined inputs on portable fallback.
        parts = [(pk, pe, live_any)]
    elif thr is not None:
        # Neutralize cells dead in one part but live overall; fully dead rows are 
        # excluded from the fold below.
        for p, _, l in parts:
            if l is not None:
                p.masked_fill_(
                    ((live_any != 0) & (l == 0)).unsqueeze(1), NEUTRAL_KEY
                )

    if thr is None:
        # No pruning: fold every row directly.
        rows = None
        state_k, state_e = top_key, top_enc
        part_ks = [p for p, _, _ in parts]
        part_es = [
            e if e.ndim == 2 else e.unsqueeze(0).expand(p.shape[0], -1)
            for p, e, _ in parts
        ]
    else:
        # Gather only live rows so dead rows are never read.
        rows = live_any.nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return top_key, top_enc
        state_k = top_key.index_select(0, rows)
        state_e = top_enc.index_select(0, rows)
        part_ks = [p.index_select(0, rows) for p, _, _ in parts]
        part_es = [
            e.index_select(0, rows) if e.ndim == 2
            else e.unsqueeze(0).expand(rows.numel(), -1)
            for _, e, _ in parts
        ]

    # Fold state and pending candidates, releasing intermediates promptly.
    merged_k = torch.cat([state_k] + part_ks, dim=1)
    merged_e = torch.cat([state_e] + part_es, dim=1)
    new_key, idx = torch.topk(merged_k, k=k, dim=1, sorted=False)
    del merged_k
    new_enc = merged_e.gather(1, idx)
    del merged_e

    if rows is None:
        return new_key, new_enc

    # Update only live rows; dead state and thresholds remain unchanged.
    top_key.index_copy_(0, rows, new_key)
    top_enc.index_copy_(0, rows, new_enc)
    thr.index_copy_(0, rows, new_key.min(dim=1).values)
    return top_key, top_enc


def _trim_mask(keys, ext_key):
    """Identify final top-k entries safely removable before merging.

    Drops candidates strictly below the applied external threshold,
    preserving ties and rows containing NaN or +inf scores.
    The merge validates the threshold to ensure correctness.
    """
    import torch

    sc = unpack_score(keys)
    odd = (torch.isnan(sc) | (sc == float("inf"))).any(dim=1, keepdim=True)
    return (keys < ext_key.unsqueeze(1)) & ~odd


# Footers read to estimate the mean document length (the first files of this
# worker's slice). The estimate only sets a default batch size, so a sample is
# enough, and it keeps the footer reads bounded on corpora with many files.
_MV_TOKEN_SAMPLE_FILES = 64


def _footer_value_count(md, column: str) -> int | None:
    """Total leaf values of `column` in one parquet footer, or None when the
    column does not have exactly one leaf (not a list-of-vectors column)."""
    if md.num_row_groups == 0:
        return 0
    prefix = column + "."
    rg0 = md.row_group(0)
    leaves = [i for i in range(md.num_columns)
              if rg0.column(i).path_in_schema == column
              or rg0.column(i).path_in_schema.startswith(prefix)]
    if len(leaves) != 1:
        return None
    i = leaves[0]
    total = 0
    for g in range(md.num_row_groups):
        n = md.row_group(g).column(i).num_values
        if n is None or n < 0:
            return None
        total += int(n)
    return total


def _counted_mean_doc_tokens(store: Store, mine: list, column: str) -> float:
    """Mean tokens per document counted from the first file's decoded column:
    the fallback when the footers cannot give the count."""
    table = store.read_columns(mine[0][1].read_path, [column])
    doc_offsets, _ = multivector_to_ragged(table[column])
    n = len(doc_offsets) - 1
    total = int(doc_offsets[-1])
    return max(1.0, total / n) if n > 0 else 1.0


def _sample_mean_doc_tokens(store: Store, mine: list, column: str, dim: int) -> float:
    """Mean tokens per document of this worker's corpus, used only to derive
    the multivector tile shape from `multivector_budget_mib`.

    Read from the parquet footers, not the vectors: a `list<list<float>>`
    column's leaf value count is (tokens x `dim`) plus one placeholder value
    per empty or null document, so value count / `dim` / rows is the mean
    tokens per document, at most a little high. A high estimate only makes
    the derived document batch smaller; the token budget is always enforced
    from the real offsets at scoring time, so results do not depend on it.

    Falls back to decoding the first file's column when a footer has no
    usable value count. Never returns less than 1.0 for no files, no tokens or
    a corpus of mostly empty documents (a safe floor: it just makes the derived
    doc-tile larger)."""
    if not mine:
        return 1.0
    if dim > 0:
        paths = [f.read_path for _, f in mine[:_MV_TOKEN_SAMPLE_FILES]]
        with ThreadPoolExecutor(max_workers=min(len(paths), 16)) as ex:
            metas = list(ex.map(store.read_metadata, paths))
        values = rows = 0
        usable = True
        for md in metas:
            n = _footer_value_count(md, column)
            if n is None:
                usable = False
                break
            values += n
            rows += md.num_rows
        if usable:
            # placeholders make a corpus of empty documents look like a
            # fraction of a token each; such a corpus gets the floor
            return max(1.0, values / dim / rows) if rows > 0 else 1.0
    logger.warning(
        "multivector: the corpus footers give no value count for column %r; "
        "counting tokens from the first file's vectors instead", column)
    return _counted_mean_doc_tokens(store, mine, column)


# The fused MaxSim reducer's int32 limit and tile padding, mirrored from
# `multivector_kernels` (`_INT32_MAX` and `offsets_fit_int32`'s
# `block_query`/`block_document` defaults). That module imports Triton, so it
# cannot be imported here for CPU-only installs; a test pins the two copies
# together.
_MV_INT32_MAX = (1 << 31) - 1
_MV_KERNEL_BLOCK_QUERY = 8
_MV_KERNEL_BLOCK_DOCUMENT = 128
_MV_FP32_BYTES = 4


def _multivector_budget_elements(budget_mib: float) -> int:
    """`params.multivector_budget_mib` -> element budget for one fp32 score
    block `(block_query_tokens x slice_doc_tokens)`.

    `int(mib * 2**20 / 4)`, floored at 1 (a sub-element budget still has to
    make progress) and capped at the fused reducer's int32 limit: the default
    8192 MiB is exactly 2**31 elements, one past `_INT32_MAX`. The cap alone
    does not keep a full tile inside the kernel's guard — the guard also
    counts tile padding — which `_mv_max_doc_tokens` handles per slice."""
    elements = int(budget_mib * (1 << 20) / _MV_FP32_BYTES)
    return max(1, min(elements, _MV_INT32_MAX))


def _mv_max_doc_tokens(budget_elements: int, max_query_tokens: int) -> int:
    """Limit document tokens per slice to fit the memory budget and int32
    indexing limits, including kernel padding. Use the same limit across
    kernels to keep work partitioning consistent. Oversized documents
    are scored alone."""

    q = max(1, max_query_tokens)
    by_budget = budget_elements // q
    by_int32 = (_MV_INT32_MAX - _MV_KERNEL_BLOCK_DOCUMENT) // (q + _MV_KERNEL_BLOCK_QUERY + 1)
    return max(1, min(by_budget, by_int32))


def _resolve_multivector_tiles(
    budget_elements: int, mean_q_tokens: float, mean_doc_tokens: float,
) -> tuple[int, int]:
    
    """Choose document and query tile sizes by splitting the score budget
    evenly across both token dimensions. Use average token counts to estimate
    item limits, then enforce actual token counts during scoring."""
    import math

    axis = math.sqrt(max(1, budget_elements))
    docs = max(1, int(axis / max(1e-9, mean_doc_tokens)))
    queries = max(1, int(axis / max(1e-9, mean_q_tokens)))
    return docs, queries


def _resolve_vt_batch_size(configured: int | None, k_floor: int, vt: str,
                           device=None) -> int | None:
    """Keep the configured batch size to respect all searches' memory budgets.
    Warn if small batches require extra top-k merges or large batches require
    slower selection. Multivector token budgets are enforced separately."""
    on_cuda = device is None or getattr(device, "type", str(device)) == "cuda"
    if (vt in ("dense", "sparse") and on_cuda and k_floor <= topk_triton.MAX_BLOCK
            and topk_triton.kernel_may_apply()):
        if configured is not None and configured > topk_triton.MAX_BLOCK:
            logger.warning(
                "params.%s_batch_size=%d exceeds the Triton top-K kernel's "
                "MAX_BLOCK=%d, so slices wider than that (unfiltered searches, "
                "files with more rows) fall back to the portable torch top-K "
                "(roughly 4x slower selection). "
                "Results are identical; set %s_batch_size <= %d to use the kernel.",
                vt, configured, topk_triton.MAX_BLOCK, vt, topk_triton.MAX_BLOCK,
            )
        elif configured is None:
            logger.info(
                "params.%s_batch_size is null, so each file is scored as one "
                "slice; files over MAX_BLOCK=%d rows take the portable top-K "
                "path (roughly 4x slower selection). Set %s_batch_size <= %d "
                "to use the Triton kernel.",
                vt, topk_triton.MAX_BLOCK, vt, topk_triton.MAX_BLOCK,
            )
    if configured is None or configured >= k_floor:
        return configured
    if vt == "multivector":
        logger.info(
            "multivector: %d documents per slice (derived from "
            "params.multivector_budget_mib) is below k=%d, so each search's "
            "top-K fills over several slices' merges; expected for MaxSim, "
            "results are unaffected.",
            configured, k_floor,
        )
        return configured
    logger.warning(
        "params.%s_batch_size=%d is below k=%d, the largest among searches "
        "sharing this vector_type's batch pass — keeping your configured "
        "value (it's a memory bound, so it takes priority); the larger-k "
        "search(es) will need extra merge rounds to fill their own top-K "
        "instead (more of them the further below k=%d your batch size is), "
        "at no extra GPU memory cost.",
        vt, configured, k_floor, k_floor,
    )
    return configured


def _unpack_row_axis(packed: np.ndarray, n_rows: int, bit_offset: int = 0) -> np.ndarray:
    """Expand packed row bits to a `(n_queries, n_rows)` boolean mask.

    `bit_offset` skips leading rows from a non-byte-aligned slice.
    """
    bits = np.unpackbits(packed, axis=1, count=bit_offset + n_rows)
    return bits[:, bit_offset:].astype(bool)


_BIT_SHIFTS: dict[object, object] = {}


def _bit_shifts(device):
    """Return cached big-endian bit masks `[0x80 ... 0x01]` for `device`.

    Using masks lets row-bit expansion produce booleans directly with
    `(packed & masks) != 0`.
    """
    got = _BIT_SHIFTS.get(device)
    if got is None:
        import torch

        got = _BIT_SHIFTS[device] = torch.tensor(
            [0x80, 0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x01],
            dtype=torch.uint8, device=device,
        )
    return got


def _unpack_row_axis_device(packed: np.ndarray, n_rows: int, device,
                            bit_offset: int = 0):
    """Unpack packed row bits on `device` in big-endian bit order.

    `bit_offset` trims leading bits from a non-byte-aligned slice.
    """
    import torch

    n_q, n_bytes = packed.shape

    # Column slicing can leave `packed` strided; compact before transfer.
    p = torch.from_numpy(np.ascontiguousarray(packed)).to(device, non_blocking=True)
    bits = (p.unsqueeze(2) & _bit_shifts(p.device).view(1, 1, 8)) != 0
    return bits.reshape(n_q, n_bytes * 8)[:, bit_offset : bit_offset + n_rows]


def _packed_slice_any(packed: np.ndarray, bit_offset: int, n_rows: int) -> bool:
    """Whether any query has a set bit in the requested row range.

    Masks the boundary bytes so bits outside the slice do not cause a
    false-positive and unnecessary slice evaluation.
    """
    if n_rows <= 0 or packed.shape[0] == 0:
        return False
    lo_byte = bit_offset >> 3
    hi_bit = bit_offset + n_rows
    hi_byte = (hi_bit + 7) >> 3
    head = np.uint8(0xFF >> (bit_offset & 7))
    tail_pad = (-hi_bit) & 7
    tail = np.uint8((0xFF << tail_pad) & 0xFF)
    if hi_byte - lo_byte == 1:
        return bool((packed[:, lo_byte] & (head & tail)).any())
    if bool((packed[:, lo_byte] & head).any()):
        return True
    if bool((packed[:, hi_byte - 1] & tail).any()):
        return True
    return bool(packed[:, lo_byte + 1 : hi_byte - 1].any())


def _pack_cols_device(B, n: int):
    """Pack each row of B into a compact bit representation on the GPU.

    Each group of 8 columns becomes one byte, with nonzero values represented
    as 1 bits and zero values as 0 bits. The first column in each group
    occupies the most significant bit.

    Input:  (rows, n) uint8 tensor
    Output: (rows, ceil(n / 8)) uint8 tensor

    If n is not divisible by 8, unused bits in the last byte are set to 0.
    Equivalent to np.packbits(B != 0, axis=1), but runs on the GPU.
    """
    import torch

    rows = int(B.shape[0])
    w = (n + 7) // 8
    if n % 8:
        B = torch.nn.functional.pad(B, (0, 8 * w - n))
    B = B.view(rows, w, 8)
    out = torch.zeros((rows, w), dtype=torch.uint8, device=B.device)
    for j in range(8):
        out |= (B[:, :, j] != 0).to(torch.uint8) << (7 - j)
    return out


# Per-chunk temporaries of `_expand_unpack` (a uint8 and a bool of this size).
_UNPACK_CHUNK_BYTES = 8 << 20


def _expand_unpack(R, combo_of_query, bit_offset: int, n: int):
    """Expand shared packed bitmasks into per-query boolean masks.

    Each query selects a packed row from R via `combo_of_query`, then unpacks
    the requested bit range. Processes queries in chunks to limit temporary
    GPU memory usage.
    """
    import torch

    n_q = int(combo_of_query.shape[0])
    w = int(R.shape[1])
    out = torch.empty((n_q, n), dtype=torch.bool, device=R.device)
    shifts = _bit_shifts(R.device).view(1, 1, 8)
    budget = min(_UNPACK_CHUNK_BYTES, (n_q * w) or 1)   # 1/8 of n_q x 8w
    step = max(1, budget // max(1, 8 * w))
    for q0 in range(0, n_q, step):
        q1 = min(n_q, q0 + step)
        rq = R.index_select(0, combo_of_query[q0:q1])
        bits = (rq.unsqueeze(2) & shifts).reshape(q1 - q0, 8 * w)
        del rq
        torch.ne(bits[:, bit_offset:bit_offset + n], 0, out=out[q0:q1])
        del bits
    return out


# Keep the full mask table on the device if it fits within the memory budget.
# Otherwise, load smaller windows as needed to limit GPU and host memory use.
_RESIDENT_PARTS_FREE_FRACTION = 0.25
_RESIDENT_WINDOW_MAX_BYTES = 1 << 30
_RESIDENT_WINDOW_BYTES = None  # Override window size for testing.

# Reuse device buffers across files to avoid repeated allocations and excess
# GPU memory reservation. Include extra capacity for varying file sizes.
_RESIDENT_HEADROOM = 1.125
_RESIDENT_ALIGN = 2 << 20

# Pool of reusable buffers per device. Access is limited to one thread,
# and operations use the same CUDA stream, so no synchronization is needed.
_RESIDENT_POOLS: dict = {}


class _Resident:
    """Track a mask's device buffer and the currently loaded window.

    The mask is loaded in fixed-width column windows to limit GPU memory
    usage. `k` identifies the loaded window (-1 if none), and `view`
    provides access to its data.
    """

    __slots__ = ("device", "buf", "width", "k", "view")

    def __init__(self, device, buf, width):
        self.device = device
        self.buf = buf
        self.width = width
        self.k = -1
        self.view = None


def _resident_device_key(device) -> str:
    """Pool key: "cuda" and "cuda:0" (the current device) are one pool."""
    import torch

    dev = torch.device(device)
    return str(_indexed_cuda(dev)) if dev.type == "cuda" else str(dev)


def _resident_largest_pooled(device) -> int:
    """Bytes of the largest idle pooled buffer of `device` (0 if none): what
    `_resident_acquire` can hand over or drop for a new mask, so it counts as
    free when sizing that mask's window."""
    if not _RESIDENT_POOLS:
        return 0
    return max((b.numel() for b in _RESIDENT_POOLS.get(_resident_device_key(device), ())),
               default=0)


def _close_resident_pools() -> None:
    """Drop all pooled buffers. Safe to call repeatedly; buffers held by live
    masks are not in the pools and stay valid."""
    _RESIDENT_POOLS.clear()


def _resident_window_width(n_parts: int, n_cols: int, device) -> int:
    """Byte-columns per window: all of them when the table fits the budget,
    else as many as `min(budget, _RESIDENT_WINDOW_MAX_BYTES)` holds (>= 1)."""
    import torch

    if _RESIDENT_WINDOW_BYTES is not None:
        return max(1, min(n_cols, _RESIDENT_WINDOW_BYTES // max(1, n_parts)))
    dev = torch.device(device)
    if dev.type != "cuda":
        return n_cols
    free_mem, _ = torch.cuda.mem_get_info(dev)
    # Include unused CUDA cached memory in the available budget, since PyTorch
    # can reuse it for new allocations.
    free_mem += torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
    free_mem += _resident_largest_pooled(device)
    budget = _RESIDENT_PARTS_FREE_FRACTION * free_mem
    if n_parts * n_cols <= budget:
        return n_cols
    return max(1, min(n_cols, int(min(budget, _RESIDENT_WINDOW_MAX_BYTES)) // max(1, n_parts)))


def _resident_acquire(device, need: int):
    """Acquire a reusable device buffer with at least `need` bytes.

    Reuses the smallest suitable buffer, or allocates a new one with extra
    capacity. Drops undersized buffers to avoid excess memory usage.
    """
    import torch

    free = _RESIDENT_POOLS.setdefault(_resident_device_key(device), [])
    fits = [i for i, b in enumerate(free) if b.numel() >= need]
    if fits:
        filters_mod._count("resident_reuses")
        return free.pop(min(fits, key=lambda j: free[j].numel()))
    if free:
        free.pop(max(range(len(free)), key=lambda j: free[j].numel()))
    cap = -(-int(need * _RESIDENT_HEADROOM) // _RESIDENT_ALIGN) * _RESIDENT_ALIGN
    filters_mod._count("resident_allocs")
    return torch.empty(max(cap, need), dtype=torch.uint8, device=device)


def _resident_entry(cm: "TextPart", device) -> _Resident:
    """Get or create the mask's resident device state.

    On first use, acquires a reusable buffer and determines the window
    size. Caches the state for reuse without uploading any data yet.
    """
    key = str(device)
    ent = cm._parts_dev.get(key)
    if ent is None:
        n_p, nb = cm.parts.shape
        width = _resident_window_width(n_p, nb, device)
        ent = cm._parts_dev[key] = _Resident(
            device, _resident_acquire(device, n_p * width), width)
    return ent


def _resident_window(cm: "TextPart", device, k: int):
    """Return the requested mask window from device memory.

    Reuses the loaded window when possible, otherwise uploads the new
    window. Copies are ordered after previous GPU operations.
    """
    import torch

    ent = _resident_entry(cm, device)
    n_p, nb = cm.parts.shape
    if ent.k != k:
        c0, c1 = k * ent.width, min(nb, (k + 1) * ent.width)
        src = cm.parts if (c0, c1) == (0, nb) else np.ascontiguousarray(cm.parts[:, c0:c1])
        view = ent.buf[: n_p * (c1 - c0)].view(n_p, c1 - c0)
        with profiling.slice_mark("bf_combo_parts_upload"):
            view.copy_(torch.from_numpy(src))
        filters_mod._count("resident_uploads")
        ent.k, ent.view = k, view
    return ent.view


def _resident_release(cm: "TextPart") -> None:
    """Return the mask's device buffers to the pool for reuse.

    Clears the mask's cached device state.
    """
    for key, ent in list(cm._parts_dev.items()):
        if isinstance(ent, _Resident):
            free = _RESIDENT_POOLS.setdefault(_resident_device_key(ent.device), [])
            if all(b is not ent.buf for b in free):
                free.append(ent.buf)
    cm.release_device()


def _combo_mask_device(cm: "TextPart", true_rows, device):
    """Build a per-query boolean mask for the selected rows on the device.

    Combines the mask's shared components on the GPU, then expands them into
    individual query masks. `parts` is read from the device (whole, or in
    column windows when it is too big) and slices with no matching rows are
    skipped.

    Returns (n_queries, n_rows) boolean tensor, or None if no rows match.
    """
    got = _combo_packed_device(cm, true_rows, device)
    if got is None:
        return None
    R, combo_of_query, bit_offset, n = got
    return _expand_unpack(R, combo_of_query, bit_offset, n)


def _combo_bits_device(cm: "TextPart", true_rows, device):
    """`_combo_mask_device` as packed bits (`pq_mask.CellBits`), or None if no
    rows match. Built by the text bits kernel (`nova_bf.text_bits_triton`)
    where it can run; otherwise the shared combinations are aligned to bit 0
    (one small shift over the distinct combinations), then gathered per
    query. Both give the same bytes."""
    if text_bits_triton.kernel_ok(device):
        got = _combo_bits_kernel(cm, true_rows, device)
        if got is not _KERNEL_DECLINED:
            return got
    got = _combo_packed_device(cm, true_rows, device)
    if got is None:
        return None
    R, combo_of_query, bit_offset, n = got
    R0 = pq_mask.shift_to_zero(R, bit_offset, n)
    return pq_mask.CellBits(R0.index_select(0, combo_of_query), n)


def _combo_packed_device(cm: "TextPart", true_rows, device):
    """The shared part of `_combo_mask_device`: `(R, combo_of_query,
    bit_offset, n)`, where row `combo_of_query[q]` of the packed `R` holds
    query q's bits `bit_offset .. bit_offset + n`, or None if no rows match
    (decided from host-side data, without a device sync)."""
    import torch

    n = _combo_rows_live(cm, true_rows)
    if n is None:
        return None
    n_p, nb = cm.parts.shape
    if isinstance(true_rows, slice):
        r0, r1 = true_rows.start, true_rows.stop
        b0, b1 = r0 >> 3, (r1 + 7) >> 3
        w = _resident_entry(cm, device).width
        k0, k1 = b0 // w, (b1 - 1) // w
        if k0 == k1:
            # a view: combine_torch only index_selects rows
            win = _resident_window(cm, device, k0)
            R = cm.combine_torch(win[:, b0 - k0 * w:b1 - k0 * w])
        else:
            # Combine each window separately into the output.
            R = None
            for k in range(k0, k1 + 1):
                lo, hi = max(b0, k * w), min(b1, (k + 1) * w)
                part = _resident_window(cm, device, k)[:, lo - k * w:hi - k * w]
                if R is None:
                    R = torch.empty((cm.n_combos, b1 - b0), dtype=torch.uint8,
                                    device=part.device)
                R[:, lo - b0:hi - b0] = cm.combine_torch(part)
        filters_mod._count("device_builds")
        return R, cm.device_index(R.device)[3], r0 & 7, n
    sel = (np.uint8(1) << (7 - (true_rows & 7)).astype(np.uint8))
    # Gather each selected row's byte from every part on the device, keep only
    # the row's own bit, then repack to bits so the combine runs at bit width.
    # Done in chunks of rows (multiples of 8, so each chunk packs into whole
    # bytes of P): the byte-wide gather is n_parts x rows, and n_parts can be
    # well above the query count, so an unchunked gather could dwarf the mask.
    cols = np.ascontiguousarray(true_rows >> 3, dtype=np.int64)
    w = _resident_entry(cm, device).width
    step = max(8, (_COMBINE_CHUNK_ROWS_BYTES // max(1, n_p)) // 8 * 8)
    P = None
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        sub = _gather_part_bytes(cm, device, cols[i0:i1], w, nb)
        sub &= torch.from_numpy(sel[i0:i1]).to(sub.device, non_blocking=True)
        if P is None:
            P = torch.empty((n_p, (n + 7) // 8), dtype=torch.uint8, device=sub.device)
        P[:, i0 >> 3:(i1 + 7) >> 3] = _pack_cols_device(sub, i1 - i0)
        del sub
    R = cm.combine_torch(P)
    filters_mod._count("device_builds")
    del P
    return R, cm.device_index(R.device)[3], 0, n


def _combo_rows_live(cm: "TextPart", true_rows):
    """The number of selected rows `n`, or None when no query can allow any of
    them, decided from host-side data (the row union) without a device sync."""
    n_p, nb = cm.parts.shape
    if cm.n_queries == 0 or nb == 0:
        return None
    host_union = cm.union_packed()
    if isinstance(true_rows, slice):
        r0, r1 = true_rows.start, true_rows.stop
        n = r1 - r0
        if n <= 0:
            return None
        if not _packed_slice_any(host_union[None, :], r0, n):
            return None
        return n
    sel = (np.uint8(1) << (7 - (true_rows & 7)).astype(np.uint8))
    if not (host_union[true_rows >> 3] & sel).any():
        return None
    n = len(true_rows)
    if n == 0:
        return None     # nothing selected: same as the packed path
    return n


# `_combo_bits_kernel` could not build this slice; take the torch chain.
_KERNEL_DECLINED = object()


def _text_bits_launch(fn, *a, **kw):
    """One text bits kernel launch: the number of launches made, or None when
    it failed (the kernels are then switched off for the process and the
    caller takes the torch chain). Out-of-memory errors propagate.

    Only errors raised by the launch call itself are caught: compilation,
    argument binding, and launch errors the driver reports synchronously.
    A fault while the kernel runs on the device is reported asynchronously,
    at a later synchronizing call outside this guard, and is not caught."""
    try:
        return fn(*a, **kw)
    except Exception as exc:
        from nova_bf.tiebreak import _is_oom

        if _is_oom(exc):
            raise
        text_bits_triton.disable(exc)
        text_bits_triton.decline("failed")
        return None


class _TextBitsHost:
    """A text mask's launch lists for the text bits kernels, fixed for the
    whole file (`_text_bits_host`).

    `host` packs, as int32, the part liveness flags (`n_parts`), the
    queries to launch (`n_live`), and the parts a row-list gather copies
    (`n_used`), so they reach the device in one upload. `dead` lists the
    queries left out (sorted int64, read-only)."""

    __slots__ = ("host", "n_parts", "n_live", "n_used", "dead")

    def __init__(self, host, n_parts, n_live, n_used, dead):
        self.host = host
        self.n_parts = n_parts
        self.n_live = n_live
        self.n_used = n_used
        self.dead = dead


def _text_bits_host(cm: "TextPart") -> _TextBitsHost:
    """The kernels' launch lists for `cm`, built once per mask from host data.

    A part with no set bit anywhere in the file is dead in every slice, and
    so is a combination that needs one (in its AND list, or as its OR
    group's only parts): its queries' bytes are zero everywhere and they are
    not launched. Everything else is launched for every slice, whether or
    not it has a bit there; the kernels then just produce zero bits, which
    costs device time but no per-slice host work. The scan's build thread
    calls this ahead of time, so the consumer thread finds it cached."""
    got = cm._kernel_host
    if got is None:
        tb = text_bits_triton
        live = cm.part_any()
        c_live = tb.combo_liveness(live, cm.or_idx, cm.combo_group, cm.and_idx)
        q_live = c_live[cm.combo_of_query]
        qlist = np.flatnonzero(q_live)
        used = (tb.used_parts(live, cm.or_idx, cm.combo_group, cm.and_idx, c_live)
                if len(qlist) else np.zeros(0, dtype=np.int64))
        dead = np.flatnonzero(~q_live)
        dead.flags.writeable = False
        host = np.concatenate([live.astype(np.int32), qlist.astype(np.int32),
                               used.astype(np.int32)])
        got = cm._kernel_host = _TextBitsHost(host, len(live), len(qlist), len(used), dead)
    return got


def _text_bits_device(cm: "TextPart", hs: _TextBitsHost, dev):
    """`(plive, qlist, used)` int32 tensors on `dev`: `hs` uploaded once per
    device and kept with the mask's other device index tensors (dropped by
    `TextPart.release_device`). The copy is queued without waiting for the
    device; `hs.host` stays alive in the mask's cache meanwhile."""
    import torch

    key = (str(dev), "text_bits")
    up = cm._dev.get(key)
    if up is None:
        up = cm._dev[key] = torch.from_numpy(hs.host).to(dev, non_blocking=True)
    o1 = hs.n_parts
    o2 = o1 + hs.n_live
    return up[:o1], up[o1:o2], up[o2:o2 + hs.n_used]


def _combo_bits_kernel(cm: "TextPart", true_rows, device):
    """Build per-query text masks using Triton, matching PyTorch output
    including padding bits.

    Contiguous slices need one combine launch per resident window. Indexed
    slices gather and pack selected bits before combining them. Which parts and queries are launched is decided once per
    file (`_text_bits_host`), so per slice the host only uploads the row list.
    `dead` lists the queries known from file-level data to match no rows.

    Returns `CellBits`, None if no rows match, or `_KERNEL_DECLINED`
    when the slice requires fallback to PyTorch.
    """
    import torch

    tb = text_bits_triton
    is_slice = isinstance(true_rows, slice)
    n = _combo_rows_live(cm, true_rows)
    if n is None:
        return None
    n_p, nb = cm.parts.shape
    w_out = (n + 7) >> 3
    if not tb.grid_fits(w_out):
        tb.decline("grid")
        return _KERNEL_DECLINED
    if 8 * nb > tb.MAX_RUNTIME_INT or cm.n_queries > tb.MAX_RUNTIME_INT:
        tb.decline("size")
        return _KERNEL_DECLINED
    hs = _text_bits_host(cm)
    n_q, n_live, dead = cm.n_queries, hs.n_live, hs.dead

    ent = _resident_entry(cm, device)
    W = ent.width
    dev = ent.buf.device
    or_t, group_t, and_t, cq_t = cm.device_index(dev)
    plive_t, qlist_t, used_t = _text_bits_device(cm, hs, dev)
    zero_fill = n_live < n_q
    launches = 0

    if is_slice:
        r0, r1 = true_rows.start, true_rows.stop
        b0, b1 = r0 >> 3, (r1 + 7) >> 3
        # Window k holds source byte columns [k W, (k + 1) W); output byte j
        # reads source bytes b0 + j and b0 + j + 1.
        plan = [(k, max(0, k * W - b0 - 1), min(w_out, (k + 1) * W - b0))
                for k in range(b0 // W, (b1 - 1) // W + 1)]
        accum = len(plan) > 1
        out = (torch.zeros if accum or zero_fill else torch.empty)(
            (n_q, w_out), dtype=torch.uint8, device=dev)
        if n_live:
            for k, j_lo, j_hi in plan:
                win = _resident_window(cm, device, k)
                got = _text_bits_launch(
                    tb.launch_combine, win, k * W, k * W + int(win.shape[1]),
                    and_t, or_t, group_t, cq_t, plive_t, qlist_t, n_live, out, w_out,
                    b0, b1, r0 & 7, j_lo, j_hi, accum=accum)
                if got is None:
                    return _KERNEL_DECLINED
                launches += got
    else:
        rows_np = np.asarray(true_rows)
        rows_t = (torch.from_numpy(rows_np.astype(np.int32)).to(dev, non_blocking=True)
                  if n_live else None)
        out = (torch.zeros if zero_fill else torch.empty)(
            (n_q, w_out), dtype=torch.uint8, device=dev)
        # The packed gather table holds a row per part (only the referenced
        # ones are written or read), so it is built in chunks of output bytes
        # that keep it within the byte budget.
        chunk = max(1, _COMBINE_CHUNK_ROWS_BYTES // max(1, n_p))
        for j0 in range(0, w_out if n_live else 0, chunk):
            j1 = min(w_out, j0 + chunk)
            i0, i1 = 8 * j0, min(n, 8 * j1)
            if W >= nb:
                wplan = [(0, j0, j1)]
            else:
                # Only the output bytes holding a row of window k need its launch.
                ks = (rows_np[i0:i1] >> 3) // W
                wplan = []
                for k in np.unique(ks).tolist():
                    pos = np.flatnonzero(ks == k) + i0
                    wplan.append((k, int(pos[0]) >> 3, (int(pos[-1]) >> 3) + 1))
            accum = len(wplan) > 1
            P = (torch.zeros if accum else torch.empty)(
                (n_p, j1 - j0), dtype=torch.uint8, device=dev)
            for k, j_lo, j_hi in wplan:
                win = _resident_window(cm, device, k)
                got = _text_bits_launch(
                    tb.launch_gather, win, k * W, k * W + int(win.shape[1]), used_t,
                    hs.n_used, rows_t, n, P, j0, j_lo, j_hi, accum=accum)
                if got is None:
                    return _KERNEL_DECLINED
                launches += got
            got = _text_bits_launch(
                tb.launch_combine, P, j0, j1, and_t, or_t, group_t, cq_t, plive_t,
                qlist_t, n_live, out, w_out, 0, w_out, 0, j0, j1, accum=False)
            if got is None:
                return _KERNEL_DECLINED
            launches += got
    filters_mod._count("device_builds")
    tb.note_slice(launches, n_q, len(dead), n_q - n_live)
    return pq_mask.CellBits(out, n, dead=dead)


# Byte budget of one row chunk of the compacted gather (n_parts x rows bytes).
_COMBINE_CHUNK_ROWS_BYTES = 64 << 20


def _gather_part_bytes(cm: "TextPart", device, cols: np.ndarray, w: int, nb: int):
    """`(n_parts, len(cols))` uint8: each part's byte at byte-columns `cols`,
    read from the device copy of `parts` (window by window if it is windowed)."""
    import torch

    if w >= nb:
        win = _resident_window(cm, device, 0)
        return win.index_select(1, torch.from_numpy(cols).to(win.device, non_blocking=True))
    sub = None
    ks = cols // w
    for k in np.unique(ks).tolist():
        pos = np.flatnonzero(ks == k)
        win = _resident_window(cm, device, k)
        if sub is None:
            sub = torch.empty((cm.parts.shape[0], len(cols)), dtype=torch.uint8,
                              device=win.device)
        got = win.index_select(
            1, torch.from_numpy(cols[pos] - k * w).to(win.device, non_blocking=True))
        sub.index_copy_(1, torch.from_numpy(pos).to(win.device, non_blocking=True), got)
        del got
    return sub


# `cache.get` sentinel: an EMPTY per-query mask caches as `None`, which is a
# real cached value here, not a miss (see `_process_shared_batch`'s `select`).
_UNCACHED = object()


def _union_keep(
    filters: list[Filter],
    keeps: dict[Filter | None, "np.ndarray | PackedRowMask | FilterPlan | None"],
    n_rows: int,
) -> np.ndarray:
    """Return the union of filtered row masks as `(n_rows,)` bool.

    Packed per-query masks are OR-reduced across queries before unpacking,
    preserving exact row membership with 1/8 the intermediate traffic.
    `n_rows` trims padding bits in the final byte.
    """
    parts = []
    for f in filters:
        m = keeps[f]
        if isinstance(m, FilterPlan):
            # Compute the union of matching rows directly from the shared mask
            # components, avoiding expansion into individual query masks.
            m = m.union_rows()
        elif isinstance(m, PackedRowMask):
            m = np.unpackbits(
                np.bitwise_or.reduce(m.packed, axis=0), count=n_rows
            ).astype(bool)
        parts.append(m)
    return np.logical_or.reduce(parts)


def _ragged_batch_ranges(
    offsets: np.ndarray, max_rows: int, max_tokens: int | None
) -> list[tuple[int, int]]:
    """Split ragged rows by both item count and actual packed token count.

    Rows are never split. If one row alone exceeds ``max_tokens``, it forms a
    one-row slice so iteration still progresses. Zero-token rows are included
    without consuming the token budget.
    """
    n_rows = len(offsets) - 1
    ranges: list[tuple[int, int]] = []
    r0 = 0
    while r0 < n_rows:
        row_cap = min(n_rows, r0 + max_rows)
        if max_tokens is None:
            r1 = row_cap
        else:
            token_cap = int(offsets[r0]) + max_tokens
            token_cap_row = int(np.searchsorted(offsets, token_cap, side="right") - 1)
            r1 = min(row_cap, max(r0 + 1, token_cap_row))
        ranges.append((r0, r1))
        r0 = r1
    return ranges


# --- two-pass dense scoring ---------------------------------------------------
#
# See `nova_bf.twopass` for the bound. The pieces live here because they need
#  `_scores` — the exact fp32 scoring the reported results must come from — 
# and the shape of `_process_batch_group`'s member loop.

# Last observed live fraction per score-matrix group, used to decide whether
# two-pass scoring is worthwhile.
_TP_LIVE_HINT: dict[tuple, float] = {}
_TP_TF32_WARNED = False


def _reset_certify_outcome() -> None:
    """Clear the last certification outcome between runs.

    A run-scoped global that no reset touched: in any process performing more
    than one run (the sweep driver, a pytest session) the disable message could
    report a PREVIOUS run's outcome. That is the same failure class the field
    was added to fix -- a confidently wrong value instead of a blank one.
    """
    _certify_outcome[0] = None


def _reset_twopass_hints() -> None:
    global _TP_OUT_DTYPE, _TP_TF32_WARNED, _TILES_FALLBACK_WARNED
    global _TILES_DECLINE_WARNED

    _TP_LIVE_HINT.clear()
    _ROW_SCALE.clear()
    _SHARE_GRAM_LOGGED.clear()
    # Warn-once state is per run, not per process.
    _TP_TF32_WARNED = False
    _TILES_FALLBACK_WARNED = False
    _TILES_DECLINE_WARNED = False

    # Re-probe the output dtype for each run so an earlier GPU/device state
    # cannot pin the bound used by later runs.
    _TP_OUT_DTYPE = _TP_UNSET


def _certify_budget_key(score_key, Q, device, out_dtype):
    """The key the certification RETRY BUDGET is counted against.

    Deliberately NOT `cert_key`. `cert_key` is right for certification -- a
    different GEMM shape genuinely has to be re-certified -- but two of its
    components churn within a run: the corpus slice height (under
    `dense_batch_size=None`, `step = batch_size or n_rows`, so it is the file's
    row count, and shards differ; under the 8192 default the last slice of
    each file differs) and the per-file `exact_fp16`. Keying the
    budget on it meant every file presented a fresh key with streak 0, so the
    cap could never fire in the DEFAULT configuration -- exactly where the
    unbounded retry it guards against is worst.

    What the budget counts is "certification keeps failing for this metric, at
    this d, on this device", and none of the churning components describe that.

    A function, not an inline tuple, so a test can assert the invariance
    directly. A source grep would be mutation-blind, which is how two earlier
    versions of this fix went unpinned.
    """
    return (score_key, int(Q.shape[1]), str(device), str(out_dtype))


# The most recent certification outcome, for the disable message in
# `_twopass_prepare`. Deliberately NOT a `_STATS` key: `_certify_two_pass`
# rolls those back in its `finally`, which is why the old message always
# printed `None`.
_certify_outcome = [None]


def _describe_certify_outcome() -> str:
    """The last certification outcome, for an operator-facing message."""
    o = _certify_outcome[0]
    if o is None:
        return "for an unrecorded reason"
    return o.kind + (f" ({o.reason!r})" if o.reason else "")


def _certify_two_pass(Q, Cb, metric, col_scale, row_scale, q_norms,
                      out_dtype):
    """Certify the two-pass bound on this configuration and machine.

    Returns `None` when certified, a reason string when the configuration must
    be refused, or `False` when this attempt was inconclusive and should be
    retried without pruning.

    Runs the structural/hardware probes, validates applied scaling, and checks
    the bound against exact scores from one real corpus slice.
    """
    import torch

    d = int(Q.shape[1])

    # Structural and hardware checks.
    reason = twopass.certify_closed_form(d, Q.device)
    if reason is not None:
        return reason

    # Verify that the factors actually applied by pass one stay within the bound.
    reason = twopass.probe_scales(col_scale, Cb.norm(dim=1).clamp_min(1e-12),
                                  row_scale, q_norms)
    if reason is not None:
        return reason

    # Certification is overhead, so preserve per-slice accounting counters.
    # Machine-health maxima intentionally survive the probe.
    before = {k: twopass._STATS[k] for k in (
        "slices_fused", "slices_unfused", "slices_pass_one_oom",
        "slices_guard_refused", "eps_evaluations", "eps_cache_hits",
        "last_refusal_reason")}
    try:
        (upper, approx, eps), outcome = twopass.upper_bounds(
            Q, Cb, col_scale, row_scale, out_dtype, metric=metric,
            with_parts=True, with_outcome=True)
    finally:
        twopass._STATS.update(before)

    # ASK, do not infer. `upper_bounds` RETURNS what pass one did, so the three
    # states this has to tell apart come from one value instead of being
    # reconstructed by diffing module globals across a `finally` that rolls
    # them back. That reconstruction produced three defects in a row; see
    # `twopass.PassOneOutcome`.
    _certify_outcome[0] = outcome
    if not outcome.ran_a_kernel:
        # INCONCLUSIVE, not a failure: nothing was computed, so there is no
        # verdict to give about HOW it was computed. The caller retries on the
        # next slice rather than disabling the run. Covers a guard refusal, an
        # empty corpus, AND an allocation failure -- including one raised AFTER
        # `slices_unfused` was incremented, which a counter delta misread as
        # "cuBLAS ran" and turned into a permanent disable.
        return False
    if not outcome.accumulator_is_ours:
        return (
            "pass one would run through cuBLAS rather than the fused kernel, "
            "and the bound's gamma_d term assumes float32 accumulation that "
            "only a torch flag requests — nothing can read back whether the "
            "library honoured it. The fused kernel accumulates in float32 by "
            "construction; without it there is no way to be sure, so this "
            "run takes the one-pass path"
        )
    # Compare against the same exact scoring path used for ground truth, in the
    # same scaled units as `upper`. OOM makes this attempt inconclusive, not unsafe.
    try:
        exact = _scores(Q, Cb, metric, q_norms, scale_in_packer=False)
        top = exact.max(dim=1).values
        del exact
    except Exception as exc:                       # noqa: BLE001
        if not _is_oom(exc):
            raise
        logger.warning(
            "two-pass: could not allocate the certification GEMM for a "
            "%d x %d slice; leaving this configuration UNCERTIFIED (so it "
            "will not prune) and retrying on the next slice.",
            int(Q.shape[0]), int(Cb.shape[0]),
        )
        return False

    # -inf is unsafe: it can make a row prunable regardless of its true score.
    neg_inf = torch.isneginf(upper)
    n_neg = int(neg_inf.sum())
    if n_neg:
        return (
            f"pass one produced an upper bound of -inf on {n_neg} of "
            f"{int(upper.numel())} query rows; `-inf < thr` holds for every "
            f"finite threshold, so each of those rows would be pruned "
            f"regardless of its exact score"
        )

    # NaN/+inf upper bounds force the row live. After rejecting -inf above,
    # every remaining upper is finite and must dominate the exact top.
    forced_live = torch.isnan(upper) | torch.isposinf(upper)
    needs_bound = ~forced_live
    n_checked = int(needs_bound.sum())
    if n_checked == 0:
        # Nothing on this slice exercised the bound; stay uncertified so the
        # next slice tries again, rather than recording a pass on no evidence.
        return False

    # A NaN exact top cannot certify a prunable row.
    if bool((needs_bound & torch.isnan(top)).any()):
        return False

    # Fail closed: this also catches top=+inf against a finite upper.
    bad = needs_bound & ~(upper >= top)
    n_bad = int(bad.sum())
    if n_bad:
        worst = float((top - upper)[bad].max())
        return (
            f"the error bound does not hold on this machine: {n_bad} of "
            f"{n_checked} checked query rows have an exact top score above "
            f"their upper bound, by as much as {worst:.3e}. Pruning on this "
            f"bound would call live rows dead"
        )

    # Measure the worst observed error relative to the bound's leading term.
    # Cosine uses unit scale; dot normalizes by N_q * ceil_pow2(max N_c)
    # (Theorems 1/1'), making the ratio dimensionless for both metrics.
    # This is diagnostic only: OOM skips measurement, not certification.
    try:
        # `float32_is_exactly_fp16` allocates (a half and a float copy).
        C_d = twopass._cf.C_const(
            d, twopass._cf.U16,
            0.0 if twopass.float32_is_exactly_fp16(Cb) else twopass._cf.U16)
        gap = (top - approx).double()
        ok_rows = needs_bound & torch.isfinite(top) & torch.isfinite(approx)
        if metric == "dot":
            # Match the query norms and corpus scale used by the bound.
            qn = twopass.query_side(Q, row_scale)["qn"]
            cn_key = twopass._cf.ceil_pow2(float(Cb.float().norm(dim=1).max()))
            scale = qn.double() * cn_key
            ok_rows = ok_rows & torch.isfinite(scale) & (scale > 0.0)
            gap = gap / scale
        measured = bool(ok_rows.any()) and C_d > 0.0
        if measured:
            shortfall = float(gap[ok_rows].max()) / C_d
    except Exception as exc:                       # noqa: BLE001
        if not _is_oom(exc):
            raise
        logger.info("two-pass: probe A's shortfall measurement could not "
                    "allocate; skipped (the bound held on every row).")
        measured = False
    if measured:
        twopass._STATS["shortfall_worst_ratio"] = max(
            twopass._STATS.get("shortfall_worst_ratio") or 0.0, shortfall)
        if shortfall > 0.75:
            # NOT a refusal: the bound held on every row, which is the safety
            # property. It is a signal that the real error has little of the
            # margin the model predicts, i.e. that a term may be missing.
            logger.warning(
                "two-pass: the first pass fell %.2f of the bound's margin "
                "(C(d); for dot, C(d) x N_q x ceil_pow2(max N_c)) below the "
                "exact maximum on this slice (metric=%s, d=%d, C=%.4e). The bound HELD on "
                "every row, but Sec.9.3 red-flags anything above 0.75 — the "
                "worst previously recorded was 0.42, a COSINE figure; a dot "
                "ratio is if anything diluted (max N_c is rounded up to a "
                "power of two, and rows whose best match has a smaller norm "
                "use less of it). Check the accumulation probe and the "
                "storage formats before trusting this configuration.",
                shortfall, metric, d, C_d,
            )
        else:
            logger.info(
                "two-pass: probe A passed at d=%d — worst shortfall %.3f x C(d) "
                "(C = %.4e), over %d rows.", d, shortfall, C_d, n_checked)
    return None


class _TwoPassPlan:
    """Exact scores and row mappings for one two-pass score matrix.

    The first `n_live` rows of `scores` correspond to live query rows; any
    remaining rows are padding. `span[m]` selects member `m`'s live rows and
    `dst[m]` maps them back into that member's full top-K state.
    """

    __slots__ = ("scores", "span", "dst", "height", "n_live", "n_full")

    def __init__(self, scores, span, dst, height, n_live, n_full):
        self.scores = scores
        self.span = span
        self.dst = dst
        self.height = height
        self.n_live = n_live
        self.n_full = n_full


# Cache each query-norm tensor's reciprocal for the run. Stable `row_scale`
# identity lets the two-pass query/eps caches persist across corpus files.
# Entries retain `q_norms` strongly so their id cannot be recycled.
_ROW_SCALE: dict[int, tuple] = {}


def _row_scale_for(q_norms):
    """Return a cached reciprocal, invalidated by in-place norm changes."""
    got = _ROW_SCALE.get(id(q_norms))
    if got is not None and got[0] is q_norms and got[2] == q_norms._version:
        return got[1]
    rs = q_norms.reciprocal()
    _ROW_SCALE[id(q_norms)] = (q_norms, rs, q_norms._version)
    return rs


def _share_gram_refusal(share_gram: bool, tp_groups: dict, score_groups: dict) -> str | None:
    """With a shared Gram, two-pass runs only if EVERY score group qualifies:
    one-pass groups already need the full Gram, so pruning the others would
    add work without avoiding that computation. Returns the groups that do
    not qualify (the reason two-pass is off), or None."""
    if share_gram and tp_groups and set(tp_groups) != set(score_groups):
        return ", ".join(
            f"{mt}{' (scaled)' if sc else ''}"
            for mt, sc in sorted(set(score_groups) - set(tp_groups)))
    return None


def _score_groups(member_idxs, specs, spec_cos_scale) -> dict:
    """Which members READ each score matrix, keyed by (metric, whether the
    query-norm divide is left to the packer)."""
    score_groups: dict[tuple, list[int]] = {}
    for m in member_idxs:
        score_groups.setdefault(
            (specs[m].metric, spec_cos_scale[m] is not None), []
        ).append(m)
    return score_groups


def _twopass_groups(batch, score_groups, specs, spec_Q, spec_q_norms,
                    spec_qsel, device, prune, two_pass=True):
    """Which score matrices this batch group may score in two passes.

    Decided ONCE per batch group, from things that cannot change slice to
    slice. Every member reading a matrix has to be eligible: the two-pass
    skips rows of the matrix itself, so a single member that cannot have its
    liveness decided would silently lose candidates.
    """
    if not isinstance(batch, DenseCorpusBatch):
        return {}
    return _twopass_group_plan(score_groups, specs, spec_Q, spec_q_norms, spec_qsel,
                               device, prune, two_pass=two_pass)


def _twopass_group_plan(score_groups, specs, spec_Q, spec_q_norms, spec_qsel, device,
                        prune, two_pass=True):
    """`_twopass_groups` for a dense batch group: needs only run-wide state,
    so the setup phase (`_precompile_plan`) asks the same question before the
    scan.

    A score group whose members ALL have a filter (fixed or per-query) scores
    one-pass unless `twopass.filtered_allowed()` (see there for why). A group
    with any unfiltered member is not excluded by that rule, though a shared
    Gram can still turn its two-pass off (`_share_gram_refusal`)."""
    import torch

    if not (two_pass and twopass.enabled() and prune):
        return {}
    # CUDA only unless debugging
    on_cuda = str(device).startswith("cuda")
    if not (on_cuda or os.environ.get("NOVA_BF_TWOPASS_ON_CPU")):
        return {}
    # Allow share_gram batches: two-pass searches compute exact scores directly
    # without using the shared Gram matrix. Both paths produce identical scores.
    # Searches that remain one-pass continue sharing the Gram as before.
    # TF32 changes CUDA exact-path arithmetic and is not covered by the bound.
    if on_cuda and torch.backends.cuda.matmul.allow_tf32:
        global _TP_TF32_WARNED
        if not _TP_TF32_WARNED:
            _TP_TF32_WARNED = True
            logger.warning(
                "two-pass dense scoring is off for this run: params.allow_tf32 "
                "is enabled, and the two-pass error bound assumes the non-TF32 "
                "float32 path. Falling back to ordinary one-pass scoring."
            )
        return {}
    out = {}
    for score_key, members in score_groups.items():
        metric, scale_in_packer = score_key
        if metric not in ("cosine", "dot"):
            continue
        if (all(not _is_unfiltered(specs[m].filter) for m in members)
                and not twopass.filtered_allowed()):
            twopass.note_filtered_skip()
            continue
        Q = spec_Q[members[0]]
        if not (hasattr(Q, "shape") and Q.ndim == 2 and Q.dtype is torch.float32):
            continue
        if twopass.padded_mode() and not twopass.padded_admits(Q.shape[0]):
            # `slice-padded` keeps its query floor; see
            # `twopass.PADDED_MIN_QUERY_ROWS`.
            continue
        # Every member of a group must read the SAME query matrix — the
        # score cache already assumes it, but the two-pass would produce
        # wrong rows rather than a redundant GEMM if it were ever false.
        if any(spec_Q[m] is not Q for m in members):
            continue

        # Members must select contiguous, unit-stride blocks of the shared query
        # matrix because downstream represents each selection by `(start, stop)`.
        # `operator.index` accepts Python/NumPy integer scalars while rejecting
        # non-index values such as floats.
        def _plain_block(q):
            if q is None:
                return True
            if not isinstance(q, slice) or q.step not in (None, 1):
                return False
            if q.start is None or q.stop is None:
                return False
            try:
                start = operator.index(q.start)
                stop = operator.index(q.stop)
            except TypeError:
                return False
            return 0 <= start <= stop <= Q.shape[0]

        if any(not _plain_block(spec_qsel[m]) for m in members):
            continue
        q_norms = spec_q_norms[members[0]]
        if metric == "cosine":
            if q_norms is None or any(spec_q_norms[m] is not q_norms for m in members):
                continue
            row_scale = _row_scale_for(q_norms)
        else:
            row_scale = None
        out[score_key] = {
            "members": list(members),
            "metric": metric,
            "scale_in_packer": scale_in_packer,
            "Q": Q,
            "q_norms": q_norms,
            "row_scale": row_scale,
            "key": tuple(members),
        }
    return out


def _tp_out_dtype():
    """Return pass one's requested GEMM output dtype.

    The default is float16 to reduce pass-one memory traffic. When
    `NOVA_BF_TWOPASS_FP32_OUT` is set, probe once whether the CUDA GEMM path
    supports float32 output from float16 inputs; otherwise fall back to
    float16. The bound accounts for the selected output rounding.
    """
    import torch

    if not os.environ.get("NOVA_BF_TWOPASS_FP32_OUT"):
        return None
    global _TP_OUT_DTYPE
    if _TP_OUT_DTYPE is _TP_UNSET:
        try:
            x = torch.zeros(8, 8, device="cuda", dtype=torch.half)
            _TP_OUT_DTYPE = (torch.float32
                             if torch.mm(x, x, out_dtype=torch.float32).dtype
                             is torch.float32 else None)
        except Exception:
            _TP_OUT_DTYPE = None
        if _TP_OUT_DTYPE is None:
            logger.info("two-pass: NOVA_BF_TWOPASS_FP32_OUT is set but this "
                        "torch has no float32 output for a half GEMM; using a "
                        "float16 result and the matching output-rounding term")
    return _TP_OUT_DTYPE


_TP_UNSET = object()
_TP_OUT_DTYPE = _TP_UNSET


def _tp_hint_key(g) -> tuple:
    """The `_TP_LIVE_HINT` entry of a two-pass group. A group compacted by
    the file-level skip keeps its own entry, so its live fractions (taken
    over its live queries) do not bias the full group's."""
    return g.get("hint_key", g["key"])


def _tp_hint_rows(g, n_full: int) -> int:
    """The query rows a two-pass group's live fraction is taken over: the
    rows its members select (padding rows of a compacted group excluded)."""
    return int(g.get("hint_rows", n_full))


def _tp_cert_key(g, sl, device) -> tuple:
    """The execution configuration a slice's pass one is certified for."""
    Q = g["Q"]
    return (g["key"], int(Q.shape[0]), int(sl.Cb.shape[0]),
            int(Q.shape[1]), str(device), str(_tp_out_dtype()),
            bool(sl.exact_fp16))


class _PassOneLaunch:
    """A pass-one score group launched ahead by `_twopass_launch`.

    Counter changes are deferred to phase B (`deltas` for increments,
    `marks` for before/after values). Device-side guard refusals are
    handled separately by `upper_bounds_finish` or `_tp_discard`.

    Phase B books counters when consuming the launch, or discards them
    otherwise. Discarded launches that ran a kernel retain their
    `slices_fused` / `slices_unfused` increment and add `slices_discarded`.

    `error` stores launch exceptions. `fuse_seen` records the fused-kernel
    state at launch; `fuse_failure` records failures deferred by this launch.
    Errors or stale fused-kernel state (`fuse_stale`) trigger an inline retry
    to preserve unpipelined behavior.
    """

    __slots__ = ("pending", "cert_key", "tile_info", "deltas", "marks",
                 "error", "fuse_seen", "fuse_failure", "refusal")

    # The pass-one kinds: a kernel ran (fused, or cuBLAS / CPU widened).
    _RAN = ("slices_fused", "slices_unfused")

    def __init__(self, cert_key, tile_info):
        self.pending = None
        self.cert_key = cert_key
        self.tile_info = tile_info
        self.deltas = {}
        self.marks = {}
        self.error = None
        self.fuse_seen = None
        self.fuse_failure = None
        # The guard refusal reason, once phase B read the launch's verdict
        # (consumed or discarded); None while unread or when none fired.
        self.refusal = None

    @property
    def fuse_stale(self) -> bool:
        """Whether the fused kernel's state differs from the one the launch
        ran under: a later inline pass one disabled it (the launch may have
        used a kernel the unpipelined run no longer had), or an earlier
        launch's deferred failure was dropped (the launch skipped a kernel
        the unpipelined run would still try)."""
        return twopass.fused_off() != self.fuse_seen

    @property
    def po_delta(self) -> int:
        return sum(self.deltas.get(k, 0) for k in self._RAN)

    @property
    def oom_delta(self) -> int:
        return self.deltas.get("slices_pass_one_oom", 0)

    @property
    def ran_kernel(self) -> bool:
        """Whether the launch produced a pass-one result from a kernel."""
        return bool(self.po_delta and not self.oom_delta
                    and self.error is None)

    def unbook(self, before: dict) -> None:
        """Take back every counter write since `before` (a `_STATS` copy)."""
        st = twopass._STATS
        for key, was in before.items():
            now = st.get(key)
            if now == was:
                continue
            if (isinstance(now, int) and isinstance(was, int)
                    and not isinstance(now, bool)):
                self.deltas[key] = now - was
                st[key] = was
            else:
                self.marks[key] = (was, now)
                st[key] = was

    def book(self, keys=None) -> None:
        """Book the held writes (all of them, or only `keys`). Once."""
        st = twopass._STATS
        for key, d in list(self.deltas.items()):
            if keys is None or key in keys:
                st[key] += d
                del self.deltas[key]
        for key, (_, now) in list(self.marks.items()):
            if keys is None or key in keys:
                st[key] = now
                del self.marks[key]


# Cache one distinct pass-one and H2D stream pair per device.
# CUDA streams come from a round-robin pool, so streams created at different
# times can alias, silently serializing pass one and H2D. Create them together
# and retry collisions to preserve overlap.
# Keep the same priority to avoid changing GPU scheduling behavior.
_DEVICE_STREAMS: dict = {}

def _device_streams(dev):
    """`(pass_one_stream, copy_stream)` for CUDA device `dev` (indexed)."""
    import torch

    got = _DEVICE_STREAMS.get(dev.index)
    if got is None:
        side = torch.cuda.Stream(device=dev)
        copy = torch.cuda.Stream(device=dev)
        # Bounded by the pool size: a round-robin pool cannot return the same
        # stream twice in a row unless it has a single entry.
        for _ in range(64):
            handle = getattr(copy, "cuda_stream", None)
            if handle is None or handle != getattr(side, "cuda_stream", None):
                break
            copy = torch.cuda.Stream(device=dev)
        got = _DEVICE_STREAMS[dev.index] = (side, copy)
    return got


def _indexed_cuda(device):
    import torch

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _pass_one_stream(device):
    """The side stream pipelined pass ones launch on; `None` off CUDA."""
    if not str(device).startswith("cuda"):
        return None
    return _device_streams(_indexed_cuda(device))[0]


def _dense_copy_stream(device):
    """The stream dense H2D staging (`DenseCorpusBatch`) copies on."""
    return _device_streams(_indexed_cuda(device))[1]


_SNAPSHOT_STREAMS: dict = {}


def _thr_snapshot_stream(device):
    """The stream threshold-exchange snapshots copy to the host on (see
    `thresholds.SnapshotPublisher`), distinct from the pass-one and H2D
    streams for the same reason as `_device_streams`; `None` off CUDA."""
    if not str(device).startswith("cuda"):
        return None
    import torch

    dev = _indexed_cuda(device)
    got = _SNAPSHOT_STREAMS.get(dev.index)
    if got is None:
        taken = {getattr(s_, "cuda_stream", None) for s_ in _device_streams(dev)}
        got = torch.cuda.Stream(device=dev)
        for _ in range(64):
            handle = getattr(got, "cuda_stream", None)
            if handle is None or handle not in taken:
                break
            got = torch.cuda.Stream(device=dev)
        _SNAPSHOT_STREAMS[dev.index] = got
    return got


def _twopass_launch(tp_groups, sl, device, step):
    """Phase A: speculatively launch pass one without making decisions.

    Launch certified groups using possibly stale live-fraction hints.
    Guards and conversions run on the current stream; the fused kernel runs
    on the side stream. No thresholds are read or decisions changed.
    """

    if not (tp_groups and sl.n_rows == step and twopass.enabled()):
        return None
    stream = _pass_one_stream(device)
    tiles = twopass.tiles_mode()
    thresh = twopass.threshold()
    force = twopass.force_engage()
    no_certify = bool(os.environ.get("NOVA_BF_TWOPASS_NO_CERTIFY"))
    st = twopass._STATS
    out = {}
    for score_key, g in tp_groups.items():
        hint = _TP_LIVE_HINT.get(_tp_hint_key(g))
        if hint is None and force:
            hint = 0.0
        if hint is None or hint > thresh:
            continue
        cert_key = _tp_cert_key(g, sl, device)
        if not (no_certify or twopass.is_certified(cert_key)):
            continue
        rec = _PassOneLaunch(cert_key, {} if tiles else None)
        before = dict(st)
        with twopass.deferred_fuse_disable():
            rec.fuse_seen = twopass.fused_off()
            deferred = twopass.fuse_pending()
            try:
                metric = g["metric"]
                col_scale = (sl.col_norms().reciprocal() if metric == "cosine"
                             else None)
                rec.pending = twopass.upper_bounds_begin(
                    g["Q"], sl.Cb, col_scale, g["row_scale"], _tp_out_dtype(),
                    metric=metric, cn=sl.col_norms_raw(),
                    corpus_exact_fp16=sl.exact_fp16, with_parts=True,
                    tiles=rec.tile_info, stream=stream)
            except Exception as exc:  # noqa: BLE001 - deferred to phase B
                rec.error = exc
            if deferred is None:
                rec.fuse_failure = twopass.fuse_pending()

        # Defer counter updates to phase B to match inline execution.
        rec.unbook(before)
        st["pipeline_launched"] += 1
        out[score_key] = rec
    return out or None


def _tp_discard(rec, retried: bool = False, count: bool = True) -> None:
    """Discard an unused phase-A launch. Idempotent.

    Drop speculative counters and deferred fused-kernel failures to match
    unpipelined execution. If a kernel ran without being retried, retain
    its fused/unfused count and add `slices_discarded`.

    Device-side guard refusals are excluded from these counts. Since this
    path does not synchronize, defer resolving the guard verdict until
    the next synchronization or stats read.

    `count=False` releases resources without updating counters.
    """
    pending, rec.pending = rec.pending, None
    settle = None
    if pending is not None:
        twopass.upper_bounds_discard(pending)
        if count and rec.cert_key is not None and rec.ran_kernel:
            ran = {k: rec.deltas[k] for k in _PassOneLaunch._RAN
                   if rec.deltas.get(k)}

            def settle(rec=rec, pending=pending, ran=ran, retried=retried):
                refused = twopass.discard_resolved(pending)
                rec.refusal = refused
                if refused is None and not retried:
                    # A kernel ran and nothing will use it: the counter
                    # identity's `slices_discarded` side.
                    st_ = twopass._STATS
                    for k, v in ran.items():
                        st_[k] += v
                    st_["slices_discarded"] += 1
    if rec.fuse_failure is not None:
        twopass.fuse_drop_pending(rec.fuse_failure)
        rec.fuse_failure = None
    if not count or rec.cert_key is None:
        return
    rec.cert_key = None          # booked once, however often it is released
    st = twopass._STATS
    st["pipeline_discarded"] += 1
    if retried:
        st["pipeline_retried"] += 1
    if settle is not None:
        twopass.defer_booking(settle)
    rec.deltas.clear()
    rec.marks.clear()


def _tp_discard_all(launched, count: bool = True) -> None:
    if not launched:
        return
    for rec in list(launched.values()):
        _tp_discard(rec, count=count)
    launched.clear()


def _tp_discard_all_quietly(launched) -> None:
    """The unwind release (`count=False`): every launch is released even if
    one release raises, and a failure is only logged -- it must never replace
    the exception already unwinding. `Exception` only: a KeyboardInterrupt
    here must escape."""
    if not launched:
        return
    for rec in list(launched.values()):
        try:
            _tp_discard(rec, count=False)
        except Exception as exc:  # noqa: BLE001
            logger.debug("pass-one release failed during unwind: %r", exc)
    launched.clear()


def _twopass_prepare(tp_groups, sl, spec_thr, spec_qsel, device,
                     audit_members=None, launched=None):
    """Build two-pass plans, falling back to full scoring when needed.

    Use approximate bounds to select live rows and compute exact scores only
    for surviving rows: at exactly the live height, or in `slice-padded` mode
    at a padded height verified bit-for-bit against the full-height GEMM.

    `launched` contains speculative pass ones from phase A. All decisions
    use current state, as in unpipelined execution; eligible launches
    replace only the inline `upper_bounds` call. Entries remain in the
    mapping, and the caller discards any left unused.
    """
    import torch

    plans = {}
    # Apply stats only if the whole group loop succeeds.
    notes = []          
    # Tiles mode decides liveness per (query, tile) and hints a TILE-pair
    # fraction, so it has its own engage cutoff (see `twopass.threshold`).
    tiles = twopass.tiles_mode()
    padded = twopass.padded_mode()
    thresh = twopass.threshold()
    force = twopass.force_engage()

    def _pass_two_height(n_live, n_full):
        # The first height tried for the slice pass two: the live height, or
        # in `slice-padded` mode the smallest candidate padded height.
        return twopass.pad_height(n_live, n_full) if padded else n_live

    for score_key, g in tp_groups.items():
        if not twopass.enabled():
            # An earlier group's live audit just disabled the two-pass: its
            # bound was violated on this device, so no plan built on it (or
            # on a pass one still to come) may be used. Score the slice in
            # one pass.
            return _tp_abandon(notes)
        # Left in `launched` once consumed (consumption is idempotent), so an
        # exception anywhere below still has the caller release it.
        pre = launched.get(score_key) if launched else None
        hint = _TP_LIVE_HINT.get(_tp_hint_key(g))
        if hint is None and force:
            # Verification runs engage before the hint exists; see
            # twopass.force_engage(). Strictly more work, never fewer guards.
            hint = 0.0
        if hint is None or hint > thresh:
            twopass._STATS["slices_plain"] += 1
            if pre is not None:
                # Launched on the hint one slice earlier; the current one
                # says plain, so this slice is scored exactly as unpipelined.
                _tp_discard(pre)
            # One-pass scoring seeds/updates the live-fraction hint.
            continue
        Q = g["Q"]
        n_full = int(Q.shape[0])
        metric = g["metric"]

        # Certify each execution configuration before allowing it to prune.
        cert_key = _tp_cert_key(g, sl, device)
        budget_key = _certify_budget_key(g["key"], Q, device, _tp_out_dtype())
        certified = twopass.is_certified(cert_key) or bool(
            os.environ.get("NOVA_BF_TWOPASS_NO_CERTIFY"))
        if pre is not None and (pre.error is not None or pre.oom_delta
                                or pre.fuse_stale or pre.cert_key != cert_key
                                or not certified):
            # A launch that failed, could not allocate (the pipelined run
            # holds one more slice on the device) or ran under a fused-kernel
            # state that has changed since is retried inline, where the
            # unpipelined run would have run it: the same result, or the
            # same exception at the same point.
            _tp_discard(pre, retried=(pre.error is not None
                                      or bool(pre.oom_delta)
                                      or pre.fuse_stale))
            pre = None
        col_scale = (sl.col_norms().reciprocal()
                     if metric == "cosine" and pre is None else None)
        if not certified:
            why = _certify_two_pass(
                Q, sl.Cb, metric, col_scale, g["row_scale"], g["q_norms"],
                _tp_out_dtype())
            if why is False:
                # Certification was INCONCLUSIVE — no verdict either way. Most
                # often no kernel ran on the probe slice, but it can also mean
                # a kernel DID run and certification could not judge it (its
                # own GEMM could not allocate, nothing exercised the bound, or
                # the exact top was NaN).
                twopass._STATS["certify_inconclusive"] += 1
                if twopass.note_inconclusive_certification(budget_key):
                    # Bounded, or this is worse than the bug it replaced: a
                    # corpus whose every slice is guard-refused would re-pay
                    # the full probe battery on every slice, forever, and
                    # never prune. The streak clears on any slice that reaches
                    # a verdict, so sporadic degenerate slices never get here.
                    twopass.disable(
                        f"certification could not be completed on "
                        f"{twopass.MAX_INCONCLUSIVE_SLICES} consecutive "
                        f"slices for this configuration — most recently "
                        f"{_describe_certify_outcome()} — so retrying only "
                        f"costs. The outcome names the cause: a *_refused or "
                        f"oom kind means pass one produced nothing, while a "
                        f"fused/cpu_widened kind means a kernel DID run and "
                        f"certification could not judge it"
                    )
                    # RETURN only when the cap actually disabled the run:
                    # every other `disable()` here returns `{}` so no plan
                    # survives a disable, and the caller clears `tp_groups`
                    # only for FUTURE slices while still consuming whatever
                    # this call returns.
                    #
                    # NOT on every inconclusive certification. `tp_groups` is
                    # keyed by (metric, scaling), so one group being refused by
                    # a group-specific guard would otherwise discard a healthy
                    # sibling's plan -- including the pass-two scores already
                    # computed -- and re-score it full height on every slice.
                    return _tp_abandon(notes)
                continue
            # A verdict either way -- PASS or refusal -- proves certification
            # can judge this configuration, so the streak starts over.
            twopass.note_conclusive_certification(budget_key)
            twopass.note_certified(why, None if why else cert_key)
            if why is not None:
                logger.warning(
                    "two-pass dense scoring is DISABLED for this run: %s. "
                    "Ground truth is unaffected — the one-pass path produces "
                    "the same results, without the speedup.", why,
                )
                twopass.disable(why)
                return _tp_abandon(notes)
            logger.info(
                "two-pass: the error bound is certified for %s at d=%d, "
                "%d queries x %d columns — no row of this slice exceeded its "
                "upper bound.", g["key"], int(Q.shape[1]), int(Q.shape[0]),
                int(sl.Cb.shape[0]),
            )

        # Distinguish a measured pass one from guard/OOM all-live fallbacks.
        oom_before = twopass._STATS["slices_pass_one_oom"]
        po_before = (twopass._STATS["slices_fused"]
                     + twopass._STATS["slices_unfused"])
        if pre is not None:
            # Apply deferred failures at the equivalent inline execution point.
            if pre.fuse_failure is not None:
                # Only apply the failure if the guards allowed the kernel to run.
                # Resolving the verdict synchronizes, but only on this rare path.
                reason, pre.fuse_failure = pre.fuse_failure, None
                if twopass.resolve_refusal(pre.pending) is not None:
                    twopass.fuse_drop_pending(reason)
                else:
                    twopass.fuse_apply_pending(reason)
            pre.book()
            tile_info = pre.tile_info
            pending, pre.pending = pre.pending, None
            with profiling.slice_mark("bf_pass_one_finish"):
                upper, _approx_dbg, _eps_dbg = twopass.upper_bounds_finish(
                    pending)
            pre.refusal = pending.refusal
            twopass._STATS["pipeline_used"] += 1
            pre.cert_key = None
        else:
            tile_info = {} if tiles else None
            upper, _approx_dbg, _eps_dbg = twopass.upper_bounds(
                Q, sl.Cb, col_scale, g["row_scale"], _tp_out_dtype(),
                metric=metric, cn=sl.col_norms_raw(),
                corpus_exact_fp16=sl.exact_fp16, with_parts=True,
                tiles=tile_info)
        # Largest epsilon gives a conservative audit margin ratio. Left on the
        # device: only an audit reads it, inside its own batched transfer.
        eps_for_audit = _eps_dbg.max() if _eps_dbg.numel() else 0.0
        del _approx_dbg, _eps_dbg
        ran_pass_one = (twopass._STATS["slices_fused"]
                        + twopass._STATS["slices_unfused"]) > po_before
        
        # Resolve deferred discard counters after `ran_pass_one` so it only
        # reflects this slice. May synchronize to read pending guard verdicts.
        twopass.flush_bookings()
        
        # Tiles mode: per-(tile, query) bounds. Absent (a guard or empty exit
        # computed no tile maxima) means every tile takes the query's bound,
        # which bounds every tile of the slice.
        tile_w = 0
        if tiles:
            tile_w = int(tile_info.get("width")
                         or twopass.default_tile_width(device))

        def _union(tiled):
            """Union the members' liveness: per (tile, query) when `tiled`,
            per query otherwise. Returns (live, tile_up, tile_live, bnds,
            dead_probe); `live` is per query either way."""
            tile_up = tile_live = None
            if tiled:
                n_tiles = -(-int(sl.Cb.shape[0]) // tile_w)
                tile_up = tile_info.get("upper")
                if tile_up is None:
                    tile_up = upper[None, :].expand(n_tiles, n_full)
                tile_live = _tile_mask(n_tiles, n_full, device)
            else:
                # (Tiled, `live` is derived from `tile_live` below.)
                live = torch.zeros(n_full, dtype=torch.bool, device=device)
            bnds = []
            dead_probe = []
            for m in g["members"]:
                qsel = spec_qsel[m]
                thr_s = unpack_score(spec_thr[m])
                want = n_full if qsel is None else (qsel.stop - qsel.start)

                # Require the exact 1-D threshold shape; numel() alone can
                # broadcast.
                if thr_s.ndim != 1 or int(thr_s.shape[0]) != want:
                    raise RuntimeError(
                        f"two-pass: member {m}'s threshold has shape "
                        f"{tuple(thr_s.shape)}, expected ({want},) to match "
                        f"its query span — any other shape would broadcast "
                        f"and silently mark the wrong rows dead"
                    )
                rng = slice(0, n_full) if qsel is None else qsel
                bnds.extend((rng.start, rng.stop))
                if tiled:
                    # The same strict rule, per (tile, query): a pair is dead
                    # only when its tile bound is below the member's
                    # threshold. Unioned across members exactly as rows are.
                    t_live = ~(tile_up[:, rng] < thr_s[None, :])
                    tile_live[:, rng] |= t_live
                    # Computed here, inside the OOM fallback below, even
                    # though only the dead audit reads it.
                    dead_probe.append((m, rng, ~t_live.any(dim=0), thr_s,
                                       t_live))
                elif qsel is None:
                    dead = upper < thr_s
                    live |= ~dead
                    dead_probe.append((m, rng, dead, thr_s, None))
                else:
                    dead = upper[qsel] < thr_s
                    live[qsel] |= ~dead
                    dead_probe.append((m, rng, dead, thr_s, None))
            if tiled:
                # A query is live when ANY of its tiles is: every row-level
                # consumer below (hint, spans, audits, counters) reads this.
                live = tile_live.any(dim=0)
            return live, tile_up, tile_live, bnds, dead_probe

        use_tiles = tiles
        try:
            live, tile_up, tile_live, bnds, dead_probe = _union(use_tiles)
        except Exception as exc:  # noqa: BLE001 - only an OOM is tolerated
            if not (use_tiles and twopass.is_oom(exc)):
                raise
            # The tile masks could not be allocated: decide this slice per
            # query, which is exactly as safe, and give it the slice path.
            twopass._STATS["tiles_bound_oom"] += 1
            use_tiles = False
            live, tile_up, tile_live, bnds, dead_probe = _union(False)

        # Optional exact audit of prune/keep decisions.
        _dr = twopass.dead_audit_rate()
        if _dr:
            twopass._STATS["dead_audit_offered"] += 1
        if _dr and ((twopass._STATS["dead_audit_offered"] - 1) % _dr == 0):
            twopass._STATS["dead_audit_sampled"] += 1
            for _m, _rng, _dead, _thr, _tlive in dead_probe:
                if audit_members is not None and _m not in audit_members:
                    # Filtered members would distort live/wasted-live grading.
                    twopass._STATS["dead_audit_skipped_filtered"] += 1
                    continue
                twopass.audit_decisions(
                    Q[_rng], sl.Cb, metric, ~_dead, _thr,
                    None if g["q_norms"] is None else g["q_norms"][_rng],
                    **({} if _tlive is None
                       else {"tile_live": _tlive, "tile_width": tile_w}))
                if not twopass.enabled():
                    break

            # Audit failure occurs before pass two, so this slice can fall back.
            if not twopass.enabled():
                twopass._STATS["slices_plain"] += 1
                if ran_pass_one:
                    twopass._STATS["slices_discarded"] += 1
                return _tp_abandon(notes)

        # Fetch all host-side counts in one D2H transfer; build live indices
        # afterward without another synchronization.
        spans, n_live, n_pairs = _tp_live_counts(
            live, bnds, tile_live if use_tiles else None)
        pass_one_oom = twopass._STATS["slices_pass_one_oom"] > oom_before
        tile_note = None
        if use_tiles:
            n_pairs_full = int(tile_live.numel())
            if not pass_one_oom:
                _TP_LIVE_HINT[_tp_hint_key(g)] = n_pairs / max(
                    1, n_pairs_full // max(1, n_full) * _tp_hint_rows(g, n_full))
            if n_pairs > twopass.TILE_CROSSOVER * n_pairs_full:
                # Slice-mode GEMM is cheaper beyond the tile crossover.
                twopass._STATS["tiles_crossover_bails"] += 1
                use_tiles = False
            elif not ran_pass_one:
                # No kernel ran, so tile rescoring would violate the counter
                # identity (fused + unfused == twopass + discarded).
                # Fall back to slice mode, which handles the all-live case.
                use_tiles = False
            else:
                tile_note = (n_pairs, n_pairs_full, tile_w)
        elif tiles:
            if not pass_one_oom:
                # The row-level decision stood in for the tile one (OOM);
                # the hint stays a fraction, now an over-estimate.
                _TP_LIVE_HINT[_tp_hint_key(g)] = n_live / max(1, _tp_hint_rows(g, n_full))
        else:
            if not pass_one_oom:
                _TP_LIVE_HINT[_tp_hint_key(g)] = n_live / max(1, _tp_hint_rows(g, n_full))

        if not use_tiles:
            M = _pass_two_height(n_live, n_full)
            if M >= n_full:
                # No useful query-row reduction remains.
                twopass._STATS["slices_plain"] += 1
                if ran_pass_one:
                    twopass._STATS["slices_discarded"] += 1
                continue

        # `live.nonzero(as_tuple=True)[0]`, the sorted live rows, at the size
        # just read: the same tensor, but no size read of its own.
        idx = _tp_live_index(live, n_live, n_full)

        span, dst, height = {}, {}, {}
        for i, m in enumerate(g["members"]):
            span[m] = (spans[2 * i], spans[2 * i + 1])
            height[m] = n_full if spec_qsel[m] is None else (
                spec_qsel[m].stop - spec_qsel[m].start)
        if n_live == 0:
            # Every row was safely pruned; no exact GEMM is needed.
            plans[score_key] = _TwoPassPlan(None, span, dst, height, 0, n_full)
            notes.append((0, n_full, 0, tile_note))
            continue

        if use_tiles:
            buf = _tp_rescore_tiles(g, sl, metric, idx, tile_live, tile_w)
            if buf is not None:
                rate = twopass.audit_rate()
                if rate and (twopass._STATS["slices_twopass"] % rate == 0):
                    twopass.audit_live_tiles(
                        buf, idx, tile_up,  tile_w,
                        g["row_scale"] if g["scale_in_packer"] else None,
                        eps_used=eps_for_audit)
                del upper, tile_up, tile_live
                for m in g["members"]:
                    lo, hi = span[m]
                    base = 0 if spec_qsel[m] is None else spec_qsel[m].start
                    dst[m] = idx[lo:hi] - base
                plans[score_key] = _TwoPassPlan(buf, span, dst, height,
                                                n_live, n_full)
                notes.append((n_live, n_full, n_live, tile_note))
                continue
            # The tile re-score declined (CUDA without the kernel) or failed:
            # this slice takes the slice-mode pass two below, with the same
            # (exactly as safe) row-level live set.
            M = _pass_two_height(n_live, n_full)
            if M >= n_full:
                twopass._STATS["slices_plain"] += 1
                if ran_pass_one:
                    twopass._STATS["slices_discarded"] += 1
                continue
        del tile_up, tile_live

        if padded:
            # Verify, once per distinct shape, that an M-row GEMM agrees
            # bit-for-bit with the full-height one.
            unchecked = False
            for cand in twopass.pad_candidates(n_live, n_full):
                if cand >= n_full:
                    M = n_full
                    break
                verdict = twopass._verify_shape(Q, sl.Cb, cand)
                if verdict is twopass.UNVERIFIED:
                    unchecked = True
                    continue
                if verdict:
                    M = cand
                    break
            else:
                # Unreachable: `pad_candidates` always ends with `n_full` and the
                # loop breaks on `cand >= n_full`, so the `for` cannot run to
                # exhaustion. Kept as the same value the loop would have set, so
                # that a future change to the ladder cannot leave `M` undefined.
                M = n_full
            if M >= n_full:
                twopass._STATS["slices_plain"] += 1
                twopass._STATS["slices_discarded"] += 1
                if unchecked:
                    if twopass.warn_unchecked_once():
                        logger.warning(
                            "two-pass: could not complete the bit-identity check "
                            "for a %d-row slice (out of memory); skipping the "
                            "two-pass for that slice and any later one that hits "
                            "the same thing. See verifications_incomplete for "
                            "the count.", n_full,
                        )
                    if twopass.note_unchecked_slice():
                        twopass.disable(
                            f"the padded-height bit-identity check could not be "
                            f"COMPLETED (out of memory) for "
                            f"{twopass.MAX_UNCHECKED_SLICES} consecutive slices; "
                            f"this is no longer plausibly transient. No height "
                            f"was found to disagree — none could be measured."
                        )
                    return _tp_abandon(notes)
                # Every candidate height was checked and disagreed. Disable the 2 pass approach
                twopass.disable(
                    f"no padded GEMM height in {twopass.pad_candidates(n_live, n_full)} "
                    f"is bit-identical to the full {n_full}-row one on this device"
                )
                return _tp_abandon(notes)

            twopass.note_checked_slice()

        # Pad by repeating the last live row; padded rows are never consumed.
        idx_pad = idx if M == n_live else torch.cat(
            (idx, idx[-1:].expand(M - n_live))
        )
        Qs = Q.index_select(0, idx_pad)
        qn = g["q_norms"]
        scores = _scores(
            Qs, sl.Cb, metric,
            None if qn is None else qn.index_select(0, idx_pad),
            scale_in_packer=g["scale_in_packer"],
            # The slice's cached norms, as one-pass `score()` passes them.
            c_norms=sl.col_norms() if metric == "cosine" else None,
        )
        del Qs, idx_pad

        # Optionally verify exact live-row maxima against the upper bound
        rate = twopass.audit_rate()
        if rate and n_live and (twopass._STATS["slices_twopass"] % rate == 0):
            twopass.audit_live_rows(
                scores, n_live, idx, upper,
                g["row_scale"] if g["scale_in_packer"] else None,
                eps_used=eps_for_audit)
        del upper

        # Map group-level live rows back into each member's local state.
        for m in g["members"]:
            lo, hi = span[m]
            base = 0 if spec_qsel[m] is None else spec_qsel[m].start
            dst[m] = idx[lo:hi] - base
        plans[score_key] = _TwoPassPlan(scores, span, dst, height, n_live, n_full)
        notes.append((n_live, n_full, M, None))

    if not twopass.enabled():
        # The LAST group's live audit disabled it (see the loop head).
        return _tp_abandon(notes)
    # Count only two-pass plans whose results are actually returned.
    for note in notes:
        _tp_note(*note)
    return plans

# Cache fixed member bounds per (bounds, device) to avoid repeated
# pageable H2D copies that block the host.
# No `record_stream` needed while all readers use the allocating stream.
# Revisit if bounds are ever accessed from another stream.
_TP_BOUNDS: dict = {}


def _tp_bounds_tensor(bnds, device):
    """`torch.tensor(bnds, dtype=int64, device=device)`, cached. Read-only:
    callers only index with it."""
    import torch

    key = (tuple(int(b) for b in bnds), str(device))
    got = _TP_BOUNDS.get(key)
    if got is None:
        if len(_TP_BOUNDS) >= 64:
            _TP_BOUNDS.clear()
        got = _TP_BOUNDS[key] = torch.tensor(key[0], dtype=torch.int64,
                                             device=device)
    return got


def _tp_live_counts(live, bnds, tile_live=None):
    """Return member spans, live rows, and live pairs in one D2H transfer.

    Prefix sums give each member's offsets into the sorted live indices,
    avoiding a separate `nonzero` synchronization. `n_pairs` is None
    when `tile_live` is absent.
    """
    import torch

    prefix = torch.nn.functional.pad(
        torch.cumsum(live, 0, dtype=torch.int64), (1, 0))
    parts = [prefix.index_select(0, _tp_bounds_tensor(bnds, live.device)),
             prefix[-1:]]
    if tile_live is not None:
        parts.append(tile_live.sum(dtype=torch.int64).reshape(1))
    got = torch.cat(parts).tolist()
    n_pairs = int(got[-1]) if tile_live is not None else None
    return got[:len(bnds)], int(got[len(bnds)]), n_pairs


_NONZERO_STATIC_OFF: set = set()     # device types without the kernel


def _tp_live_index(live, n_live: int, n_full: int):
    """Build live-row indices using a previously counted `n_live`.

    `live` must remain unchanged since counting. Allocate one extra slot
    to detect undercounts without host synchronization. Overcounts leave
    out-of-range padding, causing gathers to fail rather than silently
    selecting wrong rows.

    CUDA violations trigger device asserts; ROCm may compile these out.
    If `nonzero_static` is unavailable, fall back to `nonzero` and check
    the length on the host.
    """
    import torch

    dev = live.device.type
    if (dev not in _NONZERO_STATIC_OFF and hasattr(torch, "nonzero_static")
            and hasattr(torch, "_assert_async")):
        try:
            out = torch.nonzero_static(live, size=n_live + 1,
                                       fill_value=n_full)
            # The extra slot must be padding: else live rows were dropped.
            # (A failed assert raises RuntimeError, never caught here.)
            torch._assert_async(out[-1, 0] == n_full)
        except NotImplementedError:
            _NONZERO_STATIC_OFF.add(dev)
        else:
            # Rows of a contiguous (n_live + 1, 1): contiguous, int64.
            return out[:n_live, 0]
    idx = live.nonzero(as_tuple=True)[0]
    if int(idx.numel()) != n_live:
        raise RuntimeError(
            f"two-pass: {int(idx.numel())} live rows, but {n_live} were "
            f"counted from the same mask; it changed between the two reads")
    return idx


def _tp_abandon(notes) -> dict:
    """`_twopass_prepare` gives up on the whole slice (a refusal or disable in
    a LATER score group) after earlier groups already ran pass one and built
    plans. Those plans are dropped unbooked, so book each as a plain slice
    whose pass one was discarded -- keeping the manifest's counter identity
    (fused + unfused == twopass + discarded) -- and return no plans."""
    st = twopass._STATS
    st["slices_plain"] += len(notes)
    st["slices_discarded"] += len(notes)
    notes.clear()
    return {}


def _tp_note(n_live: int, n_full: int, M: int, tile=None) -> None:
    st = twopass._STATS
    st["slices_twopass"] += 1
    st["rows_full"] += n_full
    st["rows_live"] += n_live
    st["rows_padded"] += M

    # An all-pruned slice uses two-pass but launches no exact GEMM.
    if M:
        st["gemms"] += 1

    if tile is not None:
        # Tiles mode: `M` is the live-query count (no padding), and the work
        # is the live pairs, each `tile_w` scores (fewer in a partial tile).
        n_pairs, n_pairs_full, tile_w = tile
        st["slices_tiles"] += 1
        st["tile_pairs_live"] += n_pairs
        st["tile_pairs_full"] += n_pairs_full
        st["tile_rows_rescored"] += n_pairs * tile_w


_TILES_FALLBACK_WARNED = False
_TILES_DECLINE_WARNED = False


def _tile_mask(n_tiles: int, n_full: int, device):
    """The (n_tiles, n_full) live-pair mask; a seam for the OOM tests."""
    import torch

    return torch.zeros((n_tiles, n_full), dtype=torch.bool, device=device)


def _tiles_reference_allowed(device) -> bool:
    """Allow the torch reference on CPU; on GPU, the slice pass two runs the
    same live-row GEMM without the masking, so it is at least as efficient."""
    return not str(device).startswith("cuda")


def _tp_probe_tiles(scores, qsel, thr_packed, cos_scale, cscale, width: int):
    """Measure per-tile liveness from exact, unfiltered slice scores.

    Apply the same scaling as `pack`, then compare each tile's maximum
    against its threshold. Like the row probe, omitting `eps` can only
    underestimate liveness. Returns a (rows, n_tiles) mask.
    """
    import torch

    x = scores if qsel is None else scores[qsel]
    thr = unpack_score(thr_packed)
    n_m, n_cols = int(x.shape[0]), int(x.shape[1])
    out = torch.empty((n_m, -(-n_cols // width)), dtype=torch.bool,
                      device=x.device)
    chunk = max(1, (1 << 26) // max(1, n_cols))
    for r0 in range(0, n_m, chunk):
        blk = x[r0 : r0 + chunk]
        if cscale is not None:
            blk = blk / cscale[None, :]
        if cos_scale is not None:
            blk = blk / cos_scale[r0 : r0 + chunk, None]
        out[r0 : r0 + chunk] = ~(
            twopass.tile_amax(blk, width) < thr[r0 : r0 + chunk, None])
    return out


def _tp_rescore_tiles(g, sl, metric, idx, tile_live, tile_w):
    """Rescore live (query, tile) pairs into a `-inf`-initialized buffer.

    Return `None` to fall back to slice-mode scoring. Cosine normalization
    matches `_scores`, with query scaling deferred to the packer when needed.
    """
    from nova_bf import tile_rescore

    global _TILES_FALLBACK_WARNED, _TILES_DECLINE_WARNED
    st = twopass._STATS
    has_cn, has_qn = tile_rescore.norm_flags(metric, g["scale_in_packer"])
    cn = sl.col_norms() if has_cn else None
    qn = g["q_norms"] if has_qn else None
    why = tile_rescore.decline_reason(g["Q"], sl.Cb, tile_live, tile_w, cn, qn)
    if why is not None:
        if not _tiles_reference_allowed(sl.Cb.device):
            # On a GPU the torch reference is the slice pass two's GEMM plus
            # masking -- never better than the slice path.
            st["tiles_kernel_declined"] += 1
            st["tiles_kernel_decline_reason"] = why
            if not _TILES_DECLINE_WARNED:
                _TILES_DECLINE_WARNED = True
                logger.warning(
                    "two-pass: tiles mode cannot use its kernel here (%s); "
                    "those slices take the slice-mode pass two. Results are "
                    "unaffected. See tiles_kernel_declined for the count.",
                    why)
            return None
        st["tiles_reference_reason"] = why
    try:
        buf, used_kernel = tile_rescore.rescore(
            g["Q"], sl.Cb, idx, tile_live, tile_w, cn=cn, qn=qn)
    except Exception as exc:  # noqa: BLE001 - any failure: the slice path
        if isinstance(exc, tile_rescore.KernelMismatch):
            st["tiles_selfcheck_failures"] += 1
        st["tiles_fallbacks"] += 1
        st["tiles_fallback_reason"] = f"{type(exc).__name__}: {exc}"
        if twopass.is_oom(exc):
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001 - best effort only
                pass
        if not _TILES_FALLBACK_WARNED:
            _TILES_FALLBACK_WARNED = True
            logger.warning(
                "two-pass: the tile re-score failed (%s: %s); this slice "
                "takes the slice-mode pass two. Results are unaffected. See "
                "tiles_fallbacks for the count.", type(exc).__name__, exc)
        return None
    st["tiles_kernel" if used_kernel else "tiles_reference"] += 1
    st["tiles_selfchecks"] = tile_rescore.usage()["selfchecks"]
    return buf


def _tp_scatter_part(part_key, part_enc, live, dst, height: int):
    """Scatter a live-row top-K part back to the member's full height.

    Dead rows remain uninitialized and are masked out by `full_live`.
    """

    import torch

    n_live, k = part_key.shape
    full_key = torch.empty((height, k), dtype=part_key.dtype,
                           device=part_key.device)
    if topk_triton._poisoning():
        full_key.fill_(topk_triton.POISON_KEY)
    full_key.index_copy_(0, dst, part_key)

    if part_enc.ndim == 2:
        full_enc = torch.empty((height, part_enc.shape[1]),
                               dtype=part_enc.dtype, device=part_enc.device)
        if topk_triton._poisoning():
            full_enc.fill_(topk_triton.POISON_ID)
        full_enc.index_copy_(0, dst, part_enc)
    else:
        # Shared column IDs do not depend on query row.
        full_enc = part_enc

    full_live = torch.zeros(height, dtype=torch.uint8, device=part_key.device)
    if live is not None:
        full_live.index_copy_(0, dst, live)
    else:
        full_live.index_fill_(0, dst, 1)
    return full_key, full_enc, full_live


# The last scan's dense host pool, for the run record (`DenseHostPool.usage`).
_DENSE_POOL_USAGE: dict = {}

# The process's idle dense host pool and what it was made for (pinned,
# device, poison), kept between scans so a later scan (the timed pass after a
# warmup, the next search) reuses its buffers instead of building and tearing
# down page-locked memory inside its own wall time. A scan takes it out of
# this slot while it runs and puts it back only when it ends normally with the
# pool quiescent (`DenseHostPool.quiesce`); any other exit closes it.
_IDLE_DENSE_POOL: list = []  # [] or [(key, pool)]
_IDLE_DENSE_POOL_LOCK = threading.Lock()


def close_dense_host_pool() -> None:
    """Close the process's idle dense host pool, if any (unregisters and
    unmaps its buffers). Runs at exit; tests call it between tests."""
    with _IDLE_DENSE_POOL_LOCK:
        held = _IDLE_DENSE_POOL[:]
        _IDLE_DENSE_POOL.clear()
    for _, pool in held:
        # Quiescent: no copy reads any of its buffers, so no device sync.
        pool.close()


atexit.register(close_dense_host_pool)


def _forget_dense_host_pool_in_child() -> None:
    # A forked child must neither reuse nor close the parent's buffers (its
    # slots also refuse to unregister outside the process that registered
    # them); the lock may have been held by a thread that does not exist here.
    # Limitation: a pool a scan holds at fork time is not tracked here (forking
    # mid-scan is unsupported); its slots' pid guard still blocks unregistering.
    global _IDLE_DENSE_POOL_LOCK
    _IDLE_DENSE_POOL_LOCK = threading.Lock()
    _IDLE_DENSE_POOL.clear()
    _DENSE_POOL_USAGE.clear()


os.register_at_fork(after_in_child=_forget_dense_host_pool_in_child)


def _finish_dense_host_pool(pool, key, ok: bool, device) -> None:
    """End a scan's use of its dense host pool and record its usage
    (`_DENSE_POOL_USAGE`, with `kept_for_next_scan`): keep it for the next
    scan when the scan ended normally and the pool is quiescent, else close
    it after a device sync so no copy still reads a buffer. Any exception on
    the way closes it the same way and propagates."""
    kept = False
    usage = pool.usage()
    try:
        if ok and pool.quiesce():
            # After quiesce, so `regrow_pending` counts every free buffer the
            # end of `run_compute` will regrow (`_prepare_idle_dense_host_pool`).
            usage = pool.usage()
            with _IDLE_DENSE_POOL_LOCK:
                displaced = _IDLE_DENSE_POOL[:]
                _IDLE_DENSE_POOL[:] = [(key, pool)]
            kept = True
            for _, other in displaced:
                other.close()
    except BaseException:
        if not kept:
            pool.close(sync=_device_sync(device))
        raise
    finally:
        usage["kept_for_next_scan"] = kept
        _DENSE_POOL_USAGE.update(usage)
    if not kept:
        pool.close(sync=_device_sync(device))


def _prepare_idle_dense_host_pool() -> None:
    """Regrow the idle pool's undersized buffers for the next scan
    (`DenseHostPool.prepare_next_scan`). Called at the very end of
    `run_compute`, after the timing hooks' `done` and the outputs, so the
    work lands outside every timed section. The pool is out of the idle slot
    meanwhile; any failure closes it."""
    with _IDLE_DENSE_POOL_LOCK:
        held = _IDLE_DENSE_POOL[:]
        _IDLE_DENSE_POOL.clear()
    for key, pool in held:
        try:
            if pool.regrow_pending():
                pool.prepare_next_scan()
        except Exception as exc:  # noqa: BLE001 - the run's outputs are already written
            logger.warning("dense host pool: could not ready it for the next scan (%r); "
                           "closing it", exc)
            pool.close()
            continue
        except BaseException:
            pool.close()
            raise
        with _IDLE_DENSE_POOL_LOCK:
            if _IDLE_DENSE_POOL:
                displaced = pool
            else:
                _IDLE_DENSE_POOL.append((key, pool))
                displaced = None
        if displaced is not None:
            displaced.close()


def _dense_pool_count(io_workers: int) -> int:
    """Buffers in the scan's dense host pool: one per file that can hold
    decoded dense vectors at once, i.e. the `2 * io_workers` window of files
    in flight (`_ScanReads`) plus the file being scored, which has left the
    window. A reader then never waits for a buffer that only a later file
    could free."""
    return 2 * io_workers + 1


def _dense_host_pool(io_workers: int, device, dense_native: bool):
    """The scan's dense host pool and its reuse key `(pool, key)`, or
    `(None, None)` when no dense file is decoded natively (only the native
    reader decodes into it). Page-locked on CUDA with overlapped transfers
    (`NOVA_BF_PINNED=2`, the default), so slices copy to the GPU straight from
    it. The process's idle pool is reused when it was made for the same
    pinned mode, device and poison setting, and takes this scan's buffer
    count (`DenseHostPool.begin_scan`); otherwise it is closed and a new one
    made. Hand the pool back with `_finish_dense_host_pool`."""
    from nova_bf.host_pool import DenseHostPool, poison_enabled

    _DENSE_POOL_USAGE.clear()
    if not dense_native:
        return None, None
    pinned = str(device).startswith("cuda") and _dense_transfer_mode() == 2
    key = (pinned, str(device), poison_enabled())
    count = _dense_pool_count(io_workers)
    with _IDLE_DENSE_POOL_LOCK:
        held = _IDLE_DENSE_POOL[:]
        _IDLE_DENSE_POOL.clear()
    for old_key, pool in held:
        if old_key == key and not pool.closed:
            try:
                pool.begin_scan(count)
            except BaseException:
                pool.close()
                raise
            logger.info("dense host pool: reusing %d buffers (%.2f GiB) from an earlier scan",
                        pool.usage()["buffers"], pool.nbytes() / 2**30)
            return pool, key
        pool.close()
    cudart = None
    if pinned:
        import torch

        torch.cuda.init()
        cudart = torch.cuda.cudart()
    return DenseHostPool(count, cudart=cudart), key


def _sparse_host_pool_usage() -> dict:
    from nova_bf import sparse_host_pool

    return sparse_host_pool.usage()


def _device_sync(device):
    """A callable that waits for all work on `device`; None off CUDA."""
    if not str(device).startswith("cuda"):
        return None
    import torch

    return lambda: torch.cuda.synchronize(torch.device(device))


def _run_dense_prefetch(batch, ranges, device, process_slice) -> None:
    """Score dense slices with each next slice's H2D copy enqueued one ahead.

    The copy goes straight from the batch's host memory (a page-locked pool
    buffer on a pinned run) to the device on the copy stream, while the
    compute stream scores the current slice; consumers wait on the slice's
    ready event. Device allocation stays on this thread, in slice order, so
    an out-of-memory error raises before the previous slice's temporaries
    exist. The device backlog is two scored slices plus one prefetched.

    Profiling marks `bf_prefetch` around the enqueue and `bf_ring_slice`
    around publish-and-score.
    """
    import torch

    compute_stream = torch.cuda.current_stream(torch.device(device))
    inflight_compute: deque = deque()
    with profiling.slice_mark("bf_prefetch"):
        batch.prefetch(*ranges[0], device)
    for index, (r0, r1) in enumerate(ranges):
        # Enqueue i+1 before compute for i. Its H2D runs on the copy stream
        # while the compute stream consumes the current device tensor.
        if index + 1 < len(ranges):
            with profiling.slice_mark("bf_prefetch"):
                batch.prefetch(*ranges[index + 1], device)
        with profiling.slice_mark("bf_ring_slice"):
            # Publish through the same seam as the pageable path immediately
            # before scoring. GPU tests and profiling hooks observe this call.
            sl = batch.transfer(r0, r1, device)
            sl.wait_on(compute_stream)
            process_slice(r0, r1, sl)
        # Limit in-flight compute to two slices plus one prefetched slice.
        done = torch.cuda.Event()
        done.record(compute_stream)
        inflight_compute.append(done)
        if len(inflight_compute) > 1:
            with profiling.slice_mark("bf_backpressure"):
                t_w = time.perf_counter()
                inflight_compute.popleft().synchronize()
                _FEED_WAITS["sync_wait"] += time.perf_counter() - t_w
    # Do not carry a remaining slice's backlog into each subsequent batch.
    for done in inflight_compute:
        with profiling.slice_mark("bf_backpressure"):
            t_w = time.perf_counter()
            done.synchronize()
            _FEED_WAITS["sync_wait"] += time.perf_counter() - t_w


def _run_dense_pipelined(batch, ranges, device, launch, process_slice) -> None:
    """Run slices with pass one launched one slice ahead, without prefetching.

    Transfer and launch slice N+1 before processing N. Phase B runs
    sequentially, so each slice sees updated thresholds. At most two
    slices reside on the device.

    Supports CPU and CUDA pageable/single-slice paths. `bf_slice` covers
    transfer, launch, and processing; `bf_transfer` marks each transfer.
    """
    nxt = None
    cur_launch = None
    try:
        with profiling.slice_mark("bf_transfer"):
            sl = batch.transfer(*ranges[0], device)
        cur_launch = launch(sl)
        for index, (r0, r1) in enumerate(ranges):
            with profiling.slice_mark("bf_slice"):
                if index + 1 < len(ranges):
                    with profiling.slice_mark("bf_transfer"):
                        sl_next = batch.transfer(*ranges[index + 1], device)
                    nxt = (sl_next, launch(sl_next))
                    del sl_next
                launched, cur_launch = cur_launch, None
                process_slice(r0, r1, sl, launched)
                del launched
            if nxt is not None:
                (sl, cur_launch), nxt = nxt, None
    finally:
        # Only on an exception: release launches nothing will consume. Each
        # release is attempted even if another fails, and a failure is only
        # logged, so it never replaces the exception in flight.
        _tp_discard_all_quietly(cur_launch)
        if nxt is not None:
            _tp_discard_all_quietly(nxt[1])



@dataclass
class _DeferredGroup:
    """Deferred dense batch group with slice ranges, pass-one lookahead
    settings, and callbacks for scoring slices and flushing pending top-k results.
    """

    batch: object
    ranges: list
    pipeline: bool
    launch_pass_one: object
    process_slice: object
    flush: object
    t0: float


class _GroupLaunches(dict):
    """Pass-one launches for one slice across multiple groups, keyed by
    (group index, score key) for cleanup on failure.

    views holds each group's slice; parts holds its launches (None if none).
    """

    def __init__(self, views, parts):
        super().__init__()
        self.views = views
        self.parts = parts
        for i, part in enumerate(parts):
            for key, rec in (part or {}).items():
                self[(i, key)] = rec


def _drive_dense_groups(groups: list, device) -> float:
    """Score dense batch groups that share corpus rows.

    Each slice is transferred, widened, and normalized once. All groups
    score views of the same device slice using their own scoring logic,
    slice ranges, and pipelining settings, preserving standalone results.

    Returns wall time since the earliest group was set up.
    """
    import torch

    lead = groups[0]
    ranges = lead.ranges
    if any(g.ranges != ranges for g in groups[1:]):
        raise ValueError("dense batch groups scored together need the same slices")
    batch = lead.batch
    pipeline = any(g.pipeline for g in groups)

    def views(sl):
        return [sl] + [sl.for_group(bool(getattr(g.batch, "share_gram", False)))
                       for g in groups[1:]]

    def launch(sl):
        vs = views(sl)
        parts = [g.launch_pass_one(v) if g.pipeline else None
                 for g, v in zip(groups, vs)]
        return _GroupLaunches(vs, parts)

    def process(r0, r1, sl, launched=None):
        if launched is None:
            vs, parts = views(sl), [None] * len(groups)
        else:
            vs, parts = launched.views, launched.parts
            launched.clear()     # each group now owns (and releases) its own
        try:
            for g, v, part in zip(groups, vs, parts):
                if g.pipeline:
                    g.process_slice(r0, r1, v, part)
                else:
                    g.process_slice(r0, r1, v)
        finally:
            # A group left unscored by an earlier group's failure still
            # releases its launches; a scored group already has.
            for part in parts:
                _tp_discard_all_quietly(part)

    prefetch = (_dense_transfer_mode() == 2 and str(device).startswith("cuda")
                and len(ranges) > 1)
    if prefetch:
        batch.configure_transfer(_dense_transfer_mode())
        if pipeline:
            _run_dense_prefetch_pipelined(batch, ranges, device, launch, process)
        else:
            _run_dense_prefetch(batch, ranges, device, process)
    elif pipeline:
        _run_dense_pipelined(batch, ranges, device, launch, process)
    else:
        for r0, r1 in ranges:
            with profiling.slice_mark("bf_slice"):
                with profiling.slice_mark("bf_transfer"):
                    sl = batch.transfer(r0, r1, device)
                process(r0, r1, sl)
    for g in groups:
        g.flush()
    return time.perf_counter() - min(g.t0 for g in groups)

def _run_dense_prefetch_pipelined(batch, ranges, device, launch,
                                  process_slice) -> None:
    """Prefetch slices and launch pass one a slice ahead.

    Launch pass one for N+1 before processing N, while N+2's copy is
    enqueued. Phase B remains sequential, ensuring each slice sees updated
    thresholds.

    Preserves prefetch synchronization and allocation ordering. Up to four
    corpus slices may reside on the device: two scored, one with pass one
    queued, and one prefetched. Pass-one outputs for N and N+1 add to memory
    usage. Backpressure remains unchanged.
    """
    import torch

    compute_stream = torch.cuda.current_stream(torch.device(device))
    inflight_compute: deque = deque()
    cur = nxt = None

    def submit(index: int) -> None:
        with profiling.slice_mark("bf_prefetch"):
            batch.prefetch(*ranges[index], device)

    def publish(index: int):
        with profiling.slice_mark("bf_ring_publish"):
            sl = batch.transfer(*ranges[index], device)
            sl.wait_on(compute_stream)
        return sl, launch(sl)

    try:
        submit(0)
        cur = publish(0)
        if len(ranges) > 1:
            submit(1)
        for index, (r0, r1) in enumerate(ranges):
            if index + 1 < len(ranges):
                nxt = publish(index + 1)
                if index + 2 < len(ranges):
                    submit(index + 2)
            with profiling.slice_mark("bf_ring_slice"):
                (sl, launched), cur = cur, None
                process_slice(r0, r1, sl, launched)
                del sl, launched
            done = torch.cuda.Event()
            done.record(compute_stream)
            inflight_compute.append(done)
            if len(inflight_compute) > 1:
                with profiling.slice_mark("bf_backpressure"):
                    t_w = time.perf_counter()
                    inflight_compute.popleft().synchronize()
                    _FEED_WAITS["sync_wait"] += time.perf_counter() - t_w
            cur, nxt = nxt, None
        for done in inflight_compute:
            with profiling.slice_mark("bf_backpressure"):
                t_w = time.perf_counter()
                done.synchronize()
                _FEED_WAITS["sync_wait"] += time.perf_counter() - t_w
    finally:
        # Only on an exception: release launches nothing will consume.
        for item in (cur, nxt):
            if item is not None:
                _tp_discard_all_quietly(item[1])


def _mv_full_threshold(Q, thr_packed, qsel):
    """Expand this member's thresholds to all query rows.

    Unowned rows receive `-inf` so they cannot be pruned. Returns `None` if no
    query has a finite threshold.
    """
    import torch

    from nova_bf.tiebreak import unpack_score

    thr = unpack_score(thr_packed)
    if qsel is None:
        n_sel = Q.n_q
    elif isinstance(qsel, slice):
        # Count the rows selected by the resolved slice.
        n_sel = len(range(*qsel.indices(Q.n_q)))
    else:
        # Boolean masks and explicit row-index selectors are both supported.
        n_sel = int(qsel.sum()) if qsel.dtype == torch.bool else int(qsel.numel())

    if thr.shape[0] != n_sel:
        owned = "query rows" if qsel is None else "selected query rows"
        raise ValueError(
            f"multivector prune: threshold length {thr.shape[0]} != {n_sel} "
            f"{owned}, which would broadcast and prune against the wrong "
            "query's top-K"
        )

    if qsel is None:
        full_thr = thr
    else:
        full_thr = torch.full(
            (Q.n_q,), float("-inf"), dtype=thr.dtype, device=thr.device
        )
        full_thr[qsel] = thr

    if not bool(torch.isfinite(full_thr).any()):
        return None
    return full_thr


def _mv_note_unpruned_rate(mv_state, scores, Q, thr_packed, qsel) -> bool:
    """Estimate prune effectiveness from an unpruned slice.

    Uses exact scores to estimate how many pairs could fall below the current
    thresholds. Returns whether a measurement was recorded.
    """
    import torch

    if not mv_state.wants_probe():
        return False

    thr = _mv_full_threshold(Q, thr_packed, qsel)
    if thr is None:
        return False

    # Only rows with finite thresholds are owned and currently prunable.
    owned = torch.isfinite(thr)
    live = (scores >= thr[:, None]) & owned[:, None]

    # Collect both counts with one device-to-host sync.
    n_live, n_owned = torch.stack(
        [live.sum(dtype=torch.int64), owned.sum(dtype=torch.int64)]
    ).tolist()

    n_pairs = int(n_owned) * int(scores.shape[1])
    if n_pairs <= 0:
        return False

    mv_state.note_probe(n_pairs - int(n_live), n_pairs)
    return True

def _mv_pruned_scores(sl, Q, metric, mv_state, thr_packed, qsel, tally=None):
    """Score one multivector member with provably dead pairs at `-inf`.

    Returns `None` when pruning cannot apply. Results are not cached because
    pruning depends on this member's current top-k thresholds.
    """
    import torch

    if mv_state is None or not isinstance(sl, MultiVectorBatchSlice):
        return None

    # Avoid normalization and threshold work while the gate is closed.
    if not mv_state.gate_open():
        return None

    _MV_PRUNE["calls"] += 1

    # `NOVA_BF_PRUNE_TIMING` times the WHOLE prune path for this call: the
    # cosine normalisation, the threshold build, the scoring (including the
    # lazy certification and query fp16 copy on first use) and the counting,
    # declined calls included -- everything the prune adds over unpruned
    # scoring. Only the audit's exact re-score is left out: it is a
    # verification knob, not a cost of pruning. The syncs make device work
    # land inside the interval, which is why this is opt-in.
    timing = bool(os.environ.get("NOVA_BF_PRUNE_TIMING"))
    dev = sl.flat.device
    if timing and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter() if timing else 0.0
    try:
        # Pass one must use the same normalized representation as cosine scoring.
        c_flat = (
            torch.nn.functional.normalize(sl.flat, dim=1)
            if metric == "cosine" else sl.flat
        )
        q_flat = Q.flat_normalized if metric == "cosine" else Q.flat

        thr_all = _mv_full_threshold(Q, thr_packed, qsel)
        if thr_all is None:
            _MV_PRUNE["declined"] += 1
            return None

        res = mv_state.score(q_flat, c_flat, Q.offsets, sl.doc_offsets, thr_all)
        if res is None:
            _MV_PRUNE["declined"] += 1
            return None

        scores, dead, upper = res

        # Count only rows this member owns, in BOTH counts: `pairs` covers
        # owned rows only, so `pruned` must too. Unowned (-inf) and NaN
        # thresholds can never mark a pair dead, but a +inf one marks its whole
        # row dead, and counting that row in `pruned` but not `pairs` would
        # push `pruned_fraction` past 1.
        owned = torch.isfinite(thr_all)
        n_pruned, n_owned = torch.stack(
            [(dead & owned[:, None]).sum(dtype=torch.int64),
             owned.sum(dtype=torch.int64)]
        ).tolist()
        n_pruned, n_owned = int(n_pruned), int(n_owned)
        n_pairs = n_owned * int(dead.shape[1])

        _MV_PRUNE["pairs"] += n_pairs
        _MV_PRUNE["pruned"] += n_pruned

        # Aggregate across members when the caller provides a slice-level tally.
        if tally is None:
            mv_state.note_pruned(n_pruned, n_pairs)
        else:
            tally[0] += n_pruned
            tally[1] += n_pairs
    finally:
        if timing:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            _MV_PRUNE["sec"] += time.perf_counter() - t0

    # `upper` is produced only for audit-selected slices.
    if upper is not None:
        _mv_audit_slice(sl, Q, metric, dead, thr_all, upper, scores)

    return scores

def _mv_audit_slice(sl, Q, metric, dead, thr_all, upper, scores) -> None:
    """Audit pruning decisions against the unpruned scorer.

    Failure to obtain exact scores is logged and skipped because auditing is
    optional. A detected audit violation still propagates.
    """
    try:
        exact = sl.score(Q, metric)
    except Exception as exc:  # noqa: BLE001
        if twopass.is_oom(exc):
            logger.warning(
                "multivector prune audit could not allocate the exact MaxSim "
                "for a %d x %d slice; that slice is not graded",
                int(dead.shape[0]), int(dead.shape[1]),
            )
        else:
            logger.error(
                "multivector prune audit could not score a %d x %d slice "
                "(%r); that slice is not graded",
                int(dead.shape[0]), int(dead.shape[1]), exc,
            )
        return

    try:
        mv_fp16.audit_decisions(
            exact, dead, thr_all, upper=upper, scores=scores
        )
    finally:
        del exact

# Process-wide tally of what the prune did. `run_compute` resets it at the start
# of every run; the end-of-run summary log (`_log_mv_prune_summary`) and the
# manifest's `kernels.multivector_prune` block (`_mv_prune_usage`) both read
# it, as do tests and benchmark harnesses.
_MV_PRUNE = {"pairs": 0, "pruned": 0, "calls": 0, "declined": 0, "sec": 0.0}


def mv_prune_counters() -> dict:
    """A copy of the multivector prune's run counters, for per-file logging."""
    return dict(_MV_PRUNE)


def _log_mv_prune_summary() -> None:
    """Log end-of-run multivector prune and audit statistics."""
    if _MV_PRUNE["calls"]:
        pairs = max(_MV_PRUNE["pairs"], 1)
        logger.info(
            "mv-prune calls=%d declined=%d pruned=%.4f (%d/%d pairs)%s",
            _MV_PRUNE["calls"], _MV_PRUNE["declined"],
            _MV_PRUNE["pruned"] / pairs, _MV_PRUNE["pruned"],
            _MV_PRUNE["pairs"],
            f" prune_s={_MV_PRUNE['sec']:.1f}" if _MV_PRUNE["sec"] else "")

    g = mv_fp16.gate_stats()
    if g["closed"]:
        total = g["closed"] + g["open"]
        logger.info(
            "mv-prune gate: off for %d of %d (slice, search) passes (%.1f%%), "
            "engaged %d "
            "time(s), disengaged %d — lower "
            "params.multivector_min_prune_rate if the achieved rate was "
            "profitable",
            g["closed"], total, 100.0 * g["closed"] / max(total, 1),
            g["latched"], g["unlatched"])

    a = mv_fp16.audit_stats()
    if not a["graded_slices"]:
        if a["offered"]:
            logger.warning(
                "mv-prune audit was requested but graded 0 of %d offered "
                "slices; this run is NOT audited.",
                a["offered"])
        return

    logger.info(
        "mv-prune AUDIT slices=%d/%d offered decisions=%d bounds=%d scores=%d "
        "| correct_prune=%d correct_live=%d wasted_live=%d "
        "false_prune=%d bound_violations=%d score_mismatch=%d min_headroom=%s",
        a["graded_slices"], a["offered"], a["graded_pairs"],
        a["graded_bounds"], a["graded_scores"], a["correct_prune"],
        a["correct_live"], a["wasted_live"], a["false_prune"],
        a["bound_violations"], a["score_mismatch"],
        "n/a" if a["min_headroom"] is None else f"{a['min_headroom']:.3e}")

    if a["graded_slices"] < a["offered"]:
        logger.warning(
            "mv-prune audit graded only %d of %d offered slices; the rest "
            "are NOT verified",
            a["graded_slices"], a["offered"])

    if a["false_prune"] or a["bound_violations"] or a["score_mismatch"]:
        logger.error("mv-prune AUDIT FAILED: %s", a["disabled"])


def _mv_prune_usage(policy: str, mv_prune, inherited_disable=None) -> dict:
    """The multivector prune's run statistics, for `kernels.multivector_prune`.
    """
    calls, declined = _MV_PRUNE["calls"], _MV_PRUNE["declined"]
    pairs, pruned = _MV_PRUNE["pairs"], _MV_PRUNE["pruned"]
    failed = mv_prune._failed if mv_prune is not None else {}
    timing = bool(os.environ.get("NOVA_BF_PRUNE_TIMING"))
    # The audit can only grade a prune that exists (policy `fp16`).
    rate = mv_fp16.audit_rate() if mv_prune is not None else 0
    usage = {
        "policy": policy,
        "permitted": policy == "fp16" and not os.environ.get("NOVA_BF_NO_PRUNE"),
        # Slice-member passes that actually pruned (gate open, not declined).
        "launches": calls - declined,
        # Certification refusals by (dim, device); `None` when none refused.
        # A refusal because TF32 matmuls are enabled is reported here too.
        # Other declines (e.g. no fused kernel off CUDA) are only in `declined`.
        "uncertified": (
            "; ".join(f"dim={d} on {dev}: {r}" for (d, dev), r in failed.items())
            or None
        ),
        # A failed audit disables the prune for the rest of the PROCESS. This
        # run's own failure and one inherited from an earlier run in the same
        # process are reported apart: an inherited one leaves this run's audit
        # counters at zero while every call declines, and reading it as this
        # run's failure would blame data the audit never graded.
        "disabled_by_audit": mv_fp16.audit_stats()["disabled"],
        "disabled_by_earlier_audit": inherited_disable,
        "calls": calls,
        "declined": declined,
        # (owned query, document) pairs the pass scored, and those it pruned.
        "pairs": pairs,
        "pruned": pruned,
        "pruned_fraction": round(pruned / pairs, 6) if pairs else None,
        "gate": mv_fp16.gate_stats(),
        "timing_syncs": timing,
    }
    if timing:
        usage["seconds"] = round(_MV_PRUNE["sec"], 3)
    usage["audit"] = (
        {"enabled": True, "rate": rate, **mv_fp16.audit_stats()}
        if rate else {"enabled": False}
    )
    return usage

# (vector_type, metrics, two-pass score keys) combinations already logged this
# run; see `_note_share_gram`.
_SHARE_GRAM_LOGGED: set = set()


def _tp_all_engage(tp_groups) -> bool:
    """Decide whether shared-Gram searches should use two-pass scoring.

    Each group must qualify individually, and their combined work must
    meet the threshold. Two-pass scores each group's live rows separately,
    while one-pass shares a single GEMM across all groups.
    """
    thresh = twopass.threshold()
    force = twopass.force_engage()
    total = 0.0
    for g in tp_groups.values():
        hint = _TP_LIVE_HINT.get(_tp_hint_key(g))
        if hint is None and force:
            hint = 0.0
        if hint is None or hint > thresh:
            return False
        total += hint
    return total <= thresh


def _note_share_gram(specs, member_idxs, tp_groups, gram_refusal=None) -> None:
    """Record and log how multi-metric dense searches are scored.

    One-pass searches share a Gram matrix, while eligible two-pass groups
    prune and score independently. Both produce near-identical results.
    Record the approach in the manifest's twopass counters.
    """
    st = twopass._STATS
    st["groups_shared_gram"] += 1
    if tp_groups:
        st["groups_shared_gram_twopass"] += 1
    if gram_refusal:
        st["groups_shared_gram_kept"] += 1
    vts = tuple(sorted({str(getattr(specs[m], "vector_type", "")) for m in member_idxs}))
    metrics = tuple(sorted({specs[m].metric for m in member_idxs}))
    tp_keys = tuple(sorted(tp_groups))
    sig = (vts, metrics, tp_keys, gram_refusal)
    if sig in _SHARE_GRAM_LOGGED:
        return
    _SHARE_GRAM_LOGGED.add(sig)
    logger.info(
        "dense %s: metrics %s share one raw Gram for one-pass scoring; "
        "two-pass pruning %s.",
        "/".join(vts) or "vectors", list(metrics),
        ("ELIGIBLE for score group(s) " + ", ".join(
            f"{mt}{' (scaled)' if sc else ''}" for mt, sc in tp_keys)
         + " (each with its own pass one; it never reads the shared Gram)")
        if tp_keys else (
            f"kept off: {gram_refusal} must be scored from the full shared "
            f"Gram on every slice, and the other groups derive from it for one "
            f"divide, so pruning them would only add work"
            if gram_refusal else "not eligible for any of them"),
    )


def _process_batch_group(
    batch, member_idxs: list[int], specs: list[SearchSpec], spec_Q, spec_q_norms,
    spec_top_key, spec_top_enc, spec_thr,
    batch_size: int | None, gidx: int, device: str, orig_rows: np.ndarray | None, select,
    spec_qsel: list, spec_qrows: list, spec_cos_scale: list,
    encoded_row_ids: np.ndarray | None = None,
    ordinal_base: int = 0,
    ordinal_row_ids: np.ndarray | None = None,
    multivector_budget_elements: int | None = None,
    multivector_double_buffer: bool = False,
    two_pass: bool = True,
    mv_prune=None,
    spec_thr_ext: list | None = None,
    slice_filters=None,
    pq_mode: str | None = None,
    group_config: "_GroupConfig | None" = None,
    defer: bool = False,
):
    """Process one vector-type batch, sharing work across search members.

    Slices are transferred/scored once where possible and folded into each
    member's top-K state. Returns processing-loop wall time.

    Member row/column selection comes from one of two sources:
    `slice_filters(rows, true_rows, n_cols)` builds a `_SliceFilters` per slice
    before scoring (the filtered path, `_process_shared_batch`), whose `select`
    is used; otherwise the plain `select(m, rows, true_rows, cache)` callable,
    which returns no per-query cell masks. `pq_mode` is the run's per-query
    mask path (`pq_mask.mode`), required with `slice_filters`.

    `group_config` is set for a group compacted by the file-level skip
    (`_compact_group`): the shared-Gram decision and the two-pass groups are
    then those of the full group, so a compacted call only takes paths the
    full group takes (and the setup phase planned).

    `defer` (dense batches only): set the group up but score nothing, and
    return a `_DeferredGroup` whose slices `_drive_dense_groups` feeds, so
    two groups over the same corpus rows score each device slice in turn
    (None when the batch has no rows).
    """
    if (select is None) == (slice_filters is None):
        raise ValueError("pass exactly one of `select` and `slice_filters`")
    if slice_filters is not None and pq_mode not in pq_mask.MODES:
        raise ValueError(f"`slice_filters` needs a per-query mask path, got {pq_mode!r}")
    import torch

    n_rows = batch.n_rows
    if n_rows == 0:
        return None if defer else 0.0
    if defer and not isinstance(batch, DenseCorpusBatch):
        raise ValueError("only a dense batch group can be deferred")
    t0 = time.perf_counter()
    # Capped at the file's rows: a file smaller than the batch is then ONE
    # full-width slice (same ranges either way), so it still qualifies for
    # two-pass, exactly as it did under whole-file slices.
    step = min(batch_size, n_rows) if batch_size else n_rows
    max_doc_tokens = None
    if isinstance(batch, MultiVectorCorpusBatch) and multivector_budget_elements is not None:
        # Size document slices against the largest query-token block.
        max_query_tokens = max(
            1, max(spec_Q[m].max_block_tokens for m in member_idxs)
        )
        max_doc_tokens = _mv_max_doc_tokens(multivector_budget_elements, max_query_tokens)
    if isinstance(batch, MultiVectorCorpusBatch):
        ranges = _ragged_batch_ranges(batch.doc_offsets, step, max_doc_tokens)
    else:
        ranges = [(r0, min(r0 + step, n_rows)) for r0 in range(0, n_rows, step)]

    # Cache only score matrices shared by multiple members.
    score_share_count = Counter(
        (specs[m].metric, spec_cos_scale[m] is not None) for m in member_idxs
    )

    # Multiple dense metrics share one raw Gram matrix for their ONE-pass
    # scoring. This does not refuse the two-pass: an eligible score group
    # prunes with its own pass one and never reads the shared Gram (see
    # `_twopass_groups`, `_note_share_gram`).
    if isinstance(batch, DenseCorpusBatch):
        batch.share_gram = (len({specs[m].metric for m in member_idxs}) > 1
                            if group_config is None else group_config.share_gram)

    # Which members READ each score matrix.
    score_groups = _score_groups(member_idxs, specs, spec_cos_scale)

    # Per-query filters mask excluded scores to -inf. Fused corpus normalization
    # can turn these into NaN for non-finite norms, so affected groups fall back
    # to unfused scoring on those slices.
    masked_score_keys = {
        (specs[m].metric, spec_cos_scale[m] is not None)
        for m in member_idxs if _is_per_query(specs[m].filter)
    }
    # Determine whether corpus norms are guaranteed finite without checking them.
    # FP16 inputs are checked at read time and their squared sums cannot overflow
    # in FP32. This allows the filled path to fuse the norm divide while preserving
    # masked scores as -inf. The packed path masks after division and needs no
    # check. The plain select path always checks each slice.
    cn_batch_finite = (
        pq_mode is not None and isinstance(batch, DenseCorpusBatch)
        and batch.arr.dtype == np.float16)

    # Buffer slice top-Ks so they can be merged in larger batches.
    pending: dict[int, list[tuple]] = {m: [] for m in member_idxs}
    pending_cols: dict[int, int] = {m: 0 for m in member_idxs}

    # Decide pruning once per batch group so pruned parts are never flushed
    # through an unpruned path. A stale threshold only prunes less, never wrongly.
    prune = not os.environ.get("NOVA_BF_NO_PRUNE")

    # Determine which shared dense score matrices can use two-pass scoring.
    tp_groups = _twopass_groups(
        batch, score_groups, specs, spec_Q, spec_q_norms, spec_qsel, device, prune,
        two_pass=two_pass,
    )
    # Use two-pass with a shared Gram only if every score group qualifies.
    # Otherwise, one-pass groups already require the full Gram, so pruning
    # the others would add work without avoiding that computation.
    share_gram = bool(getattr(batch, "share_gram", False))
    if group_config is None:
        gram_refusal = _share_gram_refusal(share_gram, tp_groups, score_groups)
        if gram_refusal is not None:
            tp_groups = {}
    else:
        gram_refusal = group_config.gram_refusal
        tp_groups = {k: g for k, g in tp_groups.items() if k in group_config.tp_keys}
        group_config.mark_hints(tp_groups, spec_qsel)

    # Block-max sub-block skipping in the sparse posting kernel.
    skip_readers = _sparse_skip_readers(batch, member_idxs, specs, spec_qsel,
                                        spec_cos_scale, prune, spec_Q, spec_thr)
    skip_set = frozenset(skip_readers or ())
    from nova_bf import sparse_block_skip as _sbs

    twopass._STATS["groups_seen"] += 1
    if not tp_groups:
        twopass._STATS["groups_refused"] += 1
    if share_gram:
        _note_share_gram(specs, member_idxs, tp_groups, gram_refusal)
    
    # Probe one ordinary slice to seed two-pass profitability.
    tp_probe = [bool(tp_groups)]

    # Mutable gate for the once-per-batch live-fraction probe; probing requires a sync.
    mv_probe = [mv_prune is not None]

    def _thr(m: int):
        """Effective pruning threshold for member `m`: the running state's own
        threshold raised to any external (cross-worker) threshold. Read-only;
        the state's threshold is what `_merge_topk` updates in place."""
        t = spec_thr[m]
        if spec_thr_ext is None or spec_thr_ext[m] is None:
            return t
        return torch.maximum(t, spec_thr_ext[m])

    class _ThrView:
        """`spec_thr`-shaped read-only view returning effective thresholds, so
        the two-pass gate computes the max only for the members it touches."""
        __slots__ = ("_f",)

        def __init__(self, f):
            self._f = f

        def __getitem__(self, m):
            return self._f(m)

    def _flush_pending(m: int) -> None:
        if not pending[m]:
            return
        parts = pending[m]
        pending[m] = []
        pending_cols[m] = 0
        spec_top_key[m], spec_top_enc[m] = _merge_topk(
            spec_top_key[m], spec_top_enc[m], parts, specs[m].k,
            thr=spec_thr[m] if prune else None,
        )

    def _flush_all_pending() -> None:
        for m in member_idxs:
            _flush_pending(m)

    def process_slice(r0: int, r1: int, sl, launched=None) -> None:
        """Score and fold a slice, making all threshold-dependent decisions.

        `launched` holds this slice's speculative pass-one work. Any unused
        launches are discarded before returning.
        """
        try:
            _process_slice(r0, r1, sl, launched)
        finally:
            if launched:
                # On failure, release GPU resources without booking counters.
                # Cleanup errors are logged without masking the original.
                _tp_discard_all_quietly(launched)

    def launch_pass_one(sl):
        """Phase A of a pipelined slice (see `_twopass_launch`)."""
        if not tp_groups or (share_gram and not _tp_all_engage(tp_groups)):
            return None
        with profiling.slice_mark("bf_pass_one_launch"):
            return _twopass_launch(tp_groups, sl, device, step)

    def _process_slice(r0: int, r1: int, sl, launched) -> None:
        if orig_rows is None:
            # No CPU round-trip: build the row-index tensor directly on
            # device
            rows = torch.arange(r0, r0 + sl.n_rows, dtype=torch.int64, device=device)
            true_rows = slice(r0, r0 + sl.n_rows)
        else:
            true_rows = orig_rows[r0 : r0 + sl.n_rows]
            n_sl = len(true_rows)
            if n_sl and int(true_rows[-1]) - int(true_rows[0]) == n_sl - 1:
                # Replace contiguous orig_rows with a slice to enable faster on-device
                # mask unpacking, preserving semantics.
                a = int(true_rows[0])
                true_rows = slice(a, a + n_sl)
                rows = torch.arange(a, a + n_sl, dtype=torch.int64, device=device)
            else:
                rows = torch.from_numpy(true_rows).to(device, non_blocking=True)
        # `rows` is a counter from some start exactly when `true_rows` is a slice.
        rows_ascending = isinstance(true_rows, slice)

        if encoded_row_ids is None:
            encoded_rows = gidx * MAX_ROWS_PER_FILE + rows
        else:
            encoded_rows = torch.from_numpy(encoded_row_ids[r0 : r0 + sl.n_rows]).to(device, non_blocking=True)

        # Tie-break ordinals for these rows (see `nova_bf.tiebreak`).
        if ordinal_row_ids is None:
            ordinals = ordinal_base + rows
        else:
            ordinals = torch.from_numpy(
                ordinal_row_ids[r0 : r0 + sl.n_rows].astype(np.int64, copy=False)
            ).to(device, non_blocking=True)

        # This slice's filter state, built before two-pass decisions and exact
        # scoring (pipelined pass one is already in flight) so liveness can
        # inform them; it builds masks only on request.
        sf = (None if slice_filters is None
              else slice_filters(rows, true_rows, sl.n_rows))
        # Mask path for this slice, matching `slice_filters`.
        # Packed permanently falls back to nosync if masked top-K fails.
        # None if no per-query masks are used.
        pq_slice = pq_mask.effective(pq_mode) if sf is not None else None

        if skip_readers and isinstance(sl, SparseBatchSlice):
            # Skip against the EFFECTIVE thresholds `_thr(m)`: the own state's
            # raised to any cross-worker (exchanged) one, the same bound the
            # top-k prune below uses. A stale threshold is safe (both only
            # rise). A cell dies only if its proven upper bound is strictly
            # below max(own, external): below its own state it could never
            # enter this rank's top-k; below the external key it is below
            # the applied threshold the partial records (`spec_thr_ext` only
            # rises), so it cannot be a global winner and the merge's
            # exchange check covers it. Partials may therefore hold fewer
            # sub-threshold entries than with skipping off (untrimmed
            # partials, and rows `_trim_mask` keeps whole for NaN/+inf);
            # the merged output is unchanged. Build tables only once some
            # reader has folded k rows or holds an external threshold
            # (before that every threshold is still the sentinel).
            has_ext = (spec_thr_ext is not None
                       and any(spec_thr_ext[m] is not None for m in skip_readers))
            if has_ext or any(_sbs.rows_seen(m) >= specs[m].k for m in skip_readers):
                sl.skip_thr = _skip_threshold(
                    skip_readers, _ThrView(_thr), spec_qsel,
                    int(spec_Q[skip_readers[0]].shape[0]), device)
            else:
                _sbs.decline("state cannot be full yet")

        score_cache: dict[tuple, object] = {}
        # keyed by whatever the plain `select` memoizes on; unused with `sf`
        cache: dict[object, object] | None = {} if sf is None else None
        rank_cache: dict[int, tuple] = {}
        if rows_ascending and ordinal_row_ids is None:
            # ordinals = a constant + consecutive rows: strictly ascending
            _seed_ascending_rank(rank_cache, ordinals)
        subset_cache: dict[int, tuple] = {}

        tp_plan = {}
        # Two-pass runs only on full-width slices to avoid verifying tail shapes.
        if (tp_groups and sl.n_rows == step and share_gram
                and not _tp_all_engage(tp_groups)):
            # Shared Gram, all or nothing per slice: a group going plain
            # builds the full Gram, from which the others derive for one
            # divide, so no group two-passes this slice (and it is probed).
            twopass._STATS["slices_plain"] += len(tp_groups)
        elif tp_groups and sl.n_rows == step:
            unfiltered = {m for m in range(len(specs))
                          if _is_unfiltered(specs[m].filter)}
            with profiling.slice_mark("bf_twopass_decide"):
                tp_plan = _twopass_prepare(
                    tp_groups, sl, _ThrView(_thr), spec_qsel, device,
                    audit_members=unfiltered, launched=launched,
                )
            if not twopass.enabled():
                tp_groups.clear()
        # Launches no decision used: groups an early return skipped, or a
        # two-pass disabled since they were issued. Booked, then released.
        _tp_discard_all(launched)
        # Probe the groups this slice scored in ONE pass (per group: a group
        # whose sibling engaged must still have its hint re-measured, or it
        # stays frozen in one pass for the rest of the run).
        probe = tp_probe[0] and len(tp_plan) < len(tp_groups)
        probe_live: dict[tuple, list] = {}
        # One prune-rate measurement per SLICE, summed over its members.
        mv_tally = [0, 0]
        # Whether every corpus norm of this slice is finite; read once, and
        # only when a masked group would otherwise take the fused cnorm path.
        cn_finite: list = [None]
        # Per filter mask object: whether any query has an allowed cell.
        has_cell: dict = {}

        def _has_cell(cm) -> bool:
            """Whether any cell of this filter mask is allowed; false for a
            member folded as all `-inf` (see `_process_shared_batch`). Reads
            a device value, so it is asked only on probe slices."""
            got = has_cell.get(id(cm))
            if got is None or got[0] is not cm:
                if isinstance(cm, pq_mask.CellBits):
                    v = bool(cm.unpack().any())
                else:
                    v = not bool(cm.mask.all())
                got = has_cell[id(cm)] = (cm, v)
            return got[1]

        def _cn_finite() -> bool:
            if cn_finite[0] is None:
                cn_finite[0] = (cn_batch_finite
                                or bool(torch.isfinite(sl.col_norms()).all()))
            return cn_finite[0]

        for m in member_idxs:
            s = specs[m]
            # Query scaling changes score semantics, so it is part of the key.
            scale_in_packer = spec_cos_scale[m] is not None
            score_key = (s.metric, scale_in_packer)
            plan = tp_plan.get(score_key)
            # Defer cosine's corpus-norm divide to the packer? Every gate here
            # is load bearing:
            #   metric      - only cosine has a corpus-norm divide to defer.
            #   plan None   - the two-pass hands over an already-built compact
            #                 score matrix; its rows did not come through this
            #                 `_scores` call, so the divide is already applied.
            #   share_gram  - that path caches one raw Gram across metrics and
            #                 normalises per metric (see `score`).
            #   scale_in_p. - the corpus divide must precede the query divide;
            #                 deferring only one of them reverses the order.
            #   dense slice - `sl` is polymorphic over dense/sparse/multivector
            #                 slices and only the dense one has a corpus-norm
            #                 divide to defer, so only it accepts the keyword.
            fuse_cn = (
                fuse_cnorm()
                and isinstance(sl, DenseBatchSlice)
                and s.metric == "cosine"
                and plan is None
                and scale_in_packer
                and not getattr(sl, "share_gram", False)
                # masked cells: divide BEFORE masking when a norm is
                # non-finite, so an excluded cell stays -inf (not NaN). The
                # unfused path gives the same bits for every finite column.
                # The packed path needs no check, see `cn_batch_finite`.
                and (score_key not in masked_score_keys or pq_slice == "packed"
                     or _cn_finite())
            )
            scores = None
            if plan is None:
                # Pruned scores are member-specific (they depend on this
                # member's running threshold), so they bypass `score_cache`.
                scores = _mv_pruned_scores(
                    sl, spec_Q[m], s.metric, mv_prune if prune else None,
                    _thr(m), spec_qsel[m], tally=mv_tally,
                )
            if plan is None and scores is None:
                scores = score_cache.get(score_key)
                if scores is None:
                    scores = sl.score(
                        spec_Q[m], s.metric, spec_q_norms[m],
                        scale_in_packer=scale_in_packer,
                        **({"cnorm_in_packer": True} if fuse_cn else {}),
                    )
                    if score_share_count[score_key] > 1:
                        score_cache[score_key] = scores
                # The prune declined or is gated off, so this slice was scored
                # the ordinary way — and its scores say exactly how much the
                # prune WOULD have removed. Learning from them is what lets a
                # disengaged gate re-engage without paying for a speculative
                # pass one, the same trade the dense two-pass makes when it
                # seeds `_TP_LIVE_HINT` from one-pass scoring.
                if (mv_probe[0] and mv_prune is not None and prune
                        and scores is not None):
                    if _mv_note_unpruned_rate(mv_prune, scores, spec_Q[m],
                                              _thr(m), spec_qsel[m]):
                        mv_probe[0] = False

            sel_rows, sel_cols, cell_mask = (
                sf.select(m) if sf is not None
                else select(m, rows, true_rows, cache))
            if sel_rows is None:
                continue
            
            # An unfiltered skip reader whose `rows` subset covers the whole
            # raw matrix reads it unselected (same rows), so the mask-aware
            # top-k below stays available. A filtered reader keeps its
            # selector: the cell-mask conversion below keys on it.
            qsel = spec_qsel[m]
            if (m in skip_set and qsel is not None and _is_unfiltered(s.filter)
                    and _whole_selection(qsel, int(spec_Q[m].shape[0]))):
                qsel = None
            # Every skip reader reads the one raw matrix, so every one honours
            # the skip mask: only the mask-aware Triton top-k may read skipped
            # cells; every other read fills them with -inf first.
            lmask = None
            smask = getattr(sl, "skip_mask", None) if m in skip_set else None
            if smask is not None and smask.elided:
                if (prune and plan is None and scores is not None
                        and sel_cols is None and qsel is None and cell_mask is None
                        and spec_cos_scale[m] is None and not fuse_cn
                        and scores.shape[1] > s.k):
                    lmask = smask
                else:
                    smask.materialize()
            if plan is None:
                sel_scores = scores if sel_cols is None else scores[:, sel_cols]
                if qsel is not None:
                    sel_scores = sel_scores[qsel]
                dst = None
                full_height = sel_scores.shape[0]
                thr_m = _thr(m)
                cos_scale = spec_cos_scale[m]
            else:
                # Two-pass: select this member's live rows from the compact score matrix.
                lo, hi = plan.span[m]
                full_height = plan.height[m]
                if hi <= lo:
                    # Every query row for this member was pruned by the bound.
                    _PRUNE_APPLIED["count"] += 1
                    _live_stats_add(
                        m,
                        torch.zeros(full_height, dtype=torch.uint8, device=device),
                        full_height,
                    )
                    continue
                dst = plan.dst[m]
                sub = plan.scores[lo:hi]
                sel_scores = sub if sel_cols is None else sub[:, sel_cols]
                thr_m = _thr(m).index_select(0, dst)
                cos_scale = (
                    None if spec_cos_scale[m] is None
                    else spec_cos_scale[m].index_select(0, dst)
                )
            # Per-column divisor for the fused path. MUST be subset by
            # `sel_cols` exactly as the score columns were, or the divisor no
            # longer lines up with the scores it divides.
            cscale = None
            if fuse_cn and plan is None:
                cn = sl.col_norms()
                cscale = (cn if sel_cols is None else cn[sel_cols]).contiguous()
                _FUSE_CNORM["applied"] += 1
            elif fuse_cnorm() and s.metric == "cosine":
                # Flag on but a gate refused -- record it so a perf run can tell
                # "no speedup" apart from "never ran".
                _FUSE_CNORM["skipped"] += 1

            sel_encoded = encoded_rows if sel_cols is None else encoded_rows[sel_cols]
            sel_ordinals = (ordinals if sel_cols is None
                            else _subset_for(subset_cache, ordinals, sel_cols))
            bits = None
            if isinstance(cell_mask, pq_mask.CellBits):
                # Packed path: the top-K reads the bits, no masked copy.
                bits = cell_mask
                if qsel is not None:
                    bits = bits.rows(spec_qrows[m])
                if dst is not None:
                    bits = bits.index_select(dst)
                if not sel_scores.is_contiguous():
                    # The top-K kernel reads contiguous rows; the other paths
                    # got that from the masked copy.
                    sel_scores = sel_scores.contiguous()
            elif isinstance(cell_mask, _Excluded):
                excl = cell_mask.mask
                if qsel is not None:
                    excl = excl[spec_qrows[m]]
                if dst is not None:
                    excl = excl.index_select(0, dst)
                # Fill in place only when no other reader can see this
                # matrix: a gather made for this member, or one-pass dense
                # scores not cached for a sibling, not a shared Gram, and not
                # read again by the two-pass probe below.
                private = plan is None and (
                    sel_cols is not None
                    or (qsel is not None and not isinstance(qsel, slice))
                    or (isinstance(sl, DenseBatchSlice)
                        and not getattr(sl, "share_gram", False)
                        and score_share_count[score_key] == 1
                        and not (probe and score_key in tp_groups)))
                if private:
                    sel_scores.masked_fill_(excl, float("-inf"))
                else:
                    sel_scores = sel_scores.masked_fill(excl, float("-inf"))
            elif cell_mask is not None:
                raise TypeError(
                    f"unexpected per-query cell mask {type(cell_mask).__name__}")

            # Append to the pending buffer; merge only once
            # >= k columns accumulate.
            if sel_scores.shape[1] > s.k:
                if prune:
                    _PRUNE_APPLIED["count"] += 1
                # Ranking depends only on the selected ordinal vector, so cache it.
                sel_rank = _rank_for(rank_cache, sel_ordinals)

                part_key, part_enc, live = pack_topk(
                    sel_scores, sel_ordinals, s.k, cos_scale,
                    thr=thr_m if prune else None,
                    encoded=sel_encoded, rank=sel_rank,
                    **({"cscale": cscale} if cscale is not None else {}),
                    **({"lmask": lmask} if lmask is not None else {}),
                    **({"bmask": bits} if bits is not None else {}))
            else:
                part_key = (pack(sel_scores, sel_ordinals, cos_scale, cscale)
                            if cscale is not None
                            else pack(sel_scores, sel_ordinals, cos_scale))
                if bits is not None:
                    part_key = pq_mask.mask_keys(part_key, bits.unpack(), sel_ordinals,
                                                 cos_scale)
                part_enc = sel_encoded
                # Narrow slices apply the same prune rule after packing.
                if prune:
                    _PRUNE_APPLIED["count"] += 1
                live = live_rows(part_key, thr_m) if prune else None
            if dst is not None:
                # Restore the member's full query height before folding.
                part_key, part_enc, live = _tp_scatter_part(
                    part_key, part_enc, live, dst, full_height)
            if live is not None:
                _live_stats_add(m, live, live.shape[0])
                # A member whose every cell is excluded is folded (as -inf)
                # but left out of the probe, as if the slice were skipped:
                # its rows would otherwise feed the two-pass hint, which
                # decides which slices two-pass and so the output bits.
                if (probe and score_key in tp_groups and score_key not in tp_plan
                        and (cell_mask is None or _has_cell(cell_mask))):
                    if twopass.tiles_mode():
                        # Tiles mode hints a TILE-pair fraction, so the probe
                        # measures one, from this member's unfiltered scores.
                        live_m = _tp_probe_tiles(
                            scores, qsel, _thr(m),
                            spec_cos_scale[m],
                            sl.col_norms() if fuse_cn else None,
                            twopass.default_tile_width(device))
                    else:
                        live_m = live
                    probe_live.setdefault(score_key, []).append((m, live_m))
            pending[m].append((part_key, part_enc, live))
            pending_cols[m] += part_key.shape[1]
            if pending_cols[m] >= s.k:
                _flush_pending(m)

        for m in skip_readers or ():
            _sbs.add_rows(m, sl.n_rows)

        if mv_prune is not None and mv_tally[1]:
            mv_prune.note_pruned(mv_tally[0], mv_tally[1])

        if probe and probe_live:
            # Seed profitability from the union of live score-matrix rows. Filtering
            # may underestimate liveness, causing at most one wasted two-pass attempt;
            # _twopass_prepare then replaces it with its bound-based measurement.
            for key, lives in probe_live.items():
                g = tp_groups.get(key)
                if g is None:
                    continue
                n_full = int(g["Q"].shape[0])
                if lives and lives[0][1].ndim == 2:
                    # Tiles mode: (rows, n_tiles) per member, unioned the same way.
                    n_tiles = int(lives[0][1].shape[1])
                    union = torch.zeros((n_full, n_tiles), dtype=torch.bool,
                                        device=device)
                    for mi, lv in lives:
                        qsel = spec_qsel[mi]
                        union[slice(None) if qsel is None else qsel] |= lv
                    _TP_LIVE_HINT[_tp_hint_key(g)] = (
                        int(union.sum(dtype=torch.int64).item())
                        / max(1, _tp_hint_rows(g, n_full) * n_tiles))
                    continue

                union = torch.zeros(n_full, dtype=torch.bool, device=device)
                for mi, lv in lives:
                    qsel = spec_qsel[mi]
                    flat = lv.reshape(-1).bool()
                    if qsel is None:
                        union |= flat
                    else:
                        union[qsel] |= flat
                _TP_LIVE_HINT[_tp_hint_key(g)] = (
                    int(union.sum(dtype=torch.int64).item())
                    / max(1, _tp_hint_rows(g, n_full)))
            tp_probe[0] = False

    if defer:
        return _DeferredGroup(
            batch=batch, ranges=ranges,
            pipeline=bool(tp_groups) and twopass.pipeline_pass_one(),
            launch_pass_one=launch_pass_one, process_slice=process_slice,
            flush=_flush_all_pending, t0=t0)

    use_double_buffer = (
        multivector_double_buffer
        and isinstance(batch, MultiVectorCorpusBatch)
        and str(device).startswith("cuda")
        and len(ranges) > 1
    )

    # Whole-batch device residency (synchronous path only): when the batch's
    # token matrix comfortably fits in free CUDA memory, transfer it ONCE and
    # score every slice as a device-side view — per-slice H2D and allocation
    # overhead disappear. Slicing `flat_gpu` by token range is a zero-copy
    # contiguous view; the rebased offsets are a tiny on-device subtraction
    # (no host sync). Deliberately NOT taken when double buffering was
    # requested: the resident upload is one big serial copy, while double
    # buffering exists precisely to hide per-slice H2D behind compute — a
    # compute-bound run with `multivector_double_buffer: true` must never get
    # slower by having its overlap silently replaced with an upfront copy.
    if (
        not use_double_buffer
        and isinstance(batch, MultiVectorCorpusBatch)
        and str(device).startswith("cuda")
        and batch.flat_tokens.shape[0] > 0
        and len(ranges) > 1
    ):
        free_mem, _ = torch.cuda.mem_get_info(torch.device(device))
        # mem_get_info reports torch's cached-but-unallocated pool as used, so
        # a warm process would under-report free memory and stop taking this
        # path after its first few large batches — count that reclaimable
        # cache back in (the allocator returns it under pressure).
        free_mem += torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        need = int(batch.flat_tokens.nbytes) + int(batch.doc_offsets.nbytes)
        if need <= _MV_RESIDENT_FREE_FRACTION * free_mem:
            # Distinct marker names per path: each measures a different span, so
            # one shared name would compare unlike things. These two also fire
            # only when this path is taken, which turns on free device memory at
            # this instant -- so which markers a trace contains is a property of
            # the run, not of the config.
            with profiling.slice_mark("bf_resident_upload"):
                flat_gpu = torch.from_numpy(batch.flat_tokens).to(device)
                off_gpu = torch.from_numpy(
                    np.ascontiguousarray(batch.doc_offsets, dtype=np.int64)
                ).to(device)
            for r0, r1 in ranges:
                with profiling.slice_mark("bf_resident_slice"):
                    tk0, tk1 = int(batch.doc_offsets[r0]), int(batch.doc_offsets[r1])
                    sl = MultiVectorBatchSlice(
                        flat_gpu[tk0:tk1], off_gpu[r0 : r1 + 1] - off_gpu[r0]
                    )
                    process_slice(r0, r1, sl)
            _flush_all_pending()
            return time.perf_counter() - t0

    # Pipeline pass one only for eligible dense two-pass groups.
    # Keep launches within each file to preserve threshold exchange and state.
    pipeline = (bool(tp_groups) and isinstance(batch, DenseCorpusBatch)
                and twopass.pipeline_pass_one())

    dense_transfer_mode = _dense_transfer_mode()
    use_dense_prefetch = (
        dense_transfer_mode == 2
        and isinstance(batch, DenseCorpusBatch)
        and str(device).startswith("cuda")
        and len(ranges) > 1
    )
    if use_dense_prefetch:
        batch.configure_transfer(dense_transfer_mode)

        if pipeline:
            _run_dense_prefetch_pipelined(batch, ranges, device,
                                          launch_pass_one, process_slice)
        else:
            _run_dense_prefetch(batch, ranges, device, process_slice)
        _flush_all_pending()
        return time.perf_counter() - t0

    if pipeline:
        _run_dense_pipelined(batch, ranges, device, launch_pass_one,
                             process_slice)
        _flush_all_pending()
        return time.perf_counter() - t0

    if not use_double_buffer:
        for r0, r1 in ranges:
            with profiling.slice_mark("bf_slice"):
                with profiling.slice_mark("bf_transfer"):
                    sl = batch.transfer(r0, r1, device)
                process_slice(r0, r1, sl)
        _flush_all_pending()
        return time.perf_counter() - t0

    transfer_stream = torch.cuda.Stream(device=torch.device(device))
    compute_stream = torch.cuda.current_stream(device=torch.device(device))

    # Pinned staging RING (two buffers, sized once for the largest slice) —
    # NOT a fresh pin_memory() per slice. Ragged slices make almost every
    # per-slice pinned allocation a unique size, and torch's pinned pool
    # caches freed blocks by size without returning them to the OS, so
    # per-slice pinning grew unswappable host memory by ~the size of every
    # slice ever staged (~one file's tokens per file scanned) — observed as
    # a host OOM on a 32 GB worker by its third 4.3 GB file. Two fixed
    # buffers bound pinned memory at 2x the largest slice for the whole run.
    stage_rows = max(r1 - r0 for r0, r1 in ranges)
    stage_tokens = max(
        int(batch.doc_offsets[r1] - batch.doc_offsets[r0]) for r0, r1 in ranges
    )
    stages = [
        (
            torch.empty(
                (stage_tokens, batch.flat_tokens.shape[1]),
                dtype=torch.float32,
                pin_memory=True,
            ),
            torch.empty(stage_rows + 1, dtype=torch.int64, pin_memory=True),
        )
        for _ in range(2)
    ]

    def prefetch(index: int, r0: int, r1: int):
        # Ring-reuse safety: stage[index % 2] was last used by slice
        # index - 2, and the backpressure below synchronized on slice
        # index - 2's COMPUTE event before this call — compute waits on its
        # H2D, so that H2D (the only reader of this buffer) has completed.
        flat_stage, off_stage = stages[index % 2]
        tk0, tk1 = int(batch.doc_offsets[r0]), int(batch.doc_offsets[r1])
        flat_host = flat_stage[: tk1 - tk0]
        off_host = off_stage[: r1 - r0 + 1]
        flat_host.copy_(torch.from_numpy(batch.flat_tokens[tk0:tk1]))
        off_host.copy_(
            torch.from_numpy(
                (batch.doc_offsets[r0 : r1 + 1] - tk0).astype(np.int64, copy=False)
            )
        )
        with torch.cuda.stream(transfer_stream):
            sl = MultiVectorBatchSlice(
                flat_host.to(device, non_blocking=True),
                off_host.to(device, non_blocking=True),
            )
            ready = torch.cuda.Event()
            ready.record(transfer_stream)
        return sl, ready

    # Backpressure: bound CPU run-ahead to the two slices double buffering
    # actually wants. Without this, the CPU races through the whole loop
    # enqueueing async work while each consumed slice's record_stream'd
    # buffers stay unreclaimable until the GPU reaches them — peak device
    # memory then grows with the CPU's lead (observed as a transient CUDA
    # OOM on a 24 GB A10G in a compute-bound run). Waiting on the
    # second-newest compute event is free when transfers are the bottleneck
    # (the event has already fired) and throttles exactly when compute is.
    inflight_compute: deque = deque()
    # `bf_prefetch`, not `bf_transfer`: a pinned copy plus a non_blocking
    # enqueue. The H2D wait itself lands in `bf_ring_slice` at `wait_event`, so
    # renaming these to match the other paths would read the ring's transfers as
    # near-free and bill their real cost to compute.
    with profiling.slice_mark("bf_prefetch"):
        sl, ready = prefetch(0, *ranges[0])
    for index, (r0, r1) in enumerate(ranges):
        with profiling.slice_mark("bf_ring_slice"):
            compute_stream.wait_event(ready)
            sl.record_stream(compute_stream)
            process_slice(r0, r1, sl)
        done = torch.cuda.Event()
        done.record(compute_stream)
        inflight_compute.append(done)
        if len(inflight_compute) > 1:
            with profiling.slice_mark("bf_backpressure"):
                t_w = time.perf_counter()
                inflight_compute.popleft().synchronize()
                _FEED_WAITS["sync_wait"] += time.perf_counter() - t_w
        if index + 1 < len(ranges):
            with profiling.slice_mark("bf_prefetch"):
                sl, ready = prefetch(index + 1, *ranges[index + 1])
    _flush_all_pending()
    return time.perf_counter() - t0


def _whole_selection(qsel, n: int | None) -> bool:
    """`qsel` selects every row of an `n`-row query axis, in order: `None`, or
    the slice `[0, n)` (what `_row_selector` makes of a `rows` subset that
    covers its whole vector_type matrix, e.g. a vector_type's only search)."""
    if qsel is None:
        return True
    return (n is not None and isinstance(qsel, slice)
            and qsel.step in (None, 1) and qsel.start in (None, 0)
            and qsel.stop is not None and int(qsel.stop) == n)


def _selection_len(qsel, n: int) -> int | None:
    """Rows `qsel` selects from an `n`-row query axis (None: all), or None if
    it is not a selector `_row_selector` makes (a unit-step slice inside the
    axis, or a 1-D int64 index tensor)."""
    if qsel is None:
        return n
    if isinstance(qsel, slice):
        if qsel.step not in (None, 1) or qsel.stop is None:
            return None
        start = 0 if qsel.start is None else int(qsel.start)
        stop = int(qsel.stop)
        return stop - start if 0 <= start <= stop <= n else None
    if (getattr(qsel, "ndim", None) == 1 and getattr(qsel, "dtype", None) is not None
            and str(qsel.dtype) == "torch.int64"):
        return int(qsel.numel())
    return None


def _sparse_skip_readers(batch, member_idxs, specs, spec_qsel, spec_cos_scale,
                         prune, spec_Q=None, spec_thr=None) -> list[int] | None:
    """Return searches whose thresholds can safely drive block-max skipping,
    or None if any search is incompatible.

    All searches share the same raw sparse scores. For each query row,
    use the lowest threshold among searches that read it, ensuring skipped
    cells cannot enter any search's top-k.

    Requires unscaled dot-product searches with pruning enabled.
    Filtered searches and query subsets are supported; other metrics
    disable skipping for the group.

    Record the decision in the manifest (`block_skip.gates`).
    """

    from nova_bf import sparse_block_skip as sp

    if sp.mode() == "off" or not isinstance(batch, SparseCorpusBatch):
        return None
    why = _sparse_skip_refusal(member_idxs, specs, spec_qsel, spec_cos_scale, prune,
                               spec_Q, spec_thr)
    if why is not None:
        sp.note_gate(why)
        return None
    sp.note_gate("enabled")
    return list(member_idxs)


def _sparse_skip_refusal(member_idxs, specs, spec_qsel, spec_cos_scale, prune,
                         spec_Q=None, spec_thr=None) -> str | None:
    """Why block-max skipping cannot drive these sparse searches, or None.
    Run-wide state only, so the setup phase asks the same question."""
    from nova_bf import sparse_block_skip as sp

    why = None
    if not prune:
        why = "pruning off"
    else:
        for m in member_idxs:
            if specs[m].metric != "dot":
                why = f"metric {specs[m].metric}"
            elif spec_cos_scale[m] is not None:
                why = "query scaling"
            elif spec_Q is None or spec_thr is None:
                # heights unknown: only an unselected reader is admitted
                if spec_qsel[m] is not None:
                    why = "query subset"
            else:
                n = int(spec_Q[m].shape[0])
                t = spec_thr[m]
                if not (getattr(t, "ndim", None) == 1
                        and _selection_len(spec_qsel[m], n) == int(t.shape[0])):
                    why = "threshold shape"
            if why is not None:
                break
        if why is None and not sp.active():
            why = "skipping disabled for the run"
    return why


def _skip_threshold(readers, spec_thr, spec_qsel, n_raw: int, device):
    """Return the lowest top-k threshold among searches selecting each query row.
    `spec_thr` is indexed by member: the caller passes the EFFECTIVE
    thresholds (own state raised to any exchanged one, `_ThrView(_thr)`).
    Rows with no readers use the sentinel to disable skipping.
    For a single reader covering all rows, use its threshold directly."""
    import torch

    if len(readers) == 1 and spec_qsel[readers[0]] is None:
        return spec_thr[readers[0]]
    if len(readers) == 1 and isinstance(spec_qsel[readers[0]], slice):
        # One reader over a slice of rows: its rows take its threshold, the
        # rest the sentinel. The same keys as the general path below, built
        # without the minimum and the sentinel tensor.
        if _whole_selection(spec_qsel[readers[0]], n_raw):
            return spec_thr[readers[0]]          # every row, in order
        comb = torch.full((n_raw,), SENTINEL_KEY, dtype=torch.int64, device=device)
        comb[spec_qsel[readers[0]]] = spec_thr[readers[0]]
        return comb
    big = torch.iinfo(torch.int64).max
    comb = torch.full((n_raw,), big, dtype=torch.int64, device=device)
    for m in readers:
        q, t = spec_qsel[m], spec_thr[m]
        if q is None:
            torch.minimum(comb, t, out=comb)
        elif isinstance(q, slice):
            comb[q] = torch.minimum(comb[q], t)
        else:
            comb.scatter_reduce_(0, q, t, reduce="amin")
    return torch.where(comb == big, sentinel_key((n_raw,), device), comb)


def _is_unfiltered(f: Filter | None) -> bool:
    """`None` is the common no-filter case; an explicit-but-empty `filter: {}`
    (`Filter(must=(), should=(), must_not=())`) is semantically the same —
    `evaluate()` keeps every row either way — so both must be treated
    identically wherever "does this spec have an active filter" decides
    `run_compute`'s `has_baseline` or `_process_shared_batch`'s per-member
    masking. `f.fields()` is empty iff every condition group is empty,
    without duplicating that check against `Filter`'s own fields."""
    return f is None or not f.fields()


def _is_per_query(f: Filter | None) -> bool:
    """Does `f` have any per-query condition (`match_from_query`/
    `range_from_query`/`match_text_from_query`) anywhere? A per-query
    filter has no single EXACT row-subset to offer a shared batch grid
    (different queries need different corpus rows from the same batch), so
    it no longer forces `run_compute`'s `has_baseline` by itself (see
    `_row_union_from_gpu_leaves`/`_union_keep` — Front B): it instead
    contributes a cheap, safe over-approximation to union-compaction like
    any other filter. Its FINE per-query masking still applies afterward —
    `_process_shared_batch`'s `select` masks it via `cell_mask` (a full
    `(n_queries, rows)` invalidation) rather than a column gather."""
    return f is not None and f.is_per_query()


# Batch-group key of the filtered dense searches when unfiltered dense
# searches share the run (see `_batch_group_keys`).
DENSE_FILTERED_GROUP = "dense_filtered"


def _batch_group_keys(specs) -> list[str]:
    """Group searches that share a query matrix, scoring pass, two-pass
    plan, and file-skip decision.

    Searches are grouped by vector type, with filtered and unfiltered dense
    searches separated when both are present. This preserves independent
    pruning, union compaction, and file skipping while sharing corpus reads,
    decoding, and filter evaluation.

    Runs with only one kind of dense search retain the "dense" group key.
    """
    dense = [s for s in specs if s.vector_type == "dense"]
    split = (any(_is_unfiltered(s.filter) for s in dense)
             and any(not _is_unfiltered(s.filter) for s in dense))
    return [DENSE_FILTERED_GROUP
            if split and s.vector_type == "dense" and not _is_unfiltered(s.filter)
            else s.vector_type
            for s in specs]


def _group_vt(key: str) -> str:
    """The vector type a batch group (`_batch_group_keys`) scores."""
    return "dense" if key == DENSE_FILTERED_GROUP else key


def _ordered_groups(spec_group: list[str], vts: list[str]) -> list[str]:
    """The distinct batch groups, in vector-type order (`vts`), a vector
    type's own key first."""
    return sorted(set(spec_group),
                  key=lambda g: (vts.index(_group_vt(g)), g != _group_vt(g)))


def _group_query_matrix(Q_np: np.ndarray, group_rows, vt_rows):
    """Select a group's query rows from the loaded vector-type matrix.

    group_rows specifies the file rows to keep (None means all rows).
    Values and ordering match loading the group's queries independently.
    """
    pos = _local_positions(group_rows, vt_rows)
    if pos is None:
        return Q_np
    return np.ascontiguousarray(Q_np[pos])


def _same_rows(a, b) -> bool:
    """Whether two row selections (sorted file rows, None = every row) pick
    the same rows."""
    if a is None or b is None:
        return a is None and b is None
    return len(a) == len(b) and bool(np.array_equal(a, b))


def _is_pq_struct(cond) -> bool:
    """A per-query structured (non-text) condition."""
    return cond.match_from_query is not None or cond.range_from_query is not None


def _is_mixed(f: Filter) -> bool:
    """Per-query text AND per-query structured conditions in one filter."""
    conds = f.all_conditions()
    return (any(c.match_text_from_query is not None for c in conds)
            and any(_is_pq_struct(c) for c in conds))


def _gpu_eligible(f: Filter | None) -> bool:
    """Check whether a per-query filter can be evaluated directly on the GPU.
    """
    if f is None or not _is_per_query(f):
        return False
    return not any(cond.match_text_from_query is not None for cond in f.all_conditions())


def _not_null_mask(vals: np.ndarray) -> np.ndarray:
    """Which entries of `vals` are non-null: `None` (object-dtype arrays) or
    `nan` (any float dtype) both mean "no restriction"/"never matches" —
    same convention `filters.py`'s per-query masks already use. A plain
    int64/bool array has no null representation at all, so every entry
    counts as non-null."""
    if vals.dtype == object:
        return np.array([v is not None and v == v for v in vals], dtype=bool)
    if vals.dtype.kind == "f":
        return ~np.isnan(vals)
    return np.ones(len(vals), dtype=bool)


def _is_null_scalar(v) -> bool:
    """One MatchAny list ELEMENT is null (`None`, or float `nan`) — same
    "no restriction" convention `_not_null_mask` applies to a whole array,
    used here to drop a null nested INSIDE a query's own list (as opposed
    to the list itself being `None`) before vocab-building — `np.unique`
    can't sort `None`/`nan` against a real value any more than it can for a
    whole column (see `_encode_against_vocab`)."""
    return v is None or (isinstance(v, float) and v != v)


def _encode_against_vocab(vocab: np.ndarray, vals: np.ndarray, lut=None) -> np.ndarray:
    """Map `vals` to positions in `vocab`, using -1 for null or missing values.
    `lut` may provide a prebuilt vocab lookup; otherwise one is built per call. 
    """
    not_null = _not_null_mask(vals)
    codes = np.full(len(vals), -1, dtype=np.int64)
    if not_null.any():
        codes[not_null] = _vocab_lookup(vocab, vals[not_null], lut)
    return codes


def _encode_strings_arrow(vocab: np.ndarray, col) -> np.ndarray | None:
    """Encode string columns against a vocabulary using Arrow.

    Returns int64 vocabulary indices (-1 for null or unknown values), or
    None if the inputs require the NumPy fallback. Arrow avoids Python
    object conversion and GIL contention between scan threads.

    Supports string and large_string columns with a unique string vocabulary.
    Matches strings exactly, including trailing NUL characters.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    if vocab is None:
        return None
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        return None
    if vocab.dtype.kind == "O":
        if not all(type(v) is str for v in vocab):
            return None
    elif vocab.dtype.kind != "U" and len(vocab):
        return None
    if len(vocab) == 0:
        return np.full(len(col), -1, dtype=np.int64)
    value_set = pa.array(vocab.tolist(), type=col.type)
    pos = pc.fill_null(pc.index_in(col, value_set=value_set), -1)
    return np.asarray(pos.to_numpy(), dtype=np.int64)


def _safe_extreme(vals: np.ndarray, kind: str) -> float | None:
    """`min`/`max` of `vals`, excluding null entries — `None` if every entry
    is null (nothing to extremize). Used by `_row_union_from_gpu_leaves` so
    one query's null per-query bound (which never matches for THAT query,
    see `_range_from_query_mask`) can't poison a plain `.min()`/`.max()`
    with `nan`."""
    not_null = _not_null_mask(vals)
    if not not_null.any():
        return None
    return float(vals[not_null].min() if kind == "min" else vals[not_null].max())


def _row_union_from_gpu_leaves(
    f: Filter, leaf_arrays: dict[FilterCondition, np.ndarray],
    query_filter_vals: dict[str, np.ndarray], n_rows: int, include_static: bool = True,
) -> np.ndarray | None:
    """`(rows,)` SAFE OVER-APPROXIMATION of "does at least one query want
    this row" for a per-query filter's structured conditions (GPU-eligible
    filters, and plans with `include_static=False`: their static rows are
    already in the plan and their static leaves are not in `leaf_arrays`)
    (Front B — see
    `run_compute`'s `has_baseline`/`vt_union_filters`), or `None` if `f.must`
    has no leaf at all to build one from (caller substitutes all-`True`: no
    tightening possible, but always correct).

    Built ONLY from `f.must`'s leaves — deliberately NEVER `should` or
    `must_not`: a `must` leaf is a NECESSARY condition for the row
    regardless of anything else in the filter, so whichever query actually
    wants a row necessarily satisfies THAT query's own version of every one
    of these leaves. That shared witness is what makes ANDing the per-leaf
    masks together valid: for any row some query `q` wants, `q` itself
    admits the row via EVERY per-query `must` leaf, so the row is in every
    leaf's "some query's own value admits this row" mask, hence in their
    intersection — provably a superset of the true "some query wants this
    row" set, however many `must` conditions there are (and strictly
    tighter than ORing the same masks, whenever there's more than one). A
    STATIC `must` leaf is a necessary condition too, and its exact
    `(rows,)` mask (already sitting in `leaf_arrays`, built by
    `_corpus_leaf_array` for `_gpu_cond_mask`) needs no over-approximating
    at all — it's ANDed in the same way, so a mixed filter like "my own
    tenant AND status=active" compacts down to only active rows instead of
    every row any tenant leaf admits. `should`/`must_not` don't have the
    necessary-condition property: a `should` branch's satisfaction doesn't
    require any ONE specific condition to hold (a row could be admitted
    via a totally different, possibly static, branch), and a `must_not`
    leaf's own predicate holding is what EXCLUDES a row, not what admits
    one — using either here could silently exclude a row some query
    genuinely wants, so a filter with no `must` leaves at all gets no
    tightening here (falls back to all-`True` via the `None` return),
    never a WRONG one.

    `match_from_query`'s test (`arr != -1`) is the same expression whether
    the leaf is scalar or MatchAny: either way, `vocab` (see
    `_build_gpu_leaf_state`) is built from exactly the values SOME query's
    leaf references, so a corpus value present in it (a non-`-1` code) is
    necessarily wanted by whichever query(ies) contributed that value.
    `range_from_query` unions each configured bound independently across
    every query (the loosest — min for a lower bound, max for an upper
    one) rather than per-query per-bound; combining a query's OWN gt/lt
    pair would be tighter, but this cheaper cross-query union is still a
    valid superset (each query's own bound is at least as tight as the
    extreme, so a row a query's own bounds admit is also admitted by the
    extreme)."""
    mask = None
    static = None
    for cond in f.must:
        if cond.match_from_query is not None:
            part = leaf_arrays[cond] != -1
        elif cond.range_from_query is not None:
            arr = leaf_arrays[cond]
            r = cond.range_from_query
            part = np.ones(n_rows, dtype=bool)
            if r.gt is not None:
                lo = _safe_extreme(query_filter_vals[r.gt], "min")
                if lo is not None:
                    part &= arr > lo
            if r.gte is not None:
                lo = _safe_extreme(query_filter_vals[r.gte], "min")
                if lo is not None:
                    part &= arr >= lo
            if r.lt is not None:
                hi = _safe_extreme(query_filter_vals[r.lt], "max")
                if hi is not None:
                    part &= arr < hi
            if r.lte is not None:
                hi = _safe_extreme(query_filter_vals[r.lte], "max")
                if hi is not None:
                    part &= arr <= hi
        else:
            if not include_static:
                continue        # the caller already has the static rows
            # Static match/range leaf — leaf_arrays[cond] IS its exact
            # (rows,) boolean mask (see _corpus_leaf_array), a necessary
            # condition for every query, so it tightens the union exactly.
            static = leaf_arrays[cond] if static is None else (static & leaf_arrays[cond])
            continue
        mask = part if mask is None else (mask & part)
    if static is not None:
        mask = static if mask is None else (mask & static)
    return mask


def _build_gpu_leaf_state(
    cond: FilterCondition, query_filter_vals: dict[str, np.ndarray], device: str,
) -> tuple[object, np.ndarray | None]:
    """Setup-time (once per DISTINCT `match_from_query`/`range_from_query`
    `FilterCondition` across every GPU-eligible filter in the run — see
    `run_compute` — NOT per `Filter` and NOT per file): builds and transfers
    this ONE leaf's small per-query GPU state — vocab-encoded query codes, a
    MatchAny membership matrix, or per-bound numeric arrays — the per-query
    analog of `Q_gpu_by_vt`'s one-time transfer. Keying by the condition
    itself (not by the enclosing filter) means two different filters that
    happen to share an identical per-query leaf build and transfer it only
    ONCE, same sharing `leaf_arrays`/`leaf_gpu` already give the corpus side.

    Returns `(query_gpu_entry, vocab_or_none)`: a `match_from_query` entry is
    `("scalar", codes_gpu)` or `("list", membership_gpu)`, paired with the
    vocab needed again per file to encode the CORPUS side against the SAME
    vocab (see `_corpus_leaf_array`) — a corpus value never seen in that
    vocab can't match any query's `match_from_query` leaf, by construction.
    A `range_from_query` entry is a `{bound_name: qbounds_gpu}` dict, with no
    vocab (`None`) since it needs no factorization."""
    import torch

    if cond.match_from_query is not None:
        qvals = query_filter_vals[cond.match_from_query]
        is_list = any(isinstance(v, (list, tuple, np.ndarray)) for v in qvals)
        if is_list:
            # Vocab = union of every query's OWN list values (not the
            # corpus's distinct values) — a corpus value absent from every
            # query's list can never match anyone, so mapping it to -1 below
            # (see _gpu_cond_mask's `valid` masking) is exact, not lossy.
            # Null elements NESTED INSIDE a list (as opposed to the list
            # itself being None) are dropped before np.unique, same reason
            # _encode_against_vocab excludes nulls from its own vocab lookup.
            flat = [
                v for lst in qvals if lst is not None
                for v in lst if not _is_null_scalar(v)
            ]
            vocab = np.unique(np.asarray(flat)) if flat else np.empty(0)
            membership = _match_any_membership(vocab, qvals)
            return ("list", torch.from_numpy(membership).to(device, non_blocking=True)), vocab
        not_null = _not_null_mask(qvals)
        vocab = np.unique(qvals[not_null]) if not_null.any() else np.empty(0, dtype=qvals.dtype)
        # -2: a null per-query value never matches anything — kept distinct
        # from -1 (corpus null/absent-from-vocab) so the two sentinels can
        # never accidentally compare equal.
        codes = np.full(len(qvals), -2, dtype=np.int64)
        if not_null.any():
            codes[not_null] = _vocab_lookup(vocab, qvals[not_null])
        return ("scalar", torch.from_numpy(codes).to(device, non_blocking=True)), vocab

    r = cond.range_from_query
    bounds: dict[str, object] = {}
    for name in ("gt", "gte", "lt", "lte"):
        colname = getattr(r, name)
        if colname is None:
            continue
        qb = query_filter_vals[colname].astype(np.float64, copy=False)
        bounds[name] = torch.from_numpy(qb).to(device, non_blocking=True)
    return bounds, None


def _corpus_leaf_array(
    cond: FilterCondition, table, vocab_for_cond: np.ndarray | None, lut_for_cond=None,
) -> np.ndarray:
    """Build this condition's corpus-side array for GPU evaluation. 
    Query-driven match leaves become int64 vocab codes, query-driven ranges
    become float64 values, and static leaves reuse the CPU boolean mask. 
    `lut_for_cond` may provide a prebuilt vocab lookup to avoid rebuilding it
    for every file.
    """
    if cond.match_from_query is None and cond.range_from_query is None:
        return _condition_mask(cond, table)
    # Decode dictionary columns before checking for nulls, which must never match.
    col = filters_mod._decode_dictionary(table[cond.field])
    if cond.match_from_query is not None:
        codes = _encode_strings_arrow(vocab_for_cond, col)
        if codes is not None:
            return codes
    nulls = col.is_null().to_numpy(zero_copy_only=False) if col.null_count else None
    vals = filters_mod.corpus_values(col)     # exact ints even with nulls
    if cond.match_from_query is not None:
        codes = _encode_against_vocab(vocab_for_cond, vals, lut_for_cond)
        if nulls is not None:
            codes[nulls] = -1               # -1: matches no query
        return codes
    vals = vals.astype(np.float64, copy=nulls is not None)
    if nulls is not None:
        vals[nulls] = np.nan                # NaN: every comparison is False
    return vals


def _narrow_gpu_leaf_state(state, idx):
    """Restrict shared leaf state to the query rows in `idx`.

    Leaf state is built once per condition at full query-file height, then
    narrowed per filter so per-slice masks only cover that filter's queries.
    """
    if isinstance(state, tuple):            # match_from_query: (kind, tensor)
        kind, qstate = state
        return kind, qstate[idx]            # (n_q,) codes or (n_q, n_distinct)
    # range_from_query: {bound name: (n_q,) tensor}
    return {name: b[idx] for name, b in state.items()}


def _gpu_cond_mask(cond: FilterCondition, leaf_gpu: dict, rows, query_gpu: dict):
    """torch-native per-condition mask for one GPU-eligible leaf — the Front
    A analog of `filters._condition_mask`. `leaf_gpu[cond]` is this
    condition's corpus-side array (built once per file, transferred once —
    see `run_compute`); indexing it by `rows` (this slice's true row
    positions, already a GPU `LongTensor` — the SAME tensor `_merge_topk`'s
    id-encoding uses) narrows it to the current batch slice with no extra
    host transfer or `true_rows` bookkeeping needed here. `query_gpu[cond]`
    is this condition's per-query GPU state, built once at setup (see
    `_build_gpu_leaf_state`)."""
    import torch

    arr = leaf_gpu[cond][rows]
    if cond.match_from_query is not None:
        kind, qstate = query_gpu[cond]
        if kind == "scalar":
            return qstate[:, None] == arr[None, :]
        # MatchAny: qstate is the (n_queries, n_distinct) membership matrix;
        # arr is this slice's corpus vocab codes (-1 for null/absent). An
        # empty vocab (every query's list was null/empty) means n_distinct
        # is 0 — nothing to gather, and no valid corpus code can exist
        # either, so short-circuit before indexing a zero-width dimension
        # (arr.clamp(min=0) would otherwise still try to gather column 0
        # from it and raise IndexError).
        if qstate.shape[1] == 0:
            return torch.zeros((qstate.shape[0], arr.shape[0]), dtype=torch.bool, device=arr.device)
        # Clamp before gathering to avoid a -1 (null/absent) code wrapping
        # to the LAST column, then explicitly zero those columns out,
        # mirroring filters._match_any_from_query_mask's `valid_cols`
        # handling.
        valid = arr >= 0
        gathered = qstate[:, arr.clamp(min=0)]
        return gathered & valid[None, :]
    if cond.range_from_query is not None:
        ops = {"gt": torch.gt, "gte": torch.ge, "lt": torch.lt, "lte": torch.le}
        mask = None
        for name, qbounds in query_gpu[cond].items():
            part = ops[name](arr[None, :], qbounds[:, None])
            mask = part if mask is None else (mask & part)
        return mask
    # Static match/range: leaf_gpu[cond] is already the (rows,) boolean
    # result of filters._condition_mask, computed once per file — no
    # per-query broadcast needed for this leaf.
    return arr


def _gpu_evaluate(f: Filter, leaf_gpu: dict, rows, query_gpu: dict, device: str):
    """torch-native analog of `filters.evaluate()`, for a GPU-eligible
    per-query filter (see `_gpu_eligible`) — identical must/should/must_not
    combination logic, operating on GPU-resident tensors so a batch slice
    never needs a host round trip. Always returns a `(n_queries,
    len(rows))` bool tensor: eligibility requires at least one per-query
    leaf, so unlike `filters.evaluate()` there's no plain-`(rows,)` case to
    handle here."""
    import torch

    n = rows.numel()
    keep = torch.ones(n, dtype=torch.bool, device=device)
    for cond in _static_first(f.must):
        keep = keep & _gpu_cond_mask(cond, leaf_gpu, rows, query_gpu)
    if f.should:
        any_match = torch.zeros(n, dtype=torch.bool, device=device)
        for cond in _static_first(f.should):
            any_match = any_match | _gpu_cond_mask(cond, leaf_gpu, rows, query_gpu)
        keep = keep & any_match
    for cond in _static_first(f.must_not):
        keep = keep & ~_gpu_cond_mask(cond, leaf_gpu, rows, query_gpu)
    return keep


def _plan_mask_device(plan, rows, true_rows, leaf_gpu: dict, query_gpu: dict, device):
    """Build the per-query filter mask for this slice on the GPU.

    Combine text bitmaps, static row masks, and structured predicates
    according to the filter's Boolean logic. Return None if the text part has
    no match on this slice (known on the host). Whether any cell of the
    result matches is not checked, as that would read a device value on the
    host: an all-False mask is folded instead, which cannot change a result
    (see `_process_shared_batch`).
    """
    import torch

    m = None
    if plan.text is not None:
        m = _combo_mask_device(plan.text, true_rows, device)
        if m is None:
            return None
        if not (plan.struct_must or plan.struct_not or plan.should_applies):
            return m

    def and_(x):
        nonlocal m
        m = x if m is None else (m & x)

    keep_t, or_t = _plan_static_device(plan, device)
    if keep_t is not None:
        and_(keep_t[rows])
    for cond in plan.struct_must:
        and_(_gpu_cond_mask(cond, leaf_gpu, rows, query_gpu))
    if plan.should_applies:
        any_ = None
        if plan.should_text is not None:
            any_ = _combo_mask_device(plan.should_text, true_rows, device)
        if or_t is not None:
            x = or_t[rows]
            any_ = x if any_ is None else (any_ | x)
        for cond in plan.struct_should:
            x = _gpu_cond_mask(cond, leaf_gpu, rows, query_gpu)
            any_ = x if any_ is None else (any_ | x)
        if any_ is None:
            # Unreachable: `should_applies` requires a per-query structured
            # should member or (with no text part) static should rows, and each
            # sets `any_` above. Fail loudly rather than return "no rows" if a
            # change to `FilterPlan.should_applies` ever breaks that.
            raise RuntimeError(
                "per-query filter plan has should_applies but no should member")
        and_(any_)
    for cond in plan.struct_not:
        and_(~_gpu_cond_mask(cond, leaf_gpu, rows, query_gpu))
    if m is None or m.dim() != 2:
        raise RuntimeError("a per-query filter plan produced no per-query mask")
    return m


def _gpu_cond_bits(cond: FilterCondition, leaf_gpu: dict, rows, query_gpu: dict,
                   acc=None, op: str = "set"):
    """Combine packed condition masks into `acc` using `op`.

    Static masks are broadcast across queries. Per-query masks use the
    condition kernel when supported, otherwise `_gpu_cond_mask` followed by packing.
    """
    arr = leaf_gpu[cond][rows]
    n = int(arr.shape[0])
    if cond.match_from_query is None and cond.range_from_query is None:
        return pq_mask.combine(acc, pq_mask.pack_cols(arr.view(1, -1), n), op)
    if cond.match_from_query is not None:
        kind, qstate = query_gpu[cond]
        kind = "scalar" if kind == "scalar" else "any"
        n_q = int(qstate.shape[0])
    else:
        kind, qstate = "range", query_gpu[cond]
        n_q = int(next(iter(qstate.values())).shape[0])
    got = pq_mask.condition_bits(kind, arr, qstate, n_q, acc, op)
    if got is not None:
        return got
    leaf = pq_mask.pack_cols(_gpu_cond_mask(cond, leaf_gpu, rows, query_gpu), n)
    return pq_mask.combine(acc, leaf, op)


def _gpu_evaluate_bits(f: Filter, leaf_gpu: dict, rows, query_gpu: dict, n_q: int):
    """`_gpu_evaluate` as packed bits (`pq_mask.CellBits`), same logic."""
    import torch

    n = rows.numel()
    acc = None
    for cond in _static_first(f.must):
        acc = _gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, acc, "and")
    if f.should:
        any_ = None
        for cond in _static_first(f.should):
            any_ = _gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, any_, "or")
        acc = pq_mask.combine(acc, any_, "and")
    for cond in _static_first(f.must_not):
        acc = _gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, acc, "andnot")
    if acc is None:
        acc = torch.full((1, pq_mask.n_bytes(n)), 0xFF, dtype=torch.uint8,
                         device=rows.device)
    if acc.shape[0] != n_q:
        acc = acc.expand(n_q, -1)
    return pq_mask.CellBits(acc.contiguous(), n)


def _plan_bits_device(plan, rows, true_rows, leaf_gpu: dict, query_gpu: dict, device):
    """`_plan_mask_device` as packed bits (`pq_mask.CellBits`):
    the same combination, done on bytes. None only where that function
    returns None without a device sync (no text match on this slice, from
    host-side data)."""
    n = rows.numel()
    acc = None
    per_query = False
    if plan.text is not None:
        tb = _combo_bits_device(plan.text, true_rows, device)
        if tb is None:
            return None
        if not (plan.struct_must or plan.struct_not or plan.should_applies):
            return tb
        acc, per_query = tb.bits, True

    keep_t, or_t = _plan_static_device(plan, device)
    if keep_t is not None:
        acc = pq_mask.combine(acc, pq_mask.pack_cols(keep_t[rows].view(1, -1), n), "and")
    for cond in plan.struct_must:
        acc = _gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, acc, "and")
        per_query = True
    if plan.should_applies:
        any_ = None
        if plan.should_text is not None:
            sb = _combo_bits_device(plan.should_text, true_rows, device)
            if sb is not None:
                any_ = sb.bits
                per_query = True
        if or_t is not None:
            any_ = pq_mask.combine(any_, pq_mask.pack_cols(or_t[rows].view(1, -1), n), "or")
        for cond in plan.struct_should:
            any_ = _gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, any_, "or")
        if any_ is None:
            # Unreachable, as in `_plan_mask_device`.
            raise RuntimeError(
                "per-query filter plan has should_applies but no should member")
        per_query |= bool(plan.struct_should)
        acc = pq_mask.combine(acc, any_, "and")
    for cond in plan.struct_not:
        acc = _gpu_cond_bits(cond, leaf_gpu, rows, query_gpu, acc, "andnot")
        per_query = True
    if acc is None or not per_query:
        raise RuntimeError("a per-query filter plan produced no per-query mask")
    if acc.shape[0] != plan.n_queries:
        acc = acc.expand(plan.n_queries, -1)
    return pq_mask.CellBits(acc.contiguous(), n)


class _Excluded:
    """A per-query filter's EXCLUSION mask (True = excluded cell), as the
    `nosync` path caches it: inverted once per filter and slice."""

    __slots__ = ("mask",)

    def __init__(self, mask):
        self.mask = mask


def _plan_static_device(plan, device):
    """Upload and cache the plan's static Boolean masks once per device."""
    import torch

    if plan.static_keep is None and plan.static_or is None:
        return None, None
    key = str(device)
    got = plan._dev.get(key)
    if got is None:
        got = plan._dev[key] = tuple(
            None if a is None else torch.from_numpy(np.ascontiguousarray(a)).to(
                device, non_blocking=True)
            for a in (plan.static_keep, plan.static_or))
    return got


class _SliceFilters:
    """
    Cache one slice's per-query filter masks for score masking.

    Created once per slice. Masks are built lazily, once per filter, and
    shared by every member search that uses the filter.

    Coordinates: cell_mask(f) is (filter_n_q[f], n_cols), indexed by filter
    query rows and slice columns (including union-compacted batches); the
    caller maps a member's own query rows into it. Its form depends on the
    mask path (`NOVA_BF_PQ_MASK`, see `_process_shared_batch`): an
    `_Excluded` exclusion mask (`nosync`) or packed bits, `pq_mask.CellBits`
    (`packed`).

    A filter's mask is released after the last member using it calls select().
    """


    __slots__ = ("_specs", "_rows", "_true_rows", "n_cols", "_device",
                 "_build_mask", "_uniform_idx", "_per_query", "_masks",
                 "_local_idx", "_users", "builds")

    def __init__(self, specs, member_idxs, rows, true_rows, n_cols: int, device,
                 *, build_mask, uniform_idx, per_query):
        self._specs = specs
        self._rows = rows
        self._true_rows = true_rows
        self.n_cols = int(n_cols)
        self._device = device
        self._build_mask = build_mask      # (f, rows, true_rows) -> tensor | None
        self._uniform_idx = uniform_idx    # (f, true_rows) -> int64 tensor, None = all
        self._per_query = per_query        # f -> bool
        self._masks: dict = {}
        self._local_idx: dict = {}
        # Members of THIS group that will call `select` for each per-query filter.
        self._users = Counter(
            specs[m].filter for m in member_idxs
            if not _is_unfiltered(specs[m].filter) and per_query(specs[m].filter)
        )
        self.builds = 0   # masks built this slice (tests pin memoisation)

    # -- masks ---------------------------------------------------------------

    def cell_mask(self, f):
        """`(filter_n_q[f], n_cols)` mask for per-query filter `f`, or `None`
        when it is known without a device read that no query has an allowed
        cell in this slice."""
        got = self._masks.get(f, _UNCACHED)
        if got is _UNCACHED:
            got = self._build_mask(f, self._rows, self._true_rows)
            self.builds += 1
            self._masks[f] = got
        return got

    def _uniform_local(self, f):
        idx = self._local_idx.get(f, _UNCACHED)
        if idx is _UNCACHED:
            idx = self._uniform_idx(f, self._true_rows)
            self._local_idx[f] = idx
        return idx

    # -- the masking step ----------------------------------------------------

    def select(self, m):
        """`(sel_rows, sel_cols, cell_mask)` for member `m`, exactly as the
        pre-refactor `select` returned it (`cell_mask` still in FILTER rows;
        the caller maps it). `(None, None, None)` = nothing to fold."""
        f = self._specs[m].filter
        if _is_unfiltered(f):
            return self._rows, None, None
        if self._per_query(f):
            cm = self.cell_mask(f)
            self._done(f)
            if cm is None:
                return None, None, None
            return self._rows, None, cm
        local_idx = self._uniform_local(f)
        # Every column passes (`None`, or an index of every column): select
        # nothing, so the member reads the slice's scores as they are, exactly
        # like an unfiltered member, rather than gathering a full copy.
        if local_idx is not None and local_idx.numel() == 0:
            return None, None, None
        if local_idx is None or local_idx.numel() == self.n_cols:
            return self._rows, None, None
        return self._rows[local_idx], local_idx, None

    def _done(self, f) -> None:
        self._users[f] -= 1
        if self._users[f] <= 0:
            self._masks.pop(f, None)


def _process_shared_batch(
    batch, member_idxs: list[int], specs: list[SearchSpec], spec_Q, spec_q_norms,
    spec_top_key, spec_top_enc, spec_thr,
    keeps: dict[Filter | None, "np.ndarray | PackedRowMask | FilterPlan | None"],
    filter_is_per_query: dict[Filter | None, bool],
    filter_is_gpu_eligible: dict[Filter | None, bool], leaf_gpu: dict[FilterCondition, object],
    query_gpu_by_filter: dict[object, dict], filter_share_count: dict[Filter | None, int],
    batch_size: int | None, gidx: int, device: str, orig_rows: np.ndarray | None,
    spec_qsel: list, spec_qrows: list, filter_n_q: dict[Filter | None, int],
    spec_cos_scale: list,
    encoded_row_ids: np.ndarray | None = None,
    ordinal_base: int = 0,
    ordinal_row_ids: np.ndarray | None = None,
    multivector_budget_elements: int | None = None,
    multivector_double_buffer: bool = False,
    two_pass: bool = True,
    mv_prune=None,
    spec_thr_ext: list | None = None,
    group_config: "_GroupConfig | None" = None,
    defer: bool = False,
):
    """Process one shared corpus batch for all searches of a batch group (`_batch_group_keys`).

    `orig_rows` is None for an unfiltered baseline batch; otherwise it maps a
    batch compacted to the union of all filtered searches back to true file rows.

    Per member:
    - unfiltered: use the shared slice directly;
    - per-query filter: keep all shared columns and apply a `(queries, rows)` mask;
    - uniform filter: select that filter's surviving columns.

    Per-query masks may be GPU-evaluated or read from `PackedRowMask`. Each
    slice's masks live in one `_SliceFilters` (built before scoring, masks on
    request): a filter shared by several members is built once per slice and
    released after its last member's `select`. `filter_share_count` is no
    longer consulted here (kept in the signature for the callers).

    `encoded_row_ids` carries pre-encoded row ids for coalesced multi-file batches.
    See `_process_batch_group` for the shared scoring loop, and for `defer`.
    """
    import torch

   # Per-query mask paths (`NOVA_BF_PQ_MASK`):
    #   nosync - boolean masks, inverted once per filter.
    #   packed - packed bits read directly by the top-K kernel.
    # Both avoid GPU-to-host synchronization to detect empty masks, while
    # retaining skips that can be determined on the host.
    #
    # Processing fully excluded slices is safe because their -inf scores
    # cannot displace valid results. This may trigger earlier threshold
    # updates and change pruning behavior, but not the final results.
    # Fully excluded members are omitted from the two-pass probe to avoid
    # changing rescoring decisions. Diagnostic counters still include them.
    pq = pq_mask.mode(device)
    cur = [pq]      # this slice's path, set in `slice_filters`

    def build_mask(f, rows, true_rows):
        """This slice's `(filter_n_q[f], n_cols)` mask for per-query filter `f`,
        or `None` when a host-side check shows no allowed cell here."""
        if cur[0] == "packed":
            return _build_mask_bits(f, rows, true_rows)
        got = _build_mask_bool(f, rows, true_rows)
        # Every builder returns a fresh tensor (or a view of one), so it is
        # inverted in place.
        return None if got is None else _Excluded(got.logical_not_())

    def _build_mask_bits(f, rows, true_rows):
        pm = keeps.get(f)
        if isinstance(pm, FilterPlan):
            if pm.n_queries != filter_n_q[f]:
                raise RuntimeError(
                    f"per-query filter mask is {pm.n_queries} queries "
                    f"tall, expected {filter_n_q[f]}"
                )
            return _plan_bits_device(pm, rows, true_rows, leaf_gpu,
                                     query_gpu_by_filter.get(f, {}), device)
        if filter_is_gpu_eligible[f]:
            return _gpu_evaluate_bits(f, leaf_gpu, rows, query_gpu_by_filter[f],
                                      filter_n_q[f])
        pm = keeps[f]
        if pm.n_queries != filter_n_q[f]:
            raise RuntimeError(
                f"per-query filter mask is {pm.n_queries} queries "
                f"tall, expected {filter_n_q[f]}"
            )
        if isinstance(true_rows, slice):
            r0, r1 = true_rows.start, true_rows.stop
            if not _packed_slice_any(pm.packed, r0, r1 - r0):
                return None
            sub = np.ascontiguousarray(pm.packed[:, r0 >> 3 : (r1 + 7) >> 3])
            p = torch.from_numpy(sub).to(device, non_blocking=True)
            return pq_mask.CellBits(pq_mask.shift_to_zero(p, r0 & 7, r1 - r0), r1 - r0)
        bits = _gather_row_bits(pm, true_rows)
        if bits is None:
            return None
        packed = np.packbits(bits != 0, axis=1)
        return pq_mask.CellBits(
            torch.from_numpy(packed).to(device, non_blocking=True), len(true_rows))

    def _build_mask_bool(f, rows, true_rows):
        # NOVA_BF_NO_GPU_COMBO routing keeps no entry for GPU-eligible filters
        pm = keeps.get(f)
        if isinstance(pm, FilterPlan):
            if pm.n_queries != filter_n_q[f]:
                raise RuntimeError(
                    f"per-query filter mask is {pm.n_queries} queries "
                    f"tall, expected {filter_n_q[f]}"
                )
            return _plan_mask_device(pm, rows, true_rows, leaf_gpu,
                                     query_gpu_by_filter.get(f, {}), device)
        if filter_is_gpu_eligible[f]:
            return _gpu_evaluate(
                f, leaf_gpu, rows,
                # this filter's own query rows, so the mask is filter_n_q[f]
                # tall (see `_narrow_gpu_leaf_state`)
                query_gpu_by_filter[f], device,
            )
        # CPU per-query mask. Preserve row packing for contiguous slices; compacted
        # batches gather the selected row bits before transfer.
        pm = keeps[f]
        # A mismatched mask height would apply rows to the wrong queries silently.
        if pm.n_queries != filter_n_q[f]:
            raise RuntimeError(
                f"per-query filter mask is {pm.n_queries} queries "
                f"tall, expected {filter_n_q[f]}"
            )
        if isinstance(true_rows, slice):
            r0, r1 = true_rows.start, true_rows.stop
            if not _packed_slice_any(pm.packed, r0, r1 - r0):
                return None
            sub = pm.packed[:, r0 >> 3 : (r1 + 7) >> 3]
            return _unpack_row_axis_device(sub, r1 - r0, device, bit_offset=r0 & 7)
        bits = _gather_row_bits(pm, true_rows)
        if bits is None:
            return None
        return torch.from_numpy(np.ascontiguousarray(bits)).to(device, non_blocking=True) != 0

    def _gather_row_bits(pm, true_rows):
        """A host-side per-query mask's bits at scattered rows `true_rows`,
        one uint8 per cell (nonzero = allowed), or None when no cell is
        allowed."""
        sel = (np.uint8(1) << (7 - (true_rows & 7)).astype(np.uint8))
        bits = pm.packed[:, true_rows >> 3] & sel
        return bits if bits.any() else None

    def uniform_idx(f, true_rows):
        keep = keeps[f][true_rows]
        if keep.size and keep.all():
            # Every column passes (always so for a batch already compacted to
            # this filter): `None` tells `select` there is nothing to gather.
            return None
        local_np = np.nonzero(keep)[0]
        return torch.from_numpy(local_np).to(device, non_blocking=True)

    def per_query(f) -> bool:
        return bool(filter_is_gpu_eligible[f] or filter_is_per_query[f])

    def slice_filters(rows, true_rows, n_cols):
        cur[0] = pq_mask.effective(pq)
        return _SliceFilters(
            specs, member_idxs, rows, true_rows, n_cols, device,
            build_mask=build_mask, uniform_idx=uniform_idx,
            per_query=per_query,
        )

    return _process_batch_group(
        batch, member_idxs, specs, spec_Q, spec_q_norms, spec_top_key, spec_top_enc,
        spec_thr,
        batch_size, gidx, device, orig_rows=orig_rows, select=None,
        slice_filters=slice_filters,
        encoded_row_ids=encoded_row_ids,
        ordinal_base=ordinal_base, ordinal_row_ids=ordinal_row_ids,
        multivector_budget_elements=multivector_budget_elements,
        multivector_double_buffer=multivector_double_buffer,
        two_pass=two_pass, mv_prune=mv_prune,
        spec_qsel=spec_qsel, spec_qrows=spec_qrows,
        spec_cos_scale=spec_cos_scale,
        spec_thr_ext=spec_thr_ext,
        pq_mode=pq,
        group_config=group_config,
        defer=defer,
    )


# ---------------------------------------------------------------------------
# File-level dead-query skip (see `nova_bf.file_skip`)
# ---------------------------------------------------------------------------

def _selector_rows(sel, n: int) -> np.ndarray:
    """The row positions a query selector (`spec_qsel` / `spec_qrows`: None,
    a slice or an index tensor) picks, as host int64, for an `n`-row member."""
    if sel is None:
        return np.arange(n, dtype=np.int64)
    if isinstance(sel, slice):
        start = 0 if sel.start is None else int(sel.start)
        return np.arange(start, start + n, dtype=np.int64)
    return sel.detach().cpu().numpy().astype(np.int64, copy=False)


def _file_live(f, pm, leaf_arrays: dict, states: dict, vocab_sizes: dict, n_fq: int,
               gpu_eligible: bool, summaries: dict) -> np.ndarray | None:
    """Superset of filter `f`'s queries (in its mask rows) with a passing row
    in this file, or None when no condition narrows it. `pm` is the file's
    `keeps[f]`; `summaries` caches per-condition summaries across filters."""
    if isinstance(pm, FilterPlan):
        if pm.n_queries != n_fq:
            return None
        must = pm.struct_must
        # The should group narrows only when it is made of per-query
        # structured conditions alone; text or static members make it "maybe".
        should = (pm.struct_should
                  if pm.should_applies and pm.should_text is None and pm.static_or is None
                  else None)
    elif gpu_eligible:
        must, should = f.must, (f.should or None)
    else:
        return None
    for c in (*must, *(should or ())):
        if c not in summaries and c in leaf_arrays:
            st = states.get(c)
            size = vocab_sizes.get(c) if st is None or st.vocab_size is None else st.vocab_size
            if c.match_from_query is not None and size is None:
                continue                    # vocabulary unknown: "maybe"
            summaries[c] = file_skip.summarize(c, leaf_arrays[c], size)
    return file_skip.filter_live(must, should, summaries, states, n_fq)


class _Compaction:
    """One vector-type group's state gathered down to its live queries: the
    lists passed to `_process_shared_batch` in place of the run's own, and
    the per-member state rows to write back."""

    __slots__ = ("members", "Q", "q_norms", "spec_Q", "spec_q_norms", "top_key",
                 "top_enc", "thr", "thr_ext", "cos_scale", "qsel", "qrows", "keeps",
                 "query_gpu_by_filter", "filter_n_q", "live_idx", "height", "config")

    def scatter(self, spec_top_key, spec_top_enc, spec_thr) -> None:
        """Write the compacted members' state back into the run's state, at
        the rows they were gathered from. Other rows are untouched."""
        for m, li in self.live_idx.items():
            spec_top_key[m].index_copy_(0, li, self.top_key[m])
            spec_top_enc[m].index_copy_(0, li, self.top_enc[m])
            spec_thr[m].index_copy_(0, li, self.thr[m])

    def release(self) -> None:
        """Drop the per-file query caches built for the compacted matrix."""
        twopass.forget_query(self.Q)
        for qn in self.q_norms:
            _ROW_SCALE.pop(id(qn), None)


_ALL_DEAD = "all_dead"


def _plan_copy(pm: FilterPlan, n_queries: int) -> FilterPlan:
    """`pm` with a different query height; every other field is shared."""
    out = object.__new__(FilterPlan)
    for name in FilterPlan.__slots__:
        setattr(out, name, getattr(pm, name))
    out._n_queries = int(n_queries)
    return out


class _GroupConfig:
    """The execution configuration of a full (uncompacted) dense group,
    imposed on its compacted call: whether the metrics share one Gram, which
    score groups run in two passes, and why two-pass is off when the shared
    Gram refused it."""

    __slots__ = ("share_gram", "tp_keys", "gram_refusal")

    def __init__(self, share_gram: bool, tp_keys: frozenset, gram_refusal: str | None):
        self.share_gram = share_gram
        self.tp_keys = tp_keys
        self.gram_refusal = gram_refusal

    def mark_hints(self, tp_groups: dict, spec_qsel: list) -> None:
        """Give the compacted two-pass groups their own live-fraction hint
        entries, taken over the rows their members select."""
        for g in tp_groups.values():
            cover = np.zeros(int(g["Q"].shape[0]), dtype=bool)
            for m in g["members"]:
                q = spec_qsel[m]
                cover[slice(None) if q is None else q] = True
            g["hint_key"] = (*g["key"], "file_skip")
            g["hint_rows"] = int(cover.sum())


def _full_group_config(member_idxs, specs, spec_Q, spec_q_norms, spec_qsel,
                       spec_cos_scale, device, two_pass: bool) -> _GroupConfig:
    """What `_process_batch_group` decides for the full group: the shared-Gram
    flag and the two-pass score groups left after the shared-Gram refusal."""
    groups = _score_groups(member_idxs, specs, spec_cos_scale)
    prune = not os.environ.get("NOVA_BF_NO_PRUNE")
    tp = _twopass_group_plan(groups, specs, spec_Q, spec_q_norms, spec_qsel, device,
                             prune, two_pass=two_pass)
    share_gram = len({specs[m].metric for m in member_idxs}) > 1
    refusal = _share_gram_refusal(share_gram, tp, groups)
    return _GroupConfig(share_gram, frozenset(() if refusal is not None else tp),
                        refusal)


def _compact_group(member_idxs, specs, file_live: dict, qsel_np: list, qrows_np: list,
                   spec_Q, spec_q_norms, spec_top_key, spec_top_enc, spec_thr,
                   spec_thr_ext, spec_cos_scale, spec_qsel, spec_qrows, keeps,
                   query_gpu_by_filter, filter_n_q, filter_is_gpu_eligible, device,
                   cut: float, two_pass: bool = True):
    """Determine whether to skip or compact a dense query group for this file.

    Returns None to score the group unchanged, `_ALL_DEAD` if no queries
    can match, or a `_Compaction` containing the live query rows.

    Compaction retains the union of live rows, pads to a bucketed height,
    and excludes members with no live queries. Padding rows are never
    selected by any member.

    Preserves the group's shared-Gram and two-pass settings. Compaction
    is skipped for Euclidean scoring or when it would prevent an existing
    two-pass group from using two-pass scoring.
    """
    import torch

    live: dict[int, np.ndarray | None] = {}
    total = n_live_pairs = 0
    for m in member_idxs:
        h = int(spec_thr[m].shape[0])
        lv = file_live.get(specs[m].filter)
        lm = None if lv is None else lv[qrows_np[m]]
        live[m] = lm
        total += h
        n_live_pairs += h if lm is None else int(lm.sum())
    file_skip.note_pairs(total, n_live_pairs)
    if n_live_pairs == total:
        file_skip.note_group("all_live")
        return None
    if n_live_pairs == 0:
        file_skip.note_group("all_dead", skipped=total)
        return _ALL_DEAD
    if any(specs[m].metric == "euclidean" for m in member_idxs):
        file_skip.note_group("euclidean")
        return None

    Q = spec_Q[member_idxs[0]]
    n_full = int(Q.shape[0])
    rows = {m: (qsel_np[m] if lm is None else qsel_np[m][lm]) for m, lm in live.items()}
    U = np.unique(np.concatenate([r for r in rows.values()]))
    height = file_skip.bucket_for(len(U), n_full, cut)
    if height is None:
        file_skip.note_group("above_cutoff")
        return None

    cp = _Compaction()
    pad = np.concatenate([U, np.full(height - len(U), U[0], dtype=np.int64)])
    pad_t = torch.from_numpy(pad).to(device)
    cp.Q = Q.index_select(0, pad_t)
    cp.height = height
    # One compacted copy per distinct norm tensor, so members that shared one
    # still share one (two-pass groups require it).
    qn_map: dict[int, object] = {}
    for m in member_idxs:
        qn = spec_q_norms[m]
        if qn is not None and id(qn) not in qn_map:
            qn_map[id(qn)] = qn.index_select(0, pad_t)
    cp.q_norms = list(qn_map.values())

    cp.spec_Q = list(spec_Q)
    cp.spec_q_norms = list(spec_q_norms)
    cp.qsel = list(spec_qsel)
    cp.members = [m for m in member_idxs if live[m] is None or live[m].any()]
    for m in cp.members:
        cp.spec_Q[m] = cp.Q
        qn = spec_q_norms[m]
        cp.spec_q_norms[m] = None if qn is None else qn_map[id(qn)]
        # Always a selector (never None): the scoring loop maps a member's
        # filter rows only when it has one.
        cp.qsel[m] = _row_selector(np.searchsorted(U, rows[m]).astype(np.int64), device)

    # The full group's configuration, and whether the compacted call can keep
    # its two-pass groups. Two-pass eligibility is taken from the full group
    # only: a compacted call may never gain it.
    cp.config = _full_group_config(member_idxs, specs, spec_Q, spec_q_norms, spec_qsel,
                                   spec_cos_scale, device, two_pass)
    if cp.config.tp_keys:
        groups = _score_groups(cp.members, specs, spec_cos_scale)
        prune = not os.environ.get("NOVA_BF_NO_PRUNE")
        tp = _twopass_group_plan(groups, specs, cp.spec_Q, cp.spec_q_norms, cp.qsel,
                                 device, prune, two_pass=two_pass)
        if not (cp.config.tp_keys & set(groups)) <= set(tp):
            for qn in cp.q_norms:
                _ROW_SCALE.pop(id(qn), None)
            file_skip.note_group("two_pass_kept")
            return None

    cp.top_key, cp.top_enc, cp.thr = list(spec_top_key), list(spec_top_enc), list(spec_thr)
    cp.thr_ext = list(spec_thr_ext) if spec_thr_ext is not None else None
    cp.cos_scale, cp.qrows = list(spec_cos_scale), list(spec_qrows)
    cp.keeps = dict(keeps)
    cp.query_gpu_by_filter = dict(query_gpu_by_filter)
    cp.filter_n_q = dict(filter_n_q)
    cp.live_idx = {}

    for m in cp.members:
        lm = live[m]
        # A member without a verdict and without mask rows would keep an
        # unmapped mask under its new selector. It cannot get here: such a
        # member reads every query row (its selector is None too), so the
        # union above is the full height and `bucket_for` declined.
        assert lm is not None or spec_qrows[m] is not None, (
            f"search {specs[m].name!r}: compacted without a verdict or mask rows")
        h = int(spec_thr[m].shape[0])
        li_np = np.arange(h, dtype=np.int64) if lm is None else np.nonzero(lm)[0]
        li = torch.from_numpy(li_np).to(device)
        cp.live_idx[m] = li
        cp.top_key[m] = spec_top_key[m].index_select(0, li)
        cp.top_enc[m] = spec_top_enc[m].index_select(0, li)
        cp.thr[m] = spec_thr[m].index_select(0, li)
        if cp.thr_ext is not None and spec_thr_ext[m] is not None:
            cp.thr_ext[m] = spec_thr_ext[m].index_select(0, li)
        if spec_cos_scale[m] is not None:
            cp.cos_scale[m] = spec_cos_scale[m].index_select(0, li).contiguous()

    # Filter masks: narrowed to the live rows where the mask is built from
    # per-query state alone; a plan with a text part keeps its full height and
    # its members gather their live rows from it.
    for f in dict.fromkeys(specs[m].filter for m in cp.members):
        if f is None or not (filter_is_gpu_eligible.get(f) or isinstance(keeps.get(f), FilterPlan)):
            continue
        mems = [m for m in cp.members if specs[m].filter == f]
        pm = keeps.get(f)
        frows = {m: (qrows_np[m] if live[m] is None else qrows_np[m][live[m]]) for m in mems}
        narrow = (f in query_gpu_by_filter
                  and (not isinstance(pm, FilterPlan)
                       or (pm.text is None and pm.should_text is None)))
        if narrow:
            L = np.unique(np.concatenate(list(frows.values())))
            L_t = torch.from_numpy(L).to(device)
            # Only the filter's own conditions: a full-height filter's dict
            # is the run-wide one, holding every filter's conditions.
            states = query_gpu_by_filter[f]
            cp.query_gpu_by_filter[f] = {
                c: _narrow_gpu_leaf_state(states[c], L_t)
                for c in dict.fromkeys(f.all_conditions()) if c in states}
            cp.filter_n_q[f] = int(len(L))
            if isinstance(pm, FilterPlan):
                cp.keeps[f] = _plan_copy(pm, len(L))
            for m in mems:
                pos = np.searchsorted(L, frows[m]).astype(np.int64)
                cp.qrows[m] = _mask_rows_selector(pos, device)
        else:
            for m in mems:
                cp.qrows[m] = _mask_rows_selector(frows[m], device)
    # A uniform or unfiltered member has no mask rows to map.
    file_skip.note_group("compacted", height, skipped=total - n_live_pairs,
                         padded=height - len(U))
    return cp


def _mask_rows_selector(pos: np.ndarray, device):
    """Mask-row selector for a compacted member: a slice when it is the
    prefix `[0, n)` (a view that starts at row 0), else an index tensor (a
    gathered copy, which also starts at row 0)."""
    import torch

    if len(pos) and int(pos[0]) == 0 and bool(np.all(np.diff(pos) == 1)):
        return slice(0, len(pos))
    return torch.from_numpy(np.ascontiguousarray(pos, dtype=np.int64)).to(device)


def _load_query_columns(
    store: Store, qcfg, cols: list[str],
) -> dict[str, np.ndarray]:
    """Read a few small query columns, nothing else.

    Used for `SearchSpec.rows` selectors, which have to be resolved before the
    vector loaders run (they decide the query matrix height). Walks the same
    `store.list_parquets()` order the loaders do, so row i here is row i there.
    """
    out: dict[str, list] = {c: [] for c in cols}
    date_fmts = normalize_date_fields(qcfg.date_fields)
    for f in store.list_parquets():
        table = store.read_columns(f.read_path, list(cols), ranged=False)
        conv = convert_table_date_columns(table, date_fmts)
        for c in cols:
            out[c] += conv[c].to_pylist()
    return {c: _to_query_array(v) for c, v in out.items()}


def _resolve_spec_rows(
    specs: list, query_filter_vals: dict[str, np.ndarray], n_q: int,
) -> tuple[list, dict[str, np.ndarray | None]]:
    """Turn each spec's `rows` selector into sorted file-row indices.

    Returns `(spec_rows, vt_rows)`:
      * `spec_rows[m]` — that spec's own rows, or `None` for "every row".
      * `vt_rows[vt]`  — the UNION of that vector_type's specs' rows, or `None`
        if any of them takes every row. This is what the vector matrix gets
        built over: specs of one vector_type share a single query matrix (and
        a single score matrix per metric), so the matrix has to cover
        everything any of them asks for, and each spec indexes its own slice
        out of it afterwards.

    A selector matching nothing is an error, not an empty result: it means the
    column or the values are misspelled, and silently writing an empty output
    would look like a successful run.
    """
    spec_rows: list[np.ndarray | None] = []
    for s in specs:
        if s.rows is None:
            spec_rows.append(None)
            continue
        vals = query_filter_vals[s.rows.column]
        # Compare as strings so a selector works against an int/categorical
        # source column without the config having to mirror its dtype.
        mask = np.isin(vals.astype(str), np.asarray(s.rows.isin, dtype=str))
        idx = np.nonzero(mask)[0].astype(np.int64)
        if idx.size == 0:
            raise ValueError(
                f"search {s.name!r}: rows.column={s.rows.column!r} has no row matching "
                f"isin={s.rows.isin!r} — every query would be excluded"
            )
        spec_rows.append(idx)

    return spec_rows, _union_rows_by_key([s.vector_type for s in specs], spec_rows, n_q)


def _union_rows_by_key(keys: list, spec_rows: list, n_q: int) -> dict:
    """`key -> union of the `spec_rows` of every spec carrying that key`, or
    `None` when any of them takes every row (and likewise when the union turns
    out to cover the whole file, so the caller can skip indexing entirely).

    Two callers, same shape of question — "how tall does the thing these specs
    SHARE have to be?":

      * keyed by `vector_type`  -> the shared query/score matrix's height
        (see `_resolve_spec_rows`); keyed by batch group
        (`_batch_group_keys`) -> each group's own matrix height
      * keyed by `SearchSpec.filter` -> the shared per-query filter mask's
        height (see `run_compute`'s `filter_rows`)

    `keys` must be hashable; `Filter` is frozen for exactly this reason, and
    `None` (the unfiltered entry) is a legitimate key.
    """
    out: dict = {}
    for key, rows in zip(keys, spec_rows):
        if key not in out:
            out[key] = rows
        elif out[key] is None or rows is None:
            out[key] = None
        else:
            out[key] = np.union1d(out[key], rows)
    for key, rows in out.items():
        if rows is not None and len(rows) == n_q:
            out[key] = None  # covers everything; skip the indexing entirely
    return out


def _local_positions(
    rows: np.ndarray | None, vt_rows: np.ndarray | None,
) -> np.ndarray | None:
    """Map a spec's file-row indices to positions in its vector_type's matrix.

    `None` means "the identity" — the spec reads every row of that matrix, so
    the scoring path can skip the gather entirely.
    """
    if rows is None:
        return None
    if vt_rows is None:
        return rows  # matrix is full height: file row == matrix row
    return np.searchsorted(vt_rows, rows).astype(np.int64)


def _row_selector(idx: np.ndarray | None, device: str):
    """One `SearchSpec.rows` index array -> the object the scoring path indexes
    the query axis with: `None` (all rows — skip the indexing entirely), a
    `slice` when `idx` is one CONTIGUOUS ascending run (indexing is then a
    view, no gather-copy), or an on-device int64 index tensor otherwise.

    Module-level, not a closure inside `run_compute`, so the contiguity guard
    is directly testable: `slice(idx[0], idx[-1] + 1)` is only equivalent to
    `idx` when `idx` has no gaps, and a run whose subsets are contiguous —
    which is what you get from a queries file sorted by query set, i.e. most
    fixtures — cannot tell the two apart.
    """
    if idx is None:
        return None
    # Unit-step ascending, checked element-wise: with `_vt_row_layout` an index
    # array need not be sorted, and `[0, 2, 1, 3]` passes the endpoint test.
    if len(idx) and bool(np.all(np.diff(idx) == 1)):
        return slice(int(idx[0]), int(idx[-1]) + 1)
    import torch

    return torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64)).to(device)


def _positions_in(rows: np.ndarray, order: np.ndarray | None, n_q: int) -> np.ndarray:
    """Find each row's position in order, or use its original position
    if order is None. Raise an error if any row is missing."""
    rows = np.asarray(rows, dtype=np.int64)
    if order is None:
        return rows
    inv = np.full(n_q, -1, dtype=np.int64)
    inv[order] = np.arange(len(order), dtype=np.int64)
    pos = inv[rows]
    if len(pos) and int(pos.min()) < 0:
        raise RuntimeError("query row layout: a search's row is missing from "
                           "the matrix it indexes")
    return pos


def _contiguous_order(sets: list[np.ndarray], universe: np.ndarray):
    """Find a deterministic row order that keeps every subset contiguous,
    or return (None, reason).

    Supports disjoint and nested subsets, including whole-file searches.
    Uses a depth-first ordering that preserves file order when possible.

    Overlapping subsets that are not nested are unsupported, even if a
    valid ordering exists. In that case, the caller keeps file order.
    """
    # Distinct sets, largest first (ties: smallest first row, then content).
    uniq: dict[bytes, np.ndarray] = {}
    for s in sets:
        uniq.setdefault(np.asarray(s, dtype=np.int64).tobytes(),
                        np.asarray(s, dtype=np.int64))
    uniq.setdefault(universe.astype(np.int64).tobytes(), universe.astype(np.int64))
    nodes = sorted(uniq.values(),
                   key=lambda a: (-len(a), int(a[0]) if len(a) else -1, a.tobytes()))
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            n_in = len(np.intersect1d(a, b, assume_unique=True))
            if n_in not in (0, len(b)):
                return None, (
                    f"two searches' row subsets properly overlap ({n_in} shared "
                    f"of {len(a)} and {len(b)} rows): not laminar")
    # Parent = the smallest earlier (hence not smaller) node containing it.
    children: list[list[int]] = [[] for _ in nodes]
    for j in range(1, len(nodes)):
        parent = 0
        for i in range(j - 1, -1, -1):
            if len(np.intersect1d(nodes[i], nodes[j], assume_unique=True)) == len(nodes[j]):
                parent = i
                break
        children[parent].append(j)

    out: list[np.ndarray] = []

    def walk(i: int) -> None:
        kids = children[i]
        covered = (np.concatenate([nodes[k] for k in kids]) if kids
                   else np.zeros(0, dtype=np.int64))
        leftover = np.setdiff1d(nodes[i], covered, assume_unique=True)
        # Children by first row; each is placed before the first leftover row
        # greater than its own first row (children are disjoint from leftover).
        kids = sorted((k for k in kids if len(nodes[k])), key=lambda k: int(nodes[k][0]))
        at = 0
        for k in kids:
            cut = int(np.searchsorted(leftover, nodes[k][0]))
            if cut > at:
                out.append(leftover[at:cut])
                at = cut
            walk(k)
        if at < len(leftover):
            out.append(leftover[at:])

    walk(0)
    order = np.concatenate(out) if out else np.zeros(0, dtype=np.int64)
    # Post-conditions, cheap next to the query matrix: a permutation of the
    # universe in which every set is one block.
    if not np.array_equal(np.sort(order), universe):
        raise RuntimeError("query row layout: order is not a permutation of the rows")
    inv = np.full(int(universe[-1]) + 1 if len(universe) else 0, -1, dtype=np.int64)
    inv[order] = np.arange(len(order), dtype=np.int64)
    for s in sets:
        p = np.sort(inv[np.asarray(s, dtype=np.int64)])
        if len(p) and int(p[-1]) - int(p[0]) != len(p) - 1:
            raise RuntimeError("query row layout: a set is not contiguous")
    return order, None


def _vt_row_layout(vt_specs: list[int], spec_rows: list, vt_union, n_q: int):
    """Choose the query row order for one vector type.

    Return (order, status, reason). order is the reordered file rows,
    or None to keep the current layout.

    status is "file_order" if searches are already contiguous,
    "reordered" if rows were rearranged, or "fallback" if no valid
    order was found. Non-contiguous searches then use gathers
    and cannot use two-pass scoring.
    """
    universe = (np.arange(n_q, dtype=np.int64) if vt_union is None
                else np.asarray(vt_union, dtype=np.int64))
    sets = [universe if spec_rows[m] is None else np.asarray(spec_rows[m], dtype=np.int64)
            for m in vt_specs]
    pos = np.full(n_q, -1, dtype=np.int64)
    pos[universe] = np.arange(len(universe), dtype=np.int64)
    if all(len(s) == 0 or bool(np.all(np.diff(pos[s]) == 1)) for s in sets):
        return None, "file_order", None
    if os.environ.get("NOVA_BF_NO_ROW_REORDER"):
        return None, "fallback", "NOVA_BF_NO_ROW_REORDER is set"
    order, why = _contiguous_order(sets, universe)
    if order is None:
        return None, "fallback", why
    return order, "reordered", None


# Check widths 1–64 and two larger slices using the actual query shape.
# CPU GEMM results can depend on row order at certain widths, so the
# self-check catches cases where reordering would change scores.
_REORDER_CHECK_WIDTHS = tuple(range(1, 65)) + (128, 512)


def _reorder_bit_check(Q_file, Q_perm, order, vt_union) -> str | None:
    """Check whether reordering query rows preserves identical score and norm
    bits on this device. Return None if it does, or a reason if not.

    Uses fixed-seed synthetic corpus data, so this is a sampled check,
    not a proof."""
    import torch

    src = (np.asarray(order, dtype=np.int64) if vt_union is None
           else np.searchsorted(np.asarray(vt_union), order).astype(np.int64))
    src_t = torch.from_numpy(src).to(Q_file.device)
    if not torch.equal(Q_file.index_select(0, src_t), Q_perm):
        return "reorder self-check: permuted matrix is not a row permutation"
    if not torch.equal(Q_file.norm(dim=1).index_select(0, src_t),
                       Q_perm.norm(dim=1)):
        return "reorder self-check: query norms depend on row position on this device"
    g = torch.Generator(device="cpu").manual_seed(0x5EED)
    d = int(Q_file.shape[1])
    for w in _REORDER_CHECK_WIDTHS:
        C = torch.randn((w, d), generator=g, dtype=torch.float32).to(Q_file.device)
        same = torch.equal((Q_file @ C.T).index_select(0, src_t), Q_perm @ C.T)
        del C
        if not same:
            return (f"reorder self-check: GEMM bits depend on row position on "
                    f"this device (d={d}, width={w})")
    return None


def _permuted_query_matrix(Q_np: np.ndarray, order: np.ndarray, vt_union, device):
    """Move Q_np to the device as FP32, with rows arranged in order.
    Copy in chunks to avoid a second full-size host matrix.
    Sparse queries are densified before transfer."""
    import torch

    src = (np.asarray(order, dtype=np.int64) if vt_union is None
           else np.searchsorted(np.asarray(vt_union), order).astype(np.int64))
    n, d = len(src), (Q_np.shape[1] if Q_np.ndim == 2 else 0)
    out = torch.empty((n, d), dtype=torch.float32, device=device)
    step = max(1, (64 << 20) // max(1, d * 4))
    for i in range(0, n, step):
        out[i:i + step] = torch.from_numpy(
            np.ascontiguousarray(Q_np[src[i:i + step]], dtype=np.float32))
    return out


def _validate_query_filter_cols(
    qstore: Store, filter_cols: list[str], subset_cols: list[str] = (),
) -> None:
    """Fail fast with a clear message if a per-query filter condition
    (`match_from_query`/`range_from_query`/`match_text_from_query`) or a
    `SearchSpec.rows` selector (`rows.column`) names a queries column that
    doesn't exist — rather than letting a typo surface deep inside
    `load_queries`/`load_queries_sparse` as a generic pyarrow `ArrowInvalid`
    about a missing `FieldRef`. Peeks at the FIRST queries file's schema only
    (metadata read, no row data) since every queries file in a run is assumed
    to share one schema.

    `subset_cols` is the `rows.column` subset of `filter_cols` (they travel
    together from here on — see `run_compute`), passed separately ONLY so the
    error names the config key the reader actually has to go fix: pointing a
    misspelled `rows: {column: …}` at `match_from_query` sends them looking in
    the wrong place."""
    if not filter_cols:
        return
    files = qstore.list_parquets()
    if not files:
        return  # let the empty-queries-store case surface downstream as usual
    import pyarrow.parquet as pq

    schema_names = set(pq.ParquetFile(files[0].read_path, filesystem=qstore.fs).schema_arrow.names)
    missing = sorted(c for c in filter_cols if c not in schema_names)
    if missing:
        subset = set(subset_cols)
        missing_rows = sorted(c for c in missing if c in subset)
        missing_filter = sorted(c for c in missing if c not in subset)
        parts = []
        if missing_filter:
            parts.append(
                f"{missing_filter} referenced by a per-query filter "
                "(match_from_query/range_from_query/match_text_from_query)"
            )
        if missing_rows:
            parts.append(f"{missing_rows} referenced by a `rows` selector (rows.column)")
        raise ValueError(
            f"queries file is missing column(s): {' and '.join(parts)} "
            f"— available columns: {sorted(schema_names)}"
        )


def _validate_corpus_filter_fields(specs, corpus_files, cstore: Store) -> None:
    """Fail before the scan if the FIRST corpus file lacks a filtered field or
    holds one as a list column (see `filters.check_corpus_filter_columns`).
    Later files get the same check in the reader, against the table it has
    already decoded, so this footer read is the only extra IO."""
    users = filters_mod.filter_field_users(
        [(s.name, s.filter) for s in specs if s.filter is not None])
    if not users or not corpus_files:
        return
    f = corpus_files[0]
    filters_mod.check_corpus_filter_columns(users, cstore.read_schema(f.read_path), f.key)


def _explain_corpus_read_error(exc: BaseException, field_users, cstore: Store, f) -> None:
    """A corpus read failed. If the cause is a filtered field this file does
    not have, raise the explicit error instead of pyarrow's `No match for
    FieldRef` (chained to it); otherwise return so the caller re-raises the
    original. Reads the footer only on this failure path."""
    if not field_users:
        return
    try:
        schema = cstore.read_schema(f.read_path)
    except Exception:
        return
    if any(c not in schema.names for c in field_users):
        filters_mod.check_corpus_filter_columns(field_users, schema, f.key)


def _validate_match_types(specs, qstore: Store, corpus_files, cstore: Store, cfg) -> None:
    """Validate match predicate types using the first query and corpus file schemas."""
    named = [(s.name, s.filter) for s in specs if s.filter is not None]
    if not any(c.match_from_query is not None or c.match is not None
               for _, f in named for c in f.all_conditions()):
        return
    qfiles = qstore.list_parquets()
    if not qfiles or not corpus_files:
        return
    import pyarrow.parquet as pq

    qschema = pq.ParquetFile(qfiles[0].read_path, filesystem=qstore.fs).schema_arrow
    cschema = pq.ParquetFile(corpus_files[0].read_path, filesystem=cstore.fs).schema_arrow
    filters_mod.check_match_types(
        named, cschema, qschema,
        skip_fields=set(normalize_date_fields(cfg.corpus.date_fields)),
        skip_query_cols=set(normalize_date_fields(cfg.queries.date_fields)))


def _select_device(torch) -> str:
    """Which torch device this run scores on: CUDA when present, else CPU.

    `NOVA_BF_DEVICE` overrides the choice (`cpu` or `cuda`). It exists for the
    parity harness (tests/parity), which needs to pin a GPU box to `cpu` to
    check that both devices produce the same ground truth from the same input.
    """
    want = os.environ.get("NOVA_BF_DEVICE", "").strip().lower()
    if not want:
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want not in ("cpu", "cuda"):
        raise ValueError(
            f"NOVA_BF_DEVICE={want!r} is not a device nova-bf scores on "
            "— use 'cpu' or 'cuda' (or unset it to auto-select)"
        )
    if want == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("NOVA_BF_DEVICE='cuda' but torch reports no CUDA device")
    return want


class _ScanReads:
    """Coordinate file handoff between reader threads and the in-order consumer.

    Window permits limit files in flight to 2 * io_workers across reading,
    filtering, and buffering. Each permit is released when the consumer
    takes the file, keeping the unbounded pending queue in check.
    """

    def __init__(self, mine, io_workers: int):
        self.work: Queue = Queue()
        for item in mine:
            self.work.put(item)
        self.fq: Queue = Queue(maxsize=io_workers * 2)
        self.window = Semaphore(io_workers * 2)
        self.pending: dict[int, tuple] = {}

    def claim(self):
        """The next `(gidx, file)` to read, holding a window permit; None when
        no file is left (the permit is given back)."""
        self.window.acquire()
        try:
            return self.work.get_nowait()
        except Empty:
            self.window.release()
            return None

    def _fetch_or_raise(self) -> tuple:
        it = self.fq.get()
        if isinstance(it, Exception):
            # The cause's text is repeated in the message: a validation
            # error (missing/list filter field, bad sparse row, non-finite
            # vector) is the useful part, and a CLI may print only str().
            raise RuntimeError(
                "a reader thread failed while reading/decoding a corpus file, or a "
                "build thread while filtering/compacting it: "
                f"{type(it).__name__}: {it}"
            ) from it
        return it

    def take(self, want_gidx: int) -> tuple:
        """The item for file `want_gidx`, in file order (see `_next_in_order`);
        its window permit goes back, so a reader may start another file."""
        item = _next_in_order(want_gidx, self.pending, self._fetch_or_raise)
        self.window.release()
        return item


def io_read_ahead_setting():
    """`params.io_read_ahead` as configured for this run (True, False or
    "auto"), overridden by NOVA_BF_IO_READ_AHEAD (1/0/auto)."""
    from nova_bf.io import _env_bool

    raw = os.environ.get("NOVA_BF_IO_READ_AHEAD", "").strip().lower()
    if raw == "auto":
        return "auto"
    return _env_bool("NOVA_BF_IO_READ_AHEAD", _READ_AHEAD_CFG["setting"])


def resolve_read_ahead(cstore, files, columns) -> dict:
    """Whether this scan reads ahead: `{"on", "setting", "why"}`.

    An explicit setting (`io_read_ahead_setting`) is taken as is. "auto" is on
    unless the columns read besides the vectors (`columns`: the filter
    fields, see `_scan_read_ahead`) of the scan's first file take more than
    READ_AHEAD_AUTO_MAX_COLUMN_BYTES compressed (its footer, one read): read
    ahead, a reader would then hold a second file's columns for no gain. The
    first file stands for the corpus (corpus files are written alike)."""
    setting = io_read_ahead_setting()
    if setting != "auto":
        return {"on": bool(setting), "setting": setting, "why": "set"}
    if not columns or not files:
        return {"on": True, "setting": "auto", "why": "no columns besides the vectors"}
    try:
        n = columns_compressed_bytes(cstore.read_metadata(files[0].read_path), columns)
    except Exception as e:  # the read itself reports an unreadable file
        return {"on": True, "setting": "auto", "why": f"footer unreadable ({type(e).__name__})"}
    on = n <= READ_AHEAD_AUTO_MAX_COLUMN_BYTES
    return {"on": on, "setting": "auto",
            "why": f"other columns {n} B per file {'<=' if on else '>'} "
                   f"{READ_AHEAD_AUTO_MAX_COLUMN_BYTES} B"}


# params.io_read_ahead for the run being set up (see `_configure_rust_fetch`),
# and what the last scan set up resolved it to (`resolve_read_ahead`).
_READ_AHEAD_CFG = {"setting": "auto", "resolved": None}


class _Gate:
    """One io_worker's turn at the downloads: held from a file's claim until
    that file's downloads are over (`FileDownloads.done`)."""

    def __init__(self):
        self._lock = Lock()
        self._cur: FileDownloads | None = None

    def take(self) -> FileDownloads:
        while True:
            with self._lock:
                cur = self._cur
                if cur is None or cur.done():
                    self._cur = dl = FileDownloads()
                    return dl
            # the holder's file: its native reads raise its flags from their
            # own threads, so this waits with the GIL released and wakes as
            # the last download lands
            cur.wait()


class _ReadGates:
    """Read-ahead: each io_worker is two reader threads sharing one gate.

    A thread takes its worker's gate before it claims a file; the gate opens
    again as soon as every download of that file has landed
    (`FileDownloads`: the native reads raise it as their last column chunk
    lands, before its decode; a column fetch once its bytes are in, before
    pyarrow decodes them), so the other thread starts the next file's footer
    and downloads while this one finishes the file (last decodes, checks,
    date columns, the hand-off). Each worker so downloads one file at a time,
    as without read-ahead, and is at most one file ahead; the window
    (`_ScanReads`) and, with filters, the uncompacted cap still bound the
    files in flight.

    Without read-ahead: one thread per worker and no gate.
    """

    def __init__(self, io_workers: int, on: bool):
        self.threads = io_workers * (2 if on else 1)
        self._gates = [_Gate() for _ in range(io_workers)] if on else None

    def take(self, i: int) -> FileDownloads | None:
        """Block until reader thread `i` may claim and download a file; return
        the file's `FileDownloads` (the reader must `finish()` it once the
        file is over), or None without read-ahead."""
        if self._gates is None:
            return None
        return self._gates[i // 2].take()


@dataclass
class _CorpusRead:
    """The per-run settings a reader thread reads and decodes each corpus file
    with (see `_read_corpus_file`); the sparse fields are the queries' (vocab,
    sign and smallest positive value), unused without a sparse search."""
    cstore: Store
    vts_needed: list
    dense_col: str | None
    sparse_col: str | None
    multivector_col: str | None
    id_col: str | None
    filter_cols: list
    filter_users: dict
    read_cols: list
    read_col_groups: dict | None
    read_timing: bool
    use_native_dense: bool
    use_native_fetch: bool
    corpus_date_fmts: object
    use_native_sparse: bool = False
    use_native_multivector: bool = False
    need_sparse_norms: bool = False
    sparse_q_nonneg: bool = False
    sparse_q_min_pos: float = float("inf")
    query_vocab: object = None
    query_vocab_lut: object = None
    # set by the scan's setup (`_scan_read_ahead`): read-ahead as resolved,
    # and the columns' fetch beside the dense read (params.rust_fetch_overlap,
    # whose auto follows read-ahead)
    read_ahead: bool = False
    overlap_fetch: bool = False
    # The `host_pool.DenseHostPool` native dense reads decode into, or None
    # for a fresh array per file.
    dense_pool: object = None
    # The sparse host pool remapped sparse files are placed in
    # (`nova_bf.sparse_host_pool`), or None for the file's own arrays.
    sparse_pool: object = None


def _corpus_read_columns(vts_needed, dense_col, sparse_col, multivector_col, id_col,
                         filter_cols):
    """The corpus columns a scan reads and how: `(read_cols, read_timing,
    use_native_dense, use_native_sparse, use_native_multivector, use_native_fetch,
    read_col_groups)`."""
    read_cols = list(dict.fromkeys(
        ([dense_col] if "dense" in vts_needed else [])
        + ([sparse_col] if "sparse" in vts_needed else [])
        + ([multivector_col] if "multivector" in vts_needed else [])
        + ([id_col] if id_col else [])
        + filter_cols
    ))
    # Optional read-phase profiling, grouped by column shape/type so timings remain 
    # meaningful across corpora with different column names.
    read_timing = profiling.read_timing_on()
    # Use native dense reads when enabled and the column is needed only
    # for dense search. Read profiling always uses PyArrow.
    use_native_dense = (
        "dense" in vts_needed and rust_fetch_dense_enabled() and not read_timing
        and read_cols.count(dense_col) == 1
        and dense_col not in ([id_col] if id_col else []) + filter_cols
        and dense_col not in (
            ([sparse_col] if "sparse" in vts_needed else [])
            + ([multivector_col] if "multivector" in vts_needed else []))
    )
    if use_native_dense:
        logger.info("dense corpus column %r: rust_fetch read path (params.rust_fetch_dense)", dense_col)
    # Same rule for the native sparse read (params.rust_fetch_sparse).
    use_native_sparse = (
        "sparse" in vts_needed and rust_fetch_sparse_enabled() and not read_timing
        and read_cols.count(sparse_col) == 1
        and sparse_col not in ([id_col] if id_col else []) + filter_cols
        and sparse_col not in (
            ([dense_col] if "dense" in vts_needed else [])
            + ([multivector_col] if "multivector" in vts_needed else []))
    )
    if use_native_sparse:
        logger.info("sparse corpus column %r: rust_fetch read path (params.rust_fetch_sparse)",
                    sparse_col)
    # Same rule for the native multivector read (params.rust_fetch_multivector).
    use_native_multivector = (
        "multivector" in vts_needed and rust_fetch_multivector_enabled() and not read_timing
        and read_cols.count(multivector_col) == 1
        and multivector_col not in ([id_col] if id_col else []) + filter_cols
        and multivector_col not in (
            ([dense_col] if "dense" in vts_needed else [])
            + ([sparse_col] if "sparse" in vts_needed else []))
    )
    if use_native_multivector:
        logger.info("multivector corpus column %r: rust_fetch read path "
                    "(params.rust_fetch_multivector)", multivector_col)
    # Native DOWNLOAD (pyarrow still decodes) for the columns pyarrow reads
    # (params.rust_fetch_columns; see Store.read_columns_fetched).
    use_native_fetch = rust_fetch_columns_enabled() and not read_timing
    if use_native_fetch:
        logger.info("corpus columns read by pyarrow: rust_fetch download (params.rust_fetch_columns)")
    read_col_groups = {
        "dense": [dense_col] if "dense" in vts_needed else [],
        "sparse": [sparse_col] if "sparse" in vts_needed else [],
        "multivector": [multivector_col] if "multivector" in vts_needed else [],
        "text": [c for c in filter_cols if c in ("text", "url")],
        "other": [c for c in read_cols
                  if c not in (dense_col, sparse_col, multivector_col)
                  and c not in ("text", "url")],
    } if read_timing else None
    return (read_cols, read_timing, use_native_dense, use_native_sparse,
            use_native_multivector, use_native_fetch, read_col_groups)

def _read_corpus_file(rd: "_CorpusRead", gidx: int, f, downloads=None) -> list:
    """Read and decode a corpus file for the filter-build stage (see
    `_read_corpus_file_body`), releasing the file's pool buffer if that
    fails: nothing has read it yet."""
    held: dict = {}
    try:
        return _read_corpus_file_body(rd, gidx, f, downloads, held)
    except BaseException:
        if held.get("dense_buffer") is not None:
            held.pop("dense_buffer").release()
        if held.get("sparse_buffer") is not None:
            held.pop("sparse_buffer").release()
        raise


def _read_corpus_file_body(rd: "_CorpusRead", gidx: int, f, downloads, held: dict) -> list:
    """Read and decode a corpus file for the filter-build stage.

    `table` holds only filter columns (None if no table is needed).
    `arrs` holds decoded vectors by vector type, and under "dense_buffer"
    the `host_pool.HostBuffer` the dense vectors were decoded into (when
    `rd.dense_pool` is set and the read was native). The caller owns that
    buffer and releases it once nothing reads the vectors any more; if this
    function raises, it has released it already.
    `downloads` (read-ahead's `FileDownloads`), if given, is raised once every
    download of the file has landed: the last of the reader's own reads gets
    `downloads.main` (a native read raises it as its last chunk lands, before
    that chunk decodes; a column fetch once its bytes are in, before pyarrow
    decodes them), a column fetch run beside the dense read its own flag, and
    `main` is raised here at the latest once the file's reads are over (or
    failed), before the checks and decodes that need no network.
    """
    cstore, vts_needed, dense_col = rd.cstore, rd.vts_needed, rd.dense_col
    sparse_col, multivector_col, id_col = rd.sparse_col, rd.multivector_col, rd.id_col
    filter_cols, filter_users, read_cols = rd.filter_cols, rd.filter_users, rd.read_cols
    read_col_groups, read_timing = rd.read_col_groups, rd.read_timing
    use_native_dense, use_native_fetch = rd.use_native_dense, rd.use_native_fetch
    use_native_sparse, use_native_mv = rd.use_native_sparse, rd.use_native_multivector
    corpus_date_fmts, need_sparse_norms = rd.corpus_date_fmts, rd.need_sparse_norms
    sparse_q_nonneg, sparse_q_min_pos = rd.sparse_q_nonneg, rd.sparse_q_min_pos
    query_vocab, query_vocab_lut = rd.query_vocab, rd.query_vocab_lut
    t0 = time.perf_counter()
    # Optional per-file read timing
    rt: dict | None = None
    
    # Native dense / sparse reads return decoded vectors; PyArrow reads only
    # the remaining columns to avoid downloading vector data twice.
    # None triggers the PyArrow fallback.
    # The other columns' native download and pyarrow decode, run beside the
    # native dense or multivector read: started once that read has pinned the
    # object version (so both halves read the same version), joined below
    # where the serial path would fetch them. Only when that read is the one
    # native vector read: the columns are then fixed before the read starts.
    overlap_vec = None
    if rd.overlap_fetch and use_native_fetch and not use_native_sparse:
        if use_native_dense and not use_native_mv:
            overlap_vec = dense_col
        elif use_native_mv and not use_native_dense:
            overlap_vec = multivector_col
    overlap_cols = ([c for c in read_cols if c != overlap_vec]
                    if overlap_vec is not None else [])
    cols_job = None
    main = downloads.main if downloads is not None else None

    def dense_dest(n_rows, dim, dtype):
        # The pool buffer the native dense read decodes into, kept in `held`
        # so a failure releases it.
        buf = held["dense_buffer"] = rd.dense_pool.acquire(n_rows * dim * dtype.itemsize)
        return buf.array((n_rows, dim), dtype)

    def start_cols(etag):
        nonlocal cols_job
        part = downloads.add() if downloads is not None else None

        def fetch():
            try:
                return cstore.read_columns_fetched(
                    f.read_path, overlap_cols, etag=etag,
                    on_landed=part.set if part is not None else None)
            finally:
                if part is not None:
                    part.set()
        cols_job = Background(fetch)

    try:
        # vector type -> its natively decoded vectors, all of one object version
        native: dict = {}
        native_etag = None
        if use_native_dense:
            # The dense read is this reader's last download when nothing is
            # read after it: no native sparse read, and the other columns
            # (if any) fetched beside it.
            dense_last = not use_native_sparse and not use_native_mv and (
                overlap_cols or not [c for c in read_cols if c != dense_col])
            # The reader checks every decoded value is finite (as
            # `check_finite` below does for a pyarrow-decoded file).
            got = cstore.read_dense_versioned(
                f.read_path, dense_col, on_pinned=start_cols if overlap_cols else None,
                landed=main if dense_last else None,
                dest=dense_dest if rd.dense_pool is not None else None,
                finite_source=f"corpus file {f.key}")
            if got is not None:
                native["dense"], native_etag = got
            elif held.get("dense_buffer") is not None:
                # Fell back to pyarrow after taking a buffer: nothing read it.
                held.pop("dense_buffer").release()
            if got is None and cols_job is not None:
                # The dense read fell back after the columns started: the
                # fallback below reads every column again, so drop these
                # first (never both in memory at once).
                cols_job.discard()
                cols_job = None
        if use_native_sparse:
            # Pinned to the dense read's version, if there was one (None, and
            # so a pyarrow read of the column, if the file changed since).
            sparse_last = not [c for c in read_cols if c != sparse_col
                               and not (c == dense_col and "dense" in native)]
            got = cstore.read_sparse_versioned(f.read_path, sparse_col, etag=native_etag,
                                               landed=main if sparse_last else None)
            if got is not None:
                native["sparse"] = got[0]
                if "dense" not in native:
                    native_etag = got[1]
        if use_native_mv:
            # Pinned to an earlier native read's version, if any. The last
            # download when the columns left (if any) are fetched beside it.
            mv_rest = [c for c in read_cols if c != multivector_col
                       and not (c == dense_col and "dense" in native)
                       and not (c == sparse_col and "sparse" in native)]
            got = cstore.read_multivector_versioned(
                f.read_path, multivector_col, etag=native_etag,
                on_pinned=start_cols if overlap_cols else None,
                landed=main if (overlap_cols or not mv_rest) else None)
            if got is not None:
                native["multivector"] = got[0]
                if native_etag is None:
                    native_etag = got[1]
            elif cols_job is not None:
                # As for dense: the fallback reads every column again.
                cols_job.discard()
                cols_job = None
        got = None
        native_cols = {"dense": dense_col, "sparse": sparse_col, "multivector": multivector_col}
        if read_timing:
            table, rt = profiling.fetch_and_decode(
                cstore, f.read_path, read_cols, read_col_groups)
        elif native:
            rest_cols = [c for c in read_cols
                         if c not in [native_cols[vt] for vt in native]]
            table = None
            fetch_pinned = False
            if rest_cols:
                # Native download pinned to the SAME version as the
                # native vector reads (None if that version is gone);
                # already running if it overlaps the dense read.
                if cols_job is not None and rest_cols == overlap_cols:
                    job, cols_job = cols_job, None
                    fetched = job.result()
                    job = None
                else:
                    fetched = (cstore.read_columns_fetched(
                        f.read_path, rest_cols, etag=native_etag,
                        on_landed=main.set if main is not None else None)
                               if use_native_fetch else None)
                if fetched is not None:
                    table, fetch_pinned = fetched[0], True
                else:
                    table = cstore.read_columns(f.read_path, rest_cols, ranged=False)
                # Never keep a second reference to the table: the
                # reader drops it before compaction (peak memory).
                fetched = None
            if (table is not None and not fetch_pinned
                    and not cstore.same_version(f.read_path, native_etag)):
                # Rewritten between the two reads: never pair one
                # version's ids/filters with another's vectors.
                # Read everything again in ONE pyarrow read.
                logger.warning("%s changed during the read; re-reading it with "
                               "pyarrow", f.key)
                native = {}
                table = cstore.read_columns(f.read_path, read_cols)
            if table is not None:
                for vt, vec in native.items():
                    n_native = vec.shape[0] if vt == "dense" else len(vec[0]) - 1
                    if len(table) != n_native:
                        raise ValueError(
                            f"{f.key}: native {vt} read gave {n_native} "
                            f"rows but the other columns have {len(table)}"
                        )
        else:
            fetched = (cstore.read_columns_fetched(
                f.read_path, read_cols, on_landed=main.set if main is not None else None)
                       if use_native_fetch else None)
            table = (fetched[0] if fetched is not None
                     else cstore.read_columns(f.read_path, read_cols))
            fetched = None  # see above: no second reference to the table
    except Exception as exc:
        # A filtered field this file lacks: say so (field, file) instead
        # of pyarrow's bare `No match for FieldRef`.
        _explain_corpus_read_error(exc, filter_users, cstore, f)
        raise
    finally:
        # Not joined above (the dense read raised): wait for the columns and
        # drop them, so their read never outlives this file's. The dense
        # read's error is the one raised, as when the reads ran in turn.
        if cols_job is not None:
            cols_job.discard()
            cols_job = None
        if main is not None:
            main.set()
    # Per-file twin of the start-up check: a filtered field must not be
    # a list column in ANY file. The schema is already decoded -- free.
    if table is not None and filter_users:
        filters_mod.check_corpus_filter_columns(filter_users, table.schema, f.key)

    # Normalize declared datetime columns before any filter reads them.
    ts = time.perf_counter()
    if table is not None:
        table = convert_table_date_columns(table, corpus_date_fmts)
    if rt is not None:
        rt["dates"] = time.perf_counter() - ts

    # Decode each vector type once per file and share it across its specs.
    arrs: dict[str, object] = {}
    ts = time.perf_counter()
    if "dense" in vts_needed:
        if "dense" in native:
            # Checked finite by the reader as it decoded.
            arrs["dense"] = native.pop("dense")
        else:
            arrs["dense"] = dense_to_2d(table[dense_col])
            check_finite(arrs["dense"], f"corpus file {f.key}", dense_col)
            if held.get("dense_buffer") is not None:
                # The native vectors were dropped (the file changed between
                # its reads and was read again with pyarrow).
                held.pop("dense_buffer").release()
    if rt is not None:
        # Recorded only when the stage RAN
        if "dense" in vts_needed:
            rt["dense_cast"] = time.perf_counter() - ts
        ts = time.perf_counter()
    if "multivector" in vts_needed:
        arrs["multivector"] = (native.pop("multivector") if "multivector" in native
                               else multivector_to_ragged(table[multivector_col]))
        check_finite(arrs["multivector"][1], f"corpus file {f.key}",
                     multivector_col, row_offsets=arrs["multivector"][0])
        if rt is not None:
            rt["multivector_cast"] = time.perf_counter() - ts
    if rt is not None:
        ts = time.perf_counter()
    if "sparse" in vts_needed:
        # Time sparse decode, norms/gate, and vocab remap separately.
        sp_offsets, sp_idx, sp_val = (native.pop("sparse") if "sparse" in native
                                      else sparse_to_coo_parts(
            table[sparse_col],
            source=f"corpus file {f.key} (corpus.sparse_column `{sparse_col}`)"))
        # The native remap looks at every value anyway and reports a
        # non-finite one, so the separate pass over them is left to it.
        native_remap = False
        if query_vocab is not None:
            why = _native_remap_reason(sp_offsets, sp_idx, sp_val, query_vocab,
                                       query_vocab_lut)
            if why is None:
                native_remap = True
            else:
                _native_remap_declined(why)
        # Original (pre-remap) values: a NaN anywhere in the file
        # is an error, even on a token no query uses.
        if not native_remap:
            check_finite(sp_val, f"corpus file {f.key}", f"{sparse_col}.values",
                         row_offsets=sp_offsets)
        if rt is not None:
            rt["sparse_decode"] = time.perf_counter() - ts
            ts = time.perf_counter()
        # Norms/gate use the original, unremapped sparse values.
        sp_norms = _sparse_file_norms(sp_offsets, sp_idx, sp_val) if need_sparse_norms else None
        if rt is not None:
            rt["sparse_norms"] = time.perf_counter() - ts
            ts = time.perf_counter()
        sp_gate = _zero_gate_file_ok(sp_val, sparse_q_nonneg, sparse_q_min_pos)
        if rt is not None:
            rt["sparse_gate"] = time.perf_counter() - ts
            ts = time.perf_counter()
        raw_nnz = int(len(sp_idx))
        remapped = None
        pool_declined = False
        if native_remap:
            remapped, pool_declined = _remap_sparse_native(
                sp_offsets, sp_idx, sp_val, query_vocab, query_vocab_lut, rd.sparse_pool)
            if remapped is not None and remapped["buffer"] is not None:
                held["sparse_buffer"] = remapped["buffer"]
            if remapped is None or not remapped["finite"]:
                # Raises for a non-finite value, naming its rows.
                check_finite(sp_val, f"corpus file {f.key}", f"{sparse_col}.values",
                             row_offsets=sp_offsets)
            if remapped is not None and not remapped["finite"]:
                if held.get("sparse_buffer") is not None:
                    held.pop("sparse_buffer").release()
                remapped = None
        sp_range = None
        if remapped is not None:
            sp_offsets, sp_idx, sp_val = (remapped["offsets"], remapped["indices"],
                                          remapped["values"])
            sp_range = remapped["range"]
            if remapped["buffer"] is not None:
                arrs["sparse_pool_offsets"] = remapped["pool_offsets"]
        else:
            # The scan always has a query vocabulary; `read_corpus` (no queries)
            # has none and stops at the decoded file.
            if query_vocab is not None:
                sp_offsets, sp_idx, sp_val = _remap_sparse_file(
                    sp_offsets, sp_idx, sp_val, query_vocab, query_vocab_lut
                )
            if rd.sparse_pool is not None and not pool_declined:
                # Place the file's final CSR arrays in a pool buffer, here in the
                # reader thread, so the scan thread copies slices to the GPU
                # straight from it. None: the file keeps its own arrays. A file
                # the pool already declined for the native remap is not offered
                # again (it is counted once).
                from nova_bf import sparse_host_pool

                packed = sparse_host_pool.pack(rd.sparse_pool, sp_offsets, sp_idx, sp_val)
                if packed is not None:
                    held["sparse_buffer"], pool_offsets, sp_idx, sp_val = packed
                    arrs["sparse_pool_offsets"] = pool_offsets
        if query_vocab is not None:
            _note_remap_nnz(f.key, raw_nnz, int(len(sp_idx)))
        arrs["sparse"] = (sp_offsets, sp_idx, sp_val, sp_norms, sp_gate)
        arrs["sparse_value_range"] = (sp_range if remapped is not None
                                      else _sparse_value_range(sp_val))
        if rt is not None:
            rt["sparse_remap"] = time.perf_counter() - ts
    if rt is not None:
        ts = time.perf_counter()

    # Keep IDs contiguous and aligned with `arrs`.
    ids = table[id_col].combine_chunks() if id_col else None
    if rt is not None:
        rt["ids"] = time.perf_counter() - ts

    # Keep only filter columns; vector/ID data is already retained elsewhere.
    # `table` is None only on the native path with no other
    # columns to read (no ids, filters or other vector types).
    n_rows_file = (len(table) if table is not None
                   else int(arrs["dense"].shape[0]) if "dense" in arrs
                   else len(arrs["sparse"][0]) - 1 if "sparse" in arrs
                   else len(arrs["multivector"][0]) - 1)
    ts = time.perf_counter()
    if filter_cols:
        table = table.select(filter_cols)
    if rt is not None:
        rt["select"] = time.perf_counter() - ts
    t1 = time.perf_counter()
    if rt is not None:
        rt["rows"] = n_rows_file
        rt["total"] = t1 - t0
        profiling.read_split_add({k: v for k, v in rt.items()
                         if k not in ("rows",)})
        mb = rt["bytes"] / 1e6

        # Build stage logging from the shared field list so instrumentation stays
        # in sync when stages are added or split.
        stages = " ".join(
            f"{k}={rt[k]:.3f}s" for k in profiling.READ_SPLIT_FIELDS
            if k in rt
        )
        logger.info(
            "read-split file=%s rows=%d MB=%.0f total=%.3fs "
            "(includes the per-column-group RE-READS below, which "
            "is why the stages do not sum to it) | fetch %s | %s | "
            "group re-reads: %s",
            f.key.rsplit("/", 1)[-1], n_rows_file, mb, rt["total"],
            ("ranged" if rt.get("fetch_mode")
             else "single-stream") + f" {mb / max(rt['fetch'], 1e-9):.0f} MB/s",
            stages,
            " ".join(
                f"{k[len('decode_parquet_'):]}={v:.3f}s"
                for k, v in sorted(rt.items())
                if k.startswith("decode_parquet_")
            ) or "none",
        )
    if held.get("dense_buffer") is not None:
        # From here the caller owns it.
        arrs["dense_buffer"] = held.pop("dense_buffer")
    if held.get("sparse_buffer") is not None:
        arrs["sparse_buffer"] = held.pop("sparse_buffer")
    return [gidx, f, table, arrs, ids, n_rows_file, t1 - t0]

def _configure_rust_fetch(cfg, io_workers: int | None) -> None:
    """The run's rust_fetch settings from `cfg.params` (see `configure_rust_fetch`),
    and its read-ahead setting (`params.io_read_ahead`, resolved per scan by
    `resolve_read_ahead`)."""
    _READ_AHEAD_CFG["setting"] = cfg.params.io_read_ahead
    _READ_AHEAD_CFG["resolved"] = None
    configure_rust_fetch(
        dense=cfg.params.rust_fetch_dense, sparse=cfg.params.rust_fetch_sparse,
        multivector=cfg.params.rust_fetch_multivector,
        columns=cfg.params.rust_fetch_columns, overlap=cfg.params.rust_fetch_overlap,
        concurrency=cfg.params.rust_fetch_concurrency,
        part_mib=cfg.params.rust_fetch_part_mib, chunks=cfg.params.rust_fetch_chunks,
        staging_mib=cfg.params.rust_fetch_staging_mib, threads=cfg.params.rust_fetch_threads,
        decode_threads=cfg.params.rust_fetch_decode_threads,
        backlog_mib=cfg.params.rust_fetch_backlog_mib,
        # the scan's reader count, resolved as the scan resolves it
        io_workers=max(1, io_workers if io_workers is not None else cfg.params.io_workers))


def read_corpus(cfg: BruteForceConfig, files: list[str] | None = None,
                io_workers: int | None = None, io_thread_count: int | None = None,
                cpu_thread_count: int | None = None, max_files: int | None = None):
    """Run nova-bf's corpus reader pipeline without queries, search, or GPU.

    Uses the same I/O configuration and reader threads as `run_compute`.
    Yields (gidx, file, n_rows) in file order, discarding decoded data
    before each yield.

    `files` overrides the corpus listing; `max_files` limits file count.
    Closing the iterator stops readers after their current reads finish.

    Sparse files are fetched, decoded and checked as the scan does, but not
    projected into the query vocabulary: that step needs the queries, and
    it is per-file compute rather than reading.

    A filtered config also reads the corpus fields its filters use, as the
    scan's readers do (same columns, same version as the vectors, dates
    converted), but evaluates no filter: there are no queries, and the scan
    evaluates filters in a separate stage after the read.
    """
    vts_needed = sorted({s.vector_type for s in cfg.searches})
    # the fields the scan's readers fetch for the filters (see run_compute)
    filter_cols = sorted({c for s in cfg.searches if s.filter for c in s.filter.fields()})
    filter_users = filters_mod.filter_field_users(
        [(s.name, s.filter) for s in cfg.searches if s.filter is not None])
    io_workers = max(1, io_workers if io_workers is not None else cfg.params.io_workers)
    _configure_rust_fetch(cfg, io_workers)
    configure_thread_pools(cfg, io_thread_count, cpu_thread_count)
    cstore = Store(cfg.corpus.path, ranged_get=cfg.params.io_ranged_get, s3=cfg.corpus.s3)
    if files is None:
        all_files = filter_corpus_files(cstore.list_parquets(), cfg.corpus.include,
                                        cfg.corpus.exclude)
    else:
        all_files = [ParquetFile(p, cstore._loader_key(p)) for p in files]
    mine = list(enumerate(all_files))
    if max_files is not None:
        mine = mine[:max_files]
    dense_col, id_col = cfg.corpus.dense_column, cfg.corpus.id_column
    sparse_col, multivector_col = cfg.corpus.sparse_column, cfg.corpus.multivector_column
    (read_cols, read_timing, use_native_dense, use_native_sparse, use_native_multivector,
     use_native_fetch, read_col_groups) = (
        _corpus_read_columns(vts_needed, dense_col, sparse_col, multivector_col, id_col,
                             filter_cols))
    rd = _CorpusRead(
        cstore=cstore, vts_needed=vts_needed, dense_col=dense_col, sparse_col=sparse_col,
        multivector_col=multivector_col, id_col=id_col, filter_cols=filter_cols,
        filter_users=filter_users,
        read_cols=read_cols, read_col_groups=read_col_groups, read_timing=read_timing,
        use_native_dense=use_native_dense, use_native_fetch=use_native_fetch,
        use_native_sparse=use_native_sparse, use_native_multivector=use_native_multivector,
        corpus_date_fmts=normalize_date_fields(cfg.corpus.date_fields))
    _scan_read_ahead(rd, mine)
    # The scan's reused decode buffers, never page-locked here (no GPU).
    if "dense" in vts_needed and use_native_dense:
        from nova_bf.host_pool import DenseHostPool

        rd.dense_pool = DenseHostPool(_dense_pool_count(io_workers))
    return _read_corpus_iter(rd, mine, io_workers)


def _scan_read_ahead(rd: _CorpusRead, mine) -> dict:
    """Resolve the scan's read-ahead (`resolve_read_ahead`) over the filter
    columns its readers fetch besides the vectors, and from it the columns'
    overlap (`rust_fetch_overlap_enabled`); sets `rd.read_ahead` /
    `rd.overlap_fetch`, records both for the run's result (`overlap`,
    `overlap_setting` beside read-ahead's keys) and logs them.

    The id column (corpus.id_column) is left out of the read-ahead rule: the
    benchmark harness resolves the same rule over the filter columns alone, and
    both must reach the same decision for the same file. The recorded overlap
    is the effective one: off when the scan has no overlapped read (the
    columns' fetch runs beside the one native dense or multivector read only,
    with native column downloads, no native sparse read, and columns besides
    that vector column)."""
    vector_cols = {rd.dense_col if "dense" in rd.vts_needed else None,
                   rd.sparse_col if "sparse" in rd.vts_needed else None,
                   rd.multivector_col if "multivector" in rd.vts_needed else None}
    others = [c for c in rd.read_cols if c not in vector_cols
              and (c != rd.id_col or c in rd.filter_cols)]
    res = resolve_read_ahead(rd.cstore, [f for _g, f in mine], others)
    rd.read_ahead = res["on"]
    # the one native vector read the columns' fetch can run beside
    vec = (rd.dense_col if rd.use_native_dense and not rd.use_native_multivector
           else rd.multivector_col if rd.use_native_multivector and not rd.use_native_dense
           else None)
    can_overlap = (vec is not None and rd.use_native_fetch and not rd.use_native_sparse
                   and any(c != vec for c in rd.read_cols))
    rd.overlap_fetch = can_overlap and rust_fetch_overlap_enabled(res["on"])
    res = {**res, "overlap": rd.overlap_fetch, "overlap_setting": rust_fetch_overlap_setting()}
    _READ_AHEAD_CFG["resolved"] = res
    logger.info("read-ahead %s (io_read_ahead %s: %s); columns' overlap %s "
                "(rust_fetch_overlap %s)", "on" if res["on"] else "off", res["setting"],
                res["why"], "on" if rd.overlap_fetch else "off", res["overlap_setting"])
    return res


def _read_corpus_iter(rd: _CorpusRead, mine, io_workers: int):
    sr = _ScanReads(mine, io_workers)
    gates = _ReadGates(io_workers, rd.read_ahead)

    def reader(i):
        while True:
            dl = gates.take(i)
            try:
                item = sr.claim()
                if item is None:
                    return
                try:
                    state = _read_corpus_file(rd, *item, downloads=dl)
                    # The decoded vectors are discarded unread.
                    buf = state[3].pop("dense_buffer", None)
                    if buf is not None:
                        buf.release()
                    buf = state[3].pop("sparse_buffer", None)
                    if buf is not None:
                        buf.release()
                    sr.fq.put((state[0], state[1], state[5]))
                    state = buf = None
                except Exception as exc:
                    sr.fq.put(exc)
                    return
            finally:
                if dl is not None:
                    dl.finish()

    threads = [Thread(target=reader, args=(i,), name="bf-read", daemon=True)
               for i in range(gates.threads)]
    for t in threads:
        t.start()
    try:
        for want_gidx, _f in mine:
            yield sr.take(want_gidx)
    finally:
        # Stop early: no new files, then wake every reader waiting for a permit
        # and drain what the others still hand over until all have returned.
        while True:
            try:
                sr.work.get_nowait()
            except Empty:
                break
        for _ in threads:
            sr.window.release()
        while any(t.is_alive() for t in threads):
            try:
                sr.fq.get(timeout=0.05)
            except Empty:
                pass
        if rd.dense_pool is not None:
            rd.dense_pool.close()


def configure_thread_pools(cfg, io_thread_count: int | None,
                          cpu_thread_count: int | None) -> tuple[int, int]:
    """Size pyarrow's IO and DECODE pools; return `(decode width, io width)`.

    Both are returned because the run manifest records them. The decode width
    is RESOLVED (0/unset becomes `_usable_cpu_count()`); the io width is the
    setting as given, so a 0 there means "left at Arrow's default" -- which the
    manifest reports as 0, not as the 8 the pool actually is.

    MUST run before the first parquet read of the run, not just before the
    corpus scan: the query loaders and `_sample_mean_doc_tokens` read ahead of
    it (the latter footers only, or one multivector column in its fallback). Those
    used to run against whatever pool the environment left behind -- a single
    thread under a GPU launcher's OMP_NUM_THREADS=1.

    The decode pool is the one that silently costs a large share of read time:
    pyarrow takes its default from OMP_NUM_THREADS, and a one-thread pool
    throttles every reader thread at once while looking exactly like an IO
    bottleneck. `_usable_cpu_count()` honours affinity and cgroup quota, so a
    container gets its own share rather than the host's core count.
    """
    import pyarrow as pa

    itc = io_thread_count if io_thread_count is not None else cfg.params.io_thread_count
    if itc and itc > 0:
        pa.set_io_thread_count(itc)
        logger.info("pyarrow IO thread pool set to %d (true S3 fetch concurrency)", itc)
    # The OTHER pyarrow pool: parquet DECODE parallelism
    cpu_n = (cpu_thread_count if cpu_thread_count is not None
             else cfg.params.cpu_thread_count)
    if not cpu_n or cpu_n <= 0:
        cpu_n = _usable_cpu_count()
        machine = os.cpu_count() or 1
        if cpu_n < machine:
            logger.info(
                "cpu_thread_count=0 resolved to %d, not the machine's %d — this "
                "process is limited by CPU affinity and/or a cgroup quota. Set "
                "params.cpu_thread_count to override.",
                cpu_n, machine,
            )
    if pa.cpu_count() != cpu_n:
        logger.info(
            "pyarrow CPU thread pool %d -> %d (parquet decode parallelism)",
            pa.cpu_count(), cpu_n,
        )
    pa.set_cpu_count(cpu_n)
    return cpu_n, itc


def _qsel_start(q) -> int:
    """The first row of a search's `rows` block when the scan reads it as a
    view (`scores[qsel]`, a unit-step slice); 0 for no subset or an index
    selection, which the scan copies (so it starts aligned)."""
    if isinstance(q, slice) and q.step in (None, 1) and q.start:
        return int(q.start)
    return 0


def _setup_phase_runs(device) -> bool:
    """Whether a run on `device` has the precompile setup phase: Triton
    kernels compile only for CUDA."""
    return str(getattr(device, "type", device)).startswith("cuda")


def _precompile_plan(specs, spec_Q, spec_rows, n_q: int, vt_batch_size: dict, *,
                     cfg, device, mv_docs_per_slice, spec_q_norms, spec_qsel,
                     spec_cos_scale, spec_thr, spec_qrows=None, filter_n_q=None,
                     gpu_query_by_filter=None):
    """What the setup phase (`nova_bf.precompile`) needs to know before the
    scan: the searches, their query shapes and dtypes, each vector type's
    slice size, and the scan's own gates, asked through the same functions
    the scan calls: two-pass eligibility (`_twopass_group_plan`, the
    shared-Gram rule), block skipping (`_sparse_skip_refusal`), pruning
    (NOVA_BF_NO_PRUNE) and the packer's divides. Slice widths are left open
    (every width up to the slice size): they depend on each file's row count
    and, with a filter, on how many rows survive it.

    Per-query filters add the versions of their mask path
    (`pq_mask.mode`, see `_pq_mask_plan`); `spec_qrows`, `filter_n_q` and
    `gpu_query_by_filter` are the scan's own filter row maps, heights and
    per-query leaf state, or None where the caller has none (`nova-bf
    precompile` without a scan), which plans every case they would decide."""
    import torch

    from nova_bf import precompile as pc
    from nova_bf import sparse_block_skip as sbs

    prune = not os.environ.get("NOVA_BF_NO_PRUNE")
    facts = []
    for i, s in enumerate(specs):
        rows = n_q if spec_rows[i] is None else len(spec_rows[i])
        facts.append(pc.SearchFacts(
            vector_type=s.vector_type, metric=s.metric, k=int(s.k),
            cos_scale=spec_cos_scale[i] is not None, n_q=int(rows)))
    plan = pc.RunPlan(searches=facts, device=device, prune=prune,
                      gram_fp32=bool(os.environ.get("NOVA_BF_TWOPASS_FP32_OUT")))
    for vt, batch in vt_batch_size.items():
        plan.batch[vt] = batch
        plan.widths[vt] = None
    # Per batch group, as the scan forms them (`_batch_group_keys`): each has
    # its own query matrix, score groups and two-pass plan.
    spec_group = _batch_group_keys(specs)
    tp_members: set = set()        # searches whose slices can score in two passes
    plan.tp_groups = []
    tp_by_group: dict[str, list] = {}
    for grp in dict.fromkeys(spec_group):
        vt = _group_vt(grp)
        members = [i for i in range(len(specs)) if spec_group[i] == grp]
        groups = _score_groups(members, specs, spec_cos_scale)
        Q = spec_Q[members[0]]
        if vt == "dense" and hasattr(Q, "shape"):
            plan.dim["dense"] = int(Q.shape[1])
            tp = _twopass_group_plan(groups, specs, spec_Q, spec_q_norms, spec_qsel,
                                     device, prune,
                                     two_pass=cfg.params.two_pass == "auto")
            share_gram = len({specs[m].metric for m in members}) > 1
            if _share_gram_refusal(share_gram, tp, groups) is not None:
                tp = {}
            for key, mems in groups.items():
                metric, sip = key
                # One-pass slices: the packer divides by the query norm when
                # `sip`, and by the corpus norm too when that divide is fused.
                cn_fused = (fuse_cnorm() and metric == "cosine" and sip
                            and not share_gram)
                per_query = any(_is_per_query(specs[m].filter) for m in mems)
                for m in mems:
                    # A member with a `rows` block reads `scores[qsel]` (a row
                    # block starting at row `lo`) and its query norms as a view
                    # at element `lo` (see `pc.SearchFacts.pack`).
                    lo = _qsel_start(spec_qsel[m])
                    scale_al = (lo % 4 == 0) if sip else True
                    pack = {(sip, cn_fused, lo, scale_al)}
                    if cn_fused and per_query:
                        # masked cells with a non-finite corpus norm divide unfused
                        pack.add((sip, False, lo, scale_al))
                    if key in tp:
                        # Two-pass slices: never the fused corpus divide, and the
                        # query norms are gathered (aligned); with several
                        # members each reads a row block of one compact matrix
                        # at any row.
                        pack.add((sip, False, 0, True))
                        if len(mems) > 1:
                            pack.add((sip, False, None, True))
                        tp_members.add(m)
                    facts[m].pack = sorted(pack, key=repr)
            tp_by_group[grp] = [{"metric": key[0], "sip": key[1],
                                 "rows": int(g["Q"].shape[0])} for key, g in tp.items()]
            plan.tp_groups += tp_by_group[grp]
        elif vt == "sparse" and hasattr(Q, "shape"):
            # The posting kernel reads the queries as CSR built from this
            # matrix (`_SparseQueryCache._csr`): int64 row offsets and column
            # ids, values in the matrix's dtype.
            plan.sparse_q = {"crow": torch.int64, "col": torch.int64,
                             "values": Q.dtype, "vocab": int(Q.shape[1])}
            for m in members:
                facts[m].pack = [(False, False, _qsel_start(spec_qsel[m]), True)]
            plan.block_skip = sbs.mode() != "off" and _sparse_skip_refusal(
                members, specs, spec_qsel, spec_cos_scale, prune, spec_Q, spec_thr) is None
        elif vt == "multivector":
            for m in members:
                facts[m].pack = [(False, False, _qsel_start(spec_qsel[m]), True)]
            flat = getattr(Q, "flat", None)
            plan.mv = {
                "reduce": cfg.params.multivector_kernel in ("auto", "triton_reduce"),
                "fp16": cfg.params.multivector_prune == "fp16",
                "dim": int(flat.shape[1]) if flat is not None else 0,
                "docs_per_slice": mv_docs_per_slice,
                "similarity_dtypes": (torch.float32,),
            }
    # Two batch groups can plan the same score group shape.
    plan.tp_groups = [dict(t) for t in dict.fromkeys(
        tuple(sorted(g.items())) for g in plan.tp_groups)]
    plan.tiles = bool(plan.tp_groups) and twopass.tiles_mode()
    plan.block_skip_sub = sbs._SUB
    plan.block_skip_elide = sbs.elides()
    _pq_mask_plan(plan, specs, spec_rows, n_q, device, spec_qsel, spec_qrows,
                  filter_n_q, gpu_query_by_filter, tp_members)
    _file_skip_plan(plan, specs, spec_Q, tp_by_group)
    return plan


# Representative query heights for each way Triton specializes an integer
# argument: the value 1, a multiple of 16, anything else.
_HEIGHT_CLASS_REPS = (1, 16, 17)


def _file_skip_plan(plan, specs, spec_Q, tp_by_group: dict | None = None) -> None:
    """Add kernel variants for file-level dead-query skipping to the plan.

    Only dense groups with supported per-query filters and no Euclidean
    searches are eligible for compaction.

    Plan two-pass variants at supported compacted query heights, preserving
    the group's scoring settings. Selection and filter-mask variants are
    planned once per integer class.

    tp_by_group supplies each group's two-pass plans (None means all
    plans belong to a single dense group).
    """
    from nova_bf import precompile as pc

    if not file_skip.enabled():
        return
    use_combo = filters_mod.combo_enabled()
    spec_group = _batch_group_keys(specs)
    extra, extra_tp, extra_leaf = [], [], []
    for grp in dict.fromkeys(spec_group):
        if _group_vt(grp) != "dense":
            continue
        dense = [m for m in range(len(specs)) if spec_group[m] == grp]
        # Only a group with a per-query filter the skip can judge compacts.
        if not any(_is_per_query(specs[m].filter)
                   and (_gpu_eligible(specs[m].filter)
                        or (use_combo and _is_mixed(specs[m].filter)))
                   for m in dense):
            continue
        if any(specs[m].metric == "euclidean" for m in dense):
            continue
        Q = spec_Q[dense[0]]
        if not hasattr(Q, "shape"):
            continue
        buckets = file_skip.usable_heights(int(Q.shape[0]), file_skip.cutoff())
        if not buckets:
            continue
        tp_buckets = [b for b in buckets
                      if not twopass.padded_mode() or twopass.padded_admits(b)]
        several = len(dense) > 1
        for m in dense:
            f0 = plan.searches[m]
            pack = {(p[0], p[1], 0, True) for p in f0.pack}
            if several:
                pack |= {(p[0], p[1], None, True) for p in f0.pack}
            pack = sorted(pack, key=repr)
            bm = sorted({(*p, 0) for p in pack}, key=repr) if f0.bm_pack else []
            for n in _HEIGHT_CLASS_REPS:
                extra.append(pc.SearchFacts(
                    vector_type=f0.vector_type, metric=f0.metric, k=f0.k,
                    cos_scale=f0.cos_scale, n_q=n, pack=pack, bm_pack=bm))
        own_tp = plan.tp_groups if tp_by_group is None else tp_by_group.get(grp, [])
        extra_tp += [{**g, "rows": int(b)} for g in own_tp for b in tp_buckets]
        # Per-query filters belong to this group alone: the other dense
        # group, if any, is unfiltered.
        extra_leaf += [{**e, "n_q": n} for e in plan.leaf_bits if e["vt"] == "dense"
                       for n in _HEIGHT_CLASS_REPS]
    plan.searches = list(plan.searches) + extra
    plan.tp_groups = list(plan.tp_groups) + extra_tp
    plan.leaf_bits = list(plan.leaf_bits) + extra_leaf


def _pq_mask_plan(plan, specs, spec_rows, n_q, device, spec_qsel, spec_qrows,
                  filter_n_q, gpu_query_by_filter, tp_members) -> None:
    """Add kernel versions required by the per-query mask path to `plan`.

    Both paths require aligned top-K kernels for masked score copies,
    including when `packed` falls back to `nosync`. The packed path also
    requires kernels for reading packed masks and building per-query
    condition masks with the applicable combining operations.
    """
    pq = pq_mask.mode(device)
    for m, s in enumerate(specs):
        if not _is_per_query(s.filter):
            continue
        f = plan.searches[m]
        f.pack = sorted(set(f.pack) | {(p[0], p[1], 0, p[3]) for p in f.pack
                                       if p[2] != 0}, key=repr)
        if pq != "packed":
            continue
        # The first row of the filter's bits this member reads: its block of
        # the filter's rows when it has a selector (a view), else row 0 (the
        # whole mask, or a gathered copy).
        q = spec_qrows[m] if spec_qrows is not None else None
        if spec_qrows is None and spec_rows[m] is not None:
            r0 = None                               # not known without the scan
        elif spec_qsel[m] is not None and isinstance(q, slice):
            r0 = int(q.start or 0)
        else:
            r0 = 0
        rows = {r0} | ({0} if m in tp_members else set())
        f.bm_pack = sorted({(*p, r) for p in f.pack for r in rows}, key=repr)
    if pq != "packed":
        return
    use_combo = filters_mod.combo_enabled()
    # A per-query text condition builds a lazy text mask, whose packed bits
    # the text bits kernel builds.
    plan.text_bits = use_combo and text_bits_triton.kernel_ok(device) and any(
        _is_per_query(s.filter) and any(c.match_text_from_query is not None
                                        for c in s.filter.all_conditions())
        for s in specs)
    if filter_n_q is None:
        filter_n_q = {f: (n_q if r is None else len(r)) for f, r in _union_rows_by_key(
            [s.filter for s in specs], spec_rows, n_q).items()}
    leaves: dict = {}
    for f in dict.fromkeys(s.filter for s in specs):
        if not _is_per_query(f) or not (_gpu_eligible(f) or (use_combo and _is_mixed(f))):
            continue
        state = (gpu_query_by_filter or {}).get(f)
        fvts = sorted({s.vector_type for s in specs if s.filter == f})
        for group, op in ((f.must, "and"), (f.should, "or"), (f.must_not, "andnot")):
            for cond in group:
                if cond.match_from_query is None and cond.range_from_query is None:
                    continue
                if cond.range_from_query is not None:
                    r = cond.range_from_query
                    kinds = [("range", tuple(getattr(r, b) is not None
                                             for b in ("gt", "gte", "lt", "lte")), ())]
                elif state is not None and cond in state:
                    kind, qstate = state[cond]
                    if kind == "scalar":
                        kinds = [("scalar", (False,) * 4, ())]
                    elif int(qstate.shape[1]) == 0:
                        kinds = []                  # no query has a value: no launch
                    else:
                        kinds = [("any", (False,) * 4, (int(qstate.stride(0)),))]
                else:
                    # Scalar or list query values, and the membership width,
                    # are known only from the loaded queries: plan each class.
                    kinds = [("scalar", (False,) * 4, ()), ("any", (False,) * 4, (1, 16, 17))]
                for vt in fvts:
                    for kind, has, strides in kinds:
                        e = leaves.setdefault((vt, filter_n_q[f], kind, has), {
                            "vt": vt, "n_q": int(filter_n_q[f]), "kind": kind, "has": has,
                            "ops": set(), "memb_strides": set()})
                        e["ops"] |= {"set", op}
                        e["memb_strides"] |= set(strides)
    plan.leaf_bits = [{**e, "memb_strides": tuple(sorted(e["memb_strides"]))}
                      for e in leaves.values()]


def run_compute(
    cfg: BruteForceConfig,
    num_jobs: int | None = None,
    job_rank: int | None = None,
    io_workers: int | None = None,
    io_thread_count: int | None = None,
    cpu_thread_count: int | None = None,
    max_files: int | None = None,
    timing_hooks=None,
) -> dict[str, str]:
    """Execute all searches in cfg.searches in a single corpus pass.

    Each file is read once, decoded once per required vector type, and
    evaluated once per distinct filter. Searches within each batch group
    share GPU batches, using either the full file or the union of rows
    surviving their filters. Filtered and unfiltered dense searches form
    separate groups to preserve their independent scoring and pruning paths.

    Returns {spec.name: output_path}.

    timing_hooks: Optional callbacks (corpus_start, pause, resume, done)
    for external timing. See nova_bf.timing_hooks.
    """
    hooks = timing_hooks if timing_hooks is not None else NO_HOOKS
    hooks_started = False  # set by the multivector token sample's corpus_start()
    try:
        import torch
    except ImportError:
        raise RuntimeError("torch is required for `compute`: install nova-bf[compute]")

    # Whole-invocation timing for the manifest. The scan's own `wall0` (set much
    # further down) covers only the corpus pass, so it misses query loading and
    # result decoding.
    started_at = datetime.now(timezone.utc)
    run_t0 = time.perf_counter()
    # Process-global, so a second `run_compute` in one process (every test, and
    # the single-node path) would otherwise report the first run's branches too.
    # Same for the kernel launch counters, which live in the kernel modules.
    _reset_sparse_branches()
    _reset_prune_instrumentation()
    filters_mod.reset_combo_usage()
    # Resolved once per run so every file takes the same combine path.
    use_combo = filters_mod.combo_enabled()
    # After the reset, which returns the mode to "unconfigured".
    twopass.set_rescore_mode(cfg.params.two_pass_rescore)
    twopass.set_pipeline_pass_one(cfg.params.pipeline_pass_one)
    # Read now so a malformed value fails before the scan, not when the
    # manifest is written at the end.
    twopass.filtered_allowed()
    _configure_rust_fetch(cfg, io_workers)
    # Local imports: both modules are imported function-locally throughout this
    # file (triton is optional), and `topk_triton` is otherwise reached only via
    # `tiebreak`.
    from nova_bf import merge_triton as _mt
    from nova_bf import topk_triton as _tt
    _mt.reset_usage()
    _tt.reset_usage()
    # Check NOVA_BF_PQ_MASK before any setup, and start its usage record.
    pq_mask.configured()
    pq_mask.reset_usage()
    text_bits_triton.reset_usage()
    # File-level dead-query skip knobs (`nova_bf.file_skip`), checked up front.
    fskip_on = file_skip.enabled()
    fskip_cut = file_skip.cutoff()
    file_skip.reset(fskip_on, fskip_cut if fskip_on else None)
    from nova_bf import sparse_posting_triton as _sp
    _sp.reset()
    from nova_bf import precompile as _precompile
    _precompile.reset()
    # Sparse block skip: parse and validate its config and environment NOW,
    # before any query load or corpus listing, so a bad value fails fast with
    # the variable named.
    from nova_bf import sparse_block_skip as _sbs_cfg
    _sbs_cfg.configure(cfg.params.sparse_block_skip, cfg.params.sparse_block_skip_sub,
                       cfg.params.sparse_block_skip_elide)

    # Size pools before any Parquet reads: query loading and token sampling run
    # before the corpus scan and should not inherit a launcher's thread default.
    cpu_n, itc = configure_thread_pools(cfg, io_thread_count, cpu_thread_count)

    # Torch inherits OMP_NUM_THREADS like PyArrow. This mainly affects the
    # host->pinned staging copy performed once per dense slice.
    # NOVA_BF_TORCH_THREADS sizes Torch's pool on its own: that copy is bound
    # by memory bandwidth, and a pool as wide as the machine can stall it
    # behind busy reader threads.
    from nova_bf.io import _env_int
    torch_n = _env_int("NOVA_BF_TORCH_THREADS", cpu_n)
    try:
        # Set exactly, since `_usable_cpu_count()` may be cgroup-limited.
        # Leaving Torch above it can oversubscribe and trigger CFS throttling.
        if torch.get_num_threads() != torch_n:
            torch.set_num_threads(torch_n)
    except Exception as exc:                # noqa: BLE001 - never fail a run
        logger.warning("could not set torch's thread count: %s", exc)
    job_rank = _resolve_rank(num_jobs, job_rank)
    specs = cfg.searches
    vts_needed = sorted({s.vector_type for s in specs})  # ["dense"] / ["sparse"] / both
    device = _select_device(torch)
    if device == "cpu":
        logger.warning("No GPU detected — brute force on CPU will be slow.")
    # Reject duplicate CUDA libraries unless explicitly allowed.
    run_manifest.refuse_duplicate_cuda_libraries(device)
    if "multivector" in vts_needed and cfg.params.multivector_kernel != "torch":
        if device != "cuda":
            if cfg.params.multivector_kernel == "triton_reduce":
                raise RuntimeError(
                    f"params.multivector_kernel={cfg.params.multivector_kernel!r} "
                    "requires a CUDA GPU"
                )
            logger.info(
                "params.multivector_kernel='auto': CUDA unavailable; using torch"
            )
        else:
            try:
                import nova_bf.multivector_kernels  # noqa: F401
            except ImportError as exc:
                if cfg.params.multivector_kernel == "triton_reduce":
                    raise RuntimeError(
                        f"params.multivector_kernel={cfg.params.multivector_kernel!r} "
                        "requires Triton; "
                        "install a CUDA PyTorch distribution that includes it"
                    ) from exc
                logger.warning(
                    "params.multivector_kernel='auto': Triton unavailable; using torch"
                )
            else:
                logger.info(
                    "multivector scoring uses cuBLAS FP32 matmul plus the "
                    "fused Triton ragged reducer"
                )
    # Set TF32 explicitly each run because these flags are process-global and may
    # otherwise retain a previous run's setting. Two-pass requires TF32 to be off.
    want_tf32 = bool(cfg.params.allow_tf32) and str(device).startswith("cuda")
    torch.backends.cuda.matmul.allow_tf32 = want_tf32
    torch.backends.cudnn.allow_tf32 = want_tf32
    if want_tf32:
        logger.warning(
            "params.allow_tf32=True: TF32 matmuls enabled (CUDA) — ~1.75x faster "
            "multivector/dense matmul, but scores are NOT bit-exact f32 (~3e-4 "
            "relative error). Ensure this can't perturb your recall numbers."
        )

    # 1. queries — loaded once per DISTINCT vector_type needed across all specs
    #    (queries files are small, so no need to dedupe further than that).
    qstore = Store(cfg.queries.path, ranged_get=cfg.params.io_ranged_get, s3=cfg.queries.s3)
    # Union of every spec's per-query filter columns — same "read exactly (and
    # only) what's referenced" guarantee corpus-side filter_cols already makes,
    # extended to the query side (see Filter.query_fields()).
    query_filter_cols = sorted({c for s in specs if s.filter for c in s.filter.query_fields()})
    # `SearchSpec.rows` columns ride along with the per-query filter columns:
    # both are read from the queries file into `query_filter_vals`, and both
    # get the same "referenced columns must exist" validation below.
    subset_cols = sorted({s.rows.column for s in specs if s.rows is not None})
    query_filter_cols = sorted(set(query_filter_cols) | set(subset_cols))
    _validate_query_filter_cols(qstore, query_filter_cols, subset_cols)
    # Row subsets must be known BEFORE the loaders run, because they decide how
    # tall each vector_type's query matrix is. The selector columns are a few
    # small columns, so reading them first is cheap next to the vector columns.
    spec_rows: list = [None] * len(specs)
    vt_rows: dict[str, np.ndarray | None] = {}
    # Each search's batch group (see `_batch_group_keys`): the query matrix,
    # row layout, scoring pass and file-skip decision are per group; the
    # corpus read and decode are per vector type.
    spec_group = _batch_group_keys(specs)
    groups = _ordered_groups(spec_group, vts_needed)
    group_rows: dict[str, np.ndarray | None] = {}
    n_q_pre: int | None = None  # None = no selectors, so nothing to cross-check
    if subset_cols:
        pre = _load_query_columns(qstore, cfg.queries, subset_cols)
        n_q_pre = len(next(iter(pre.values())))
        spec_rows, vt_rows = _resolve_spec_rows(specs, pre, n_q_pre)
        group_rows = _union_rows_by_key(spec_group, spec_rows, n_q_pre)
    Q_np_by_vt: dict[str, np.ndarray] = {}
    query_vocab = None  # sparse only: sorted distinct query token ids (see _build_query_vocab)
    query_vocab_lut = None  # built once from `query_vocab` (see _build_vocab_lut)
    mv_q_offsets = None  # multivector only: (n_q+1,) query-token offsets (see load_queries_multivector)
    # Sparse gate + query-representation state (see _zero_gate_file_ok/_SparseQueryCache):
    # query-side flags fixed run-wide; the indicator holder is shared by every
    # file's batch and builds its CSR lazily, only if a signed file appears.
    sparse_q_nonneg, sparse_q_min_pos = False, float("inf")
    sparse_q_cache = _SparseQueryCache()
    query_ids: list[str] | None = None
    payload: dict[str, list] | None = None
    query_filter_vals: dict[str, np.ndarray] | None = None
    for vt in vts_needed:
        if vt == "sparse":
            Q_np, query_vocab, q_ids, q_payload, q_filter_vals = load_queries_sparse(
                qstore, cfg.queries, query_filter_cols, rows=vt_rows.get(vt)
            )
            if len(query_vocab) == 0 and len(q_ids) > 0:
                logger.warning(
                    "sparse query vocabulary is empty (every query has zero nonzero entries) — "
                    "every corpus row will score 0; check queries.sparse_column is correct."
                )
            # ONE table for the whole run. `_remap_sparse_file` looks up against
            # this same vocabulary once per corpus file, in the reader threads;
            # rebuilding it there costs a full-width memset per file and, with
            # several readers, several of them resident at once.
            query_vocab_lut = _build_vocab_lut(query_vocab)
            # Query side of the zero-score no-overlap gate (see
            # `_zero_gate_file_ok`): computed on Q as SCORED (post-densify,
            # duplicates summed), once per run.
            sparse_q_nonneg = bool((Q_np >= 0).all())
            q_pos = Q_np[Q_np > 0]
            sparse_q_min_pos = float(q_pos.min()) if q_pos.size else float("inf")
            del q_pos
        elif vt == "multivector":
            # Q_np is the flat (total_query_tokens, D) token matrix — its
            # `.shape[1]` is the token dim, keeping the dim log / consistency
            # check below identical to dense. The per-query token offsets ride
            # alongside in `mv_q_offsets`.
            Q_np, mv_q_offsets, q_ids, q_payload, q_filter_vals = load_queries_multivector(
                qstore, cfg.queries, query_filter_cols
            )
            if Q_np.shape[0] == 0 and len(q_ids) > 0:
                logger.warning(
                    "multivector queries have zero tokens total (every query decoded empty) — "
                    "every corpus row will score 0; check queries.multivector_column is correct."
                )
        else:
            Q_np, q_ids, q_payload, q_filter_vals = load_queries(
                qstore, cfg.queries, query_filter_cols, rows=vt_rows.get(vt)
            )
        Q_np_by_vt[vt] = Q_np
        if query_ids is None:
            query_ids, payload, query_filter_vals = q_ids, q_payload, q_filter_vals
        elif q_ids != query_ids:
            # Both loaders read the same query store via the same deterministic
            # store.list_parquets() order, so q_ids should be IDENTICAL, not just
            # equal length — checking exact identity (not just len()) catches a
            # row-order mismatch too (e.g. a future loader change that filters or
            # reorders rows differently per column), which a length-only check
            # would silently let through and misattribute query N's dense vector
            # to query M's sparse vector (or id/payload) in the output.
            raise RuntimeError(
                f"queries.{vt}_column produced "
                f"query ids that don't match a different vector_type's load for the same "
                f"query set (first mismatch at row "
                f"{next((i for i, (a, b) in enumerate(zip(q_ids, query_ids)) if a != b), min(len(q_ids), len(query_ids)))}"
                f"; {len(q_ids)} vs {len(query_ids)} total rows) — the two columns must "
                "agree on row count and order"
            )
    n_q = len(query_ids)
    if n_q_pre is not None and n_q_pre != n_q:
        # `spec_rows` indexes `Q`, `query_ids` and `payload` by FILE row, but it
        # was resolved from a SEPARATE pass over the queries store
        # (`_load_query_columns`) made before the vector loaders ran. The two
        # walk the same `store.list_parquets()` order, so they agree — but if
        # they ever stop agreeing, every subset silently addresses the wrong
        # queries (or IndexErrors deep inside a loader). Same reason the
        # cross-vector_type check above compares id IDENTITY, not just length.
        raise RuntimeError(
            f"queries store returned {n_q_pre} rows when reading the "
            f"`rows` selector column(s) but {n_q} rows when loading vectors — "
            "the query row set changed between the two reads, so a row subset "
            "cannot be trusted to name the right queries"
        )
    for i_spec, s in enumerate(specs):
        dim = Q_np_by_vt[s.vector_type].shape[1]
        # Per-spec query count, NOT the file's: with `rows` those differ, and
        # this is the line someone scans to confirm a run covers what they meant.
        s_n_q = n_q if spec_rows[i_spec] is None else len(spec_rows[i_spec])
        logger.info(
            "search=%r queries=%d%s %s=%d metric=%s k=%d device=%s%s",
            s.name, s_n_q, "" if s_n_q == n_q else f" of {n_q}",
            "vocab" if s.vector_type == "sparse" else "dim", dim,
            s.metric, s.k, device,
            f" rank={job_rank}/{num_jobs}" if num_jobs else "",
        )
        if s.filter is not None:
            logger.info("search=%r filter: %s", s.name, s.filter.model_dump(exclude_defaults=True))

    # 2. corpus files (global, deterministic order); this worker takes a stride
    #    slice so its global indices stay stable for id decoding. Shared across
    #    every spec — they must all see the identical file set/order/truncation.
    cstore = Store(cfg.corpus.path, ranged_get=cfg.params.io_ranged_get, s3=cfg.corpus.s3)
    all_files = cstore.list_parquets()
    # Restrict the recursive glob to the intended shards (see corpus.include/exclude).
    # Applied BEFORE striding so the global file index — and thus make_point_id — is
    # over the filtered set, consistent between compute workers and merge.
    all_files = filter_corpus_files(all_files, cfg.corpus.include, cfg.corpus.exclude)
    _validate_corpus_filter_fields(specs, all_files, cstore)
    _validate_match_types(specs, qstore, all_files, cstore, cfg)
    # Compute the corpus fingerprint for both the manifest and threshold exchange.
    corpus_fp = run_manifest.corpus_fingerprint(all_files)
    if num_jobs is not None:
        mine = [(i, f) for i, f in enumerate(all_files) if i % num_jobs == job_rank]
    else:
        mine = list(enumerate(all_files))
    logger.info("corpus files: %d total, %d for this worker", len(all_files), len(mine))
    if max_files is not None and max_files < len(mine):
        logger.warning(
            "--max-files=%d: benchmarking on the first %d of %d slice files — "
            "OUTPUT WILL BE PARTIAL (not valid ground truth).",
            max_files, max_files, len(mine),
        )
        mine = mine[:max_files]

    # Estimate multivector tile sizes from the memory budget and average
    # tokens per query and document. Enforce the actual token budget during scoring.
    mv_budget_elements = None
    mv_docs_per_slice = None
    mv_queries_per_tile = None
    if "multivector" in vts_needed:
        mv_budget_elements = _multivector_budget_elements(cfg.params.multivector_budget_mib)
        mean_q_tok = float(mv_q_offsets[-1]) / max(1, n_q) if n_q else 1.0
        hooks.corpus_start()  # timing hook: this sample reads corpus files (footers)
        mean_doc_tok = _sample_mean_doc_tokens(
            cstore, mine, cfg.corpus.multivector_column,
            int(Q_np_by_vt["multivector"].shape[1]),
        )
        hooks.pause()  # timing hook: query-only setup follows until the scan
        hooks_started = True
        mv_docs_per_slice, mv_queries_per_tile = _resolve_multivector_tiles(
            mv_budget_elements, mean_q_tok, mean_doc_tok,
        )
        logger.info(
            "multivector budget=%g MiB (%d fp32 score elements) derived "
            "docs_per_slice=%d queries_per_tile=%d (mean tokens/query=%.1f, "
            "tokens/doc=%.1f); actual ragged offsets enforce the budget at "
            "scoring time",
            cfg.params.multivector_budget_mib,
            mv_budget_elements,
            mv_docs_per_slice,
            mv_queries_per_tile,
            mean_q_tok,
            mean_doc_tok,
        )

    # Each search has its own top-k state, but searches of the same vector
    # type share one query matrix. Cosine uses query norms during scoring
    # rather than storing a second normalized matrix, saving GPU memory.
    #
    # Reorder GPU query rows when needed to make each search's rows contiguous
    # and eligible for two-pass scoring. Keep the original file order on the
    # host and restore top-k results to that order after scanning.
    # Threshold exchange handles the row mapping during the scan.
    # Searches of one batch group share one query matrix: their vector type's
    # loaded matrix itself, or the rows of it the group asks for when the
    # vector type holds several groups.
    Q_np_by_group: dict[str, np.ndarray] = {}
    for grp in groups:
        vt = _group_vt(grp)
        Q_np_by_group[grp] = (
            Q_np_by_vt[vt] if sum(_group_vt(h) == vt for h in groups) == 1
            else _group_query_matrix(Q_np_by_vt[vt], group_rows.get(grp), vt_rows.get(vt)))
    vt_order: dict[str, np.ndarray | None] = {}   # per batch group
    row_layout: dict[str, dict] = {}               # per batch group
    for grp in groups:
        vt = _group_vt(grp)
        vt_specs = [m for m in range(len(specs)) if spec_group[m] == grp]
        if vt == "multivector" or all(spec_rows[m] is None for m in vt_specs):
            vt_order[grp], status, why = None, "file_order", None
        else:
            vt_order[grp], status, why = _vt_row_layout(
                vt_specs, spec_rows, group_rows.get(grp), n_q)
            if status == "reordered" and vt != "dense":
                # Only the dense two-pass gains from contiguity; sparse would
                # trade a gather for a view while moving each query's
                # nonzeros to another position in the query CSR, whose
                # summation order on GPU (cuSPARSE) is not verified to be
                # position-independent. Keep file order.
                vt_order[grp], status, why = (
                    None, "fallback",
                    f"{vt}: reordering is dense-only (no two-pass to gain)")
            elif status == "reordered" and all(
                    specs[m].metric == "euclidean" for m in vt_specs):
                # Euclidean-only scores with `cdist`: never two-pass eligible,
                # and its bits depend on a row's position.
                vt_order[grp], status, why = (
                    None, "fallback",
                    "euclidean-only: no two-pass to gain, and cdist is "
                    "row-position dependent")
        row_layout[grp] = {"status": status, "reason": why}
    Q_gpu_by_vt: dict[str, object] = {}            # per batch group
    for grp in groups:
        vt = _group_vt(grp)
        # Two groups of one vector type asking for the same rows in file
        # order read one matrix (and so one set of query norms and one
        # cached half-precision copy) instead of two identical ones.
        twin = next((h for h in Q_gpu_by_vt
                     if vt == "dense" and _group_vt(h) == vt
                     and vt_order.get(h) is None and vt_order.get(grp) is None
                     and _same_rows(group_rows.get(h), group_rows.get(grp))), None)
        if twin is not None:
            Q_gpu_by_vt[grp] = Q_gpu_by_vt[twin]
            continue
        if vt_order.get(grp) is None:
            flat = torch.tensor(Q_np_by_group[grp], dtype=torch.float32, device=device)
        else:
            flat = _permuted_query_matrix(
                Q_np_by_group[grp], vt_order[grp], group_rows.get(grp), device)
            # Permuting is output-neutral only if a row's GEMM / norm bits do
            # not depend on its position (false e.g. for MKL CPU kernels at
            # many (d, n_q) shapes). Checked once on this device; a mismatch keeps file
            # order.
            ref = torch.tensor(Q_np_by_group[grp], dtype=torch.float32, device=device)
            why = _reorder_bit_check(ref, flat, vt_order[grp], group_rows.get(grp))
            if why is None:
                del ref
            else:
                flat, vt_order[grp] = ref, None
                row_layout[grp] = {"status": "fallback", "reason": why}
        st_ = row_layout[grp]
        if st_["status"] == "reordered":
            logger.info(
                "query rows (%s): matrix rows permuted so every search's row "
                "subset is one contiguous block (%s); results are written in "
                "file order", grp,
                ", ".join(s.name for m, s in enumerate(specs) if spec_group[m] == grp))
        elif st_["status"] == "fallback":
            logger.warning(
                "query rows (%s): kept file order (%s); non-contiguous subsets "
                "index the query matrix with a gather and get no two-pass "
                "pruning", grp, st_["reason"])
        if vt == "multivector":
            # The token matrix + offsets (device for reductions, host for the
            # block-loop bounds) + tile size, wrapped so a spec's `Q` carries
            # everything `MultiVectorBatchSlice.score` needs.
            off_cpu = np.ascontiguousarray(mv_q_offsets, dtype=np.int64)
            Q_gpu_by_vt[grp] = MultiVectorQuery(
                flat, torch.tensor(off_cpu, dtype=torch.int64, device=device),
                off_cpu, n_q, mv_queries_per_tile, cfg.params.multivector_kernel,
            )
        else:
            Q_gpu_by_vt[grp] = flat
    # How many DISTINCT metrics each batch group carries — the same quantity
    # `_process_batch_group` gates the shared-Gram path on (its `member_idxs`
    # is exactly this group's spec list), computed here so a euclidean spec that
    # can never share is not charged for query norms it will not read.
    vt_distinct_metrics = {
        grp: len({specs[m].metric for m in range(len(specs)) if spec_group[m] == grp})
        for grp in groups
    }
    q_norms_by_vt: dict[str, object] = {}   # per batch group
    spec_Q, spec_q_norms, spec_top_key, spec_top_enc = [], [], [], []
    spec_thr = []
    for i_spec, s in enumerate(specs):
        grp = spec_group[i_spec]
        # Multivector cosine normalizes each TOKEN inside score() (not a
        # per-query scalar divide like dense/sparse), so it needs no `q_norms`
        # — and Q here is a MultiVectorQuery, not a tensor with .norm().
        #
        # `euclidean` (dense-only — rejected for sparse/multivector at config
        # load) takes `q_norms` ONLY when the shared-Gram derivation can
        # actually engage for its batch group, i.e. some sibling spec uses a
        # different metric: `_scores`'s euclidean branch ignores the argument,
        # so building it for a euclidean-only run would be one O(n_q × dim)
        # reduction and an (n_q,) tensor that nothing ever reads.
        needs_q_norms = s.metric == "cosine" or (
            s.metric == "euclidean" and vt_distinct_metrics[grp] > 1
        )
        if needs_q_norms and s.vector_type != "multivector":
            if grp not in q_norms_by_vt:
                # One norm vector per query matrix: groups sharing a matrix
                # share its norms too.
                shared = next((q_norms_by_vt[h] for h in q_norms_by_vt
                               if Q_gpu_by_vt[h] is Q_gpu_by_vt[grp]), None)
                # clamp matches F.normalize's eps — a zero query scores 0
                # everywhere instead of NaN (and its no-overlap gate already
                # -infs every cell anyway).
                q_norms_by_vt[grp] = (
                    shared if shared is not None
                    else Q_gpu_by_vt[grp].norm(dim=1).clamp_min(1e-12)
                )
            spec_q_norms.append(q_norms_by_vt[grp])
        else:
            spec_q_norms.append(None)
        spec_Q.append(Q_gpu_by_vt[grp])
        # Height is this spec's OWN query count, not the file's: with several
        # specs over a unioned queries file that is the difference between
        # sum(len(subset)) and n_specs * n_q rows of running top-K state.
        h = n_q if spec_rows[i_spec] is None else len(spec_rows[i_spec])
        # The state holds packed keys, so the empty slot is the key for
        # `(-inf, worst ordinal)` — every real candidate outranks it, and the
        # decode gate recovers `-inf` from it exactly.
        spec_top_key.append(sentinel_key((h, s.k), device))
        spec_top_enc.append(torch.zeros((h, s.k), dtype=torch.int64, device=device))
        # Per-query prune threshold: the weakest key currently in each top-k state.
        # Starts at the sentinel so nothing is pruned before the state fills.
        spec_thr.append(sentinel_key((h,), device))

    # Cross-worker threshold exchange (see thresholds.py). `spec_thr_ext[m]`
    # holds the packed external maximum for member m, or None; the effective
    # pruning threshold is max(local, external) at the point of use.
    spec_thr_ext: list = [None] * len(specs)
    thr_exchange = None
    thr_version_seen = 0
    # Snapshot publishing (see `_publish_thresholds_impl`): the publisher,
    # whether it runs in the background (CUDA, until a background failure),
    # when the scan's exchange started and when the last snapshot was taken.
    thr_snapshots = None
    thr_snapshot_async = False
    thr_scan_t0 = 0.0
    thr_last_snapshot_t = float("-inf")
    thr_last_apply_t = float("-inf")
    thr_exchange_stats: dict = {"enabled": False, "configured": bool(cfg.params.threshold_exchange)}
    # Per search: the lowered external thresholds this worker ended up pruning
    # against (host float32, -inf where none), written into its partial as the
    # `applied_threshold` column for the merge to verify against.
    spec_thr_applied: list = [None] * len(specs)

    _run_scope_memo: list[str] = []

    def _run_scope_id() -> str:
        """sha256 scoping the threshold exchange's `_thresholds/<id>/` under
        `output.path`. Covers every search's run identity (config, corpus
        fingerprint, num_jobs, max_files, tiebreak), the query CONTENT, the
        corpus listing with sizes, and this package's code hash, so files left
        by any other run (or other code) on the same output path are never
        read as this run's. Identical on every rank of one run; computed once."""
        if not _run_scope_memo:
            import hashlib as _hashlib
            h = _hashlib.sha256("\n".join(sorted(
                run_identity(config_identity(cfg, s_), corpus_fp["sha256"],
                             num_jobs, max_files, cfg.params.tiebreak)
                for s_ in specs
            )).encode())
            for vt in sorted(Q_np_by_vt):
                h.update(vt.encode())
                _thresholds.hash_array(h, Q_np_by_vt[vt])
            if mv_q_offsets is not None:
                _thresholds.hash_array(h, np.asarray(mv_q_offsets))
            for f_ in all_files:
                h.update(f"{f_.key}:{f_.size}\n".encode())
            h.update(_thresholds.code_hash().encode())
            _run_scope_memo.append(h.hexdigest())
        return _run_scope_memo[0]

    def _start_threshold_exchange() -> None:
        """Constructed right before the scan's try/finally so that a failure
        in the remaining setup cannot leak its threads."""
        nonlocal thr_exchange, thr_exchange_stats, thr_snapshots, thr_snapshot_async
        nonlocal thr_scan_t0
        if not cfg.params.threshold_exchange:
            return
        if not num_jobs or num_jobs < 2:
            # The default config has it on, so a lone worker is the normal
            # case here, not a misconfiguration: note it, don't warn.
            thr_exchange_stats["reason"] = "single-worker run"
            logger.info(
                "threshold exchange off: single-worker run (no peers to exchange with)"
            )
        elif os.environ.get("NOVA_BF_NO_PRUNE"):
            thr_exchange_stats["reason"] = "NOVA_BF_NO_PRUNE"
            logger.warning(
                "params.threshold_exchange is set but NOVA_BF_NO_PRUNE disables "
                "pruning; nothing to apply thresholds to, continuing without it"
            )
        else:
            # Scope the exchange to THIS run
            exchange_id = _run_scope_id()
            try:
                thr_exchange = _thresholds.ThresholdExchange(
                    Store(cfg.output.path, s3=cfg.output.s3), exchange_id, job_rank, num_jobs,
                    {specs[m].name: (int(spec_thr[m].shape[0]),
                                     _thresholds.publish_width(specs[m].k, num_jobs))
                     for m in range(len(specs))},
                    refresh_s=cfg.params.threshold_exchange_refresh_s,
                    fetch_concurrency=cfg.params.threshold_exchange_fetch_concurrency,
                )
            except Exception as exc:  # noqa: BLE001 — degrade to no exchange
                thr_exchange = None
                thr_exchange_stats["reason"] = f"setup failed: {exc}"
                logger.warning(
                    "params.threshold_exchange is set but the exchange could not be set "
                    "up under %s (%s); continuing without it", cfg.output.path, exc,
                )
                return
            thr_exchange.stats["configured"] = True
            thr_exchange_stats = thr_exchange.stats
            # Compute-thread wall time in the exchange hooks (see `_thr_timed`).
            thr_exchange.stats.update({
                "apply_calls": 0, "apply_seconds_total": 0.0, "apply_seconds_max": 0.0,
                "publish_calls": 0, "publish_seconds_total": 0.0, "publish_seconds_max": 0.0,
                # Hook calls that raised and were skipped (see `_thr_guarded`).
                "apply_failures": 0, "publish_failures": 0,
                # Per-file hook calls that did no work: the publish because the
                # last snapshot is recent (or still in flight), the apply
                # because no newer peer list has arrived since the last fold
                # (unchanged) or the last fold is recent (interval).
                "publish_skipped_interval": 0, "publish_skipped_busy": 0,
                "apply_skipped_unchanged": 0, "apply_skipped_interval": 0,
                # Snapshots taken: copied in the background vs on this thread.
                "publish_snapshots_async": 0, "publish_snapshots_sync": 0,
                "snapshot_schedule_s": [thr_exchange.snapshot_min_s,
                                        thr_exchange.snapshot_max_s,
                                        thr_exchange.snapshot_growth],
                "apply_schedule_s": [thr_exchange.snapshot_min_s,
                                     thr_exchange.apply_max_s,
                                     thr_exchange.snapshot_growth],
            })
            thr_snapshots = _thresholds.SnapshotPublisher(
                thr_exchange.publish, stream=_thr_snapshot_stream(device))
            thr_snapshot_async = _snapshot_in_background(device)
            thr_scan_t0 = time.monotonic()
            logger.info(
                "threshold exchange ON: rank %d/%d publishes its top-m scores per "
                "query (m = publish width: %s) under %s/%s and prunes against the "
                "k-th best of its own top-m ∪ every peer's (refresh every %.1fs, up "
                "to %d concurrent GETs; code hash %s — workers with a different one "
                "form a separate exchange group)",
                job_rank, num_jobs,
                ", ".join(f"{n}={w}" for n, w in thr_exchange.stats["publish_width"].items()),
                cfg.output.path, thr_exchange.subdir,
                cfg.params.threshold_exchange_refresh_s, thr_exchange.fetch_concurrency,
                _thresholds.code_hash()[:12],
            )
            # A worker starting after its peers inherits their thresholds for
            # its very first file, not just from the second file on (-1 =
            # before any file).
            _apply_external_thresholds(-1)

    _spec_dim_cache: dict[int, int | None] = {}

    def _spec_dim(m: int) -> int | None:
        """Longest fp32 accumulation behind one score of this search, for the
        absolute term of the re-run allowance (`thresholds.lower_for_slack`):
        dense = the vector dimension; sparse = the most non-zeros any query
        carries (an overlap can be no longer); multivector = token dimension
        times the most tokens any query has (MaxSim sums one dot per query
        token). None falls back to the minimum allowance. Constant for the
        run, so computed once (the sparse count scans the densified query
        matrix, seconds at production shape)."""
        if m in _spec_dim_cache:
            return _spec_dim_cache[m]
        _spec_dim_cache[m] = _spec_dim_compute(m)
        return _spec_dim_cache[m]

    def _spec_dim_compute(m: int) -> int | None:
        vt = specs[m].vector_type
        try:
            q = Q_np_by_vt[vt]
            if vt == "sparse":
                return int(np.count_nonzero(np.asarray(q), axis=1).max()) if q.shape[0] else None
            if vt == "multivector":
                if mv_q_offsets is None:
                    return None
                toks = int(np.diff(np.asarray(mv_q_offsets)).max()) if len(mv_q_offsets) > 1 else 0
                return int(q.shape[1]) * max(toks, 1)
            return int(q.shape[1]) if q.ndim == 2 else None
        except Exception:  # noqa: BLE001 — unexpected query layout: minimum allowance
            return None

    def _canonicalize_state() -> None:
        """Restore reordered top-k results and thresholds to file row order.
        Remove row mappings so later readers see the original layout.
        Row gathers preserve values exactly."""
        for m in range(len(specs)):
            c = spec_to_canon[m]
            if c is None:
                continue
            spec_top_key[m] = spec_top_key[m].index_select(0, c)
            spec_top_enc[m] = spec_top_enc[m].index_select(0, c)
            spec_thr[m] = spec_thr[m].index_select(0, c)
            if spec_thr_ext[m] is not None:
                spec_thr_ext[m] = spec_thr_ext[m].index_select(0, c)
            spec_to_canon[m] = spec_to_state[m] = None

    def _own_top(m: int, publish: bool = False):
        """This worker's current top-m scores for search ``m``, (h, m) in FILE
        row order (as on every rank), non-finite entries (NaN/inf corpus
        rows, empty slots) as -inf: what it publishes and what it unions
        with its peers.

        float32, or with ``publish`` float16 rounded toward -inf; rows in any
        order (only the union's k-th best is ever used). Built in row chunks
        into one output, so the temporaries stay a chunk's size."""
        w = thr_exchange.sizes[specs[m].name][1]
        key = spec_top_key[m]
        k = int(key.shape[1])
        idx = spec_to_canon[m]
        n = int(key.shape[0])
        out = torch.empty((n, min(w, k)), dtype=torch.float16 if publish else torch.float32,
                          device=key.device)
        for r0 in range(0, n, _THR_CHUNK_ROWS):
            r1 = min(n, r0 + _THR_CHUNK_ROWS)
            # A slice is a view; only a reordered state gathers its rows.
            kk = key[r0:r1] if idx is None else key.index_select(0, idx[r0:r1])
            sc = unpack_score(kk)
            sc = torch.where(torch.isfinite(sc), sc, float("-inf"))
            if w < k:
                sc = torch.topk(sc, w, dim=1, sorted=False).values
            out[r0:r1] = _thresholds.fp16_floor_tensor(sc) if publish else sc
        return out

    def _thr_timed(key: str, fn, *args) -> None:
        """Track exchange hook wall time, calls, and maximum duration.

        CUDA timings include implicit synchronization but exclude asynchronous
        work not yet completed when the hook returns.
        """
        t0 = time.perf_counter()
        try:
            fn(*args)
        finally:
            if thr_exchange is not None:
                dt = time.perf_counter() - t0
                st = thr_exchange.stats
                st[f"{key}_calls"] = st.get(f"{key}_calls", 0) + 1
                st[f"{key}_seconds_total"] = round(st.get(f"{key}_seconds_total", 0.0) + dt, 6)
                st[f"{key}_seconds_max"] = round(max(st.get(f"{key}_seconds_max", 0.0), dt), 6)

    def _thr_guarded(key: str, fn, *args) -> None:
        """Run an exchange hook, counting and logging recoverable failures.

        Retains the last valid pruning thresholds on failure.
        Propagates CUDA device faults.
        """
        try:
            _thr_timed(key, fn, *args)
        except Exception as exc:  # noqa: BLE001 — see above; re-raised if not ours
            if _is_device_fault(exc):
                raise
            st = thr_exchange.stats
            st[f"{key}_failures"] = st.get(f"{key}_failures", 0) + 1
            if st[f"{key}_failures"] == 1:
                logger.warning(
                    "threshold exchange: %s step failed (%s: %s); skipping it, this "
                    "rank prunes against its last valid thresholds. Further failures "
                    "are counted in threshold_exchange_stats.%s_failures, not logged.",
                    key, type(exc).__name__, exc, key, exc_info=True,
                )

    def _apply_external_thresholds(file_idx: int | None = None, force: bool = False) -> None:
        if thr_exchange is not None:
            _thr_guarded("apply", _apply_external_thresholds_impl, file_idx, force)

    def _publish_thresholds(force: bool = False) -> None:
        if thr_exchange is not None:
            _thr_guarded("publish", _publish_thresholds_impl, force)

    def _apply_external_thresholds_impl(file_idx: int | None = None,
                                        force: bool = False) -> None:
        """Update the external top-k bound using peer snapshots and the worker's
        current top-m scores, returning the union's k-th best as packed keys.

        Recompute only when new peer data is available and apply_interval has
        elapsed. Otherwise, retain the previous valid bound without device work
        or host synchronization.

        force bypasses both checks for the final refresh before trimming partials.
        """
        nonlocal thr_version_seen, thr_last_apply_t
        if thr_exchange is None:
            return
        if not force and thr_exchange.current_version() == thr_version_seen:
            thr_exchange.stats["apply_skipped_unchanged"] += 1
            return
        now = time.monotonic()
        if (not force and now - thr_last_apply_t
                < thr_exchange.apply_interval(now - thr_scan_t0)):
            thr_exchange.stats["apply_skipped_interval"] += 1
            return
        version, lists, changed = thr_exchange.latest(thr_version_seen)
        if lists is not None:
            thr_last_apply_t = now
            for m in range(len(specs)):
                thr = _thresholds.union_kth(_own_top(m), lists[specs[m].name],
                                            specs[m].k, device)
                thr_np = thr.cpu().numpy()
                # Stay None until some row carries a finite bound: an
                # all -inf key means nothing to every consumer (`_thr`, the
                # `applied_threshold` column, trim), but `None` also lets
                # sparse block skip keep declining instead of building its
                # tables to find no dead cell.
                if spec_thr_ext[m] is not None or np.isfinite(thr_np).any():
                    new_key = _thresholds.keys_from_scores(thr_np, device, dim=_spec_dim(m))
                    if spec_to_state[m] is not None:
                        # File order (the union above) -> this rank's state order.
                        new_key = new_key.index_select(0, spec_to_state[m])
                    # Never lower: the recorded applied value must be >= every key
                    # this worker ever pruned against (the lowering rounds 1-2 ulp
                    # near zero, and a peer list can be replaced by a shorter one).
                    spec_thr_ext[m] = (new_key if spec_thr_ext[m] is None
                                       else torch.maximum(spec_thr_ext[m], new_key))
                if thr_exchange.stats["first_applied_file"] is None:
                    # -1 = before the first file (inherited at startup); "final" =
                    # first applied by the end-of-scan refresh (`trim_partials`),
                    # i.e. nothing was pruned against a peer's list during the scan.
                    thr_exchange.stats["first_applied_file"] = (
                        "final" if file_idx is None else file_idx)
            thr_exchange.stats["applies"] += 1
            if changed:
                thr_exchange.stats["versions_applied"] += 1
        # Only once applied in full: after a failed apply (`_thr_guarded`)
        # the next one still counts the version as newly applied.
        thr_version_seen = version

    def _publish_thresholds_impl(force: bool = False) -> None:
        """Publish the worker's current per-query top-m scores to peers.

        Called after each file, but snapshots are taken only when
        snapshot_interval has elapsed. Less frequent updates loosen the
        peers' bounds without affecting correctness.

        Scores are rounded toward -inf in FP16 and published asynchronously
        using SnapshotPublisher. New snapshots are skipped while one is in
        flight. Repeated background failures trigger synchronous publishing;
        device faults are re-raised.

        force bypasses the interval, waits for any pending snapshot, and
        publishes synchronously at the end of the scan.
        """
        nonlocal thr_snapshot_async, thr_last_snapshot_t
        if thr_exchange is None or thr_snapshots is None:
            return
        st = thr_exchange.stats
        snap = thr_snapshots
        if force and not snap.close(timeout=_THR_SNAPSHOT_DRAIN_S):
            # A snapshot still in flight could land after a final one and
            # replace it with older (looser, still valid) lists; leave it as
            # the last publish rather than race it.
            logger.warning(
                "threshold exchange: a background snapshot is still running "
                "after %.0fs; skipping the final publish", _THR_SNAPSHOT_DRAIN_S)
            return
        err = snap.take_error()
        if err is not None:
            if snap.consecutive_failures >= _THR_ASYNC_MAX_FAILURES:
                # From here on snapshots are taken on this thread.
                thr_snapshot_async = False
            if not force or _is_device_fault(err):
                raise err
            # The final publish still goes ahead; count the lost one.
            st["publish_failures"] += 1
            logger.warning("threshold exchange: a background publish failed "
                           "(%s: %s)", type(err).__name__, err)
        now = time.monotonic()
        if not force:
            interval = thr_exchange.snapshot_interval(now - thr_scan_t0)
            if now - thr_last_snapshot_t < interval:
                st["publish_skipped_interval"] += 1
                return
            if snap.busy:
                st["publish_skipped_busy"] += 1
                return
        out = {specs[m].name: _own_top(m, publish=True) for m in range(len(specs))}
        thr_last_snapshot_t = now
        if not force and thr_snapshot_async and snap.submit(out):
            st["publish_snapshots_async"] += 1
            return
        snap.run_inline(out)
        st["publish_snapshots_sync"] += 1


    # Build query selectors once per run. spec_qsel selects score rows,
    # while spec_qrows selects filter rows. None means all rows;
    # contiguous selections use slices to avoid gathers.
    #
    # For reordered queries, track each search's state row order and the
    # mappings between that order and file order. No mapping is needed
    # when the state is already in file order.
    spec_state_rows: list = [None] * len(specs)
    spec_to_canon: list = [None] * len(specs)
    spec_to_state: list = [None] * len(specs)
    spec_qsel = []
    for m in range(len(specs)):
        grp = spec_group[m]
        order = vt_order.get(grp)
        if order is None:
            spec_qsel.append(_row_selector(
                _local_positions(spec_rows[m], group_rows.get(grp)), device))
            continue
        # A whole-file search means the matrix is full height (its union is
        # every row), so its canonical rows are all of them.
        canon = (np.arange(n_q, dtype=np.int64) if spec_rows[m] is None
                 else np.asarray(spec_rows[m], dtype=np.int64))
        pos = _positions_in(canon, order, n_q)
        to_state = np.argsort(pos, kind="stable")
        spec_state_rows[m] = canon[to_state]
        if not np.array_equal(to_state, np.arange(len(to_state))):
            spec_to_state[m] = torch.from_numpy(to_state).to(device)
            spec_to_canon[m] = torch.from_numpy(
                np.argsort(to_state, kind="stable")).to(device)
        # A whole-matrix search keeps `None` (no indexing at all), as today.
        spec_qsel.append(None if spec_rows[m] is None
                         else _row_selector(pos[to_state], device))
        if spec_rows[m] is not None and not isinstance(spec_qsel[m], slice):
            raise RuntimeError(
                f"search {specs[m].name!r}: the reordered query layout did not "
                f"give it a contiguous block")
    # Dense cosine's per-query divisor, restricted to each spec's OWN rows so it
    # lines up with the score matrix after `spec_qsel`.
    spec_cos_scale = [
        None if (specs[m].metric != "cosine" or specs[m].vector_type != "dense"
                 or spec_q_norms[m] is None)
        else (spec_q_norms[m] if spec_qsel[m] is None
              else spec_q_norms[m][spec_qsel[m]]).contiguous()
        for m in range(len(specs))
    ]
    # A per-query filter masks excluded cells to -inf BEFORE the packer divides
    # by the query norm, and -inf / NaN (or / inf) is NaN: an excluded row would
    # come back as a NaN candidate. A filtered cosine search whose own queries
    # include a non-finite norm therefore divides by the query norm in `_scores`
    # instead (before masking): same bits for every finite query, excluded
    # cells stay -inf. One check per run.
    for m in range(len(specs)):
        cs = spec_cos_scale[m]
        if cs is not None and _is_per_query(specs[m].filter) and not bool(torch.isfinite(cs).all()):
            logger.warning(
                "search %r: %d of its queries have a non-finite norm (NaN/inf "
                "query vector); dividing by the query norm before the per-query "
                "filter mask so filter-excluded rows stay excluded",
                specs[m].name, int((~torch.isfinite(cs)).sum()))
            spec_cos_scale[m] = None

    # spec_qrows is built further down, once `filter_rows` is known: its base is
    # the per-FILTER mask height, not the file's. See there.
    if any(r is not None for r in spec_rows):
        logger.info(
            "query-row subsets active: %s (file has %d queries; per-spec top-K "
            "state covers %d rows total instead of %d)",
            ", ".join(
                f"{s.name}={len(spec_rows[m])}"
                for m, s in enumerate(specs) if spec_rows[m] is not None
            ),
            n_q,
            sum(n_q if r is None else len(r) for r in spec_rows),
            n_q * len(specs),
        )

    # Per vector_type: does any spec have no filter (or an explicit-but-empty
    # one — see `_is_unfiltered`) OR a per-query filter (see `_is_per_query` —
    # it has no single row-subset to offer, since different queries need
    # different rows)? If so, every spec of that vector_type shares the whole
    # file, uncompacted (`has_baseline`); otherwise every spec has a uniform
    # active filter, so the shared grid is instead the UNION of those
    # filters' surviving rows (`_union_keep`, computed fresh per file below).
    # See this module's docstring for the full rationale.
    spec_filter = [s.filter for s in specs]
    distinct_filters: list[Filter | None] = list(dict.fromkeys(spec_filter))
    # Computed once per distinct filter (not per file/slice) — the hot
    # per-member `select` closure below does a cheap dict lookup instead of
    # recomputing `Filter.is_per_query()` (a must/should/must_not walk).
    filter_is_per_query: dict[Filter | None, bool] = {f: _is_per_query(f) for f in distinct_filters}
    # Which of those per-query filters can skip filters.py's CPU/numpy path
    # entirely and evaluate GPU-natively instead (Front A — see
    # _gpu_eligible); each such filter's match_from_query/range_from_query
    # leaves get their small per-query GPU state (vocab codes, membership
    # matrices, bound tensors) built ONCE here, not per file — the
    # per-query analog of Q_gpu_by_vt's one-time transfer above. Keyed by
    # the FilterCondition itself (not by Filter), so two different filters
    # sharing an identical per-query leaf build/transfer it only once —
    # same sharing leaf_arrays/leaf_gpu already give the corpus side below.
    filter_is_gpu_eligible: dict[Filter | None, bool] = {f: _gpu_eligible(f) for f in distinct_filters}
    # Mixed per-query filters also need GPU state for their structured predicates.
    filter_is_mixed: dict[Filter | None, bool] = {
        f: bool(use_combo and f is not None and _is_mixed(f)) for f in distinct_filters}
    gpu_query_gpu: dict[FilterCondition, object] = {}
    gpu_vocabs: dict[FilterCondition, np.ndarray] = {}
    # Prebuild vocab lookup tables once instead of once per corpus file. 
    # The byte cap applies across all conditions to bound resident memory; 
    # conditions that do not fit fall back to per-file lookup construction.
    gpu_vocab_luts: dict[FilterCondition, _VocabLut] = {}
    lut_budget = _VOCAB_LUT_PREBUILD_BYTES
    for f in distinct_filters:
        if not (filter_is_gpu_eligible[f] or filter_is_mixed[f]):
            continue
        for cond in f.all_conditions():
            if cond.match_from_query is None and cond.range_from_query is None:
                continue  # a static (or text) leaf needs no per-query GPU state
            if cond in gpu_query_gpu:
                continue
            qgpu, vocab = _build_gpu_leaf_state(cond, query_filter_vals, device)
            gpu_query_gpu[cond] = qgpu
            if vocab is not None:
                gpu_vocabs[cond] = vocab
                # Sized BEFORE it is built
                need = _vocab_lut_nbytes(vocab)
                if 0 < need <= min(_VOCAB_LUT_MAX_BYTES, lut_budget):
                    lut = _build_vocab_lut(vocab)
                    if lut is not None:      # `need` already implies this
                        gpu_vocab_luts[cond] = lut
                        lut_budget -= need
    if gpu_vocab_luts:
        logger.info(
            "per-query filter vocab lookup tables: %d prebuilt (%.1f MiB total), "
            "reused by every corpus file instead of rebuilt per file per reader",
            len(gpu_vocab_luts),
            sum(t.nbytes for t in gpu_vocab_luts.values()) / (1 << 20),
        )
    # How many specs share each distinct filter. No longer read by
    # _process_shared_batch (its per-slice `_SliceFilters` releases each mask
    # after the last member using it); still passed through its signature.
    filter_share_count: dict[Filter | None, int] = Counter(spec_filter)

    # Narrow per-query filter masks / plans to the query rows that actually use them.
    # This keeps unrelated query sets in a unified file from increasing mask memory.
    filter_rows: dict[Filter | None, np.ndarray | None] = _union_rows_by_key(
        spec_filter, spec_rows, n_q
    )

    # Uniform and unfiltered paths have no query axis to narrow. Per-query filters
    # are restricted to their own rows, avoiding oversized (queries x slice) masks
    # and unnecessary leaf/combine work. See `_narrow_gpu_leaf_state`.
    for f in list(filter_rows):
        if f is None or not filter_is_per_query[f]:
            filter_rows[f] = None
    # Build filters used by one reordered batch group in its query row order,
    # keeping each search's mask rows contiguous. Shared filters stay in
    # file order, so reordered searches gather their mask rows.
    for f in list(filter_rows):
        if f is None or not filter_is_per_query[f]:
            continue
        f_groups = {spec_group[m] for m, s in enumerate(specs) if s.filter == f}
        order = vt_order.get(next(iter(f_groups))) if len(f_groups) == 1 else None
        if order is None:
            continue
        base = filter_rows[f]
        filter_rows[f] = (order if base is None
                          else order[np.isin(order, np.asarray(base))])

    # Query-axis height of each filter mask.
    filter_n_q: dict[Filter | None, int] = {
        f: (n_q if r is None else len(r)) for f, r in filter_rows.items()
    }

    # Slice per-query filter values to the same rows used by each mask.
    filter_query_vals: dict[Filter, dict[str, np.ndarray]] = {
        f: (
            query_filter_vals if r is None
            else {c: v[r] for c, v in query_filter_vals.items()}
        )
        for f, r in filter_rows.items() if f is not None
    }

    # Precompute file-independent text-query tokenization once per filter with
    # text (GPU-eligible filters have no per-query text, so they need none).
    filter_text_prep: dict[Filter, object] = {
        f: prepare_text_queries(f, filter_query_vals[f])
        for f in distinct_filters
        if f is not None and not filter_is_gpu_eligible[f]
    }

    # Per-FILTER view of the shared per-condition GPU query state, narrowed to
    # that filter's own query rows.
    gpu_query_by_filter: dict[object, dict] = {}
    for f in distinct_filters:
        if f is None or not (filter_is_gpu_eligible[f] or filter_is_mixed[f]):
            continue
        r = filter_rows[f]
        if r is None:
            gpu_query_by_filter[f] = gpu_query_gpu   # full height: share as-is
            continue
        idx = torch.as_tensor(np.asarray(r), dtype=torch.long, device=device)
        gpu_query_by_filter[f] = {
            cond: _narrow_gpu_leaf_state(gpu_query_gpu[cond], idx)
            for cond in f.all_conditions() if cond in gpu_query_gpu
        }

    # Map each spec's query rows into its filter mask's local row numbering
    spec_qrows = [
        _row_selector(_local_positions(spec_rows[m], filter_rows[specs[m].filter]), device)
        if spec_state_rows[m] is None
        else _row_selector(_positions_in(spec_state_rows[m],
                                         filter_rows[specs[m].filter], n_q), device)
        for m in range(len(specs))
    ]
    # The scoring loop maps a per-query mask into a member's rows only when the
    # member has a query selector (`cell_mask[spec_qrows[m]]` under
    # `qsel is not None`). A whole-matrix search on a reordered vector_type
    # whose filter mask is NOT in that matrix's order (a filter shared with
    # another vector_type) would have its mask applied unmapped, so give it an
    # explicit full-height selector to force the mapping.
    for m in range(len(specs)):
        if (spec_state_rows[m] is None or spec_qsel[m] is not None
                or not (filter_is_per_query.get(specs[m].filter)
                        or filter_is_gpu_eligible.get(specs[m].filter))):
            continue
        q = spec_qrows[m]
        if not (isinstance(q, slice) and q.start == 0 and q.stop == n_q):
            spec_qsel[m] = slice(0, n_q)
    if any(r is not None for r in filter_rows.values()):
        logger.info(
            "per-query filter mask height: %s (file has %d queries)",
            "; ".join(
                "+".join(s.name for s in specs if s.filter == f) + f"={filter_n_q[f]}"
                for f, r in filter_rows.items() if r is not None
            ),
            n_q,
        )

    # Host-side filter state and member query-row mappings for file-level
    # skipping of dense queries. Copy only each filter's own conditions,
    # sharing host copies across filters with the same state.
    fskip_states: dict[Filter, dict] = {}
    if fskip_on:
        host_by_state: dict[int, file_skip.HostLeafState] = {}
        for f in distinct_filters:
            if (f is None or not filter_is_per_query[f] or f not in gpu_query_by_filter
                    or not any(s.filter == f and s.vector_type == "dense" for s in specs)):
                continue
            states = gpu_query_by_filter[f]
            fskip_states[f] = {}
            for c in dict.fromkeys(f.all_conditions()):
                if c not in states:
                    continue
                st = states[c]
                if id(st) not in host_by_state:
                    host_by_state[id(st)] = file_skip.HostLeafState(st)
                fskip_states[f][c] = host_by_state[id(st)]
    fskip_vocab = {c: len(v) for c, v in gpu_vocabs.items()}
    fskip_qsel_np = [
        _selector_rows(spec_qsel[m], int(spec_thr[m].shape[0])) for m in range(len(specs))]
    fskip_qrows_np = [
        _selector_rows(spec_qrows[m], int(spec_thr[m].shape[0])) for m in range(len(specs))]

    # Batch group -> its searches (see `_batch_group_keys`).
    vt_spec_idxs: dict[str, list[int]] = {grp: [] for grp in groups}
    for i, s in enumerate(specs):
        vt_spec_idxs[spec_group[i]].append(i)

    vt_configured_batch = {
        "dense": cfg.params.dense_batch_size,
        "sparse": cfg.params.sparse_batch_size,
        "multivector": mv_docs_per_slice,  # derived from multivector_budget_mib
    }
    # Per batch group: the whole file, or the union of its filters' rows.
    has_baseline: dict[str, bool] = {}
    vt_batch_size: dict[str, int | None] = {}     # per vector type
    vt_union_filters: dict[str, list[Filter]] = {}  # per batch group
    for vt in vts_needed:
        # Every search of this vector_type slices the corpus with one batch
        # size, so k_floor spans ALL of them, not just a same-filter subset
        # — see _resolve_vt_batch_size's docstring.
        k_floor = max(s.k for s in specs if s.vector_type == vt)
        vt_batch_size[vt] = _resolve_vt_batch_size(vt_configured_batch[vt], k_floor, vt,
                                                   device)
    for grp, idxs in vt_spec_idxs.items():
        # Front B: a per-query filter no longer forces the whole file — see
        # keeps[f]'s row-level union for a per-query filter (built in the
        # scan's build stage below) and _row_union_from_gpu_leaves's docstring.
        has_baseline[grp] = any(_is_unfiltered(specs[i].filter) for i in idxs)
        bs = vt_batch_size[_group_vt(grp)]
        if has_baseline[grp]:
            logger.info(
                "vector_type=%r: %d search(es) share one full-file batch pass (batch_size=%s)",
                grp, len(idxs), bs,
            )
        else:
            vt_union_filters[grp] = list(dict.fromkeys(spec_filter[i] for i in idxs))
            logger.info(
                "vector_type=%r: no unfiltered search — %d search(es) share one batch pass "
                "over the union of %d distinct filter(s) (batch_size=%s)",
                grp, len(idxs), len(vt_union_filters[grp]), bs,
            )
    # Keep the sparse dense-swap decision fixed for the run using the resolved batch size.
    sparse_q_cache.batch_size = vt_batch_size.get("sparse")
    sparse_q_cache.sparse_chunk = cfg.params.sparse_chunk
    sparse_q_cache.kernel = cfg.params.sparse_kernel
    from nova_bf import sparse_posting_triton as _sp_policy
    _sp_policy.set_policy(cfg.params.sparse_kernel)
    # Only a filter that actually appears in SOME vt's union ever reaches
    # _union_keep (a filter whose vt has has_baseline=True never does) — so
    # only these need the per-file row-level union computed at all (Front B).
    filters_needing_row_union: set[Filter] = {f for fs in vt_union_filters.values() for f in fs}

    # Cross-file batch coalescing: when a vt's union filters are
    # ALL uniform (none per-query) and a real batch_size is configured,
    # small per-file post-compaction batches (selective filters -> few
    # surviving rows/file) get coalesced across several files into one
    # larger GPU call instead of paying per-file, per-member fixed overhead
    # on each tiny batch (see `_flush_coalesce_group` below). Excluded
    # whenever a per-query filter shares the vt: per-query masking
    # (`_gpu_evaluate`'s `leaf_gpu`, or the CPU-fallback `keeps[f]` packed
    # mask) is built PER FILE, sized to that one file's own rows —
    # coalescing would need those rebuilt/concatenated across files too,
    # which `_flush_coalesce_group` doesn't attempt (it only rebuilds
    # UNIFORM filters' plain `(rows,)` keeps entries). `vt_batch_size[vt]`
    # is `None` whenever the user hasn't configured a real batch size
    # (meaning no memory-bounding is wanted either), so coalescing is
    # skipped then too, rather than accumulating an unbounded number of
    # files before ever flushing.
    dense_groups = [grp for grp in groups if _group_vt(grp) == "dense"]
    coalesce_eligible_vts: set[str] = {   # batch groups
        grp for grp in vt_union_filters
        if vt_batch_size[_group_vt(grp)] is not None
        and not any(filter_is_per_query[f] for f in vt_union_filters[grp])
    }

    # Prefetch corpus files with a POOL of reader threads so many S3 GETs are in
    # flight at once — otherwise the GPU sits idle behind one file's latency at a
    # time. pyarrow releases the GIL during IO, so threads parallelize. Reader
    # threads may FINISH in any order, but the consumer below folds files into
    # the running top-K in a FIXED order (ascending `gidx`) regardless of
    # arrival order — see the comment above the consumer loop for why: the
    # merge is commutative in the SCORES it produces, but not in which of
    # several EXACTLY tied candidates a run picks.
    dense_col, sparse_col = cfg.corpus.dense_column, cfg.corpus.sparse_column
    multivector_col = cfg.corpus.multivector_column
    id_col = cfg.corpus.id_column  # None → derive make_point_id(file_key, row) at decode

    # --- tie-break ordinals (see `nova_bf.tiebreak`) --------------------------
    #
    # Every corpus row this worker reads gets a dense ordinal in
    # `[0, rows_this_worker)`, which rides in the low half of the packed
    # selection key and decides which of two EXACTLY-tied candidates wins.
    #
    #   ordinal  the row's position in CORPUS order — `rows_before` below is
    #            just a running counter, so this costs nothing.
    #   id       the row's position in SORTED-ID order, from one sort of this
    #            worker's whole id column here at startup.
    #
    # The `id` sort spans the worker's entire file list rather than each file,
    # because ordinals have to interleave across files to stay comparable when
    # the running top-K folds a later file against an earlier one.
    tiebreak = cfg.params.tiebreak
    rows_before = 0                      # ordinal of this worker's next row
    id_ordinals: dict[int, np.ndarray] | None = None
    # Whether `tiebreak='id'` orders NUMERICALLY. Read from the corpus SCHEMA,
    # not from any row, so every worker resolves the same rule — including one
    # that drew no files at all (`--num-jobs` above the file count).
    id_is_int = tie_unsigned = False
    if tiebreak == "id" and all_files:
        import pyarrow as _pa

        _t = cstore.read_schema(all_files[0].read_path).field(id_col).type
        id_is_int = _pa.types.is_integer(_t)
        tie_unsigned = _pa.types.is_unsigned_integer(_t)
        if not (
            id_is_int or _pa.types.is_string(_t) or _pa.types.is_large_string(_t)
        ):
            # Binary is deliberately NOT accepted. The ordinals would order it
            # by raw bytes, but `hit_ids` render it through Python's bytes
            # repr — whose order differs (`str(b'\\x41z') < str(b'\\x0az')`,
            # because 'A' < '\\') — and `merge` orders those reprs. The two
            # sides would disagree and the winner would move with --num-jobs.
            raise ValueError(
                f"params.tiebreak='id' needs an integer or string "
                f"corpus.id_column; {id_col!r} is {_t}. Use params.tiebreak='ordinal'."
            )
    # Rank ids concurrently with corpus reads. Readers do not use `id_ordinals`;
    # the consumer joins this pass before its first ordinal fold.
    id_rank: dict[str, object] = {}
    id_rank_cancel = Event()
    id_rank_lock = Lock()

    if tiebreak == "id" and mine:
        t_ord = time.perf_counter()

        id_fetch = rust_fetch_columns_enabled()

        def _read_id_column(f):
            # Native download of just the id column's chunks when
            # params.rust_fetch_columns is on (pyarrow still decodes them; see
            # Store.read_columns_fetched); otherwise -- or on any fallback --
            # pyarrow's own projected read.
            if id_fetch:
                got = cstore.read_columns_fetched(f.read_path, [id_col])
                if got is not None:
                    return got[0][id_col]
            return cstore.read_columns(
                f.read_path, [id_col],
                # `None` = the store's setting; `False` projects the column
                # instead of buying the whole file. See ID_PASS_RANGED_GET.
                ranged=None if ID_PASS_RANGED_GET else False,
            )[id_col]

        def _rank_ids() -> None:
            try:
                # `map` preserves file order, including duplicate-id tie order.
                pool_n = max(1, min(ID_PASS_WORKERS, len(mine)))
                with id_rank_lock:
                    if id_rank_cancel.is_set():
                        return
                    pool = ThreadPoolExecutor(max_workers=pool_n)
                    id_rank["pool"] = pool
                try:
                    futures = []
                    for _, f in mine:
                        # Serialize each submission with scan cancellation, without
                        # holding the lock while reads or future results finish.
                        with id_rank_lock:
                            if id_rank_cancel.is_set():
                                return
                            futures.append(pool.submit(_read_id_column, f))
                    # Resolve in file order, preserving the old `map`
                    # guarantee. A failed scan cancels all queued reads.
                    id_arrays = []
                    for future in futures:
                        if id_rank_cancel.is_set():
                            return
                        id_arrays.append(future.result())
                except BaseException:
                    # Submission and read failures both cancel queued work.
                    id_rank_cancel.set()
                    raise
                finally:
                    pool.shutdown(
                        wait=not id_rank_cancel.is_set(), cancel_futures=True
                    )
                    id_rank.pop("pool", None)

                if id_rank_cancel.is_set():
                    return

                id_rank["ordinals"] = dict(zip(
                    [g for g, _ in mine],
                    build_ordinals(id_arrays),
                ))

                n_ids = sum(len(a) for a in id_arrays)
                logger.info(
                    "params.tiebreak='id': ranked %s ids from this worker's %d "
                    "file(s) in %.1fs (%d-way, in parallel with scan reads); ties "
                    "go to the lowest %r, then to the earliest corpus row.",
                    f"{n_ids:,}",
                    len(mine),
                    time.perf_counter() - t_ord,
                    pool_n,
                    id_col,
                )
            except BaseException as exc:
                id_rank["error"] = exc

        rank_thread = Thread(target=_rank_ids, daemon=True)
        id_rank["thread"] = rank_thread


    def _await_ordinals() -> None:
        """Join the id pass and publish its result once."""
        nonlocal id_ordinals

        rank_thread = id_rank.pop("thread", None)
        if rank_thread is None:
            return

        rank_thread.join()

        if "error" in id_rank:
            raise id_rank["error"]

        id_ordinals = id_rank.pop("ordinals")


    # Read only fields referenced by at least one filter.
    filter_cols = sorted({
        c
        for s in specs
        if s.filter
        for c in s.filter.fields()
    })
    # {field: [search names]} for the per-file column checks' messages.
    filter_users = filters_mod.filter_field_users(
        [(s.name, s.filter) for s in specs if s.filter is not None])

    corpus_date_fmts = normalize_date_fields(cfg.corpus.date_fields)

    (read_cols, read_timing, use_native_dense, use_native_sparse, use_native_multivector,
     use_native_fetch, read_col_groups) = (
        _corpus_read_columns(vts_needed, dense_col, sparse_col, multivector_col,
                             id_col, filter_cols))
    # HERE, not in `profiling.configure()`: that runs after the reader threads
    # start, so resetting there discards timings files have already reported
    # (measured: 82% of the split silently lost, and no test catches it).
    profiling.reset_read_split()
    if read_timing:
        logger.info(
            "NOVA_BF_READ_TIMING is set: the read phase is split into fetch / "
            "parquet decode / per-column-group decode / our own decode steps. "
            "This COSTS time — the file is pulled into a buffer before being "
            "parsed, and each column group is decoded again — so read_secs "
            "from this run is not comparable to a normal one."
        )
    need_sparse_norms = any(s.vector_type == "sparse" and s.metric == "cosine" for s in specs)
    # Corpus id strings carried through to decode, kept in RAM per file (only when
    # id_column is set). gidx → pyarrow string array aligned with that file's rows.
    # Shared by every spec; set below whenever ANY spec could still resolve a hit
    # from this file (unfiltered, or a filter keeping ≥1 row) — never gated on the
    # CURRENT spec alone, since a restrictive spec's filter dropping a whole file
    # must not block a DIFFERENT spec's id resolution for that same file.
    corpus_ids: dict[int, object] = {}
    io_workers = max(1, io_workers if io_workers is not None else cfg.params.io_workers)

    # One process-wide pool for CPU text tokenization. Its width follows
    # `cpu_thread_count`, while `io_workers` controls only files in flight.
    filter_pool = ThreadPoolExecutor(
        max_workers=cpu_n, thread_name_prefix="bf-scan",
    )

    # The setup phase: compile every Triton kernel version the scan will use,
    # before the scan (and its clock) starts; timed apart from the scan as
    # `setup_s` (see `nova_bf.precompile`).
    setup_t0 = time.perf_counter()
    if _setup_phase_runs(device):
        try:
            pc_plan = _precompile_plan(specs, spec_Q, spec_rows, n_q, vt_batch_size,
                                       cfg=cfg, device=device,
                                       mv_docs_per_slice=mv_docs_per_slice,
                                       spec_q_norms=spec_q_norms, spec_qsel=spec_qsel,
                                       spec_cos_scale=spec_cos_scale, spec_thr=spec_thr,
                                       spec_qrows=spec_qrows, filter_n_q=filter_n_q,
                                       gpu_query_by_filter=gpu_query_by_filter)
            pc_error = None
        except Exception as exc:  # noqa: BLE001 - the scan compiles as it would without it
            logger.warning("precompile: could not plan the run (%s: %s); kernels "
                           "compile during the scan", type(exc).__name__, exc)
            pc_plan = _precompile.RunPlan(searches=[], device=device)
            pc_error = f"{type(exc).__name__}: {exc}"
        _precompile.prepare(cfg, device, pc_plan, plan_error=pc_error)
    setup_secs = time.perf_counter() - setup_t0

    # The buffers natively decoded dense files land in, reused file after
    # file and, when this scan ends normally, by the process's next scan (see
    # `nova_bf.host_pool`); handed back or closed in the scan's `finally`.
    # Fetched before the clock resumes, so replacing or trimming a pool kept
    # from an earlier scan is not timed.
    dense_pool = dense_pool_key = None
    # Buffers for the filtered dense group's compacted rows when a scan holds
    # both dense groups (`DenseCorpusBatch.compact_copy`): one per file that
    # can be in flight, as for the file buffers, made for this scan only.
    compact_pool = None
    sparse_pool = None
    scan_ok = False
    # The `per-file-extra` line's state; made in the scan's `try`, closed in
    # its `finally`.
    fstats = None
    try:
        dense_pool, dense_pool_key = _dense_host_pool(
            io_workers, device, "dense" in vts_needed and use_native_dense)
        if dense_pool is not None and DENSE_FILTERED_GROUP in dense_groups:
            from nova_bf.host_pool import DenseHostPool

            # Yields to the file pool: when memory is short the compacted
            # rows fall back to pageable memory, never the file pool (whose
            # refusal stops the run) is refused because of them.
            compact_pool = DenseHostPool(_dense_pool_count(io_workers),
                                         cudart=dense_pool.cudart, yield_to=dense_pool)
        from nova_bf import sparse_host_pool
        # Only whole-file sparse batches are served from the pool: a scan
        # whose sparse searches are all filtered compacts every file first.
        _native_remap_reset()
        sparse_pool = sparse_host_pool.make_pool(
            io_workers, device,
            "sparse" in vts_needed and bool(has_baseline.get("sparse")),
            "no sparse search" if "sparse" not in vts_needed
            else "every sparse search is filtered (files are compacted)")
        # Timing hook (observe only): the scan's corpus readers start below.
        if hooks_started:
            hooks.resume()
        else:
            hooks.corpus_start()
        _precompile.start_scan()
        # Shut down the shared filter pool on any scan exit; wait for in-flight tasks
        # because they may still be writing into arrays owned by this process.
        rank_thread = id_rank.get("thread")
        if rank_thread is not None:
            rank_thread.start()
    except BaseException:
        # The scan's own `finally` below does this from here on.
        try:
            _precompile.finish()
        finally:
            try:
                if sparse_pool is not None:
                    sparse_host_pool.finish_pool(sparse_pool, False, _device_sync(device))
            finally:
                if compact_pool is not None:
                    compact_pool.close()        # no buffer was handed out yet
                if dense_pool is not None:
                    _finish_dense_host_pool(dense_pool, dense_pool_key, False, device)
        raise
    try:
        from nova_bf import sparse_block_skip as _sbs_stats
        fstats = file_stats.FileStats(
            device, specs, rust_fetch_fetch_stats, rust_fetch_decode_stats,
            {"file_skip": file_skip.counters, "block_skip": _sbs_stats.counters,
             "mv_prune": mv_prune_counters, "feed": feed_wait_counters,
             "host_pool": dense_pool.counters_snapshot if dense_pool is not None else dict})
        _start_threshold_exchange()
        # The files to read, the `2 * io_workers` window of files in flight (read
        # start through consume, including files waiting for or in the
        # filter-build stage) and the queue readers hand finished files to.
        sr = _ScanReads(mine, io_workers)
        fq = sr.fq
        rd = _CorpusRead(
            cstore=cstore, vts_needed=vts_needed, dense_col=dense_col,
            sparse_col=sparse_col, multivector_col=multivector_col, id_col=id_col,
            filter_cols=filter_cols, filter_users=filter_users, read_cols=read_cols,
            read_col_groups=read_col_groups, read_timing=read_timing,
            use_native_dense=use_native_dense, use_native_fetch=use_native_fetch,
            use_native_sparse=use_native_sparse, use_native_multivector=use_native_multivector,
            corpus_date_fmts=corpus_date_fmts, need_sparse_norms=need_sparse_norms,
            sparse_q_nonneg=sparse_q_nonneg, sparse_q_min_pos=sparse_q_min_pos,
            query_vocab=query_vocab, query_vocab_lut=query_vocab_lut,
            dense_pool=dense_pool, sparse_pool=sparse_pool)
        _scan_read_ahead(rd, mine)

        # Separate reading and filtering so downloads continue during filter
        # evaluation and compaction. Without filters, the reader builds inline.
        # `build_q` is unbounded because the window already limits pending files.
        build_q: Queue | None = (
            Queue() if any(f is not None for f in distinct_filters) else None)
        # Readers acquire a permit before downloading and release it after compaction.
        # Allow io_workers plus 50% extra permits to keep downloads running while
        # bounding the memory held by uncompacted files. Build threads never wait
        # for permits.
        uncompacted: Semaphore | None = (
            Semaphore(io_workers + (io_workers + 1) // 2)
            if build_q is not None else None)

        def _release_once(sem: Semaphore):
            done = [False]

            def release() -> None:
                if not done[0]:
                    done[0] = True
                    sem.release()
            return release

        # Whether packed text masks will be built by the text bits kernels
        # (CUDA, kernels on, packed per-query masks): only then are their
        # per-file launch lists worth building ahead.
        warm_text_bits = (text_bits_triton.kernel_ok(device)
                            and pq_mask.mode(device) == "packed")

        def _build_file(state: list, release_uncompacted=None) -> None:
            # The filter-build stage for one read file: filters, leaf arrays,
            # batches and compaction, then the hand-off to the consumer. `state`
            # is emptied first so this frame holds the only references and can
            # drop the table before compaction.
            gidx, f, table, arrs, ids, n_rows_file, rsec = state
            state.clear()
            t1 = time.perf_counter()
            # Evaluate each distinct filter once per file. With the lazy combine on,
            # every per-query filter comes back as a `FilterPlan` for the GPU; legacy
            # routing gives `PackedRowMask`s, and GPU-eligible filters there keep only
            # a row-union mask here when compaction needs one.
            n_rows = n_rows_file
            if n_rows > MAX_ROWS_PER_FILE:
                raise ValueError(
                    f"{f.key} has {n_rows} rows, exceeding MAX_ROWS_PER_FILE="
                    f"{MAX_ROWS_PER_FILE}; encoded row ids (gidx * MAX_ROWS_PER_FILE "
                    f"+ row) would collide with the next file's rows"
                )
            keeps: dict[Filter | None, np.ndarray | None] = {}
            leaf_arrays: dict[FilterCondition, np.ndarray] = {}

            # CPU-fallback filters can run concurrently. Use a private outer pool so tasks
            # waiting on the shared scan pool cannot deadlock that same pool.
            # With the lazy combine on, EVERY filter goes through `evaluate`
            # (per-query ones come back as a `FilterPlan` / `TextPart`
            # for the GPU); off, GPU-eligible filters keep `_gpu_evaluate`.
            cpu_fallback_filters = [
                f for f in distinct_filters
                if f is not None and (use_combo or not filter_is_gpu_eligible[f])
            ]
            # one mask per static condition per file, shared by all filters
            static_cache: dict = {}
            if len(cpu_fallback_filters) > 1:
                with ThreadPoolExecutor(max_workers=len(cpu_fallback_filters)) as pool:
                    masks = list(pool.map(
                        lambda f: evaluate(f, table, filter_query_vals[f],
                                           filter_pool, filter_text_prep.get(f),
                                           combo=use_combo, static_cache=static_cache,
                                           parts_budget=cfg.params.combo_parts_max_bytes),
                        cpu_fallback_filters,
                    ))
            else:
                masks = [evaluate(f, table, filter_query_vals[f], filter_pool,
                                  filter_text_prep.get(f), combo=use_combo,
                                  static_cache=static_cache,
                                  parts_budget=cfg.params.combo_parts_max_bytes)
                         for f in cpu_fallback_filters]
            for f, mask in zip(cpu_fallback_filters, masks):
                # Warm each plan's text-part row union here, on the build thread:
                # the GPU thread then skips empty slices on the host
                # without a sync.
                if isinstance(mask, FilterPlan):
                    for part in mask.masks():
                        part.union_packed()
                        # and the text bits kernels' per-file launch lists,
                        # when they will run
                        if warm_text_bits:
                            _text_bits_host(part)
                keeps[f] = mask

            # GPU-eligible filters share/deduplicate corpus leaf arrays.
            for f in distinct_filters:
                if f is None:
                    keeps[f] = None
                elif isinstance(keeps.get(f), FilterPlan):
                    # its per-query structured conditions run on the GPU
                    plan = keeps[f]
                    for cond in f.all_conditions():
                        if _is_pq_struct(cond) and cond not in leaf_arrays:
                            leaf_arrays[cond] = _corpus_leaf_array(
                                cond, table, gpu_vocabs.get(cond),
                                gpu_vocab_luts.get(cond),
                            )
                    if f in filters_needing_row_union:
                        # superset of what the structured must side admits
                        # (static rows are already in the plan)
                        plan.struct_union = _row_union_from_gpu_leaves(
                            f, leaf_arrays, query_filter_vals, n_rows, include_static=False)
                elif filter_is_gpu_eligible[f]:
                    for cond in f.all_conditions():
                        if cond not in leaf_arrays:
                            leaf_arrays[cond] = _corpus_leaf_array(
                                cond, table, gpu_vocabs.get(cond),
                                gpu_vocab_luts.get(cond),
                            )
                    if f in filters_needing_row_union:
                        union = _row_union_from_gpu_leaves(f, leaf_arrays, query_filter_vals, n_rows)
                        keeps[f] = union if union is not None else np.ones(n_rows, dtype=bool)

            # File-level dead-query skip: which of each filter's queries could
            # match some row of this file, from the leaf arrays just built (no
            # extra reads; the file is read and decoded the same either way).
            file_live: dict = {}
            if fskip_states:
                summaries: dict = {}
                for f, states in fskip_states.items():
                    lv = _file_live(f, keeps.get(f), leaf_arrays, states, fskip_vocab,
                                    filter_n_q[f], filter_is_gpu_eligible[f], summaries)
                    if lv is not None:
                        file_live[f] = lv
                summaries = None

            # Drop raw table references before compaction/next-file blocking.
            table = masks = mask = None

            # Build per-vector-type batches and compact filtered-only types in the build
            # stage. `raw_stats` records pre-compaction work; `batch_orig_rows` maps
            # compacted rows back to true file rows.
            batches: dict[str, object] = {}
            raw_stats: dict[str, tuple[int, int]] = {}
            batch_orig_rows: dict[str, np.ndarray | None] = {}
            if "dense" in vts_needed:
                # Compacted in place, in its pool buffer when it has one.
                b = DenseCorpusBatch(arrs["dense"], arrs.pop("dense_buffer", None))
                # Report float32-equivalent bytes because scoring always uses float32.
                raw_stats["dense"] = (
                    b.n_rows, int(b.arr.shape[0]) * int(b.arr.shape[1]) * 4,
                )
                # With two dense batch groups the unfiltered one scores the
                # whole file, so the filtered one compacts without moving rows
                # within the shared array (`compact_copy`).
                for grp in dense_groups:
                    if has_baseline[grp]:
                        batches[grp], batch_orig_rows[grp] = b, None
                    else:
                        keep = _union_keep(vt_union_filters[grp], keeps, n_rows)
                        batches[grp], batch_orig_rows[grp] = (
                            b.compact(keep) if len(dense_groups) == 1
                            else b.compact_copy(keep, compact_pool))
                keep = None
            if "multivector" in vts_needed:
                mv_offsets, mv_flat = arrs["multivector"]
                b = MultiVectorCorpusBatch(mv_offsets, mv_flat)
                raw_stats["multivector"] = (b.n_rows, b.nbytes)
                if has_baseline["multivector"]:
                    batches["multivector"], batch_orig_rows["multivector"] = b, None
                else:
                    batches["multivector"], batch_orig_rows["multivector"] = b.compact(
                        _union_keep(vt_union_filters["multivector"], keeps, n_rows)
                    )
            if "sparse" in vts_needed:
                sp_offsets, sp_idx, sp_val, sp_norms, sp_gate = arrs["sparse"]
                b = SparseCorpusBatch(
                    sp_offsets, sp_idx, sp_val, sp_norms, query_vocab, need_sparse_norms,
                    sp_gate, sparse_q_cache,
                )
                b.value_range = arrs.get("sparse_value_range")
                sparse_buf = arrs.pop("sparse_buffer", None)
                if sparse_buf is not None:
                    b.attach_buffer(sparse_buf, arrs.pop("sparse_pool_offsets"))
                raw_stats["sparse"] = (b.n_rows, b.nbytes)
                if has_baseline["sparse"]:
                    batches["sparse"], batch_orig_rows["sparse"] = b, None
                else:
                    batches["sparse"], batch_orig_rows["sparse"] = b.compact(
                        _union_keep(vt_union_filters["sparse"], keeps, n_rows)
                    )
                    if sparse_buf is not None:
                        # The compacted batch has arrays of its own.
                        sparse_buf.release()
                sparse_buf = None
            # This frame's raw table and uncompacted vectors are dropped now, so a
            # reader may start another download. When an unfiltered search shares
            # a vector type (`has_baseline`), its batch is the whole file and is
            # not compacted; such files are then bounded by `window` alone.
            arrs = b = mv_offsets = mv_flat = None
            sp_offsets = sp_idx = sp_val = sp_norms = sp_gate = None
            if release_uncompacted is not None:
                release_uncompacted()
            # `filter_secs` includes both filter evaluation and compaction, but not
            # the time the file waited for a build thread.
            t2 = time.perf_counter()

            fq.put((gidx, batches, batch_orig_rows, raw_stats, ids, keeps, leaf_arrays,
                    n_rows, rsec, t2 - t1, file_live))
            arrs = batches = batch_orig_rows = raw_stats = None
            keeps = leaf_arrays = ids = b = union = file_live = None

        gates = _ReadGates(io_workers, rd.read_ahead)
        readers_lock = Lock()
        readers_left = [gates.threads]

        def reader(i):
            try:
                _read_files(i)
            finally:
                # The LAST reader to finish, however it finished, queues one end
                # marker per build thread. Markers then come after every file, so
                # all build threads stay busy until the queue is drained, rather
                # than idle ones leaving while the last files are still queued.
                if build_q is not None:
                    with readers_lock:
                        readers_left[0] -= 1
                        last = readers_left[0] == 0
                    if last:
                        for _ in range(io_workers):
                            build_q.put(None)

        def builder():
            while True:
                state = build_q.get()
                if state is None:
                    return
                release = _release_once(uncompacted)
                try:
                    _build_file(state, release)
                except Exception as exc:
                    # As in `reader`: the failed file keeps its `window` permit.
                    # Its `uncompacted` permit goes back so no reader hangs on it.
                    release()
                    fq.put(exc)
                    return

        def _read_files(i):
            while True:
                dl = gates.take(i)
                try:
                    if not _read_one(dl):
                        return
                finally:
                    if dl is not None:
                        dl.finish()

        def _read_one(downloads) -> bool:
            """Claim, read and hand off one file; False when no file is left or
            the read failed (the thread then stops)."""
            item = sr.claim()
            if item is None:
                return False
            gidx, f = item
            # Taken after `window`, before the download (and its clock)
            # starts; the build stage owns it from the hand-off on.
            handed_off = False
            if uncompacted is not None:
                uncompacted.acquire()
            # Propagate reader failures through the queue so the consumer does not block
            # forever waiting for a file whose reader thread exited.
            try:
                state = _read_corpus_file(rd, gidx, f, downloads=downloads)
                # Hand the file to the filter-build stage. With filters it runs
                # on a build thread, so this reader can start its next download
                # now; this file keeps its `window` permit until consumed.
                if build_q is None:
                    _build_file(state)
                else:
                    build_q.put(state)
                    handed_off = True
                state = None
            except Exception as exc:
                # Keep the `window` permit held so surviving readers cannot race
                # ahead after failure; the `uncompacted` one is released.
                if uncompacted is not None and not handed_off:
                    uncompacted.release()
                fq.put(exc)
                return False
            return True

        for i in range(gates.threads):
            Thread(target=reader, args=(i,), name="bf-read", daemon=True).start()
        if build_q is not None:
            for _ in range(io_workers):
                Thread(target=builder, name="bf-build", daemon=True).start()

        # Run-wide timing diagnostics:
        # io_wait: time waiting for reader output.
        # compute_stage_secs: scan-thread time spent uploading slices,
        #   launching kernels, and performing host work (not GPU-busy time).
        # read_secs: cumulative read time across reader threads.
        # filter_secs: cumulative filter evaluation and compaction time.
        # sync_secs: end-of-file bookkeeping and final GPU drain, primarily
        # waiting for previously queued GPU work to complete.
        any_filter = any(s.filter is not None for s in specs)
        io_wait = compute_stage_secs = read_secs = filter_secs = sync_secs = 0.0
        live_seen_prev: dict[int, tuple[int, int]] = {}
        rows_seen = 0
        # Decoded-byte accounting used for throughput metrics. Dense bytes are
        # normalized to float32-equivalent size; other vector types use their batch size.
        bytes_seen = 0
        wall0 = time.perf_counter()

        # Reset the process-wide prune tallies FIRST, and unconditionally.
        # A disable left by an earlier run's failed audit survives the reset
        # (by design); remember it so the manifest can say it was inherited.
        mv_inherited_disable = mv_fp16.audit_disabled()
        _MV_PRUNE.update({k: (0.0 if isinstance(v, float) else 0)
                          for k, v in _MV_PRUNE.items()})
        mv_fp16.reset_gate_stats()
        mv_fp16.reset_audit_counters()

        # The multivector prune is OPT-OUT: `params.multivector_prune` defaults
        # to "fp16", and `off` is how a config declines it. Certification and
        # the float16 query copy are done lazily from the first corpus slice,
        # so this only allocates state; `None` leaves every scoring path
        # byte-for-byte as it was.
        mv_prune = None
        if "multivector" in vts_needed and cfg.params.multivector_prune == "fp16":
            from nova_bf.mv_fp16 import Fp16State

            # Reject a malformed NOVA_BF_MV_PRUNE_AUDIT here, at startup,
            # rather than letting it silently mean "not audited" for a run the
            # operator asked to have verified.
            mv_fp16.check_audit_env()

            # The audit DISABLE is deliberately not cleared: if the bound was
            # wrong once it is wrong for the same code again.
            if mv_fp16.audit_disabled():
                logger.warning(
                    "float16 multivector prune stays OFF: an earlier run in "
                    "this process failed its audit (%s)",
                    mv_fp16.audit_disabled())
            mv_prune = Fp16State(
                min_prune_rate=cfg.params.multivector_min_prune_rate)

        # Per-batch-group buffers for coalescing compacted file batches into larger
        # `_process_shared_batch` calls. Flush when accumulated rows reach the target,
        # with a final flush for any remainder.
        coalesce_buf: dict[str, list[tuple]] = {grp: [] for grp in coalesce_eligible_vts}
        coalesce_rows: dict[str, int] = {grp: 0 for grp in coalesce_eligible_vts}

        def _flush_coalesce_group(grp: str) -> float:
            vt = _group_vt(grp)
            buf = coalesce_buf[grp]
            # A file contributing no rows — an empty shard, or every row dropped by
            # the union filter — must be dropped BEFORE concatenating.
            buf = [e for e in buf if e[1].n_rows]
            if not buf:
                coalesce_buf[grp] = []
                coalesce_rows[grp] = 0
                return 0.0
            concat = {
                "dense": _concat_dense_batches,
                "sparse": _concat_sparse_batches,
                "multivector": _concat_multivector_batches,
            }[vt]
            # A group of one file (common when every file alone fills a batch)
            # has nothing to join: the batch and the per-row arrays below are
            # used as they are rather than copied by a one-element concatenate.
            combined_batch = concat([entry[1] for entry in buf])

            def _join(parts):
                return parts[0] if len(parts) == 1 else np.concatenate(parts)

            encoded_ids = _join([
                file_gidx * MAX_ROWS_PER_FILE + orig_rows
                for file_gidx, _, orig_rows, _, _, _ in buf
            ])

            # Build tie-break ordinals in the same concatenated row order as the coalesced
            # batch. Each file needs its own ordinal mapping/base.
            ordinal_ids = _join([
                (f_ord[orig_rows] if f_ord is not None else f_base + orig_rows)
                for _, _, orig_rows, _, f_base, f_ord in buf
            ]).astype(np.int64, copy=False)
            
            # Rebuild uniform keep masks in the coalesced batch's row order so downstream
            # selection can use identity indexing (`orig_rows=None`).
            combined_keeps = {
                f: _join([
                    file_keeps[f][orig_rows] for _, _, orig_rows, file_keeps, _, _ in buf
                ])
                for f in vt_union_filters[grp]
            }
            elapsed = _process_shared_batch(
                combined_batch, vt_spec_idxs[grp], specs, spec_Q, spec_q_norms,
                spec_top_key, spec_top_enc, spec_thr,
                combined_keeps, filter_is_per_query, filter_is_gpu_eligible, {}, gpu_query_by_filter,
                filter_share_count, vt_batch_size[vt], 0, device, orig_rows=None,
                encoded_row_ids=encoded_ids, ordinal_row_ids=ordinal_ids,
                spec_qsel=spec_qsel, spec_qrows=spec_qrows, filter_n_q=filter_n_q,
                spec_cos_scale=spec_cos_scale,
                multivector_budget_elements=(
                    mv_budget_elements if vt == "multivector" else None
                ),
                multivector_double_buffer=(
                    cfg.params.multivector_double_buffer if vt == "multivector" else False
                ),
                two_pass=cfg.params.two_pass == "auto",
                mv_prune=mv_prune if vt == "multivector" else None,
                spec_thr_ext=spec_thr_ext,
            )
            coalesce_buf[grp] = []
            coalesce_rows[grp] = 0
            return elapsed

        prof_window = profiling.configure()
        if prof_window is not None:
            logger.info(
                "%s=%d:%d — the scan runs normally and torch.profiler records only "
                "those files, so the trace is the STEADY state rather than the "
                "live-heavy first files.",
                profiling.PROFILE_FILES, *prof_window,
            )
        prev_t, prev_compute, prev_io = wall0, compute_stage_secs, io_wait
        prev_sync = sync_secs
        # `twopass.stats()` is cumulative for the whole run, and the per-file
        # line reports DELTAS, so the previous reading has to be carried the
        # same way `prev_compute` is.
        prev_tp = {"tile_pairs_full": 0, "tile_pairs_live": 0,
                   "slices_twopass": 0, "slices_plain": 0, "rows_full": 0,
                   "rows_live": 0, "rows_padded": 0}
        with tqdm(total=len(mine), unit="file", dynamic_ncols=True, desc="bf") as bar:
            for want_gidx, _f in mine:
                w0 = time.perf_counter()
                # In file order; the file's window permit goes back, so a reader
                # may start another.
                (gidx, batches, batch_orig_rows, raw_stats, ids, keeps, leaf_arrays, file_rows,
                 rsec, fsec, file_live) = sr.take(want_gidx)
                io_wait += time.perf_counter() - w0
                # For `per-file-extra`: files already read and waiting behind
                # this one, and rows per vector type before and after the filter.
                ready_ahead = len(sr.pending) + sr.fq.qsize()
                rows_kept = {vt: getattr(b, "n_rows", None) for vt, b in batches.items()}
                rows_in = {vt: st[0] for vt, st in raw_stats.items()}
                read_secs += rsec
                filter_secs += fsec
                bar.update(1)
                profiling.start(bar.n)

                # The build stage already wrapped and, when needed, union-compacted each batch.

                # Transfer GPU-eligible filter leaf arrays once per file; payload filters are
                # independent of vector type.
                leaf_gpu: dict[FilterCondition, object] = {
                    cond: torch.from_numpy(arr).to(device, non_blocking=True)
                    for cond, arr in leaf_arrays.items()
                }

                # Account for the pre-compaction corpus once per vector type, not per spec.
                #
                # Retain ids only when some spec may still hit this file. GPU row-union masks
                # are conservative, so this may retain unnecessary ids but never drops needed
                # ones.
                if id_col and any(mask is None or mask.any() for mask in keeps.values()):
                    corpus_ids[gidx] = ids
                
                # Advance ordinals by the file's original row count so tie-break order is
                # independent of filtering/compaction.
                ordinal_base = rows_before
                rows_before += file_rows
                if rows_before > MAX_ROWS_PER_WORKER:
                    raise RuntimeError(
                        f"this worker's corpus slice exceeds {MAX_ROWS_PER_WORKER:,} "
                        "rows, which overflows the 32-bit tie-break field and would "
                        "make ties non-deterministic again. Split the work further "
                        "with a larger `--num-jobs`."
                    )
                
                # Consume each file's precomputed ordinal mapping once and release it.
                _await_ordinals()
                file_ordinals = None if id_ordinals is None else id_ordinals.pop(gidx)

                for vt in vts_needed:
                    raw_rows, raw_bytes = raw_stats[vt]
                    rows_seen += raw_rows
                    bytes_seen += raw_bytes

                def _group_compaction(grp):
                    """File-level dead-query skip: the group's queries that
                    can match this file (see `_compact_group`), None for
                    all of them, or `_ALL_DEAD`."""
                    if not (file_live and _group_vt(grp) == "dense"
                            and isinstance(batches[grp], DenseCorpusBatch)
                            and batches[grp].n_rows
                            and any(specs[m].filter in file_live
                                    for m in vt_spec_idxs[grp])):
                        return None
                    return _compact_group(
                        vt_spec_idxs[grp], specs, file_live, fskip_qsel_np,
                        fskip_qrows_np, spec_Q, spec_q_norms, spec_top_key,
                        spec_top_enc, spec_thr, spec_thr_ext, spec_cos_scale,
                        spec_qsel, spec_qrows, keeps, gpu_query_by_filter,
                        filter_n_q, filter_is_gpu_eligible, device, fskip_cut,
                        two_pass=cfg.params.two_pass == "auto")

                def _group_score(grp, g, defer=False):
                    """Score (or, with `defer`, set up) one group on this
                    file's batch, `g` its compaction or None."""
                    vt = _group_vt(grp)
                    return _process_shared_batch(
                        batches[grp], vt_spec_idxs[grp] if g is None else g.members,
                        specs, spec_Q if g is None else g.spec_Q,
                        spec_q_norms if g is None else g.spec_q_norms,
                        spec_top_key if g is None else g.top_key,
                        spec_top_enc if g is None else g.top_enc,
                        spec_thr if g is None else g.thr,
                        keeps if g is None else g.keeps,
                        filter_is_per_query, filter_is_gpu_eligible, leaf_gpu,
                        gpu_query_by_filter if g is None else g.query_gpu_by_filter,
                        filter_share_count, vt_batch_size[vt], gidx, device,
                        orig_rows=batch_orig_rows[grp],
                        ordinal_base=ordinal_base,
                        ordinal_row_ids=(
                            None if file_ordinals is None
                            else (
                                file_ordinals if batch_orig_rows[grp] is None
                                else file_ordinals[batch_orig_rows[grp]]
                            )
                        ),
                        spec_qsel=spec_qsel if g is None else g.qsel,
                        spec_qrows=spec_qrows if g is None else g.qrows,
                        filter_n_q=filter_n_q if g is None else g.filter_n_q,
                        spec_cos_scale=spec_cos_scale if g is None else g.cos_scale,
                        multivector_budget_elements=(
                            mv_budget_elements if vt == "multivector" else None),
                        multivector_double_buffer=(
                            cfg.params.multivector_double_buffer
                            if vt == "multivector" else False),
                        two_pass=cfg.params.two_pass == "auto",
                        mv_prune=mv_prune if vt == "multivector" else None,
                        spec_thr_ext=spec_thr_ext if g is None else g.thr_ext,
                        group_config=None if g is None else g.config,
                        defer=defer,
                    )

                def _group_done(g) -> None:
                    if g is not None:
                        g.scatter(spec_top_key, spec_top_enc, spec_thr)
                        g.release()

                # Dense groups over the same rows of this file (a filtered
                # group none of whose rows its filters drop) score each
                # device slice together (`_drive_dense_groups`).
                together = [grp for grp in dense_groups
                            if grp not in coalesce_eligible_vts
                            and batches[grp].rows_shared_with(batches[dense_groups[0]])]
                if len(together) < 2:
                    together = []
                for grp in groups:
                    vt = _group_vt(grp)
                    if grp in coalesce_eligible_vts:
                        coalesce_buf[grp].append((
                            gidx, batches[grp], batch_orig_rows[grp],
                            {f: keeps[f] for f in vt_union_filters[grp]},
                            ordinal_base, file_ordinals,
                        ))
                        coalesce_rows[grp] += batches[grp].n_rows
                        if coalesce_rows[grp] >= vt_batch_size[vt]:
                            compute_stage_secs += _flush_coalesce_group(grp)
                    elif grp in together:
                        if grp != together[0]:
                            continue        # scored with the first
                        live_cps = [(h, cp) for h in together
                                    for cp in (_group_compaction(h),)
                                    if cp is not _ALL_DEAD]
                        if len(live_cps) == 1:
                            compute_stage_secs += _group_score(*live_cps[0])
                        elif live_cps:
                            handles = [_group_score(h, cp, defer=True)
                                       for h, cp in live_cps]
                            empty = [hd is None for hd in handles]
                            if any(empty) and not all(empty):
                                # Only an empty batch defers to None, and
                                # these groups share one batch's rows.
                                raise RuntimeError(
                                    "dense batch groups scored together: one "
                                    "group has rows to score and another none")
                            if not any(empty):
                                compute_stage_secs += _drive_dense_groups(
                                    handles, device)
                            handles = empty = None
                        for _, cp in live_cps:
                            _group_done(cp)
                        live_cps = cp = None
                    else:
                        cp = _group_compaction(grp)
                        if cp is _ALL_DEAD:
                            continue
                        compute_stage_secs += _group_score(grp, cp)
                        _group_done(cp)
                        cp = None

                t_book = time.perf_counter()
                # This file's dense rows are done with: a coalesced batch still
                # waiting for later files takes a copy of its own, and the pool
                # buffer goes back, to be reused once every GPU copy recorded
                # on it has run.
                # With two dense groups the filtered one may hold its
                # compacted rows in a buffer of its own (`compact_pool`).
                file_bufs = list({id(b.buffer): b.buffer for grp in dense_groups
                                  for b in (batches.get(grp),)
                                  if getattr(b, "buffer", None) is not None}.values())
                if file_bufs:
                    for grp in dense_groups:
                        if grp in coalesce_buf:
                            coalesce_buf[grp] = [
                                (e[0], e[1].detached(), *e[2:])
                                if any(e[1].buffer is fb for fb in file_bufs) else e
                                for e in coalesce_buf[grp]
                            ]
                    for fb in file_bufs:
                        fb.release()
                file_bufs = None
                # The same for this file's sparse pool buffer.
                file_buf = getattr(batches.get("sparse"), "buffer", None)
                if file_buf is not None:
                    if "sparse" in coalesce_buf:
                        coalesce_buf["sparse"] = [
                            (e[0], e[1].detached(), *e[2:]) if e[1].buffer is file_buf else e
                            for e in coalesce_buf["sparse"]
                        ]
                    file_buf.release()
                    file_buf = None

                # This file's slices are all enqueued: return its lazy masks'
                # resident `parts` buffers to the pool and drop their index
                # tensors now, before the next file's masks take buffers,
                # rather than whenever the last reference happens to drop.
                for m in keeps.values():
                    if isinstance(m, FilterPlan):
                        for part in m.masks():
                            _resident_release(part)
                        m.release_device()

                # Threshold exchange: publish ours, pick up the peers' maximum.
                _publish_thresholds()
                _apply_external_thresholds(gidx)

                # Per-file live fractions from cumulative device counters.
                stats = live_fractions()
                parts_log: list[str] = []
                if stats:
                    live_seen = {**live_seen_prev}
                    for m, st in sorted(stats.items()):
                        prev_l, prev_r = live_seen_prev.get(m, (0, 0))
                        d_live, d_rows = st["live"] - prev_l, st["rows"] - prev_r
                        live_seen[m] = (st["live"], st["rows"])
                        if d_rows:
                            parts_log.append(
                                f"{specs[m].name}={d_live / d_rows:.4f}"
                            )
                    live_seen_prev = live_seen
                sync_secs += time.perf_counter() - t_book

                # Log per-file deltas so startup and steady-state behavior can be separated.
                # `dgpu` is this file's compute-stage time (see `compute_stage_secs`),
                # not CUDA device execution time; `dsync` is its end-of-file
                # bookkeeping (see `sync_secs`).
                now = time.perf_counter()
                logger.info(
                    "per-file file=%d n=%d/%d t=%.2f dwall=%.2f dgpu=%.2f "
                    "dio_wait=%.2f read=%.2f filter=%.2f rows=%d dsync=%.2f%s",
                    gidx, bar.n, len(mine), now - wall0, now - prev_t,
                    compute_stage_secs - prev_compute, io_wait - prev_io, rsec, fsec, file_rows,
                    sync_secs - prev_sync,
                    (" " + " ".join(parts_log)) if parts_log else "",
                )
                prev_t, prev_compute, prev_io = now, compute_stage_secs, io_wait
                prev_sync = sync_secs
                logger.info("per-file-extra %s", fstats.line(
                    gidx, ready_ahead, rows_in, rows_kept, file_live, spec_thr))
                profiling.stop(bar.n)
                # NOVA_BF_STRICT_NO_COMPILE: a kernel compiled during this file
                # ends the run here, outside any kernel wrapper's fallback.
                _precompile.check()

                # Report this file's two-pass behavior from per-file stat deltas.
                tp = twopass.stats()
                d_full = tp["rows_full"] - prev_tp["rows_full"]
                if d_full:
                    logger.info(
                        "twopass file=%d slices=%d/%d live=%.4f padded=%.4f%s",
                        gidx,
                        tp["slices_twopass"] - prev_tp["slices_twopass"],
                        (tp["slices_twopass"] - prev_tp["slices_twopass"]
                         + tp["slices_plain"] - prev_tp["slices_plain"]),
                        (tp["rows_live"] - prev_tp["rows_live"]) / d_full,
                        (tp["rows_padded"] - prev_tp["rows_padded"]) / d_full,
                        ("" if not tp["tile_pairs_full"] - prev_tp["tile_pairs_full"]
                         else " tiles=%.4f" % (
                             (tp["tile_pairs_live"] - prev_tp["tile_pairs_live"])
                             / (tp["tile_pairs_full"] - prev_tp["tile_pairs_full"])))
                        + ("" if tp["unavailable"] is None
                           else f" DISABLED: {tp['unavailable']}"),
                    )
                prev_tp = {k: tp[k] for k in prev_tp}

                if bar.n % 200 == 0:
                    postfix = f"io_wait={io_wait:.0f}s compute={compute_stage_secs:.0f}s"
                    if any_filter:
                        postfix += f" filter={filter_secs:.0f}s"
                    bar.set_postfix_str(postfix, refresh=False)

        # Flush any coalesced tail that never reached its target batch size.
        # This happens after file-scoped profiling, so tail GPU work is not traced.
        tail_compute = 0.0
        for vt in coalesce_eligible_vts:
            tail_compute += _flush_coalesce_group(vt)
        compute_stage_secs += tail_compute
        # The last scoring is done: put every reordered search's state back in
        # file row order, ONCE. From here on (final publish/apply, the applied
        # threshold, trim, sort, write) everything is file order, as before.
        _canonicalize_state()
        if thr_exchange is not None:
            # Final publish (so late-starting peers inherit this worker's fully
            # converged thresholds) and stop the exchange threads.
            _publish_thresholds(force=True)
            thr_exchange.close(final=True)
            if thr_snapshots is not None:
                thr_exchange.stats["snapshots"] = dict(thr_snapshots.stats)
            if cfg.params.trim_partials:
                # Final, synchronous refresh on this thread (the poller has
                # stopped; the changed peer files are still fetched
                # concurrently, on a transient pool, see `_fetched`):
                # whatever the peers published while this
                # rank finished its scan raises the bound the partial is
                # trimmed against at write time. `_apply_external_thresholds`
                # keeps it monotone, so the value recorded below is still >=
                # every threshold this rank pruned against.
                t_ref = time.perf_counter()
                try:
                    folded = thr_exchange.poll_once()
                except Exception as exc:  # noqa: BLE001 — trim less, never fail
                    folded = 0
                    logger.warning("threshold exchange: final refresh failed (%s); "
                                   "trimming against the last known thresholds", exc)
                _apply_external_thresholds(None, force=True)
                thr_exchange.stats["final_refresh"] = {
                    "peer_files_folded": int(folded),
                    "seconds": round(time.perf_counter() - t_ref, 3),
                }
            # What this worker actually pruned against (the lowered, applied
            # external thresholds), for the partial's `applied_threshold`
            # column. Nothing prunes after this point (the tail flush above
            # was the last scoring), so this is >= every threshold used —
            # and, with `trim_partials`, it is exactly the threshold the
            # write-time trim below drops entries against.
            for m in range(len(specs)):
                spec_thr_applied[m] = (
                    unpack_score(spec_thr_ext[m]).cpu().numpy().astype(np.float32, copy=False)
                    if spec_thr_ext[m] is not None
                    else np.full(int(spec_thr[m].shape[0]), -np.inf, dtype=np.float32)
                )
        if prof_window is not None and tail_compute > 0.0:
            logger.warning(
                "%.2fs of GPU work ran in the trailing coalesce flush, which is "
                "AFTER the per-file loop and therefore outside the %s=%d:%d window "
                "— that work is absent from the trace. Coalesced vector types (%s) "
                "buffer until `*_batch_size` rows; if a type never reaches it, all "
                "of its work lands here. Lower the batch size for that type, or "
                "profile a run with enough files to fill a group.",
                tail_compute, profiling.PROFILE_FILES, *prof_window,
                ", ".join(sorted(coalesce_eligible_vts)) or "none",
            )
        scan_ok = True
    finally:
        # The dense host pool is handled last and on every exit, even when
        # an earlier cleanup step raises, so its page-locked buffers are
        # always either kept for the next scan or closed.
        try:
            if fstats is not None:
                fstats.close()
            # Stop counting kernel builds and restore Triton's hooks, on every exit.
            _precompile.finish()
            if thr_snapshots is not None:
                # Stop the background snapshot first, so it cannot hand
                # over a publish after the exchange is closed.
                thr_snapshots.close(timeout=_THR_SNAPSHOT_DRAIN_S)
            if thr_exchange is not None:
                # No final publish from a failed scan; just stop the threads.
                thr_exchange.close(final=False)
            # A scan failure must not make the daemon coordinator fetch the rest
            # of this rank's ids. Active reads are not interruptible, but queued
            # reads are cancelled and no failure path joins the coordinator.
            with id_rank_lock:
                id_rank_cancel.set()
                rank_pool = id_rank.get("pool")
            if rank_pool is not None:
                rank_pool.shutdown(wait=False, cancel_futures=True)
            # No more filter work can be submitted after this point.
            try:
                filter_pool.shutdown()
            finally:
                # Release run-local two-pass device caches, including on failure.
                try:
                    twopass.release()
                finally:
                    _close_resident_pools()
        except BaseException:
            # A failed cleanup counts as a failed scan: the pool is closed.
            scan_ok = False
            raise
        finally:
            try:
                if sparse_pool is not None:
                    sparse_host_pool.finish_pool(sparse_pool, scan_ok, _device_sync(device))
            finally:
                try:
                    if compact_pool is not None:
                        compact_pool.close(sync=_device_sync(device))
                finally:
                    if dense_pool is not None:
                        _finish_dense_host_pool(dense_pool, dense_pool_key, scan_ok,
                                                device)

    # NOVA_BF_STRICT_NO_COMPILE: a compile in the scan's last file ends the run.
    _precompile.check()

    # Wait for GPU work to finish so search timing includes execution,
    # not just kernel launches. The final sort would wait anyway.
    if str(getattr(device, "type", device)).startswith("cuda") and torch.cuda.is_available():
        t_drain = time.perf_counter()
        torch.cuda.synchronize()
        sync_secs += time.perf_counter() - t_drain
    wall = time.perf_counter() - wall0
    gb = bytes_seen / 1e9
    wall_mbps = bytes_seen / 1e6 / max(wall, 1e-9)         # effective aggregate S3 throughput
    stream_mbps = bytes_seen / 1e6 / max(read_secs, 1e-9)  # avg single-connection throughput
    logger.info(
        "timing: %d files / %d rows / %.2f GB in %.1fs | consumer io_wait=%.1fs compute_stage=%.1fs "
        "sync=%.1fs | "
        "read latency avg=%.3fs/file (summed %.0fs over %d threads)%s",
        len(mine), rows_seen, gb, wall, io_wait, compute_stage_secs, sync_secs,
        read_secs / max(1, len(mine)), read_secs, io_workers,
        f" | filter eval avg={filter_secs / max(1, len(mine)):.3f}s/file "
        f"(summed {filter_secs:.0f}s over {io_workers} threads)" if any_filter else "",
    )
    # Emit one machine-parseable line per run with a stable schema.
    # `wall_mbps` measures aggregate download throughput; compare it against
    # sustained NIC bandwidth to identify saturation.
    # Read and filter times are summed across threads; divide by io_workers
    # to estimate wall time. Since the stages overlap, `io_wait` can reflect
    # either a download or filtering bottleneck.
    read_wall = read_secs / max(1, io_workers)
    filter_wall = filter_secs / max(1, io_workers)
    logger.info(
        "bf-bench io_workers=%d cpu_threads=%d files=%d rows=%d gb=%.3f wall_s=%.1f "
        "wall_mbps=%.1f stream_mbps=%.1f io_wait_s=%.1f compute_stage_s=%.1f filter_s=%.1f "
        "read_wall_s=%.1f filter_wall_s=%.1f setup_s=%.1f sync_s=%.1f",
        io_workers, cpu_n, len(mine), rows_seen, gb, wall,
        wall_mbps, stream_mbps, io_wait, compute_stage_secs, filter_secs,
        read_wall, filter_wall, setup_secs, sync_secs,
    )
    _log_mv_prune_summary()

    split = profiling.read_split_totals()
    read_counters = profiling.read_counter_totals()
    if split:
        # Summed over reader threads, like `read_secs` itself — divide by
        # `io_workers` for the wall-comparable figure.
        logger.info(
            # %.3f: six stages each carry a fraction of what one used to, and
            # %.1f printed every one of them as 0.0.
            "bf-bench read_split_s (summed over %d readers; total includes the "
            "instrumentation's own group re-reads, so the stages do not sum to "
            "it) " + " ".join(
                f"{k}=%.3f" for k in profiling.READ_SPLIT_FIELDS
            ) + " total=%.3f file_fetch_mbps=%.0f",
            io_workers,
            *[split.get(k, 0.0) for k in profiling.READ_SPLIT_FIELDS],
            split.get("total", 0.0),
            read_counters.get("read_bytes", 0.0) / 1e6
            / max(split.get("fetch", 0.0), 1e-9),
        )
        logger.info(
            "bf-bench read_split counters: read_bytes=%.0fMB ranged_files=%.0f "
            "of %d (this path fetches WHOLE files, so read_bytes is not what an "
            "untimed run transfers — and `file_fetch_mbps` above is over those "
            "whole-file bytes, where `wall_mbps`/`stream_mbps` are over decoded "
            "VECTOR bytes; the three share no denominator)",
            read_counters.get("read_bytes", 0.0) / 1e6,
            read_counters.get("ranged_files", 0.0), len(mine),
        )
        by_group = {k[len("decode_parquet_"):]: v for k, v in split.items()
                    if k.startswith("decode_parquet_")}
        if by_group:
            logger.info(
                "bf-bench read_split parquet decode by column group "
                "(re-read per group, so these OVERLAP and do not sum to "
                "decode_parquet): %s",
                " ".join(f"{k}={v:.1f}s" for k, v in sorted(by_group.items())),
            )
    # Diagnose WHY the consumer starved (io_wait high), distinguishing the two
    # pipeline stages. `io_workers` sets both the reader and the build-thread
    # count, but more readers only help when reads are the bottleneck. Comparing
    # io_wait against the compute stage alone would mislabel a filter-bound run "IO-bound"
    # and wrongly advise more readers.
    if io_wait > 3 * max(compute_stage_secs, 1e-6):
        if filter_wall > read_wall:
            logger.info(
                "FILTER-bound: build threads spend more wall filtering (~%.0fs) than "
                "readers spend on IO (~%.0fs); io_wait=%.0fs is filter-driven, not slow IO "
                "(aggregate read %.0f MB/s). params.io_workers (currently %d) also sets the "
                "build-thread count, but raising it adds downloads and RAM too — prefer "
                "reducing filter cost or adding ranks.",
                filter_wall, read_wall, io_wait, wall_mbps, io_workers,
            )
        else:
            logger.info(
                "IO-bound: readers spend more wall on IO (~%.0fs) than filtering (~%.0fs) "
                "and the consumer idles %.0f%% waiting — raise params.io_workers "
                "(currently %d).",
                read_wall, filter_wall,
                100 * io_wait / max(io_wait + compute_stage_secs, 1e-9), io_workers,
            )

    # 4. decode each spec's final top-K into hit ids and write its own output.
    #    Either recompute make_point_id from (file_key, row) — only K*n_q ids,
    #    nothing corpus-wide — or, when an id column is configured, read it back
    #    from the in-RAM per-file arrays. Shared by every spec: depends only on
    #    id_col/corpus_ids/all_files, none of which is per-spec.
    
    # ID decoding is on the n_q*k hot path. Flatten per-file IDs once so encoded
    # (gidx, row) pairs resolve as one vectorized `take` instead of scalar lookups.
    # Built lazily and only when an ID column is configured.
    flat_ids: list = [None]  # boxed so the closure can memoize into it

    def _flat_ids():
        if flat_ids[0] is None:
            import pyarrow as pa

            gidxs = sorted(corpus_ids)
            arrays = [
                corpus_ids[g].combine_chunks()
                if isinstance(corpus_ids[g], pa.ChunkedArray) else corpus_ids[g]
                for g in gidxs
            ]
            lens = np.fromiter((len(a) for a in arrays), dtype=np.int64,
                               count=len(arrays))
            # `base` is indexed by gidx, so it must span the largest gidx seen,
            # not just len(arrays) — a filtered run can leave gaps.
            base = np.zeros((max(gidxs) + 1) if gidxs else 1, dtype=np.int64)
            base[np.asarray(gidxs, dtype=np.int64)] = np.concatenate(
                ([0], np.cumsum(lens)[:-1])
            ) if len(lens) else np.zeros(0, dtype=np.int64)

            # Prevent 32-bit offset overflow
            if arrays and pa.types.is_string(arrays[0].type):
                arrays = [a.cast(pa.large_string()) for a in arrays]
            elif arrays and pa.types.is_binary(arrays[0].type):
                arrays = [a.cast(pa.large_binary()) for a in arrays]
            values = pa.concat_arrays(arrays) if arrays else pa.array([])
            if pa.types.is_string(values.type):
                values = values.cast(pa.large_string())
            elif pa.types.is_binary(values.type):
                values = values.cast(pa.large_binary())
            flat_ids[0] = (values, base)
        return flat_ids[0]

    if id_col is not None:
        def resolve_id(e: int) -> str:
            gidx = e // MAX_ROWS_PER_FILE
            row = e % MAX_ROWS_PER_FILE
            return str(corpus_ids[gidx][row].as_py())

        def resolve_id_value(e: int):
            """The id's RAW value, before stringification — what `merge` needs
            to order a numeric id column, since `"10"` precedes `"9"`."""
            return corpus_ids[e // MAX_ROWS_PER_FILE][e % MAX_ROWS_PER_FILE].as_py()
    else:
        def resolve_id(e: int) -> str:
            return make_point_id(
                all_files[e // MAX_ROWS_PER_FILE].key, e % MAX_ROWS_PER_FILE
            )

    # Storage dtypes of the vectors that were actually scored, read from the
    # file footers (schema only, no column data). Best-effort: this is
    # provenance, so a store that cannot answer costs the metadata key, never
    # the run.
    def _dtypes_for(spec) -> dict[str, str]:
        column = (
            cfg.corpus.sparse_column
            if spec.vector_type == "sparse"
            else cfg.corpus.multivector_column
            if spec.vector_type == "multivector"
            else cfg.corpus.dense_column
        )
        qcolumn = (
            cfg.queries.sparse_column
            if spec.vector_type == "sparse"
            else cfg.queries.multivector_column
            if spec.vector_type == "multivector"
            else cfg.queries.dense_column
        )
        out: dict[str, str] = {}
        try:
            if all_files:
                out["corpus_dtype"] = vector_dtype(
                    cstore.read_schema(all_files[0].read_path), column or ""
                )
        except Exception as exc:  # noqa: BLE001 - provenance must never fail a run
            logger.debug("could not read corpus dtype for provenance: %s", exc)
        try:
            qfiles = qstore.list_parquets()
            if qfiles:
                out["queries_dtype"] = vector_dtype(
                    qstore.read_schema(qfiles[0].read_path), qcolumn or ""
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not read queries dtype for provenance: %s", exc)
        return out

    out = Store(cfg.output.path, s3=cfg.output.s3)
    results: dict[str, str] = {}
    # Per-search rows for the run manifest, filled as each output is written.
    manifest_searches: list[dict] = []
    # The corpus as an ordered file list, hashed once: it identifies which run
    # these partials belong to (see results.run_identity) AND goes in the
    # manifest. Computed over `all_files` — post include/exclude, PRE stride —
    # so every rank of one run derives the identical value without coordinating.
    corpus_fp = run_manifest.corpus_fingerprint(all_files)
    # A sharded run's partials must carry whatever `merge` needs to apply the
    # SAME rule across workers that each worker applied within itself. The
    # worker's ordinal cannot travel — it is a private relabelling, meaningless
    # against another worker's — so:
    #
    #   ordinal          the row's GLOBAL corpus position, which `enc` already
    #                    is (`gidx * MAX_ROWS_PER_FILE + row`, and `gidx`
    #                    indexes the same path-sorted list in every worker).
    #   id, string col   nothing: `merge` compares `hit_ids` directly.
    #   id, numeric col  the id's numeric order image, because `hit_ids` reach
    #                    `merge` already stringified.
    #
    # A string id column needs nothing at all, and a single-node run needs
    # nothing either, since there is no reduce.
    if tiebreak == "ordinal":
        # `enc` IS the ordinate — no per-hit work, just write the column.
        resolve_tie = None
        needs_ordinate = True
    elif id_is_int:
        def resolve_tie(e: int) -> int:
            return id_order_scalar(resolve_id_value(e), tie_unsigned)
        needs_ordinate = True
    else:
        resolve_tie = None
        needs_ordinate = False
    want_tie_column = needs_ordinate and num_jobs is not None

    # Each result write is independent. Keep at most 32 submitted tables alive:
    # compression/upload of one result overlaps building the next, while a
    # pathological number of searches cannot retain every table at once.
    pending_writes: list[tuple[SearchSpec, int, str, int, dict, object]] = []
    write_pool = ThreadPoolExecutor(
        max_workers=min(32, max(1, len(specs))), thread_name_prefix="bf-write"
    )

    # Write timing. Each search's parquet is written on a `bf-write` thread, so
    # a write can run while later searches are still being sorted and built.
    # Two different numbers follow from that:
    #   write_secs_summed  each write's own duration (open -> parquet encode ->
    #                      close/commit), summed over searches. Writes overlap
    #                      each other and the main thread, so this is NOT a
    #                      share of the run's wall time.
    #   write_wait_secs    time the main thread sat blocked waiting for writes
    #                      to finish: the part of writing that does add to the
    #                      run's wall time.
    # `result_build_secs` is the main thread's own per-search work between the
    # sort and handing the table to a writer (ids, payload, Arrow table).
    write_secs_summed = 0.0
    write_wait_secs = 0.0
    result_build_secs = 0.0

    def _timed_write(name_w: str, table_w) -> tuple[str, float]:
        t0 = time.perf_counter()
        path_w = out.write(name_w, table_w)
        return path_w, time.perf_counter() - t0

    def _collect_write(item: tuple[SearchSpec, int, str, int, dict, object]) -> None:
        nonlocal write_secs_summed, write_wait_secs
        s_w, _i_w, _name_w, out_n_w, entry_w, future = item
        wait_t0 = time.perf_counter()
        path, secs = future.result()
        write_wait_secs += time.perf_counter() - wait_t0
        write_secs_summed += secs
        logger.info("search=%r wrote %s (%d queries) write_s=%.3f",
                    s_w.name, path, out_n_w, secs)
        results[s_w.name] = path
        entry_w["output_path"] = path
        entry_w.setdefault("timing", {})["write_seconds"] = round(secs, 3)

    # Wall time of the final per-search top-K sort and its copy to the host
    # (below). It follows the scan, so `scan_seconds` excludes it; an engine
    # that returns its sorted top-K to the host inside its timed pass has paid
    # this, so `search_seconds` (= scan + this) is the comparable figure.
    result_sort_secs = 0.0
    try:
        for i, s in enumerate(specs):
            sort_t0 = time.perf_counter()
            # Sort the final top-K by packed key so ties follow deterministic tie-break
            # order. Process query rows in chunks to bound peak GPU memory during sorting.
            h_i = spec_top_key[i].shape[0]
            chunk = max(1, min(h_i, DECODE_CHUNK_SLOTS // max(1, s.k)))
            # Optionally trim partial results using the applied external threshold.
            trim_on = thr_exchange is not None and cfg.params.trim_partials
            trim_key = spec_thr_ext[i] if trim_on else None
            enc_parts, sc_parts, trim_parts = [], [], []
            for r0 in range(0, h_i, chunk):
                kb, order = torch.sort(
                    spec_top_key[i][r0 : r0 + chunk], dim=1, descending=True
                )
                enc_parts.append(spec_top_enc[i][r0 : r0 + chunk].gather(1, order).cpu().numpy())
                del order
                if trim_key is not None:
                    trim_parts.append(_trim_mask(kb, trim_key[r0 : r0 + chunk]).cpu().numpy())
                # Recover scores from the packed keys.
                sc_parts.append(unpack_score(kb).cpu().numpy())
                del kb
            enc = enc_parts[0] if len(enc_parts) == 1 else np.concatenate(enc_parts)
            sc = sc_parts[0] if len(sc_parts) == 1 else np.concatenate(sc_parts)
            del enc_parts, sc_parts
            # Release this search's GPU state before decoding results on the CPU.
            spec_top_key[i] = spec_top_enc[i] = None
            # The `.cpu()` copies above waited for the device, so this interval
            # also covers any scan work still queued when `wall` was taken.
            result_sort_secs += time.perf_counter() - sort_t0
            hooks.pause()  # timing hook: this search's decode + write follow
            build_t0 = time.perf_counter()
            valid = sc > float("-inf")
            nan_hits = np.isnan(sc).sum(axis=1).astype(np.int32) if num_jobs is not None else None
            if trim_key is not None:
                trim = trim_parts[0] if len(trim_parts) == 1 else np.concatenate(trim_parts)
                del trim_parts
                n_before = int(valid.sum())
                # The trimmed entries are FINITE (see `_trim_mask`), so
                # `nan_hits` above is unaffected; dropping them from `valid`
                # is all the writer below needs.
                valid &= ~trim
                n_kept = int(valid.sum())
                logger.info(
                    "search=%r trim: kept %d of %d entries (%.4f of k*NQ=%d; "
                    "dropped %d below the applied external threshold)",
                    s.name, n_kept, n_before, n_kept / max(1, s.k * h_i),
                    s.k * h_i, n_before - n_kept,
                )
                trim_stats = {"entries_before": n_before, "entries_kept": n_kept,
                              "kept_fraction_of_k_nq": round(n_kept / max(1, s.k * h_i), 6)}
            elif trim_on:
                # Exchange on but no peer list was ever applied: nothing to
                # trim against, the partial is written whole.
                n_kept = int(valid.sum())
                logger.info("search=%r trim: no external threshold applied; kept all "
                            "%d entries (%.4f of k*NQ=%d)", s.name, n_kept,
                            n_kept / max(1, s.k * h_i), s.k * h_i)
                trim_stats = {"entries_before": n_kept, "entries_kept": n_kept,
                              "kept_fraction_of_k_nq": round(n_kept / max(1, s.k * h_i), 6)}
            else:
                trim_stats = None
            # A spec with a `rows` subset wrote state for its OWN queries only, so
            # its output covers those rows — ids and payload are sliced to match.
            # `query_ids`/`payload` stay full-length upstream (both loaders return
            # every row) precisely so this slice is the only place that has to know.
            rows_i = spec_rows[i]
            out_n = sc.shape[0]
            import pyarrow as pa

            counts = valid.sum(axis=1).astype(np.int64)
            # `ListArray` offsets are int32; casting silently wraps on overflow and would
            # corrupt the output. Guard `n_q * k` rather than switching to `LargeListArray`,
            # which would change the published GT schema.
            total_hits = int(counts.sum())
            if total_hits > np.iinfo(np.int32).max:
                raise ValueError(
                    f"search {s.name!r}: {total_hits:,} hits overflows the int32 "
                    f"ListArray offsets (limit {np.iinfo(np.int32).max:,}). Reduce k "
                    f"or the query count, or switch this producer and merge.py's to "
                    f"pa.LargeListArray — which changes the output schema."
                )
            offsets = pa.array(
                np.concatenate(([0], np.cumsum(counts))).astype(np.int32), type=pa.int32()
            )
            flat_enc = enc[valid]                       # row-major == list order
            hit_scores = pa.ListArray.from_arrays(
                offsets, pa.array(sc[valid], type=pa.float32())
            )

            raw_taken = None  # the id values for these hits, resolved ONCE
            if id_col is not None:
                values, base = _flat_ids()
                flat_idx = (base[flat_enc // MAX_ROWS_PER_FILE]
                            + (flat_enc % MAX_ROWS_PER_FILE))
                raw_taken = values.take(pa.array(flat_idx))
                hit_ids = pa.ListArray.from_arrays(
                    # `large_string`, NOT `string`: see `_flat_ids`. Casting down
                    # here would wrap the offsets again.
                    offsets, raw_taken.cast(pa.large_string()).fill_null("None")
                )
            else:
                # make_point_id is an md5 per hit; point_ids_array computes them
                # in bulk (natively when the extension is installed).
                hit_ids = pa.ListArray.from_arrays(offsets, point_ids_array(
                    [f.key for f in all_files], flat_enc, MAX_ROWS_PER_FILE))

            hit_tie = None
            if want_tie_column:
                if resolve_tie is None:
                    # ordinal mode: the encoded value already IS the global corpus
                    # position, so no resolution at all.
                    tie_vals = pa.array(flat_enc.astype(np.int64), type=pa.int64())
                else:
                    # `id` mode over a numeric column. Reuses `raw_taken` rather
                    # than resolving every element a second time
                    tie_vals = id_order_array(raw_taken, tie_unsigned)
                hit_tie = pa.ListArray.from_arrays(offsets, tie_vals)

            if rows_i is None:
                out_ids, out_payload = query_ids, payload
            else:
                out_ids = [query_ids[r] for r in rows_i]
                out_payload = {c: [v[r] for r in rows_i] for c, v in payload.items()}
            # Stamped on the PARTIALS too, not just the final file: a partial is a
            # parquet someone can pick up on its own, and a merge that mixed
            # partials from two different runs is exactly the mistake this makes
            # visible.
            dtypes = _dtypes_for(s)
            table = build_result_table(
                out_ids, out_payload, hit_ids, hit_scores,
                provenance(
                    cfg, s, dtypes,
                    corpus_sha=corpus_fp["sha256"],
                    num_jobs=num_jobs,
                    job_rank=job_rank,
                    # A `--max-files` run read only part of its own slice, so its
                    # output is not ground truth. Fingerprinting it separately is
                    # what stops a benchmarking partial from ever merging with a
                    # real one.
                    max_files=max_files,
                    threshold_exchange=(thr_exchange.run_id if thr_exchange is not None else False),
                ),
                hit_tie=hit_tie,
                applied_threshold=(spec_thr_applied[i] if thr_exchange is not None else None),
                nan_hits=nan_hits,
            )
            short_i = int((counts < s.k).sum())
            if num_jobs is not None:
                width = max(3, len(str(num_jobs - 1)))
                name = f"{partial_dir(cfg, s)}/rank{job_rank:0{width}d}.parquet"
                # This worker's slice of the corpus naturally has fewer than k
                # candidates per query most of the time (stride partitioning spreads
                # the corpus thin) -- that's expected here, not a signal of anything.
                # Only `merge` (or this function's own single-node path below) sees
                # the true final count, so that's the only place worth warning.
            else:
                name = result_name(cfg, s)
                warn_if_short(short_i, out_n, s.k, s.name, logger)
            entry = run_manifest.search_entry(s)
            entry.update({
                "queries": out_n,
                "output_file": name,
                "hit_tie_column": want_tie_column,
                # Storage dtypes of the vectors actually scored.
                "corpus_dtype": dtypes.get("corpus_dtype"),
                "queries_dtype": dtypes.get("queries_dtype"),
            })
            if trim_stats is not None:
                entry["trim"] = trim_stats
            if num_jobs is None:
                # Only a whole-corpus run can say anything true about short top-Ks.
                # On a partial, "fewer than k hits" is the normal state of a stride
                # slice, so reporting it would read as a defect that isn't one.
                entry["queries_short_of_k"] = short_i
            build_secs = time.perf_counter() - build_t0
            result_build_secs += build_secs
            entry["timing"] = {"build_seconds": round(build_secs, 3)}
            manifest_searches.append(entry)
            pending_writes.append((
                s, i, name, out_n, entry, write_pool.submit(_timed_write, name, table)
            ))
            del table
            if len(pending_writes) >= 32:
                _collect_write(pending_writes.pop(0))
            hooks.resume()  # timing hook
        hooks.done()  # timing hook: every search's sorted top-K is on the host
        for item in pending_writes:
            _collect_write(item)
    finally:
        write_pool.shutdown(wait=True, cancel_futures=True)

    # The comparable figure as a log line too (the manifest's
    # `timing.search_seconds`), for scripts that read the log rather than the
    # manifest (which may live on S3): reads + filters + scoring + top-K
    # through the sorted top-K on the host; query load, setup and result
    # writing excluded, as in a streaming baseline's timed pass.
    logger.info(
        "bf-bench-search search_s=%.2f scan_s=%.2f result_sort_s=%.3f setup_s=%.3f",
        wall + result_sort_secs, wall, result_sort_secs, setup_secs,
    )
    # Result writing, on its own line so the `bf-bench-search` fields stay as
    # they are. `write_wait_s` is what writing added to wall time;
    # `write_s_summed` is the writes' own durations added up, and they overlap
    # (see `_collect_write`). The run manifest's own write is not included.
    logger.info(
        "bf-bench-write searches=%d result_build_s=%.3f write_wait_s=%.3f write_s_summed=%.3f",
        len(specs), result_build_secs, write_wait_secs, write_secs_summed,
    )

    # The run manifest — written LAST, so it only ever describes outputs that
    # actually landed, and best-effort, so it cannot fail a run that produced
    # them (see manifest.py).
    # See `counts.queries_searched`: any unsubsetted search covers every query,
    # otherwise it is the union of the subsets (searches may overlap, so this is
    # a set union, not a sum).
    queries_searched = (
        n_q if any(r is None for r in spec_rows)
        else len(set().union(*(set(r.tolist()) for r in spec_rows)))
    )
    doc = run_manifest.base_manifest(cfg, "compute", device=device)
    doc["compute"].update(run_manifest.gpu_peak(device))
    doc["compute"].update(run_manifest.host_peak())
    doc["compute"].update(run_manifest.loaded_cuda_libraries(device))
    if doc["compute"].get("cuda_library_duplicates"):
        # mapped lazily, after the start-of-run refusal: the outputs have landed,
        # so recorded (every copy in the manifest), not raised
        logger.error("two copies of a CUDA library were mapped during the run: %s "
                     "(see the manifest's compute.cuda_library_duplicates)",
                     sorted(doc["compute"]["cuda_library_duplicates"]))
    if "sparse" in vts_needed:
        doc["params"]["sparse_branches"] = dict(_SPARSE_BRANCHES)
    # Which corpus, as an ordered file list — the ids depend on that order.
    # Fingerprinted over `all_files` (post include/exclude, PRE stride), so
    # every rank of one run reports the identical hash and a mismatch means
    # the ranks disagreed about the corpus, not about their slice of it.
    doc["source"]["corpus"]["fingerprint"] = corpus_fp
    # `params` records what RAN, so the CLI overrides and the sizes resolved at
    # runtime replace the configured values (which are `null` whenever a knob
    # was left to be derived — see `_resolve_vt_batch_size`); the multivector
    # tile shape is always derived from `multivector_budget_mib`.
    doc["params"].update({
        "io_workers": io_workers,
        # RESOLVED (NOVA_BF_IO_READ_AHEAD over the configured value; "auto"
        # resolved from the first file's footer): on or off, then the setting
        # it came from and why
        "io_read_ahead": (_READ_AHEAD_CFG["resolved"] or {}).get("on"),
        "io_read_ahead_setting": (_READ_AHEAD_CFG["resolved"] or {}).get("setting"),
        "io_read_ahead_why": (_READ_AHEAD_CFG["resolved"] or {}).get("why"),
        # RESOLVED: the columns' fetch beside the dense read (auto follows
        # io_read_ahead); `rust_fetch.overlap` below is its setting
        "rust_fetch_overlap": (_READ_AHEAD_CFG["resolved"] or {}).get("overlap"),
        "io_thread_count": itc,
        # RESOLVED, not configured
        "cpu_thread_count": cpu_n,
        # RESOLVED: Torch's CPU pool (NOVA_BF_TORCH_THREADS, else cpu_thread_count)
        "torch_thread_count": torch.get_num_threads(),
        "batch_size_by_vector_type": vt_batch_size,
        # Per vector type, record whether query rows kept file order, were
        # reordered to make each search contiguous, or fell back with a reason.
        # Results are always written in file order.
        "query_row_layout": row_layout,
        # Multivector: the configured MiB is recorded with `params` above;
        # these are what it RESOLVED to (all null without a multivector
        # search). Docs/queries are the even split's item caps, not settings.
        "multivector_budget_elements": mv_budget_elements,
        "multivector_derived_docs_per_slice": mv_docs_per_slice,
        "multivector_derived_queries_per_tile": mv_queries_per_tile,
        # Dense H2D policy and actual use: 0 is pageable, 2 page-locks the
        # host buffer pool and copies slices from it on the copy stream, one
        # slice ahead. `mode` is the resolved POLICY: `pinned_slices` counts
        # slices actually copied from page-locked memory (0 on a CPU or
        # pageable run), `copy_stream_slices` those copied one ahead.
        "dense_transfer": dense_transfer_usage(),
        # The host buffers native dense reads decoded into (`nova_bf.host_pool`):
        # buffers allowed and created, page-locked or not, bytes held at the
        # end, and created/grown/reused counts and reader wait seconds. Empty
        # when no dense file was read natively.
        "dense_host_pool": dict(_DENSE_POOL_USAGE),
        "sparse_host_pool": _sparse_host_pool_usage(),
        "sparse_native_remap": _native_remap_usage(),
        "sparse_remap_nnz": _remap_nnz_usage(),
        # RESOLVED pass-one pipelining (NOVA_BF_PIPELINE_PASS_ONE over the
        # config); `kernels.twopass.pipeline_*` says what it actually did.
        "pipeline_pass_one": twopass.pipeline_pass_one(),
        # RESOLVED native I/O settings (NOVA_BF_RUST_FETCH_* over the config),
        # and `decode_stats`: the process's rust_fetch decode counters at the
        # end of the run (cumulative per client; see rust_fetch_decode_stats).
        # `fetch_stats` its download counters (stalls, retries, timeouts; see
        # rust_fetch_fetch_stats). Per-file fallbacks to pyarrow are logged, not counted here.
        "rust_fetch": {**rust_fetch_settings(), "decode_stats": rust_fetch_decode_stats(),
                       "fetch_stats": rust_fetch_fetch_stats()},
        # Per-query text combine: lazy `TextPart` combined on the device
        # (permitted unless NOVA_BF_NO_GPU_COMBO) and what actually ran.
        "text_filter_combine": {**filters_mod.combo_usage(), "permitted": use_combo},
        # File-level dead-query skip (NOVA_BF_FILE_SKIP). `pairs_total` counts
        # the (query, file) pairs of dense, non-coalesced groups that got a
        # verdict; `pairs_live` those that could match; `pairs_skipped` those
        # actually left unscored (a group left whole scores its dead pairs
        # too); `rows_padded` the padding rows compacted matrices scored. Per
        # file and vector type: whether the group was compacted (with its
        # padded height), skipped as all dead, or left whole and why.
        "file_skip": file_skip.usage(),
        # Snapshot exchange statistics to avoid concurrent updates during serialization.
        "threshold_exchange_stats": dict(thr_exchange_stats),

        # Record whether partial-result trimming was enabled with an active exchange.
        "trim_partials_effective": bool(thr_exchange is not None and cfg.params.trim_partials),
        # Kernel versions compiled before the scan, and any the scan still had
        # to compile (`nova_bf.precompile`).
        "precompile": _precompile.stats(),
        # What actually RAN, not what the kill switches permitted.
        "kernels": run_manifest.kernel_usage(
            _PRUNE_APPLIED["count"],
            # Keyed by SEARCH NAME, not member index. Rows of a group compacted
            # by the file-level skip count its live queries only.
            {specs[m].name: st for m, st in live_fractions().items()},
            two_pass_policy=cfg.params.two_pass,
        ),
    })
    # Only a run with a multivector search gets the block, like
    # `sparse_branches` above; per rank, not carried by `merge`.
    if "multivector" in vts_needed:
        doc["params"]["kernels"]["multivector_prune"] = _mv_prune_usage(
            cfg.params.multivector_prune, mv_prune, mv_inherited_disable)
    doc.update({
        "started_at": started_at.isoformat(),
        "sharding": {
            "num_jobs": num_jobs,
            "job_rank": job_rank,
            "corpus_files_total": len(all_files),
            "corpus_files_this_worker": len(mine),
            "max_files": max_files,
            # A `--max-files` run read only part of its own slice, so its output
            # is NOT valid ground truth. That has to survive into the artifact
            # record — it is exactly the file someone later mistakes for real.
            "partial_slice": max_files is not None,
        },
        "searches": manifest_searches,
        "counts": {
            # The queries FILE's row count. With `rows` subsets a search covers
            # fewer than this (each search's own count is in `searches[]`), so
            # the name says which number this is rather than letting a reader
            # take it for "queries searched".
            "queries_in_file": n_q,
            # The union across searches of the rows any search actually scored.
            # A search with no `rows` covers the whole file, so one of those
            # makes the union the whole file regardless of what the others subset.
            "queries_searched": queries_searched,
            "corpus_rows_scanned": rows_seen,
            "corpus_bytes_decoded": bytes_seen,
        },
        # `elapsed_seconds` is the whole invocation; `scan_seconds` and the four
        # splits below cover the corpus pass only (see the bf-bench log line);
        # `search_seconds` adds the final result sort + copy-back to the scan.
        # read/filter seconds are SUMMED across io_workers reader threads, so
        # divide by io_workers to compare either with wall time.
        "timing": {
            "elapsed_seconds": round(time.perf_counter() - run_t0, 2),
            # The setup phase before the scan (kernel precompilation, see
            # `params.precompile`); not part of `scan_seconds` or `search_seconds`.
            "setup_seconds": round(setup_secs, 3),
            "scan_seconds": round(wall, 2),
            # Final top-K sort + device-to-host copy, all searches (after the
            # scan), and the scan plus it: the figure to compare with an engine
            # whose timed pass ends with sorted results on the host.
            "result_sort_seconds": round(result_sort_secs, 3),
            "search_seconds": round(wall + result_sort_secs, 2),
            # Result output, all searches (outside `search_seconds`; the run
            # manifest's own write is not included). `result_build_seconds`:
            # main-thread time turning each sorted top-K into its output
            # table. `write_wait_seconds`: main-thread time blocked waiting
            # for parquet writes, which run on background threads; this is
            # what writing adds to wall time. `write_seconds_summed`: the
            # writes' own durations added up; they overlap each other and the
            # main thread, so it can exceed `write_wait_seconds`. Each
            # search's own figures are in `searches[].timing`.
            "result_build_seconds": round(result_build_secs, 3),
            "write_wait_seconds": round(write_wait_secs, 3),
            "write_seconds_summed": round(write_secs_summed, 3),
            "io_wait_seconds": round(io_wait, 2),
            # the scan thread's compute-stage wall time, not GPU-busy time
            "compute_stage_seconds": round(compute_stage_secs, 2),
            # end-of-file bookkeeping, mostly waiting for queued GPU work
            "sync_seconds": round(sync_secs, 2),
            "read_seconds_summed": round(read_secs, 2),
            "filter_seconds_summed": round(filter_secs, 2),
            "rows_per_second": round(rows_seen / wall, 1) if wall > 0 else 0,
            "wall_mbps": round(wall_mbps, 1),
            "stream_mbps": round(stream_mbps, 1),
            # Read timing inflates read-derived metrics, so record it explicitly in the
            # manifest. Use the flag rather than split contents so empty ranks agree.
            "read_timing": read_timing,
            **({"read_split": {k: round(v, 3) for k, v in split.items()}}
               if split else {}),
            # Keep non-time read counters separate from `read_split`.
            **({"read_bytes": int(read_counters.get("read_bytes", 0)),
                "ranged_files": int(read_counters.get("ranged_files", 0))}
               if read_counters else {}),
        },
        "output_files": [e["output_file"] for e in manifest_searches],
    })
    run_manifest.write(out, run_manifest.manifest_name(cfg, "compute", job_rank, num_jobs), doc)
    # After `done` and the manifest: readies the kept dense host pool for the
    # process's next scan without touching any timed section.
    _prepare_idle_dense_host_pool()
    from nova_bf import sparse_host_pool as _shp_idle

    _shp_idle.prepare_idle()
    return results
