"""Build the reader-side filter work of a filtered harness run.

One place for what the harness (bench/systems/harness_cli.py) and the read-only I/O tune
(bench/data/io_tune_filtered.py) both need, so the tune times exactly the readers a run uses:

- the filter of one nova-bf search, and the checks its --filter-mode / --filter-compact
  combination must pass;
- the per-query filter values and the query-row selection, read from the query file;
- the DuckDB threads per reader (default: the usable CPUs split across the concurrent
  downloads);
- the FilterJob each reader builds its DuckFilter from, and the compaction the readers do.

Nothing here reads the corpus vectors or loads query vectors.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq

from bench.data.filters import duckdb_filter as dfm
from bench.data.filters.reader import COMPACT_MAX_FRAC, CompactSpec, FilterJob
from bench.data.sources import list_parquet, usable_cpu_count

# duckdb_filter's substring pre-check: used when a text column has at most this many phrases
FILTER_PREFILTER_MAX_PHRASES = 8
# the DuckFilter options every filtered harness reader uses
ENGINE_KW = {"prefilter_max_phrases": FILTER_PREFILTER_MAX_PHRASES, "text_impl": "bitmap"}


def load(filter_config, filter_search):
    """The search's filter: (filter dict, corpus date_fields, query date_fields, rows selector
    or None, the search's own config entry), from a nova-bf config."""
    from bench.data.filters.search import load_filter_config
    return load_filter_config(filter_config, filter_search)


def check_modes(fdict, cdates, filter_mode, filter_compact, backend=None):
    """The parsed filter spec, after refusing a mode its filter cannot run: gather is for
    static filters, union compaction for per-query ones, and FAISS (backend gpu / cpu) has no
    per-query filtered search. ``backend`` None skips the backend check."""
    spec = dfm.parse_filter(fdict, cdates)
    if spec.per_query and filter_mode == "gather":
        raise SystemExit("--filter-mode gather handles static filters only; this filter is "
                         "per-query (use --filter-mode bitmap)")
    if not spec.per_query and filter_compact != "none":
        raise SystemExit("--filter-compact union is for per-query filters (a static "
                         "filter's compaction is --filter-mode gather)")
    if spec.per_query and backend in ("gpu", "cpu"):
        raise SystemExit("--filter-config: FAISS has no per-query filtered search on the GPU; "
                         "per-query filters run on --backend cuvs (or masked)")
    return spec


def query_rows(query_file, spec, rows, n_vectors=None):
    """The query file's filter-value columns and row selector, the selection applied.

    Returns (table of the needed columns over the selected rows, selected row indices or None
    for all). ``n_vectors``, when given, is the query vector count the table must match."""
    from bench.data.filters.search import query_row_index
    qcols = spec.query_columns()
    qfs, refs = list_parquet(query_file)
    need = sorted(set(qcols) | ({rows["column"]} if rows and rows.get("column") else set()))
    have = set(pq.read_schema(refs[0].path, filesystem=qfs).names)
    missing = [c for c in need if c not in have]
    if missing:
        raise SystemExit(f"--query-file {query_file}: no column(s) {missing} "
                         "(per-query filter values / the query row selector)")
    qt = pa.concat_tables([pq.read_table(r.path, filesystem=qfs, columns=need) for r in refs])
    if n_vectors is not None and qt.num_rows != n_vectors:
        raise SystemExit(f"--query-file: {qt.num_rows} filter rows vs {n_vectors} vectors")
    idx = query_row_index(qt, rows)
    if idx is not None:
        if len(idx) == 0:
            raise SystemExit(f"--filter-config: the query row selection {rows} keeps no row")
        qt = qt.take(pa.array(idx))
    return qt, idx


def downloads(prefetch, workers, n_files):
    """Concurrent downloads of a reader layout (sources.reader_layout's first value); 1 for the
    inline reader (prefetch 0)."""
    return min(prefetch, workers, n_files) if prefetch else 1


def reader_threads(filter_threads, prefetch, workers, n_files):
    """DuckDB threads per reader: ``filter_threads`` when given, else the usable CPUs split
    across the concurrent downloads (the reader split adds processes, not downloads)."""
    return filter_threads or max(1, usable_cpu_count() // max(1, downloads(prefetch, workers,
                                                                           n_files)))


def make_job(fdict, spec, qtable, cdates, qdates, threads):
    """The FilterJob the readers build their DuckFilter from: the per-query filter values only
    for a per-query filter."""
    qcols = spec.query_columns()
    qt = qtable.select(qcols) if qtable is not None and qcols else None
    return FilterJob(fdict, qt if spec.per_query else None, cdates, qdates, threads,
                     engine_kw=dict(ENGINE_KW))


def compact_spec(filter_mode, filter_compact, filter_skip="queries"):
    """The readers' compaction (ParquetSource filter_compact): gather = the static filter's
    passing rows; union = the rows any searched query wants; None = whole blocks (bitmap
    without union)."""
    if filter_mode == "gather":
        return CompactSpec("gather")
    if filter_mode == "bitmap" and filter_compact == "union":
        return CompactSpec("union", filter_skip, COMPACT_MAX_FRAC)
    return None


def check_corpus_fields(fs, files, job):
    """Refuse early if the first file lacks a filter field (not a reader traceback)."""
    names = set(pq.read_schema(files[0].path, filesystem=fs).names)
    missing = [f for f in job.fields if f not in names]
    if missing:
        raise SystemExit(f"--filter-config: corpus file {files[0].path} has no column(s) {missing}")


def job_for(filter_config, filter_search, query_file, filter_mode, filter_compact,
            threads=None, nq=None):
    """A filtered harness run's FilterJob without its query vectors (the I/O tune's use):
    the search's filter, its checks, the selected query rows (then the first ``nq``, as the
    harness's --nq cuts them) and ``threads`` DuckDB threads per reader (set per setting by the
    caller when None). Returns (FilterJob, spec, selected query count or None)."""
    fdict, cdates, qdates, rows, _ = load(filter_config, filter_search)
    spec = check_modes(fdict, cdates, filter_mode, filter_compact)
    qt, n_q = None, None
    if spec.query_columns() or rows:
        if not query_file:
            raise SystemExit("--filter-config: a per-query filter / query row selection needs "
                             "--query-file")
        qt, _ = query_rows(query_file, spec, rows)
        if nq and nq < qt.num_rows:
            qt = qt.slice(0, nq)
        n_q = qt.num_rows
    return make_job(fdict, spec, qt, cdates, qdates, threads), spec, n_q
