"""Load corpus blocks for benchmark engines.

ParquetSource streams local or S3 files through an ordered pool of reader
processes using shared memory. InMemorySource holds decoded data in RAM
for verification.

Timed reads use nova-bf's native Rust reader, while verification uses
independent PyArrow decoding. Blocks preserve their stored dtype unless
conversion is requested.

Source statistics track I/O and decoding; the caller separately measures
time spent waiting for blocks.
"""

import contextlib
import errno
import fcntl
import functools
import glob
import math
import mmap
import multiprocessing as mp
import multiprocessing.connection as mpc
import os
import re
import resource
import secrets
import signal
import struct
import sys
import threading
import traceback
import types
import warnings
import weakref
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import _RemoteTraceback
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
import pyarrow.parquet as pq

from bench.timing import Stages, now

# the timed read mode (--read-mode); read_file also takes ARROW (untimed pyarrow
# decode for the verify reload and the query file)
READ_MODES = ("native",)
ARROW = "arrow"
FILE_MODES = (ARROW, "native")
# nova-bf's rust_fetch defaults (io.py): in-flight GETs per process-wide client
# (NOVA_BF_RUST_FETCH_CONC), bytes per GET (..._PART_MIB), column chunks in flight
# per file (..._CHUNKS; dense: one per row group, sparse: two). The harness reads
# $NOVA_BF_RUST_FETCH_CHUNKS as nova-bf does (native_chunks_in_flight), so one setting
# moves both readers.
NATIVE_CONCURRENCY = 128
NATIVE_PART_BYTES = 16 << 20
NATIVE_CHUNKS_IN_FLIGHT = 8
NOVABF_ENV_CHUNKS = "NOVA_BF_RUST_FETCH_CHUNKS"
# nova-bf's params.rust_fetch_overlap: a native read's filter columns download
# (and decode) beside the dense read, pinned to its object version, instead of
# after it. Read from the same environment variable as nova-bf, so one setting
# switches both readers: 1 / 0 / auto (default auto: on exactly when the readers
# read ahead, native_overlap_for).
NATIVE_OVERLAP_ENV = "NOVA_BF_RUST_FETCH_OVERLAP"
# rust_fetch's default cap on the staging buffers a Client keeps between reads. The
# harness's Clients start at it (or at their share of an explicit cap) and each read
# raises it to what that read's chunks need (native_raise_staging), as nova-bf's does
NATIVE_STAGING_POOL_BYTES = 1 << 30
# nova-bf's params.io_read_ahead: two readers per download take turns downloading, so
# one starts the next file as soon as the other's downloads have landed, while that one
# finishes its file (reader_layout, _reader_main). The same environment variable as
# nova-bf: 1 / 0 / auto (default auto, resolve_read_ahead).
READ_AHEAD_ENV = "NOVA_BF_IO_READ_AHEAD"
# nova-bf's READ_AHEAD_AUTO_MAX_COLUMN_BYTES: under auto, read-ahead is off when the
# columns read besides the vectors take more than this compressed in the first file
READ_AHEAD_AUTO_MAX_COLUMN_BYTES = 512 << 20
# nova-bf reads with pyarrow when any of these is set (custom S3 endpoint);
# native mode refuses instead (it never silently reads another way)
NATIVE_ENDPOINT_ENV = ("AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT")
RANGE_SCOPES = ("total", "per-file")
# float types carried to the device at their stored width (they widen to
# float32 exactly); anything else is widened to float32 on the host
STORED_DTYPES = (np.dtype(np.float16), np.dtype(np.float32))


@dataclass
class Block:
    # global row id of the file's first row; also vectors[0]'s, except in a
    # reader-compacted block (``compact`` set), whose row i is file row keep[i]
    offset: int
    vectors: np.ndarray  # (n, d), C-contiguous
    path: str = ""
    info: dict | None = None  # this read's stamps (read_file ``rec``), if timed
    filter: object = None     # filters.reader.FilterBlock when the source filters
    # filters.reader.Compacted when the reader compacted the block (--filter-mode
    # gather / --filter-compact union): ``vectors`` are then only the kept
    # rows (file rows ``compact.keep``), ``filter`` is over them (union), and
    # the file's own row count is ``compact.n_rows``
    compact: object = None


@dataclass
class FileRef:
    path: str
    size: int


@dataclass
class Footer:
    """What a file's parquet footer says about the selected column."""
    num_rows: int
    num_row_groups: int
    column_bytes: int    # sum of the column's total_compressed_size over row groups
    dim: int | None      # fixed_size_list: its list_size; list / large_list: leaf
                         # values / rows of the first non-empty row group
    value_type: str      # list value type as Arrow prints it (halffloat, float, ...)
    value_bits: int | None = None  # its bit width if a float type (16 / 32 / 64), else None
    max_rg_rows: int | None = None  # rows of the file's largest row group
    list_kind: str | None = None    # list / large_list / fixed_size_list (else None)
    compression: str | None = None  # the column's codec (first row group), e.g. SNAPPY
    # sparse struct<indices: list<int>, values: list<float>> columns
    # (sparse.SparseCodec; None otherwise): an upper bound on the file's
    # nonzeros (the indices leaf's value count over the row groups, which
    # also counts each empty list's placeholder) and the values' float width
    sparse_nnz: int | None = None
    sparse_value_bits: int | None = None
    # multi-vector list<list<float>> columns (multivector.MultiVectorCodec; None
    # otherwise): an upper bound on the file's token values (n_tok * dim: the
    # leaf's value count over the row groups, which also counts each null or
    # empty list's placeholder) and the values' float width
    mv_values: int | None = None
    mv_value_bits: int | None = None
    # the largest row group's total_compressed_size of the column (all its leaves)
    max_chunk_bytes: int | None = None
    # every OTHER top-level column: name -> (total_compressed_size,
    # total_uncompressed_size) over the file (all its leaves); what a filter
    # column fetch downloads and, roughly, what pyarrow decodes it to
    other_columns: dict | None = None
    # multi-vector columns whose tokens are a fixed_size_list: its list_size
    mv_list_size: int | None = None


def _cgroup_cpu_quota():
    """CPU count allowed by the cgroup quota, or None if unlimited (copied
    from nova-bf compute.py). v2 then v1; failed probes are ignored."""
    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max") as fh:
            quota, period = fh.read().split()[:2]
        if quota != "max":
            q, per = int(quota), int(period)
            if q > 0 and per > 0:
                return max(1, -(-q // per))  # ceil: a 1.5-cpu quota allows 2
    except Exception:  # noqa: BLE001 - absent, unreadable, or an odd layout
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


def usable_cpu_count():
    """CPUs this process can actually use: ``os.cpu_count()`` capped by CPU
    affinity and the cgroup quota (nova-bf ``_usable_cpu_count``)."""
    n = os.cpu_count() or 1
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):  # not Linux, or not permitted
        pass
    quota = _cgroup_cpu_quota()
    if quota:
        n = min(n, quota)
    return max(1, n)


def default_workers():
    """Default reader count: all usable CPUs but one."""
    return max(1, usable_cpu_count() - 1)


def configure_arrow_pools(cpu_thread_count=None, io_thread_count=None):
    """Size pyarrow's decode (cpu) and IO pools; returns the resulting
    ``(pa.cpu_count(), pa.io_thread_count())``. Must run before the first
    parquet read (as nova-bf's ``configure_thread_pools``).

    pyarrow takes its cpu pool size from OMP_NUM_THREADS, and SkyPilot exports
    OMP_NUM_THREADS=1: a one-thread decode pool throttles every reader at once
    and looks just like an I/O bottleneck. So the cpu pool is always set
    explicitly: ``cpu_thread_count`` or, when unset/0, ``usable_cpu_count()``.
    The io pool is only set when ``io_thread_count`` > 0 (else Arrow's default)."""
    if io_thread_count and io_thread_count > 0:
        pa.set_io_thread_count(io_thread_count)
    if not cpu_thread_count or cpu_thread_count <= 0:
        cpu_thread_count = usable_cpu_count()
    pa.set_cpu_count(cpu_thread_count)
    return pa.cpu_count(), pa.io_thread_count()


def is_vector_list(typ):
    """True for the column types a block is decoded from: ``list``,
    ``large_list`` and ``fixed_size_list`` (of a float type; anything else
    fails in ``table_vectors``). A ``fixed_size_list`` carries d in its type 
    and has no offsets buffer; the others carry d per row."""
    return (pa.types.is_list(typ) or pa.types.is_large_list(typ)
            or pa.types.is_fixed_size_list(typ))


def read_footer(fs, path, column):
    """Footer-only facts about ``column`` (one small read: ``read_metadata``).

    A 0-row file raises ValueError ("empty file"), a missing column KeyError.
    d is a ``fixed_size_list``'s ``list_size`` (from the Arrow schema pyarrow
    stores in the footer), else leaf values / rows of the first non-empty
    row group."""
    return footer_from_metadata(pq.read_metadata(path, filesystem=fs), path, column)


def footer_from_metadata(md, path, column):
    """``read_footer`` from an already-read ``FileMetaData`` ``md``."""
    if md.num_rows == 0:
        raise ValueError(f"{path}: empty file")
    col_bytes, dim, leaves, codec = 0, None, set(), None
    schema = md.schema.to_arrow_schema()
    sparse = _sparse_struct(schema.field(column).type) \
        if schema.get_field_index(column) >= 0 else None
    sparse_nnz = 0 if sparse else None
    mv = _mv_value_type(schema.field(column).type) \
        if schema.get_field_index(column) >= 0 else None
    mv_values = 0 if mv is not None else None
    max_chunk = 0
    others = {}
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        rg_bytes = 0
        for j in range(rg.num_columns):
            cc = rg.column(j)
            top = cc.path_in_schema.split(".")[0]
            if top != column:
                c, u = others.get(top, (0, 0))
                others[top] = (c + cc.total_compressed_size, u + cc.total_uncompressed_size)
                continue
            leaves.add(cc.path_in_schema)
            col_bytes += cc.total_compressed_size
            rg_bytes += cc.total_compressed_size
            codec = codec or cc.compression
            if sparse and cc.path_in_schema.split(".")[1:2] == ["indices"]:
                sparse_nnz += cc.num_values
            if mv is not None:
                mv_values += cc.num_values  # the one leaf: every token value
            # list<float> with no nulls: leaf values = rows * d
            if dim is None and rg.num_rows and cc.num_values % rg.num_rows == 0:
                dim = cc.num_values // rg.num_rows
        max_chunk = max(max_chunk, rg_bytes)
    if not leaves:
        raise KeyError(f"{path}: no column {column!r}")
    if len(leaves) > 1:
        dim = None  # a struct, not list<float>: let decode complain
    typ = schema.field(column).type
    if pa.types.is_fixed_size_list(typ):
        dim = typ.list_size
    vtyp = typ.value_type if hasattr(typ, "value_type") else typ
    bits = vtyp.bit_width if pa.types.is_floating(vtyp) else None
    kind = next((k for k, f in LIST_KINDS if f(typ)), None)
    rg_rows = max(md.row_group(i).num_rows for i in range(md.num_row_groups))
    sparse_bits = sparse[1].value_type.bit_width if sparse else None
    if mv is not None:
        dim = None  # per token, not per row: the decode finds it
    mv_list_size = typ.value_type.list_size \
        if mv is not None and pa.types.is_fixed_size_list(typ.value_type) else None
    return Footer(md.num_rows, md.num_row_groups, col_bytes, dim, str(vtyp), bits,
                  rg_rows, kind, codec, sparse_nnz, sparse_bits, mv_values,
                  mv.bit_width if mv is not None else None, max_chunk, others,
                  mv_list_size)


def _mv_value_type(typ):
    """Float value type of a multi-vector ``list<list<float>>`` type, else None.

    Same as multivector.mv_value_type, repeated here to avoid importing it."""
    lists = (pa.types.is_list, pa.types.is_large_list)
    if not any(f(typ) for f in lists):
        return None
    inner = typ.value_type
    if not (any(f(inner) for f in lists) or pa.types.is_fixed_size_list(inner)):
        return None
    vt = inner.value_type
    return vt if pa.types.is_floating(vt) else None


def _sparse_struct(typ):
    """``(indices list type, values list type)`` of a sparse struct type, else None.

    Same as sparse.sparse_fields, repeated here to avoid importing it."""
    if not pa.types.is_struct(typ):
        return None
    names = {typ.field(i).name for i in range(typ.num_fields)}
    if not {"indices", "values"} <= names:
        return None
    it, vt = typ.field("indices").type, typ.field("values").type
    if not all(pa.types.is_list(t) or pa.types.is_large_list(t) for t in (it, vt)):
        return None
    if not (pa.types.is_integer(it.value_type) and pa.types.is_floating(vt.value_type)):
        return None
    return it, vt


LIST_KINDS = (("fixed_size_list", pa.types.is_fixed_size_list),
              ("large_list", pa.types.is_large_list), ("list", pa.types.is_list))


def choose_read_mode(mode, footer, size):
    """``(mode, column_share)``: the mode, checked, and the column's share of the
    file's bytes (column bytes / file bytes, from its footer)."""
    if mode not in FILE_MODES:
        raise ValueError(f"read mode {mode!r} not in {FILE_MODES}")
    share = footer.column_bytes / size if size else 0.0
    return mode, share


def resolve_read_mode(fs, ref, column, mode):
    """``choose_read_mode`` on ``ref``'s footer (one tiny read)."""
    if ref.size == 0:
        raise ValueError(f"{ref.path}: empty file")
    return choose_read_mode(mode, read_footer(fs, ref.path, column), ref.size)


def range_concurrency_for(readers, total=NATIVE_CONCURRENCY, scope="total"):
    """Per-file range concurrency when ``readers`` files are fetched at once.

    Scope ``total`` (the harness default): ``total`` in-flight GETs shared by
    all readers (at least one each). Scope ``per-file``: every reader gets
    ``total``, which is what nova-bf really does (io.py only suggests dividing;
    compute.py passes 24 per file x io_workers)."""
    if scope not in RANGE_SCOPES:
        raise ValueError(f"range scope {scope!r} not in {RANGE_SCOPES}")
    if scope == "per-file":
        return max(1, total)
    return max(1, total // max(1, readers))


def list_parquet(uri, recursive=False):
    """List the parquet files of ``uri``; returns ``(fs, [FileRef])``.

    ``uri`` is a local path or any URI ``pyarrow.fs.FileSystem.from_uri``
    understands (``s3://bucket/prefix``). A directory/prefix lists its
    ``*.parquet`` files (non-recursive unless ``recursive``), sorted by full
    path so row offsets are deterministic (nova-bf sorts a recursive listing
    the same way); a file is used as-is."""
    if "://" not in uri:
        uri = os.path.abspath(uri)
    is_dir = uri.split("?", 1)[0].endswith("/")   # from_uri drops the trailing "/"
    fs, path = pafs.FileSystem.from_uri(uri)
    path = path.rstrip("/") or path  # "s3://bucket/prefix/" lists like the prefix
    if not is_dir:
        # a trailing "/" names a prefix, which is listed without looking up the bare key: on S3
        # that lookup is a HeadObject, which a role allowed only under "prefix/" is refused
        info = fs.get_file_info(path)
        if info.type == pafs.FileType.NotFound:
            raise FileNotFoundError(uri)
        if info.type == pafs.FileType.File:
            return fs, [FileRef(info.path, info.size)]
    infos = fs.get_file_info(pafs.FileSelector(path, recursive=recursive))
    refs = sorted(
        (FileRef(i.path, i.size) for i in infos
         if i.type == pafs.FileType.File and i.path.endswith(".parquet")),
        key=lambda r: r.path,
    )
    if not refs:
        raise FileNotFoundError(f"no *.parquet files under {uri}")
    return fs, refs


def _combine_chunks(chunked):
    """``chunked.combine_chunks()``, a module function so tests can count calls."""
    return chunked.combine_chunks()


def table_vectors(table, column, out=None):
    """Arrow table -> ``(n, d)`` C-contiguous array in the stored dtype.

    float16 / float32 stay as stored; anything else is widened to float32, as
    nova-bf's ``dense_to_2d``. Zero-copy from the Arrow buffer when possible
    (one chunk, no nulls). The column is a ``list`` / ``large_list`` (every
    row's length checked: ragged is an error) or a ``fixed_size_list`` (d is
    its ``list_size``; no lengths to check, no offsets to read).

    With ``out`` (a writable buffer, e.g. a reader process's ring slot) the block
    is written into the start of ``out`` instead, each chunk (row group)
    copied straight into its row range, and the result is an array over
    ``out``: one copy per block, where ``combine_chunks`` plus a later copy
    into the slot would be two for a multi-row-group file."""
    chunked = table.column(column)
    col = _combine_chunks(chunked) if out is None else chunked
    n = len(col)
    if col.null_count:
        raise ValueError(f"column {column!r} has {col.null_count} null rows")
    if not is_vector_list(col.type):
        raise TypeError(f"column {column!r} is {col.type}, expected list<float>, "
                        "large_list<float> or fixed_size_list<float>")
    if n == 0:
        raise ValueError(f"column {column!r} has no rows")
    if pa.types.is_fixed_size_list(col.type):
        d = col.type.list_size
    else:
        lens = pc.list_value_length(col)
        mm = pc.min_max(lens).as_py()
        if mm["min"] != mm["max"]:
            raise ValueError(f"ragged {column!r}: list lengths {mm['min']}..{mm['max']}")
        d = mm["min"]
    if d == 0:
        # every row an empty list: no vectors to search (the preload's footer
        # would read d = 1 from the empty lists' placeholder leaves)
        raise ValueError(f"column {column!r} has empty lists (d = 0)")
    if out is not None:
        return _chunks_into(chunked, column, n, d, out)
    # flatten() honours a sliced/offset list array (``.values`` would not),
    # fixed_size_list included (its child is sliced at offset x d).
    flat = col.flatten()
    if flat.null_count:
        raise ValueError(f"column {column!r} has null elements")
    x = flat.to_numpy(zero_copy_only=False).reshape(n, d)
    if x.dtype not in STORED_DTYPES:
        x = x.astype(np.float32)
    return np.ascontiguousarray(x)


def block_dtype(list_type):
    """The dtype ``table_vectors`` returns for a ``list_type`` column (list /
    large_list / fixed_size_list; stored float16 / float32, anything else
    float32)."""
    dt = np.dtype(list_type.value_type.to_pandas_dtype())
    return dt if dt in STORED_DTYPES else np.dtype(np.float32)


def _check_slot_room(nbytes, mm, path=""):
    if nbytes > len(mm):
        raise ValueError(f"{path}: decoded block is {nbytes} B, larger than a "
                         f"shared-memory ring slot ({len(mm)} B, sized from the "
                         "footers: rows x d x itemsize)")


def _chunks_into(chunked, column, n, d, out):
    """``table_vectors``' ``out`` path: copy each chunk into its rows of ``out``.

    Chunk by chunk: flatten (zero-copy for a float chunk without nulls) and copy
    into rows ``[row, row + m)`` of an ``(n, d)`` array over ``out`` (numpy copy,
    GIL released; a float64 chunk is cast on the way). The array's ``base`` is
    ``out``. ``out`` may also be an ``(n, d)`` numpy array (a preloaded file's
    rows, ``_row_groups_into``), filled at its own dtype (the host widen happens
    in the copy) and returned."""
    if isinstance(out, np.ndarray):
        if out.shape != (n, d):
            raise ValueError(f"column {column!r}: a row group of {n} x {d} values where "
                             f"the footer gives {out.shape[0]} x {out.shape[1]} (ragged: "
                             "list lengths differ between row groups?)")
        dst = out
    else:
        dt = block_dtype(chunked.type)
        _check_slot_room(n * d * dt.itemsize, out)
        dst = np.ndarray((n, d), dt, buffer=out)
    row = 0
    for chunk in chunked.chunks:
        m = len(chunk)
        if not m:
            continue
        flat = chunk.flatten()
        if flat.null_count:
            raise ValueError(f"column {column!r} has null elements")
        src = flat.to_numpy(zero_copy_only=False).reshape(m, d)
        if src.dtype not in STORED_DTYPES and dst.dtype != np.float32:
            # e.g. float64 stored, float16 wanted: go through float32 first, like
            # the stream path (table_vectors' float32, then the host cast), so
            # both round the same way and the blocks are bit-identical
            src = src.astype(np.float32)
        np.copyto(dst[row:row + m], src, casting="same_kind")
        row += m
    return dst


def _out_for(table, column, dtype, out):
    """``out`` if the block can be decoded straight into it (no host cast to
    ``dtype`` would follow), else None."""
    if out is None or dtype is None:
        return out
    typ = table.schema.field(column).type
    if not is_vector_list(typ):
        return None  # table_vectors raises the TypeError
    return out if block_dtype(typ) == np.dtype(dtype) else None


# The verify reload decodes each row group in record batches of ~PRELOAD_BATCH_BYTES,
# copying each batch into the footer-sized array and dropping it. This bounds memory:
# a whole-file pq.read_table holds 3-6x the block, one read_row_group ~5x its row group.
PRELOAD_BATCH_BYTES = 4 << 20
# column chunks are streamed through a buffer this size (unbuffered, a whole chunk is
# read at once: 84 MB per decode thread on Pes2o-VE)
PRELOAD_BUFFER_BYTES = 8 << 20


def preload_workers(num_row_groups, threads=None):
    """Row groups ``_row_groups_into`` decodes at once: one per decode thread
    (default: Arrow's cpu pool), at most the file's row-group count."""
    return max(1, min(threads or pa.cpu_count(), num_row_groups))


def preload_batch_rows(d, itemsize, batch_bytes=PRELOAD_BATCH_BYTES):
    """Rows per record batch of ``_row_groups_into`` (at least 1)."""
    return max(1, batch_bytes // max(1, d * itemsize))


def arrow_array(shape, dtype):
    """A writable C-contiguous array over a page-aligned Arrow buffer.

    Gives reload blocks the same host memory as streamed blocks (4 KiB pages,
    page-aligned). ``np.empty`` differs: numpy requests huge pages for large arrays
    and its data starts 16 B past a page boundary."""
    dtype = np.dtype(dtype)
    nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    buf = pa.allocate_buffer(nbytes + mmap.PAGESIZE)
    lead = -buf.address % mmap.PAGESIZE
    return np.frombuffer(buf, np.uint8, nbytes, lead).view(dtype).reshape(shape)


def _row_groups_into(open_src, md, path, column, dtype, batch_bytes, buffer_size=0):
    """Decode ``column`` of a parquet file into a new ``(rows, d)`` ``arrow_array``.

    ``md`` is the file's metadata; ``open_src()`` opens a fresh input file over
    it (one per row group read). ``dtype`` None keeps the stored dtype, as
    ``table_vectors``. ``preload_workers`` row groups run at a time, each on one
    thread (``use_threads=False``), read in record batches of
    ``preload_batch_rows`` rows; each batch is copied straight into its rows
    (``table_vectors``' ``out`` path, with its null / ragged / d checks) and
    dropped. ``buffer_size`` > 0 streams each column chunk through a buffer of
    that size. Returns None when the footer cannot size the array (not a float
    list column): the caller then falls back to the whole-file read, which
    raises the proper error."""
    foot = footer_from_metadata(md, path, column)
    if foot.dim is None or foot.value_bits is None or foot.list_kind is None:
        return None
    stored = np.dtype(np.float16) if foot.value_bits == 16 else np.dtype(np.float32)
    x = arrow_array((md.num_rows, foot.dim), stored if dtype is None else dtype)
    rows = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
    starts = np.cumsum([0] + rows)
    batch = preload_batch_rows(foot.dim, foot.value_bits // 8, batch_bytes)

    def one(i):
        if not rows[i]:
            return
        at, end = int(starts[i]), int(starts[i + 1])
        with open_src() as src:
            pf = pq.ParquetFile(src, metadata=md, buffer_size=buffer_size, pre_buffer=False)
            for rb in pf.iter_batches(batch_size=batch, row_groups=[i], columns=[column],
                                      use_threads=False):
                n = rb.num_rows
                if at + n > end:
                    at += n
                    break  # more rows than the footer says
                table_vectors(pa.Table.from_batches([rb]), column, out=x[at:at + n])
                at += n
        if at != end:
            raise ValueError(f"{path}: row group {i} decoded {at - starts[i]} rows "
                             f"(or more), the footer says {rows[i]}")

    k = preload_workers(len(rows))
    if k == 1:
        for i in range(len(rows)):
            one(i)
        return x
    pool = ThreadPoolExecutor(max_workers=k, thread_name_prefix="rgdec")
    try:
        for fut in [pool.submit(one, i) for i in range(len(rows))]:
            fut.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return x


def read_file(fs, path, column, dtype=None, stats=None, size=None,
              mode=ARROW, range_concurrency=NATIVE_CONCURRENCY,
              range_bytes=NATIVE_PART_BYTES, footers=None, rec=None, out=None,
              batch_bytes=0, codec=None, extra_columns=(), extra=None, downloads=None):
    """Fetch and decode one Parquet file, optionally converting its dtype.

    ``native`` uses the Rust reader; ``arrow`` uses PyArrow for queries and
    verification. Records fetch, decode, and conversion times in ``stats``
    and ``rec``. Empty files raise an error.

    ``out`` allows decoding directly into a shared-memory ring slot when
    no host conversion is needed. ``batch_bytes`` enables parallel row-group
    decoding for verification.

    ``codec`` handles sparse and multivector data. ``extra_columns`` loads
    filter metadata alongside vectors, using a separate ETag-matched fetch
    in native mode.

    ``downloads`` (read-ahead's ``FileDownloads``), if given, is raised as nova-bf's
    ``_read_corpus_file`` raises it, for every modality: the last download of the file
    gets ``downloads.main`` (a native dense / sparse read raises it as its last chunk
    lands, before that chunk decodes; a native column fetch once its bytes are in,
    before pyarrow decodes them; an arrow read once ``pq.read_table`` returns), a filter
    column fetch run beside the dense read its own flag. The caller raises everything
    once the read returns (``FileDownloads.finish``)."""
    if mode not in FILE_MODES:
        raise ValueError(f"read mode {mode!r} not in {FILE_MODES}")
    extra_columns = [c for c in extra_columns if c != column]
    if extra_columns:
        if extra is None:
            raise ValueError("extra_columns needs an `extra` dict to return them in")
        if codec is not None:
            raise ValueError("extra_columns with a sparse codec is not supported")
        if batch_bytes:
            # the reload's batch read cannot carry them, and a second read
            # could see another version of the object
            raise ValueError("extra_columns with the batch (preload) path is not supported")
        if mode == "native":
            # the native vector read cannot carry them: one more read of just these
            rec = rec if rec is not None else {}
            return _read_native_filtered(fs, path, column, dtype, stats, size,
                                         range_concurrency, range_bytes, footers, rec, out,
                                         extra_columns, extra, downloads)
    if codec is not None:
        if mode == "native":
            if getattr(codec, "name", None) == "multivector":
                fell_back = False
                if native_multivector_enabled():
                    # nova-bf's path with params.rust_fetch_multivector: rust_fetch
                    # downloads the column's chunks and decodes them itself
                    try:
                        return _read_native_multivector(fs, path, column, dtype, stats,
                                                        size, range_concurrency, range_bytes,
                                                        footers, rec, out, codec, downloads)
                    except NativeRefused as e:
                        if e.fallback is None:
                            raise
                        # as nova-bf: a layout the decoder refuses is read the other way
                        _warn_mv_fallback(e)
                        fell_back = True
                x = _read_native_fetched(fs, path, column, dtype, stats, size,
                                         range_concurrency, range_bytes, footers, rec,
                                         out, codec, downloads)
                if fell_back and stats is not None:
                    stats.add("native_fallbacks", 1)
                return x
            if hasattr(codec, "decode_native"):
                # nova-bf's path for a sparse column: rust_fetch downloads the
                # column's chunks and decodes them itself
                return _read_native_sparse(fs, path, column, dtype, stats, size,
                                           range_concurrency, range_bytes, footers, rec,
                                           out, codec, downloads)
            # a codec rust_fetch does not decode: rust_fetch downloads it,
            # pyarrow decodes
            return _read_native_fetched(fs, path, column, dtype, stats, size,
                                        range_concurrency, range_bytes, footers, rec, out,
                                        codec, downloads)
        batch_bytes = 0
    if mode == "native":
        return read_native(fs, path, column, dtype, stats, size, range_concurrency,
                           range_bytes, footers, rec, out,
                           landed=downloads.main if downloads is not None else None)
    t0 = now()
    looked_up = size is None
    if looked_up:
        size = fs.get_file_info(path).size
    if size == 0:
        raise ValueError(f"{path}: empty file")
    # the column's byte / row-group counts come from the footer; a file's
    # first read fetches it (one small GET), counted as fetch: the only part
    # of an arrow read that can be separated from decode
    foot = footers.get(path) if footers is not None else None
    if foot is None:
        foot = read_footer(fs, path, column)
        if footers is not None:
            footers[path] = foot
        looked_up = True
    nbytes, n_rg = foot.column_bytes, foot.num_row_groups
    md = pq.read_metadata(path, filesystem=fs) if batch_bytes else None
    t1 = now() if looked_up or md is not None else t0  # 0 when nothing was fetched
    # the batch path casts while it copies
    x = None if md is None else _row_groups_into(
        lambda: fs.open_input_file(path), md, path, column, dtype, batch_bytes,
        PRELOAD_BUFFER_BYTES)
    if x is None:
        table = pq.read_table(path, filesystem=fs, columns=[column, *extra_columns])
        t_rt = now()
        if downloads is not None:
            downloads.main.set()
        if table.num_rows == 0:
            raise ValueError(f"{path}: empty file")
        if extra_columns:
            extra["table"] = table.select(extra_columns)
            table = table.select([column])
        x = table_vectors(table, column, _out_for(table, column, dtype, out)) \
            if codec is None else _codec_decode(codec, table, column, dtype, out, stats)
        del table
    else:
        t_rt = now()
    t2 = now()
    t3 = t2
    if codec is not None:
        if codec.needs_widen(x, dtype):
            x = codec.widen(x, dtype)
            t3 = now()
    elif dtype is not None and x.dtype != dtype:
        x = np.ascontiguousarray(x.astype(dtype))
        t3 = now()
    read_table, convert = t_rt - t1, t2 - t_rt
    if stats is not None:
        stats.add("fetch", t1 - t0)
        stats.add("read_table", read_table)
        stats.add("convert", convert)
        stats.add("decode", read_table + convert)
        stats.add("widen", t3 - t2)
        stats.add("bytes", nbytes)
        stats.add("rows", x.shape[0] if codec is None else codec.rows(x))
        stats.add("files", 1)
        stats.add("row_groups", n_rg)
        stats.peak("max_row_groups", n_rg)
    if rec is not None:
        rec.update(w_start=t0, w_end=t3, fetch=t1 - t0, read_table=read_table,
                   convert=convert, widen=t3 - t2)
    return x


def _read_native_filtered(fs, path, column, dtype, stats, size, concurrency, part_bytes,
                          footers, rec, out, columns, extra, downloads=None):
    """Read dense vectors and filter columns using nova-bf's native read path,
    with both reads pinned to the same ETag.

    When overlap is enabled, fetch filter columns concurrently once the
    dense read is planned; otherwise, fetch them afterward. Dense read
    errors take precedence over filter column errors.

    Record column download and decode times (`payload_fetch`,
    `payload_read_table`), fetch start (`payload_start`), and time spent
    inside (`payload_overlap`) and after (`payload_read`) the dense read.
    """

    def fetch(pin, landed=None):
        try:
            table, image, fetched, t1, t2 = _native_fetch_columns(
                fs, path, columns, concurrency, part_bytes, pin_etag=pin,
                on_landed=landed.set if landed is not None else None)
        finally:
            if landed is not None and landed is not main:
                landed.set()
        _release_image(image, table)  # give the image's pages back before returning
        return table, fetched, t1, t2

    job = None
    main = downloads.main if downloads is not None else None
    overlap = native_overlap_for(downloads is not None)

    def start(plan):
        nonlocal job
        part = downloads.add() if downloads is not None else None
        job = _Background(lambda: fetch(plan.etag, part))

    try:
        # the dense read is the file's last download when the columns run beside it
        x = read_native(fs, path, column, dtype, stats, size, concurrency, part_bytes,
                        footers, rec, out, on_plan=start if overlap else None,
                        landed=main if overlap else None)
    except BaseException:
        if job is not None:   # the dense read's error wins, as when serial
            job.discard()
        raise
    t = now()   # the dense read's end
    try:
        if job is None:
            t_start = t
            table, fetched, t1, t2 = fetch(rec.get("native_etag"), main)
        else:
            t_start = job.started
            table, fetched, t1, t2 = job.result()
    except NativeRefused as e:
        raise NativeRefused(f"{path}: --read-mode native refused the filter "
                            f"columns ({e})") from e
    finally:
        job = None
        if main is not None:
            main.set()
    extra["table"] = table
    t_end = now()
    hidden = max(0.0, min(t2, t) - t_start)
    if stats is not None:
        stats.add("payload_fetch", t1 - t_start)
        stats.add("payload_read_table", t2 - t1)
        stats.add("payload_fetched_bytes", fetched)
        stats.add("payload_read", t_end - t)
        stats.add("payload_overlap", hidden)
    rec.update(payload_start=t_start, payload_fetch=t1 - t_start, payload_read_table=t2 - t1,
               payload_path="native-fetch", payload_overlap=hidden,
               payload_end=t_end,
               payload_read=t_end - t,   # the filter columns' time after the dense read
               w_end=t_end)              # the whole read: payload included
    return x


def _codec_decode(codec, table, column, dtype, out, stats):
    """``codec.decode``, passing ``stats`` to a codec with ``decode_stats`` set.

    That is sparse.ProjectingCodec, which times ``project`` inside ``convert``."""
    if getattr(codec, "decode_stats", False):
        return codec.decode(table, column, dtype, out, stats=stats)
    return codec.decode(table, column, dtype, out)


# ------------------------------------------------------- native (rust_fetch)

_NATIVE = {"pid": None, "clients": {}, "orphans": []}
_NATIVE_LOCK = threading.Lock()


def _reset_native_lock_in_child():
    """A forked child gets a fresh lock (the parent's may be held mid-fork)."""
    global _NATIVE_LOCK
    _NATIVE_LOCK = threading.Lock()


os.register_at_fork(after_in_child=_reset_native_lock_in_child)


class NativeRefused(ValueError):
    """``--read-mode native`` could not read a file the way nova-bf's native path does.

    Raised for rust_fetch ``UnsupportedLayout`` / ``CorruptParquet`` /
    ``MemoryError`` or the pyarrow schema guard. nova-bf would read that file
    with pyarrow instead; here a refused file fails the read, except a refusal of
    the native multivector decoder, which falls back to the rust_fetch download
    and pyarrow decode (``fallback`` is its once-per-reason warning key; None
    for a refusal that fails the read)."""

    fallback = None


def native_import():
    """``rust_fetch`` (nova-bf's native I/O wheel), or a clear ImportError."""
    try:
        import rust_fetch
    except ImportError as e:
        raise ImportError(f"--read-mode native needs rust_fetch (nova-bf's native I/O "
                          f"wheel, python/nova-bf/rust_io): {e}") from e
    return rust_fetch


def _env_bool(name, default=True):
    """``$name`` as nova-bf parses a boolean (1/0, true/false, yes/no, on/off;
    unset or empty: ``default``)."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (1/0, true/false), got {raw!r}")


NATIVE_MULTIVECTOR_ENV = "NOVA_BF_RUST_FETCH_MULTIVECTOR"


def native_multivector_enabled():
    """$NOVA_BF_RUST_FETCH_MULTIVECTOR (unset: on, as nova-bf's
    params.rust_fetch_multivector default): multivector columns through rust_fetch's
    native decoder instead of its download and pyarrow's decode."""
    return _env_bool(NATIVE_MULTIVECTOR_ENV, True)


_MV_FALLBACK_WARNED = set()
_MV_FALLBACK_LOCK = threading.Lock()


def _warn_mv_fallback(e):
    """Warn once per reason (per process) that the native multivector decoder refused a
    file and it was read with the rust_fetch download and pyarrow decode, as nova-bf's
    ``fallback-multivector`` warning."""
    with _MV_FALLBACK_LOCK:
        if e.fallback in _MV_FALLBACK_WARNED:
            return
        _MV_FALLBACK_WARNED.add(e.fallback)
    warnings.warn(f"{e}; reading it with the rust_fetch download and pyarrow decode "
                  "(further files with this reason are not reported)", RuntimeWarning,
                  stacklevel=3)


def native_overlap_setting():
    """$NOVA_BF_RUST_FETCH_OVERLAP: True, False or "auto" (unset: auto, as nova-bf's
    params.rust_fetch_overlap default)."""
    if os.environ.get(NATIVE_OVERLAP_ENV, "").strip().lower() in ("", "auto"):
        return "auto"
    return _env_bool(NATIVE_OVERLAP_ENV)


def native_overlap_for(read_ahead):
    """Whether a native read's filter columns run beside its dense read, as nova-bf's
    ``rust_fetch_overlap_enabled``: the setting when explicit, else (auto) the readers'
    resolved ``read_ahead``. The overlap only pays through read-ahead (the file's
    downloads all land before its decodes end, so the next file starts sooner); alone it
    only holds the columns beside the dense read."""
    setting = native_overlap_setting()
    return bool(read_ahead) if setting == "auto" else bool(setting)


def read_ahead_setting():
    """$NOVA_BF_IO_READ_AHEAD: True, False or "auto" (unset: auto, as nova-bf's
    params.io_read_ahead default)."""
    if os.environ.get(READ_AHEAD_ENV, "").strip().lower() in ("", "auto"):
        return "auto"
    return _env_bool(READ_AHEAD_ENV)


def resolve_read_ahead(first_footer, columns, setting=None):
    """nova-bf's ``compute.resolve_read_ahead``: ``{"on", "setting", "why"}``.

    An explicit ``setting`` (default ``read_ahead_setting()``) is taken as is. "auto" is
    on unless ``columns`` (the columns read besides the vectors: the filter fields) take
    more than READ_AHEAD_AUTO_MAX_COLUMN_BYTES compressed in the first file
    (``first_footer.other_columns``). nova-bf counts the same columns: the filter fields,
    not its id column (compute._scan_read_ahead), so both decide alike for a file."""
    setting = read_ahead_setting() if setting is None else setting
    if setting != "auto":
        return {"on": bool(setting), "setting": setting, "why": "set"}
    if not columns or first_footer is None:
        return {"on": True, "setting": "auto", "why": "no columns besides the vectors"}
    sizes = first_footer.other_columns or {}
    n = sum(sizes.get(c, (0, 0))[0] for c in set(columns))
    on = n <= READ_AHEAD_AUTO_MAX_COLUMN_BYTES
    return {"on": on, "setting": "auto",
            "why": f"other columns {n} B per file {'<=' if on else '>'} "
                   f"{READ_AHEAD_AUTO_MAX_COLUMN_BYTES} B"}


def read_ahead_enabled(first_footer=None, columns=()):
    """Whether readers read ahead (``resolve_read_ahead``)."""
    return resolve_read_ahead(first_footer, columns)["on"]


def _new_landed():
    """nova-bf io.py ``new_landed``: a ``rust_fetch.Landed`` (a native read raises it
    from its own threads as its last chunk lands), or a ``threading.Event``."""
    try:
        return native_import().Landed()
    except (ImportError, AttributeError, RuntimeError):
        return threading.Event()


def _native_landed(landed):
    """``landed`` when a native read can raise it itself, else None."""
    return landed if landed is not None and type(landed).__name__ == "Landed" else None


class FileDownloads:
    """nova-bf io.py ``FileDownloads``: when one file's downloads are over, for
    read-ahead (``_reader_main``). ``main`` goes to the reader's last read (a native
    read raises it as its last chunk lands, a column fetch once its bytes are in,
    before pyarrow decodes them) and is raised by the reader at the latest once the
    file's reads are over; a download run beside them (the filter columns' fetch
    beside the dense read) takes its own flag from ``add()``, made before ``main``
    can be raised. ``wait()`` until every flag is raised; ``finish()`` raises them
    all."""

    def __init__(self):
        self.main = _new_landed()
        self._parts = []

    def add(self):
        part = _new_landed()
        self._parts.append(part)
        return part

    def done(self):
        return self.main.is_set() and all(p.is_set() for p in list(self._parts))

    def wait(self):
        self.main.wait()
        for p in list(self._parts):
            p.wait()

    def finish(self):
        for p in list(self._parts):
            p.set()
        self.main.set()


class _Background:
    """nova-bf io.py ``Background``: ``fn()`` on its own thread, started at once;
    ``result()`` waits and returns its value or raises its exception; ``discard()``
    waits and drops both. ``started`` is the ``now()`` stamp it started at."""

    def __init__(self, fn, name="bench-read-cols"):
        self._fn, self._out, self._exc = fn, None, None
        self._t = threading.Thread(target=self._run, name=name, daemon=True)
        self.started = now()
        self._t.start()

    def _run(self):
        try:
            self._out = self._fn()
        except BaseException as e:  # noqa: BLE001 - handed to result()
            self._exc = e
        finally:
            self._fn = None

    def result(self):
        self._t.join()
        out, exc, self._out, self._exc = self._out, self._exc, None, None
        if exc is not None:
            try:
                raise exc
            finally:
                exc = None
        return out

    def discard(self):
        self._t.join()
        self._out = self._exc = None


def native_url(fs, path):
    """``(url, region)`` rust_fetch reads ``path`` of ``fs`` by.

    ``s3://bucket/key`` with pyarrow's resolved region (as nova-bf ``Store``),
    or the absolute local path. Anything else (another filesystem, a custom S3
    endpoint) raises ValueError: nova-bf would read it with pyarrow, and native
    mode never silently reads another way."""
    kind = fs.type_name
    if kind == "s3":
        env = [k for k in NATIVE_ENDPOINT_ENV if os.environ.get(k)]
        if env:
            raise ValueError(f"--read-mode native: {env[0]} is set (custom S3 endpoint); "
                             "nova-bf reads such stores with pyarrow, not natively")
        return "s3://" + path, getattr(fs, "region", None) or None
    if kind == "local":
        return os.path.abspath(path), None
    raise ValueError(f"--read-mode native reads local paths and s3:// only, not {kind}")


# The fewest tokio threads a reader process's Client runs with (reader_tokio_threads
# usually gives more: its share of nova-bf's tokio threads per download).
READER_CLIENT_THREADS = 2
READER_CLIENT_THREADS_ENV = "BENCH_READER_CLIENT_THREADS"

# Process-specific thread count, set by _reader_main.
# None uses rust_fetch's default for inline reads and network tuning.
_CLIENT_THREADS = None

# Default rust_fetch backlog for downloaded chunks awaiting decoding.
# Active decodes are bounded separately by decode_threads. Each harness
# reader receives at least the backlog available to a nova-bf reader.
# Override: NOVA_BF_RUST_FETCH_BACKLOG_MIB.
NATIVE_BACKLOG_BYTES = 1 << 30

# Match nova-bf's rust_fetch settings and environment overrides.
# Each harness process receives all of nova-bf's decode threads and
# at least its proportional share of runtime threads.
NOVABF_ENV_THREADS = "NOVA_BF_RUST_FETCH_THREADS"
NOVABF_ENV_DECODE_THREADS = "NOVA_BF_RUST_FETCH_DECODE_THREADS"
NOVABF_ENV_BACKLOG_MIB = "NOVA_BF_RUST_FETCH_BACKLOG_MIB"
NOVABF_ENV_STAGING_MIB = "NOVA_BF_RUST_FETCH_STAGING_MIB"
NOVABF_CLIENT_THREADS_MAX = 16     # nova_bf.io._NATIVE_THREADS_MAX
NOVABF_DECODE_THREADS_MAX = 1024   # nova_bf.io._DECODE_THREADS_MAX

# Minimum backlog allocation (rust_fetch accounts in KiB).
NATIVE_BACKLOG_MIN_BYTES = 1 << 10
# Per-decode-thread scratch memory for native reads, covering a decompressed
# page and its dictionary in addition to the chunk's staging buffer.
# rust_fetch retains one scratch buffer per thread and discards buffers
# exceeding this size.
NATIVE_DECODE_SCRATCH_BYTES = 64 << 20

# Process-specific Client decode settings ({"decode_threads", "decode_backlog_bytes"}),
# set by _reader_main; empty uses rust_fetch's defaults (sized for a process that
# reads alone).
_CLIENT_DECODE = {}


def _novabf_env_int(name, default, lo=1, hi=None):
    """``$name`` as nova-bf's ``_env_int`` reads it: an integer in [lo, hi], else
    ``default`` (unset, or not such an integer: nova-bf warns and uses its default)."""
    raw = os.environ.get(name, "").strip()
    try:
        v = int(raw) if raw else default
    except ValueError:
        return default
    return default if v < lo or (hi is not None and v > hi) else v


def novabf_cpus():
    """The CPUs nova-bf sizes its rust_fetch Client by (``nova_bf.io._usable_cpus``:
    the CPU affinity)."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def novabf_client_threads(cpus=None):
    """nova-bf's Client tokio threads (``_native_threads``): $NOVA_BF_RUST_FETCH_THREADS,
    else min(cpus, NOVABF_CLIENT_THREADS_MAX)."""
    cpus = novabf_cpus() if cpus is None else int(cpus)
    return _novabf_env_int(NOVABF_ENV_THREADS, min(cpus, NOVABF_CLIENT_THREADS_MAX))


def novabf_decode_threads(cpus=None):
    """nova-bf's Client decode threads, all its readers together
    (``_native_decode_threads``): $NOVA_BF_RUST_FETCH_DECODE_THREADS, else the CPUs
    minus the tokio threads, but at least half of them."""
    cpus = novabf_cpus() if cpus is None else int(cpus)
    auto = min(max(1, cpus - novabf_client_threads(cpus), cpus // 2),
               NOVABF_DECODE_THREADS_MAX)
    return _novabf_env_int(NOVABF_ENV_DECODE_THREADS, auto, hi=NOVABF_DECODE_THREADS_MAX)


def native_chunks_in_flight():
    """Column chunks in flight per native read: $NOVA_BF_RUST_FETCH_CHUNKS, read as
    nova-bf reads it (a positive integer, else its default), else
    NATIVE_CHUNKS_IN_FLIGHT."""
    return _novabf_env_int(NOVABF_ENV_CHUNKS, NATIVE_CHUNKS_IN_FLIGHT)


def novabf_backlog_bytes():
    """nova-bf's Client decode backlog (``_backlog_mib``): $NOVA_BF_RUST_FETCH_BACKLOG_MIB,
    else NATIVE_BACKLOG_BYTES."""
    return _novabf_env_int(NOVABF_ENV_BACKLOG_MIB, NATIVE_BACKLOG_BYTES >> 20) << 20


def novabf_staging_bytes():
    """nova-bf's explicit staging cap (``_staging_mib``): $NOVA_BF_RUST_FETCH_STAGING_MIB
    (>= 0) in bytes, or None (unset: the harness's Clients keep rust_fetch's default)."""
    v = _novabf_env_int(NOVABF_ENV_STAGING_MIB, -1, lo=0)
    return None if v < 0 else v << 20


def reader_backlog_bytes(procs, file_bytes=None):
    """Allocate each reader at least its proportional share of nova-bf's
    backlog and enough to hold the largest file's compressed column,
    capped at the full shared backlog. This prevents backlog limits
    from constraining harness readers more than nova-bf's readers.
    If file_bytes is unknown, allocate the full backlog."""
    total = novabf_backlog_bytes()
    one = total if file_bytes is None else min(total, max(0, int(file_bytes)))
    return max(NATIVE_BACKLOG_MIN_BYTES, total // max(1, int(procs)), one)


def reader_decode_settings(decode_threads, procs, threads=None, file_bytes=None):
    """Configure a reader's rust_fetch Client with explicit decode and
    runtime thread counts and a per-process decode backlog.

    Divide the configured staging pool evenly across reader processes,
    allowing each read to raise its cap to meet its chunk memory needs.
    """
    
    procs = max(1, int(procs))
    out = {"decode_threads": max(1, int(decode_threads)),
           "decode_backlog_bytes": reader_backlog_bytes(procs, file_bytes)}
    staging = novabf_staging_bytes()
    if staging is not None:
        out["staging_pool_bytes"] = staging // procs
    if threads is not None:
        out["threads"] = max(1, int(threads))
    return out


def reader_decode_threads(procs, cpus=None):
    """Assign each reader process nova-bf's full decode thread count,
    ensuring a single file can use the same decoding parallelism.
    Total decode threads are therefore `procs` times nova-bf's count."""
    return [novabf_decode_threads(cpus)] * max(1, int(procs))


def reader_tokio_threads(procs, downloads=None, cpus=None):
    """Assign each reader process at least its share of nova-bf's Tokio
    threads per concurrent download, rounded up, subject to the minimum
    from `reader_client_threads()`. Total threads are at least nova-bf's.
    If `downloads` is None, assume one download per process."""
    procs = max(1, int(procs))
    downloads = procs if downloads is None else max(1, min(int(downloads), procs))
    share = -(-novabf_client_threads(cpus) // downloads)
    return [max(reader_client_threads(), share)] * procs


def reader_client_settings(procs, cpus=None, file_bytes=None, downloads=None):
    """Every reader process's Client settings (``reader_decode_settings``), one per
    process: nova-bf's decode threads (``reader_decode_threads``), its backlog
    (``reader_backlog_bytes``, ``file_bytes``: the largest file's column, compressed),
    its share of an explicit staging cap, and its tokio threads (``reader_tokio_threads``
    over ``downloads`` concurrent downloads; None: one per process)."""
    procs = max(1, int(procs))
    dec = reader_decode_threads(procs, cpus)
    thr = reader_tokio_threads(procs, downloads, cpus)
    return [reader_decode_settings(dec[i], procs, thr[i], file_bytes) for i in range(procs)]


def reader_file_bytes(footers):
    """The largest file's column bytes (compressed, every leaf) among ``footers`` (an
    iterable of ``Footer``), what ``reader_backlog_bytes`` sizes a process's backlog by;
    None when there is none."""
    sizes = [f.column_bytes for f in footers if f is not None]
    return max(sizes) if sizes else None


def native_staging_need(max_chunk_bytes, n_chunks, decode=None, in_flight=None):
    """Estimate staging memory for one native read using the reader's
    download concurrency, decode backlog, and decode thread count.
    Include chunks downloading, awaiting decoding, or actively decoding,
    capped by the file's total chunk count. `decode=None` uses rust_fetch
    defaults."""
    if decode is None:
        decode = {"decode_threads": usable_cpu_count(),
                  "decode_backlog_bytes": NATIVE_BACKLOG_BYTES}
    c, n = max(0, int(max_chunk_bytes)), max(1, int(n_chunks))
    in_flight = native_chunks_in_flight() if in_flight is None else int(in_flight)
    downloading = min(in_flight, n) * c
    waiting = max(decode["decode_backlog_bytes"], c)
    decoding = min(decode["decode_threads"], n) * c
    return min(n * c, downloading + waiting + decoding)


def native_staging_cap(max_chunk_bytes, n_chunks, decode=None):
    """The staging cap a process's Client keeps after a read raised it
    (``native_raise_staging``): its starting cap (an explicit share, else rust_fetch's
    default NATIVE_STAGING_POOL_BYTES), raised to ``native_staging_need``."""
    start = (decode or {}).get("staging_pool_bytes", NATIVE_STAGING_POOL_BYTES)
    return max(start, native_staging_need(max_chunk_bytes, n_chunks, decode))


def native_raise_staging(client, plan, n_chunks):
    """Raise the client's staging cap to meet the read's memory needs,
    matching nova-bf's behavior. Never lowers the cap.
    No-op if the client lacks staging adjustment support or chunk sizes
    are unavailable."""
    raise_ = getattr(client, "raise_staging_pool_bytes", None)
    chunk = getattr(plan, "max_chunk_bytes", None)
    if raise_ is None or not chunk or not n_chunks:
        return
    raise_(int(native_staging_need(chunk, n_chunks, dict(_CLIENT_DECODE) or None)))


def native_columns_read_bytes(footer, columns=()):
    """Estimate peak host memory for native column reads, including compressed
    chunks and the decoded PyArrow table held concurrently.
    Dictionary-encoded columns may decode beyond their estimated size.
    Returns 0 if no columns are requested or their footer metadata is absent."""
    sizes = footer.other_columns or {}
    return sum(c + u for c, u in (sizes.get(name, (0, 0)) for name in set(columns)))


def native_dense_read_transient(footer, decode=None, columns=(), overlap=True):
    """Estimate peak host memory for a native dense read, excluding its output,
    using the reader's Client settings (`decode=None` uses rust_fetch defaults).

    Include staging buffers for downloading, queued, and decoding chunks,
    plus per-thread decode scratch. Bound chunk counts by the download
    limit, backlog capacity, decode concurrency, and file's chunk count.
    Use the largest chunk size or estimate it from row-group metadata.

    For filtered reads, add auxiliary column memory when overlapping.
    Otherwise, take the maximum of the dense read's peak and the auxiliary
    read's memory plus retained staging buffers and decode scratch.

    Staging buffers are retained between files up to the Client's cap.
    This is a structural memory estimate, not an empirical measurement."""
    if decode is None:
        decode = {"decode_threads": usable_cpu_count(),
                  "decode_backlog_bytes": NATIVE_BACKLOG_BYTES}
    groups = max(1, footer.num_row_groups)
    rg_rows = footer.max_rg_rows or footer.num_rows
    chunk = footer.max_chunk_bytes or math.ceil(
        footer.column_bytes * rg_rows / max(1, footer.num_rows))
    decoding = min(groups, decode["decode_threads"])
    # the backlog: whole chunks, plus the smaller last row group's if it fits beside them
    backlog = decode["decode_backlog_bytes"]
    fit = max(1, backlog // chunk)
    last = max(0, footer.column_bytes - (groups - 1) * chunk)
    waiting = fit * chunk + (last if 0 < last < chunk and fit * chunk + last <= backlog else 0)
    held = min(groups * chunk,
               (min(groups, native_chunks_in_flight()) + decoding) * chunk + waiting)
    cols = native_columns_read_bytes(footer, columns)
    # an uncompressed chunk's pages are read in place: no scratch
    if (footer.compression or "").upper() == "UNCOMPRESSED":
        scratch = 0
    else:
        decoded = (rg_rows * footer.dim * footer.value_bits // 8
                   if footer.dim and footer.value_bits else chunk)
        scratch = decoding * min(decoded, NATIVE_DECODE_SCRATCH_BYTES)
    if overlap or not cols:
        return held + scratch + cols
    kept = min(held, native_staging_cap(chunk, groups, decode))
    return max(held + scratch, kept + scratch + cols)


def reader_client_threads():
    """Tokio threads for each reader process's Client: READER_CLIENT_THREADS, or
    a positive integer from $BENCH_READER_CLIENT_THREADS."""
    raw = os.environ.get(READER_CLIENT_THREADS_ENV, "").strip()
    if not raw:
        return READER_CLIENT_THREADS
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n < 1:
        raise ValueError(f"{READER_CLIENT_THREADS_ENV}={raw!r}: expected a positive integer")
    return n


def native_client(region, concurrency, part_bytes):
    """This process's rust_fetch Client for ``(region, concurrency, part_bytes)``.

    Made on first use, as nova-bf's ``_native_client``: one per process, shared
    by all its threads; ``concurrency`` caps in-flight GETs across all their
    calls. A Client inherited across ``fork()`` is unusable (rust_fetch refuses
    it), so a forked child builds its own and keeps the inherited ones
    referenced (dropping one in the child is not safe). Reader processes are
    spawned, so each simply makes its own, with ``reader_client_threads()``
    runtime threads."""
    rust_fetch = native_import()
    threads, decode = _CLIENT_THREADS, dict(_CLIENT_DECODE)
    with _NATIVE_LOCK:
        if _NATIVE["pid"] != os.getpid():
            _NATIVE["orphans"].append(_NATIVE["clients"])
            _NATIVE["pid"], _NATIVE["clients"] = os.getpid(), {}
        # $NOVA_BF_RUST_FETCH_SLOW_FACTOR: the slow-part retry, as nova-bf's
        # rust_fetch_slow_override reads it; part of the key, so a Client built with
        # another value is never reused
        slow = os.environ.get("NOVA_BF_RUST_FETCH_SLOW_FACTOR", "").strip()
        key = (region, int(concurrency), int(part_bytes), threads, tuple(sorted(decode.items())),
               float(slow) if slow else None)
        client = _NATIVE["clients"].get(key)
        if client is None:
            client = rust_fetch.Client(region=region, concurrency=int(concurrency),
                                       part_size=int(part_bytes),
                                       **({"threads": threads} if threads else {}), **decode,
                                       **({"slow_factor": float(slow)} if slow else {}))
            _NATIVE["clients"][key] = client
        return client


def native_fetch_stats():
    """This process's rust_fetch download counters (``Client.fetch_stats``: gets, retries,
    stalls, part timeouts, errors, ...), summed over its Clients, cumulative since each was
    made; empty with a build that has none."""
    with _NATIVE_LOCK:
        clients = list(_NATIVE["clients"].values()) if _NATIVE["pid"] == os.getpid() else []
    out = {}
    for c in clients:
        get = getattr(c, "fetch_stats", None)
        for k, v in (get() if get is not None else {}).items():
            out[k] = out.get(k, 0) + v
    return out


def add_fetch_stats(stats, before):
    """Add this process's rust_fetch download counters since ``before`` (a
    ``native_fetch_stats()`` snapshot) to ``stats`` as ``fetch_<name>``; returns the new
    snapshot."""
    now_ = native_fetch_stats()
    if stats is not None:
        for k, v in now_.items():
            stats.add(f"fetch_{k}", v - before.get(k, 0))
    return now_


def native_drop_clients():
    """Drop this process's Clients (their tokio runtimes and threads shut down).

    A run keeps its Client(s) to the end. Tests call this so Clients do not
    pile up in one long-lived process: each holds worker threads and their
    malloc arenas, and under ``ulimit -v`` dozens of them exhaust the address
    space."""
    with _NATIVE_LOCK:
        if _NATIVE["pid"] == os.getpid():
            _NATIVE["clients"] = {}


def native_warm_up(fs, path, concurrency, part_bytes):
    """Pay native mode's one-off costs outside the timed passes: the Client
    (tokio runtime, S3 credential / region resolution) and a first HEAD of
    ``path`` (TLS connection). Best effort, like ``_warm_up_fs``; a missing
    rust_fetch still raises (nothing could be read)."""
    native_import()
    try:
        url, region = native_url(fs, path)
        native_client(region, concurrency, part_bytes).head(url)
    except Exception:  # noqa: BLE001 - the timed read reports it
        pass


def native_schema_mismatch(foot, plan):
    """Why pyarrow would not read the column as the plan's plain ``(n_rows, dim)``
    float block, or None.

    nova-bf's ``pq.read_schema`` guard in ``_read_dense_native``, checked here
    against the pyarrow-parsed ``Footer`` (which honours ``ARROW:schema``)."""
    want = {"float16": ("halffloat", 16), "float32": ("float", 32)}.get(plan.dtype)
    if foot.list_kind is None:
        return f"pyarrow reads the column as {foot.value_type}, not a list"
    if want is None or (foot.value_type, foot.value_bits) != want:
        return f"pyarrow reads list<{foot.value_type}>, rust_fetch {plan.dtype}"
    if foot.num_rows != plan.n_rows:
        return f"pyarrow's footer has {foot.num_rows} rows, rust_fetch {plan.n_rows}"
    if plan.n_rows and foot.dim is not None and foot.dim != plan.dim:
        return f"pyarrow's footer gives d = {foot.dim}, rust_fetch {plan.dim}"
    return None


def _native_dense(fs, path, column, foot, concurrency, part_bytes, out, dtype,
                  on_plan=None, landed=None):
    """Native dense read of one file; returns ``(x, plan, t_plan)``.

    ``on_plan(plan)``, if given, is called once the read has passed every check
    and is about to download the column chunks (nova-bf's ``on_pinned``): other
    reads started there can pin ``plan.etag`` and run beside this one. ``landed``
    (``FileDownloads``' flag) is raised by rust_fetch once every chunk has downloaded.

    ``plan`` is rust_fetch's ``dense_plan`` (a HEAD + the footer GET, ``size``
    None as nova-bf), checked against pyarrow's footer. Then ``read_dense_into``
    (ranged GETs of the column chunks + decode, pipelined, GIL released) writes
    straight into ``out`` (a ring slot) when no host cast follows, else into a
    new ``arrow_array``. ``t_plan`` is the ``now()`` stamp after the plan."""
    rust_fetch = native_import()
    url, region = native_url(fs, path)
    client = native_client(region, concurrency, part_bytes)
    refusals = (ValueError, MemoryError, rust_fetch.CorruptParquet)
    try:
        plan = client.dense_plan(url, column, None)
    except refusals as e:
        raise NativeRefused(f"{type(e).__name__}: {e}") from e
    t_plan = now()
    why = native_schema_mismatch(foot, plan)
    if why:
        raise NativeRefused(why)
    if plan.n_rows == 0:
        raise ValueError(f"{path}: empty file")
    native_raise_staging(client, plan, getattr(plan, "num_row_groups", None))
    stored = np.dtype(plan.dtype)
    shape = (plan.n_rows, plan.dim)
    if out is not None and (dtype is None or np.dtype(dtype) == stored):
        _check_slot_room(plan.n_rows * plan.dim * stored.itemsize, out, path)
        x = np.ndarray(shape, stored, buffer=out)  # x.base is out: nothing to publish
    else:
        x = arrow_array(shape, stored)
    if on_plan is not None:
        on_plan(plan)
    kw = {"landed": _native_landed(landed)} if _native_landed(landed) is not None else {}
    try:
        client.read_dense_into(plan, x.reshape(-1).view(np.uint8), native_chunks_in_flight(),
                               **kw)
    except refusals as e:
        raise NativeRefused(f"{type(e).__name__}: {e}") from e
    return x, plan, t_plan

# Native fetch for columns not decoded directly by rust_fetch (multivector, IDs,
# text, filters). Downloads only the required Parquet chunks, then decodes with PyArrow.
# Unlike nova-bf, unsupported files raise an error instead of falling back to PyArrow.

_FETCH_PAD = 4096           # io.py: past each chunk (PARQUET-816 page-header slack)
_FETCH_COALESCE = 8 << 10   # io.py: merge ranges this close (pyarrow pre_buffer's hole limit)
_FETCH_TAIL = 1 << 20       # io.py: the first tail read (footer + metadata)
# io.py: the last images' pyarrow buffers stay referenced, so no Arrow worker
# thread ever drops the final reference to one (process-exit aborts)
_FETCH_KEEPALIVE = deque(maxlen=4)


def _fetch_image(client, url, size, pin):
    """io.py ``_fetch_image``: read the footer into a file-sized image.

    One tail read, plus a second read if the footer is longer than the tail.
    Returns ``(image, have_from)``, or None when the bytes are not a parquet footer."""
    if size < 12:
        return None
    image = _zeroed_image(size)
    if os.environ.get("NOVA_BF_RUST_FETCH_CANARY"):
        image.fill(0xA5)  # tests: make any read of an unfetched byte loud
    tail = min(size, _FETCH_TAIL)
    client.read_ranges_into(url, image, [(size - tail, tail, size - tail)], if_match=pin)
    if bytes(image[size - 4:]) != b"PAR1":
        return None
    flen = int.from_bytes(bytes(image[size - 8:size - 4]), "little")
    if flen + 8 > size:
        return None
    have_from = size - tail
    if flen + 8 > tail:
        start = size - 8 - flen
        client.read_ranges_into(url, image, [(start, size - tail - start, start)], if_match=pin)
        have_from = start
    return image, have_from


def _zeroed_image(size):
    """io.py ``_zeroed_image``: a zeroed, writable uint8 array.

    Above 1 MiB it is an anonymous private mmap (pages allocated only when
    written) with huge pages off, so the unfetched parts of the file cost no memory."""
    if size < (1 << 20):
        return np.zeros(size, dtype=np.uint8)
    m = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    if hasattr(mmap, "MADV_NOHUGEPAGE"):
        m.madvise(mmap.MADV_NOHUGEPAGE)
    return np.frombuffer(m, dtype=np.uint8)


def _release_image(image, table):
    """io.py ``_release_image``: give the image's pages back (MADV_DONTNEED)
    unless an Arrow buffer of ``table`` still points into it."""
    base = image.ctypes.data
    end = base + image.nbytes
    for col in table.columns:
        for chunk in col.chunks:
            stack = [chunk]
            while stack:
                arr = stack.pop()
                for b in arr.buffers():
                    if b is not None and b.size and base <= b.address < end:
                        return
                stack.extend(getattr(arr, "children", None) or [])
                dct = getattr(arr, "dictionary", None)
                if dct is not None:
                    stack.append(dct)
    m = image.base
    m = getattr(m, "obj", m)  # np.frombuffer(mmap) -> memoryview -> mmap
    if isinstance(m, mmap.mmap) and hasattr(mmap, "MADV_DONTNEED"):
        m.madvise(mmap.MADV_DONTNEED)


def _leaf_count(t):
    """io.py ``_leaf_count``: parquet leaf columns of an Arrow type."""
    if isinstance(t, pa.BaseExtensionType):  # incl. C++ canonical (uuid, json, opaque)
        return _leaf_count(t.storage_type)
    if pa.types.is_struct(t):
        return sum(_leaf_count(t.field(i).type) for i in range(t.num_fields))
    if pa.types.is_map(t):
        return _leaf_count(t.key_type) + _leaf_count(t.item_type)
    if (pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t)
            or pa.types.is_list_view(t) or pa.types.is_large_list_view(t)):
        return _leaf_count(t.value_type)
    return 1


def _column_ranges(image, size, columns, have_from=None):
    """io.py ``_column_ranges``: the selected columns' chunk ranges as
    ``(offset, length, dest)`` triples.

    From rust_fetch.chunk_spans, padded, coalesced, the fetched footer
    excluded. None when the metadata is ambiguous or unsupported (io.py then
    reads with pyarrow)."""
    end = size if have_from is None else have_from
    try:
        pf = pq.ParquetFile(pa.BufferReader(pa.py_buffer(image)))
        md, arrow = pf.metadata, pf.schema_arrow
        names = arrow.names
        counts = [_leaf_count(f.type) for f in arrow]
        if sum(counts) != md.num_columns or len(set(names)) != len(names):
            return None
        want = set(columns)
        if not want <= set(names):
            return None
        leaves, j = [], 0
        for name, c in zip(names, counts):
            if name in want:
                leaves.extend(range(j, j + c))
            j += c
        # Chunk offsets come from rust_fetch, not pyarrow's RowGroupMetaData
        # .column(): on some malformed size statistics that accessor lets a
        # C++ exception reach std::terminate and aborts the whole process
        # (a plain pyarrow read raises a clean error on the same file).
        # chunk_spans refuses those footers, so we decline instead.
        rust_fetch = native_import()
        flen = int.from_bytes(bytes(image[size - 8:size - 4]), "little")
        if flen <= 0 or flen > size - 12:
            return None
        footer = bytes(image[size - 8 - flen:size - 8])
        spans = []
        for start, dpo, length in rust_fetch.chunk_spans(footer, leaves):
            if dpo is not None and 0 < dpo < start:
                start = dpo
            if start < 0 or length < 0 or start + length > size:
                return None
            s0, e0 = start, min(end, start + length + _FETCH_PAD)
            if s0 < e0:
                spans.append((s0, e0))
    except Exception:  # noqa: BLE001 - io.py: any doubt declines
        return None
    if not spans:
        return []
    spans.sort()
    merged = [list(spans[0])]
    for s, e in spans[1:]:
        if s <= merged[-1][1] + _FETCH_COALESCE:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e - s, s) for s, e in merged]


def _native_fetch(fs, path, column, concurrency, part_bytes, on_landed=None):
    """One column: ``_native_fetch_columns(..., [column])``."""
    return _native_fetch_columns(fs, path, [column], concurrency, part_bytes,
                                 on_landed=on_landed)


def _native_fetch_columns(fs, path, columns, concurrency, part_bytes, pin_etag=None,
                          on_landed=None):
    """nova-bf's ``Store.read_columns_fetched``; returns
    ``(table, image, fetched_bytes, t_fetched, t_read)``.

    HEAD (size, ETag), footer into the image, the columns' chunk ranges in one
    ETag-pinned ``read_ranges_into``, then ``pq.read_table`` from the image.
    Every case where io.py would fall back to pyarrow raises ``NativeRefused``
    instead; transport errors and missing files raise as they are, because a
    benchmark must never silently switch readers. ``pin_etag`` (filter columns after
    a dense read) refuses an object whose ETag changed, so filter columns are never
    paired with another version's vectors. ``on_landed()``, if given, is called once
    the download is in, before the decode (io.py's ``on_landed``)."""
    rust_fetch = native_import()
    if any(c.startswith("__") for c in columns) or \
            any("=" in seg for seg in path.split("/")[:-1]):
        raise NativeRefused("a __ column or a hive k=v directory: io.py reads it with "
                            "pyarrow (dataset semantics)")
    url, region = native_url(fs, path)
    client = native_client(region, concurrency, part_bytes)
    refusals = (ValueError, MemoryError, rust_fetch.CorruptParquet)
    image = None
    try:
        size, pin = client.head(url)
        if pin_etag is not None and pin != pin_etag:
            raise NativeRefused(f"object changed since the dense read (ETag {pin_etag!r} "
                                f"-> {pin!r})")
        got = _fetch_image(client, url, size, pin)
        if got is None:
            raise NativeRefused("not a parquet footer")
        image, have_from = got
        ranges = _column_ranges(image, size, list(columns), have_from)
        if ranges is None:
            try:   # a missing column is the arrow mode's KeyError, not a refusal
                names = pq.ParquetFile(pa.BufferReader(pa.py_buffer(image))).schema_arrow.names
            except Exception:  # noqa: BLE001 - unreadable metadata: refuse below
                names = None
            missing = [c for c in columns if names is not None and c not in names]
            if missing:
                _release_image(image, pa.table({}))
                raise KeyError(f"{path}: no column {missing[0]!r}")
            raise NativeRefused("column ranges declined (ambiguous or unsupported metadata)")
        if ranges:
            client.read_ranges_into(url, image, ranges, if_match=pin)
        if on_landed is not None:
            on_landed()
    except BaseException as e:
        # whatever ends the fetch, give the image's pages back at once (the
        # error's traceback may keep this frame alive for a while)
        if image is not None:
            _release_image(image, pa.table({}))
        if isinstance(e, NativeRefused):
            raise
        if isinstance(e, refusals):
            raise NativeRefused(f"{type(e).__name__}: {e}") from e
        if isinstance(e, OSError):
            if "object changed" in str(e):  # io.py: falls back to pyarrow
                raise NativeRefused(f"object changed during the read: {e}") from e
            if e.errno == errno.ENOMEM:     # the image mmap (io.py: falls back to pyarrow)
                raise NativeRefused(f"could not map the file-sized image: {e}") from e
        raise
    t_fetched = now()
    fetched = (size - have_from) + sum(n for _, n, _ in ranges)  # footer reads + chunks
    buf = pa.py_buffer(image)
    try:
        table = pq.read_table(pa.BufferReader(buf), columns=list(columns), use_threads=True)
    except Exception as e:  # noqa: BLE001 - io.py: any failure falls back
        _release_image(image, pa.table({}))  # nothing decoded from it: give its pages back
        raise NativeRefused(f"pyarrow could not read the fetched image: {e}") from e
    finally:
        _FETCH_KEEPALIVE.append(buf)
    return table, image, fetched, t_fetched, now()


def _read_native_fetched(fs, path, column, dtype, stats, size, concurrency, part_bytes,
                         footers, rec, out, codec, downloads=None):
    """``read_native`` for a codec column rust_fetch does not decode (multivector):
    rust_fetch download, pyarrow decode, then ``codec.decode`` into the packed block
    (``out`` unless widened).

    Timing: ``fetch`` (= ``native_read``) = HEAD + footer + chunk GETs and the range
    planning; ``read_table`` = pyarrow decode from the image; ``convert`` = footer
    facts, image release and ``codec.decode``; ``widen`` = ``codec.widen``. ``bytes``
    is the column's compressed size; ``fetched_bytes`` what was actually downloaded
    (a file under 1 MiB is fetched whole). A refused file raises ``NativeRefused``."""
    t0 = now()
    if size is None:
        size = fs.get_file_info(path).size
    if size == 0:
        raise ValueError(f"{path}: empty file")
    try:
        table, image, fetched, t1, t_rt = _native_fetch(
            fs, path, column, concurrency, part_bytes,
            on_landed=downloads.main.set if downloads is not None else None)
    except NativeRefused as e:
        raise NativeRefused(f"{path}: --read-mode native refused this file ({e}); "
                            "nova-bf would read it with pyarrow") from e
    if table.num_rows == 0:
        _release_image(image, pa.table({}))
        raise ValueError(f"{path}: empty file")
    # footer facts every mode reports (row groups; ``bytes`` = the column's
    # compressed bytes): from the Footer cache (ParquetSource.start), else
    # parsed from the fetched image's footer; timed in ``convert``
    foot = footers.get(path) if footers is not None else None
    if foot is None:
        try:
            foot = footer_from_metadata(pq.read_metadata(pa.BufferReader(pa.py_buffer(image))),
                                        path, column)
        except BaseException:
            _release_image(image, pa.table({}))
            raise
    _release_image(image, table)
    x = _codec_decode(codec, table, column, dtype, out, stats)
    del table, image
    t2 = t3 = now()
    if codec.needs_widen(x, dtype):
        x = codec.widen(x, dtype)
        t3 = now()
    read_table, convert = t_rt - t1, t2 - t_rt
    if stats is not None:
        stats.add("fetch", t1 - t0)
        stats.add("native_read", t1 - t0)
        stats.add("read_table", read_table)
        stats.add("convert", convert)
        stats.add("decode", read_table + convert)
        stats.add("widen", t3 - t2)
        stats.add("bytes", foot.column_bytes)
        stats.add("fetched_bytes", fetched)
        stats.add("rows", codec.rows(x))
        stats.add("files", 1)
        stats.add("native_fallbacks", 0)
        stats.add("row_groups", foot.num_row_groups)
        stats.peak("max_row_groups", foot.num_row_groups)
    if rec is not None:
        rec.update(w_start=t0, w_end=t3, fetch=t1 - t0, read_table=read_table,
                   convert=convert, widen=t3 - t2, native_read=t1 - t0,
                   read_path="native-fetch")
    return x


def native_sparse_mismatch(foot, plan):
    """Why pyarrow would not read the column as the plan's sparse struct, or None.

    The sparse twin of ``native_schema_mismatch``, against the pyarrow-parsed ``Footer``
    (which honours ``ARROW:schema``): the same rows, nonzero bound and value width."""
    if foot.sparse_nnz is None:
        return "pyarrow does not read the column as a sparse struct<indices, values>"
    if foot.num_rows != plan.n_rows:
        return f"pyarrow's footer has {foot.num_rows} rows, rust_fetch {plan.n_rows}"
    if foot.sparse_nnz != plan.nnz_bound:
        return f"pyarrow's footer bounds the nonzeros by {foot.sparse_nnz}, rust_fetch " \
               f"{plan.nnz_bound}"
    bits = {"float16": 16, "float32": 32}.get(plan.value_dtype)
    if foot.sparse_value_bits != bits:
        return f"pyarrow reads {foot.sparse_value_bits}-bit values, rust_fetch {plan.value_dtype}"
    return None


def _read_native_sparse(fs, path, column, dtype, stats, size, concurrency, part_bytes,
                        footers, rec, out, codec, downloads=None):
    """``read_native`` for a sparse column: nova-bf's ``Store.read_sparse_versioned``.

    ``sparse_plan`` (a HEAD + the footer GET), checked against pyarrow's footer, then
    ``codec.decode_native``: ``read_sparse_into`` fetches the column's chunks (ETag-pinned)
    and decodes each as it lands, straight into the packed block (``out`` unless widened).
    Timing as ``read_native``: ``fetch`` = uncached footer read + plan; ``read_table`` (=
    ``native_read``) = the chunk GETs and decode, pipelined inside rust_fetch; ``convert`` =
    the block's checks and layout; ``widen`` = ``codec.widen``. A file rust_fetch refuses
    raises ``NativeRefused`` (nova-bf would read it with pyarrow); data ``table_csr``
    refuses raises ValueError as in arrow mode."""
    t0 = now()
    if size is None:
        size = fs.get_file_info(path).size
    if size == 0:
        raise ValueError(f"{path}: empty file")
    foot = footers.get(path) if footers is not None else None
    if foot is None:
        foot = read_footer(fs, path, column)  # pyarrow's view, for the schema guard
        if footers is not None:
            footers[path] = foot
    rust_fetch = native_import()
    refusals = (ValueError, MemoryError, rust_fetch.CorruptParquet)

    def refused(why):
        return NativeRefused(f"{path}: --read-mode native refused this file ({why}); "
                             "nova-bf would read it with pyarrow")
    if column.startswith("__") or any("=" in seg for seg in path.split("/")[:-1]):
        raise refused("a __ column or a hive k=v directory: io.py reads it with pyarrow "
                      "(dataset semantics)")
    url, region = native_url(fs, path)
    client = native_client(region, concurrency, part_bytes)
    if not (hasattr(client, "sparse_plan") and hasattr(client, "read_sparse_into")):
        # nova-bf would read sparse files with pyarrow on such a build; native
        # mode never reads another way, so the build must be updated.
        raise RuntimeError(f"--read-mode native: the installed rust_fetch "
                           f"({getattr(rust_fetch, '__version__', '?')}) has no native sparse "
                           "decoder; rebuild python/nova-bf/rust_io (`make bf`)")
    try:
        plan = client.sparse_plan(url, column, None)
    except refusals as e:
        raise refused(f"{type(e).__name__}: {e}") from e
    t1 = now()
    why = native_sparse_mismatch(foot, plan)
    if why:
        raise refused(why)
    if plan.n_rows == 0:
        raise ValueError(f"{path}: empty file")
    native_raise_staging(client, plan, getattr(plan, "num_chunks", None))
    t_read = []
    landed = _native_landed(downloads.main if downloads is not None else None)
    kw = {"landed": landed} if landed is not None else {}

    def read_into(indptr, indices, values):
        t = now()
        try:
            return client.read_sparse_into(plan, indptr, indices, values,
                                           native_chunks_in_flight(), **kw)
        except refusals as e:
            raise refused(f"{type(e).__name__}: {e}") from e
        finally:
            t_read.append(now() - t)
    if getattr(codec, "decode_stats", False):
        x = codec.decode_native(read_into, plan, column, dtype, out, stats=stats)
    else:
        x = codec.decode_native(read_into, plan, column, dtype, out)
    t2 = t3 = now()
    if codec.needs_widen(x, dtype):
        x = codec.widen(x, dtype)
        t3 = now()
    read_table = sum(t_read)
    convert = (t2 - t1) - read_table
    if stats is not None:
        stats.add("fetch", t1 - t0)
        stats.add("read_table", read_table)
        stats.add("native_read", read_table)
        stats.add("convert", convert)
        stats.add("decode", read_table + convert)
        stats.add("widen", t3 - t2)
        stats.add("bytes", foot.column_bytes)
        stats.add("rows", codec.rows(x))
        stats.add("files", 1)
        stats.add("native_fallbacks", 0)
        stats.add("row_groups", foot.num_row_groups)
        stats.peak("max_row_groups", foot.num_row_groups)
    if rec is not None:
        rec.update(w_start=t0, w_end=t3, fetch=t1 - t0, read_table=read_table,
                   convert=convert, widen=t3 - t2, native_read=read_table,
                   read_path="native", native_etag=plan.etag)
    return x


def native_mv_mismatch(foot, plan):
    """Why pyarrow would not read the column as the plan's multi-vector list<list<float>>,
    or None.

    The multivector twin of ``native_schema_mismatch``, against the pyarrow-parsed
    ``Footer`` (which honours ``ARROW:schema``): the same rows, value bound and width."""
    if foot.mv_values is None:
        return "pyarrow does not read the column as a multi-vector list<list<float>>"
    if foot.num_rows != plan.n_rows:
        return f"pyarrow's footer has {foot.num_rows} rows, rust_fetch {plan.n_rows}"
    if foot.mv_values != plan.value_bound:
        return f"pyarrow's footer bounds the values by {foot.mv_values}, rust_fetch " \
               f"{plan.value_bound}"
    bits = {"float16": 16, "float32": 32}.get(plan.value_dtype)
    if foot.mv_value_bits != bits:
        return f"pyarrow reads {foot.mv_value_bits}-bit values, rust_fetch {plan.value_dtype}"
    return None


def _read_native_multivector(fs, path, column, dtype, stats, size, concurrency, part_bytes,
                             footers, rec, out, codec, downloads=None):
    """``read_native`` for a multi-vector column: nova-bf's ``Store.read_multivector_versioned``.

    ``multivector_plan`` (a HEAD + the footer GET), checked against pyarrow's footer, then
    ``codec.decode_native``: ``read_multivector_into`` fetches the column's chunks
    (ETag-pinned) and decodes each as it lands, straight into the packed block (``out``
    unless widened afterwards). Timing as ``_read_native_sparse``. A refusal by the
    decoder or the schema guard raises ``NativeRefused`` with ``fallback`` set, which
    ``read_file`` reads with the rust_fetch download and pyarrow decode instead (as
    nova-bf falls back to pyarrow); a ``__`` column or hive directory fails the read."""
    t0 = now()
    if size is None:
        size = fs.get_file_info(path).size
    if size == 0:
        raise ValueError(f"{path}: empty file")
    foot = footers.get(path) if footers is not None else None
    if foot is None:
        foot = read_footer(fs, path, column)  # pyarrow's view, for the schema guard
        if footers is not None:
            footers[path] = foot
    rust_fetch = native_import()
    refusals = (ValueError, MemoryError, rust_fetch.CorruptParquet)

    def refused(why, fallback=False):
        e = NativeRefused(f"{path}: --read-mode native refused this file ({why}); "
                          "nova-bf would read it with pyarrow")
        if fallback:
            # keyed by the reason without the path or its numbers, as nova-bf's warning
            e.fallback = re.sub(r"(?<![A-Za-z_\d])\d+", "N",
                                str(why).replace(url, "").replace(path, ""))
        return e
    if column.startswith("__") or any("=" in seg for seg in path.split("/")[:-1]):
        raise refused("a __ column or a hive k=v directory: io.py reads it with pyarrow "
                      "(dataset semantics)")
    url, region = native_url(fs, path)
    client = native_client(region, concurrency, part_bytes)
    if not (hasattr(client, "multivector_plan") and hasattr(client, "read_multivector_into")):
        # nova-bf would read multivector files with pyarrow on such a build; native mode
        # never reads another way, so the build must be updated.
        raise RuntimeError(f"--read-mode native: the installed rust_fetch "
                           f"({getattr(rust_fetch, '__version__', '?')}) has no native "
                           "multivector decoder; rebuild python/nova-bf/rust_io (`make bf`) or "
                           f"set {NATIVE_MULTIVECTOR_ENV}=0")
    try:
        plan = client.multivector_plan(url, column, None)
    except refusals as e:
        raise refused(f"{type(e).__name__}: {e}", fallback=True) from e
    t1 = now()
    why = native_mv_mismatch(foot, plan)
    if why:
        raise refused(why, fallback=True)
    if plan.n_rows == 0:
        raise ValueError(f"{path}: empty file")
    native_raise_staging(client, plan, getattr(plan, "num_chunks", None))
    t_read = []
    landed = _native_landed(downloads.main if downloads is not None else None)
    kw = {"landed": landed} if landed is not None else {}

    def read_into(offsets, values, widen):
        t = now()
        try:
            return client.read_multivector_into(plan, offsets, values,
                                                native_chunks_in_flight(), widen, **kw)
        except refusals as e:
            raise refused(f"{type(e).__name__}: {e}", fallback=True) from e
        finally:
            t_read.append(now() - t)
    x = codec.decode_native(read_into, plan, column, dtype, out,
                            list_size=foot.mv_list_size)
    t2 = t3 = now()
    if codec.needs_widen(x, dtype):
        x = codec.widen(x, dtype)
        t3 = now()
    read_table = sum(t_read)
    convert = (t2 - t1) - read_table
    if stats is not None:
        stats.add("fetch", t1 - t0)
        stats.add("read_table", read_table)
        stats.add("native_read", read_table)
        stats.add("convert", convert)
        stats.add("decode", read_table + convert)
        stats.add("widen", t3 - t2)
        stats.add("bytes", foot.column_bytes)
        stats.add("rows", codec.rows(x))
        stats.add("files", 1)
        stats.add("native_fallbacks", 0)
        stats.add("row_groups", foot.num_row_groups)
        stats.peak("max_row_groups", foot.num_row_groups)
    if rec is not None:
        rec.update(w_start=t0, w_end=t3, fetch=t1 - t0, read_table=read_table,
                   convert=convert, widen=t3 - t2, native_read=read_table,
                   read_path="native", native_etag=plan.etag)
    return x


def read_native(fs, path, column, dtype=None, stats=None, size=None,
                concurrency=NATIVE_CONCURRENCY, part_bytes=NATIVE_PART_BYTES,
                footers=None, rec=None, out=None, on_plan=None, landed=None):
    """``read_file`` for ``mode="native"``: nova-bf's ``Store._read_dense_native``.

    Timing (same keys as arrow mode): ``fetch`` = uncached footer read + ``dense_plan``
    (HEAD + footer GET); ``read_table`` (= ``native_read``) = ``read_dense_into``, the
    chunk GETs and decode, pipelined inside rust_fetch so not separable; ``convert``
    ~0 (decoded in place); ``widen`` = host cast. Refused files, transport errors and
    missing files raise: a run never reads another way. ``on_plan``, ``landed``: see
    ``_native_dense``."""
    t0 = now()
    if size is None:
        size = fs.get_file_info(path).size
    if size == 0:
        raise ValueError(f"{path}: empty file")
    foot = footers.get(path) if footers is not None else None
    if foot is None:
        foot = read_footer(fs, path, column)  # pyarrow's view, for the schema guard
        if footers is not None:
            footers[path] = foot
    try:
        x, plan, t1 = _native_dense(fs, path, column, foot, concurrency, part_bytes, out,
                                    dtype, on_plan, landed)
    except NativeRefused as e:
        raise NativeRefused(f"{path}: --read-mode native refused this file ({e}); "
                            "nova-bf would read it with pyarrow") from e
    t_rt = now()
    t2 = t3 = now()
    if dtype is not None and x.dtype != dtype:
        x = np.ascontiguousarray(x.astype(dtype))
        t3 = now()
    read_table, convert = t_rt - t1, t2 - t_rt
    if stats is not None:
        stats.add("fetch", t1 - t0)
        stats.add("read_table", read_table)
        stats.add("native_read", read_table)
        stats.add("convert", convert)
        stats.add("decode", read_table + convert)
        stats.add("widen", t3 - t2)
        stats.add("bytes", plan.column_bytes)
        stats.add("rows", x.shape[0])
        stats.add("files", 1)
        stats.add("native_fallbacks", 0)
        stats.add("row_groups", plan.num_row_groups)
        stats.peak("max_row_groups", plan.num_row_groups)
    if rec is not None:
        rec.update(w_start=t0, w_end=t3, fetch=t1 - t0, read_table=read_table,
                   convert=convert, widen=t3 - t2, native_read=read_table,
                   read_path="native", native_etag=plan.etag)
    return x


# ------------------------------------------------- shared-memory block ring

# how reader processes share the decode thread total: split = shares sum to it;
# full = each reader gets all of it (oversubscribed when several decode at once)
READER_POOLS = ("split", "full")
SHM_DIR = "/dev/shm"
SHM_PREFIX = "nova-stream-"
# MAP_POPULATE: readers map ring slots with page tables filled in at start-up, so the
# first copy into a slot takes no per-page faults inside the timed publish
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0)
# Python >= 3.13: an mmap need not keep its fd open (trackfd=False). Before 3.13 every
# process holds one fd per ring slot, so RLIMIT_NOFILE must cover the ring.
_MMAP_KW = {"trackfd": False} if sys.version_info >= (3, 13) else {}
# Most tasks in flight (--prefetch). The parent writes every in-flight task (16 B) to
# the task pipe before reading any reply, so the pipe must hold them all or the
# parent and readers deadlock. 1024 x 16 B = 16 KiB fits a default 64 KiB pipe;
# _ProcReaders.start still checks (and raises) the real capacity, since a user over
# /proc/sys/fs/pipe-user-pages-soft gets 4-8 KiB pipes.
MAX_PREFETCH = 1024
_F_GETPIPE_SZ = getattr(fcntl, "F_GETPIPE_SZ", None)  # Linux, Python >= 3.10
_F_SETPIPE_SZ = getattr(fcntl, "F_SETPIPE_SZ", None)


def split_threads(total, readers):
    """``total`` threads split across ``readers``: ``total // readers`` each,
    the first ``total % readers`` readers one more, so they sum to ``total``
    (e.g. 7 over 3: ``[3, 2, 2]``). A reader needs at least one thread, so a
    ``total`` smaller than ``readers`` gives every reader 1 (``readers`` in
    all, more than asked)."""
    readers = max(1, readers)
    base, extra = divmod(max(0, total), readers)
    return [max(1, base + (i < extra)) for i in range(readers)]


def reader_pool_threads(cpu_thread_count, io_thread_count, readers, pool="split"):
    """Arrow pool sizes ``(cpu, io)`` per reader process, two lists indexed by reader.

    ``split`` (default): the readers together get what one shared pool would. Decode
    total = ``cpu_thread_count`` or, at 0, the usable CPUs; IO total =
    ``io_thread_count`` or, at 0, zeros (each reader then splits Arrow's own default
    itself). ``full``: every reader gets the whole decode total; IO stays split (it
    serves only the start-up footer read, not the timed GETs)."""
    if pool not in READER_POOLS:
        raise ValueError(f"reader pool {pool!r} not in {READER_POOLS}")
    readers = max(1, readers)
    total = cpu_thread_count if cpu_thread_count and cpu_thread_count > 0 \
        else usable_cpu_count()
    io = split_threads(io_thread_count, readers) if io_thread_count and io_thread_count > 0 \
        else [0] * readers
    cpu = [total] * readers if pool == "full" else split_threads(total, readers)
    return cpu, io


def pool_split_str(counts):
    """Per-reader pool sizes in the CSV's compact form: ``<readers>x<threads>``
    groups joined by ``+``, larger pools first (``[3, 2, 2]`` -> ``1x3+2x2``;
    an even split is one group, ``4x2``). None if any size is unknown."""
    if not counts or any(c is None for c in counts):
        return None
    groups = Counter(counts)
    return "+".join(f"{groups[t]}x{t}" for t in sorted(groups, reverse=True))


# How long a split reader waits on its download permit before it checks again whether the
# parent is still alive (a reader blocked there never sees the task pipe's EOF)
PERMIT_POLL_S = 1.0


def reader_layout(prefetch, workers, n_files, split=False, read_ahead=False):
    """Return (downloads, readers, window) for prefetch > 0.

    Cap concurrent downloads by prefetch, workers, and file count.
    Without split or read-ahead, readers = downloads and window = prefetch.
    With split, use downloads + ceil(downloads / 2) readers to overlap
    filter evaluation with downloads. Otherwise, read-ahead uses
    2 * downloads readers, releasing download permits once bytes land.
    Both layouts expand the window to max(prefetch, 2 * downloads).

    Fall back to the unsplit layout when too few files remain.
    """
    n = min(prefetch, workers, n_files)
    readers = (min(n + (n + 1) // 2, n_files) if split
               else min(2 * n, n_files) if read_ahead else n)
    if readers <= n:
        return n, n, prefetch
    return n, readers, min(max(prefetch, 2 * n), MAX_PREFETCH)


def _shm_path(name):
    """Path of shared-memory segment ``name`` under /dev/shm."""
    return os.path.join(SHM_DIR, name)


def _unlink(name):
    """Remove segment ``name``; a missing one is fine."""
    try:
        os.unlink(_shm_path(name))
    except FileNotFoundError:
        pass


def _sweep_shm(prefix):
    """Remove every segment named ``prefix*`` (one reader pool's ring: parent
    pid + random token)."""
    for p in glob.glob(_shm_path(glob.escape(prefix) + "*")):
        try:
            os.unlink(p)
        except FileNotFoundError:
            pass


def shm_segments(prefix=SHM_PREFIX):
    """Names of the live segments starting with ``prefix`` (tests / debugging)."""
    return sorted(os.path.basename(p) for p in glob.glob(_shm_path(glob.escape(prefix) + "*")))


def shm_free_bytes():
    """Bytes an unprivileged process can still allocate in /dev/shm."""
    st = os.statvfs(SHM_DIR)
    return st.f_bavail * st.f_frsize


def _madvise_huge(mm):
    """Best effort ``MADV_HUGEPAGE``; True if the advice was accepted.

    On /dev/shm (a tmpfs mount) it only takes effect when the mount allows it
    (``huge=advise``, or ``always`` / ``within_size``, which need no advice);
    the default ``huge=never`` keeps 4 KiB pages."""
    adv = getattr(mmap, "MADV_HUGEPAGE", None)
    if adv is None:
        return False
    try:
        mm.madvise(adv)
        return True
    except OSError:
        return False


def create_slot(name, nbytes):
    """Create, map and pre-fault shared-memory segment ``name`` of ``nbytes``.

    The segment is ``/dev/shm/<name>`` (what ``shm_open`` /
    ``multiprocessing.shared_memory`` create on Linux). After huge-page advice,
    one write per page allocates every tmpfs page now, before the timed passes,
    so no later copy into it pays for page allocation. Made by hand rather than
    with ``SharedMemory`` to stay out of multiprocessing's resource tracker (the
    pool owns the cleanup). The caller must check /dev/shm has room first
    (``_BlockRing``): a tmpfs that fills up while pages are touched gives
    SIGBUS, not an exception. Returns the parent's mapping; on any failure the
    segment is removed."""
    fd = os.open(_shm_path(name), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.ftruncate(fd, nbytes)
        mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE, **_MMAP_KW)
    except BaseException:
        os.close(fd)
        _unlink(name)
        raise
    os.close(fd)
    try:
        _madvise_huge(mm)  # before the faults, or it cannot apply
        np.frombuffer(mm, np.uint8)[::mmap.PAGESIZE] = 0
    except BaseException:
        mm.close()
        _unlink(name)
        raise
    return mm


def map_slot(name):
    """A reader's mapping of an existing ring slot, page tables populated."""
    fd = os.open(_shm_path(name), os.O_RDWR)
    try:
        size = os.fstat(fd).st_size
        mm = mmap.mmap(fd, size, flags=mmap.MAP_SHARED | _MAP_POPULATE,
                       prot=mmap.PROT_READ | mmap.PROT_WRITE, **_MMAP_KW)
    finally:
        os.close(fd)
    _madvise_huge(mm)
    return mm


def publish_to_slot(x, mm, path=""):
    """Copy block ``x`` (C-contiguous) into the start of slot mapping ``mm``:
    one memcpy (numpy, GIL released) into pages that are already allocated
    and mapped."""
    _check_slot_room(x.nbytes, mm, path)
    dst = np.ndarray(x.shape, x.dtype, buffer=mm)
    np.copyto(dst, x)
    del dst  # release the export


def buffer_address(buf):
    """The start address of a writable buffer (a ring slot's mmap), for
    cudaHostRegister. The numpy export is dropped before returning."""
    a = np.frombuffer(buf, np.uint8)
    addr = a.ctypes.data
    del a
    return addr


class _BlockRing:
    """The persistent shared-memory slots blocks travel through.

    ``n`` slots of ``slot_bytes`` (the run's largest block), created and pre-faulted
    before the passes and reused for every file. ``view`` hands a slot out as a
    zero-copy array whose finalizer frees the slot once the array and everything
    derived from it are gone, so a slot is never overwritten while the consumer can
    see it. ``prefetch + 1`` slots suffice when the consumer drops each block before
    the next; a consumer that keeps blocks makes ``take`` grow the ring (``grown``).
    The free list is a deque because finalizers run on any thread. /dev/shm room is
    checked up front (a full tmpfs gives SIGBUS, not an error)."""

    def __init__(self, prefix, slot_bytes, n, pin=None):
        self.prefix, self.slot_bytes = prefix, max(1, int(slot_bytes))
        self.mms, self.free, self.grown = [], deque(), 0
        # --h2d pinned: each slot is page-locked once after creation and unregistered
        # before its mapping can go (close(), or this finalizer, which holds the mappings)
        self.pin, self.pinned = pin, []
        self._fin = weakref.finalize(self, _BlockRing._unpin, pin, self.pinned, self.mms)
        self._check_room(n)
        try:
            for _ in range(n):
                self._add()
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _unpin(pin, pinned, mms):
        """Unregister every pinned slot (once: the list is emptied first, so
        a second call, or one cut short, never unregisters twice). ``mms``
        is only held so no slot is unmapped before this ran."""
        if pin is None or not pinned:
            return
        addrs = list(pinned)
        pinned.clear()
        pin.unregister(addrs)

    def name(self, i):
        """Segment name of slot ``i``."""
        return f"{self.prefix}slot{i}"

    def _check_room(self, n):
        need, have = n * self.slot_bytes, shm_free_bytes()
        if need > have:
            raise OSError(errno.ENOSPC,
                          f"shared memory: the block ring needs {n} x {self.slot_bytes} B "
                          f"= {need / 2**30:.2f} GiB in {SHM_DIR}, only {have / 2**30:.2f} "
                          "GiB free; /dev/shm must hold (prefetch + 1) x the largest "
                          "block (Docker: --shm-size)")

    def _add(self):
        i = len(self.mms)
        self.mms.append(create_slot(self.name(i), self.slot_bytes))
        if self.pin is not None:
            # a slot that grows the ring is pinned too (run_pass never grows it)
            addr = buffer_address(self.mms[i])
            self.pin.register(addr, self.slot_bytes)
            self.pinned.append(addr)
        self.free.append(i)
        return i

    def __len__(self):
        return len(self.mms)

    def take(self):
        """A free slot; grows the ring by one when none is free."""
        try:
            return self.free.popleft()
        except IndexError:
            pass
        self._check_room(1)
        self.grown += 1
        self._add()
        return self.free.pop()

    def put(self, slot):
        self.free.append(slot)

    def view(self, slot, shape, dtype):
        """Array over ``slot``; the slot goes back on the free list when the array is gone."""
        x = np.ndarray(shape, dtype, buffer=self.mms[slot])
        fin = weakref.finalize(x, self.free.append, slot)
        fin.atexit = False
        return x

    def view_parts(self, slot, parts):
        """Several arrays over one slot, ``parts`` = [(offset, shape, dtype)].

        All are views of one base array that carries the free-list finalizer,
        so the slot comes back only when every part (and anything derived
        from them) is gone."""
        base = np.ndarray((self.slot_bytes,), np.uint8, buffer=self.mms[slot])
        fin = weakref.finalize(base, self.free.append, slot)
        fin.atexit = False
        out = []
        for offset, shape, dtype in parts:
            dtype = np.dtype(dtype)
            n = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            out.append(base[offset:offset + n].view(dtype).reshape(shape))
        del base
        return out

    def close(self):
        try:
            self._fin()  # unpin before any mapping can go (no-op when not pinned)
        finally:
            for i in range(len(self.mms)):
                _unlink(self.name(i))
            self.mms = []  # unmapped when the last array over each is gone
            self.free.clear()


# ------------------------------------------------------------ reader processes

def _merge_stats(stats, d):
    """Fold a worker's ``Stages.as_dict()`` into ``stats`` (``max_*`` keys are
    peaks, the rest sums)."""
    for key, v in d.items():
        if key.startswith("max_"):
            stats.peak(key, v)
        else:
            stats.add(key, v)


# One task on the shared task pipe: (tid, ring slot), 16 bytes; tid < 0 = stop.
# Far below PIPE_BUF (4096), so the parent's os.write of a record is atomic and
# each reader's os.read of exactly one record gets one whole record, never part
# of one: no lock between the readers (see _ProcReaders).
_TASK = struct.Struct("<qq")


def _recv_task(fd):
    """The next ``(tid, slot)`` from the shared task pipe, or None on EOF (the
    parent is gone: nobody else holds the write end)."""
    b = os.read(fd, _TASK.size)
    while b and len(b) < _TASK.size:  # never seen (atomic records); be safe
        more = os.read(fd, _TASK.size - len(b))
        if not more:
            return None
        b += more
    return _TASK.unpack(b) if b else None


def _warm_up_reads():
    """Pay a reader's one-off read costs at start-up, outside the timed passes.

    ``pq.read_table`` imports ``pyarrow.dataset`` lazily (~0.1 s) and the first
    parquet read / decode / ``table_vectors`` warms Arrow's code paths. Without
    this they land in each reader's first timed read (~110 ms vs ~1.5 ms for
    later reads of a tiny file on a dev box)."""
    import pyarrow.dataset  # noqa: F401 - imported lazily by pq.read_table
    buf = pa.BufferOutputStream()
    pq.write_table(pa.table({"v": pa.array([[0.0, 1.0]] * 4, pa.list_(pa.float32()))}), buf)
    raw = buf.getvalue()
    pq.read_metadata(pa.BufferReader(raw))
    table_vectors(pq.read_table(pa.BufferReader(raw), columns=["v"]), "v")


def _warm_up_fs(fs, path):
    """Pay a reader's one-off filesystem costs at start-up, outside the timed passes.

    One footer read of a corpus file through this process's own (pickled)
    ``fs``: on S3, credential resolution, client creation and the first TLS
    connection happen on first use, which would otherwise be the reader's
    first timed read. Best effort: a failure is left for the timed read of
    that file to report."""
    try:
        with fs.open_input_file(path) as f:
            pq.read_metadata(f)
    except Exception:  # noqa: BLE001 - the real read reports it
        pass


def _reader_main(tasks, conn, fs, read_fn, cpu_threads, io_threads, index, readers,
                 prefix, n_slots, files, kw, permit=None, evals=None, decode=None):
    """Reader process loop.

    Initialize Arrow pools, warm up reads, and map the shared-memory ring.
    Decode each assigned file into its slot and report metadata, timings,
    CPU usage, or errors to the parent.

    Acquire a download permit before taking a task. Release it once all
    downloads have landed with read-ahead, or after publishing the block
    otherwise. Record permit wait time separately.

    For split filtered reads, `evals` limits concurrent filter evaluation,
    compaction, and publication to nova-bf's build-thread count.
    Record this wait as `filter_eval_wait`.

    `decode` supplies per-process rust_fetch Client settings, derived
    locally from `readers` if unspecified.

    The parent handles SIGINT and cleanup. If it dies, remove the
    shared-memory segments and exit.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    global _CLIENT_THREADS, _CLIENT_DECODE
    _CLIENT_THREADS = reader_client_threads()
    ppid = os.getppid()
    if not io_threads:  # its share of Arrow's default IO pool, as this fresh process sees it
        io_threads = split_threads(pa.io_thread_count(), readers)[index]
    configure_arrow_pools(cpu_threads, io_threads)
    # native decodes: nova-bf's decode threads, this process's backlog and tokio threads
    _CLIENT_DECODE = dict(decode) if decode is not None else \
        reader_client_settings(readers, downloads=readers)[index]
    if "threads" in _CLIENT_DECODE:
        _CLIENT_THREADS = _CLIENT_DECODE.pop("threads")
    _warm_up_reads()
    if files:
        _warm_up_fs(fs, files[0][0])
        if kw.get("mode") == "native":  # this process's own Client, outside the passes
            native_warm_up(fs, files[0][0], kw["range_concurrency"], kw["range_bytes"])
    read_fn = read_fn or read_file
    # filtered search: each reader builds its own filter at start-up, so query-side
    # prep and self-checks run outside the timed passes
    t_flt = now()
    flt = kw["filter_job"].build() if kw.get("filter_job") is not None else None
    flt_setup = now() - t_flt if flt is not None else None   # -> filter_setup_s
    flt_fields = kw["filter_job"].fields if flt is not None else ()
    slots = {i: map_slot(f"{prefix}slot{i}") for i in range(n_slots)}
    vec_regions = {}  # slot -> (memoryview of its vector region, its address)
    foot_cache = {}   # path -> the latest footer this reader read (a rewrite refreshes it)
    conn.send(("ready", os.getpid(), pa.cpu_count(), pa.io_thread_count(), flt_setup))
    fd = tasks.fileno()
    global _TASK_SLOT
    read_ahead = bool(kw.get("read_ahead")) and permit is not None
    while True:
        held, waited, held_lock, eval_held = [False], None, threading.Lock(), [False]

        # bound to this task's own `held` (a watcher thread still running after the
        # loop has moved on must never release the next task's permit)
        def downloaded(held=held, held_lock=held_lock):
            with held_lock:
                if held[0]:
                    held[0] = False
                    permit.release()
        if permit is not None:
            # timed, so a reader blocked here still notices that the parent is gone
            t_wait = now()
            while not permit.acquire(timeout=PERMIT_POLL_S):
                if os.getppid() != ppid:
                    _sweep_shm(prefix)
                    return
            held[0], waited = True, (t_wait, now())
        try:
            task = _recv_task(fd)
        except OSError:
            task = None
        if task is None or os.getppid() != ppid:
            _sweep_shm(prefix)  # parent gone without its cleanup; tasks are moot
            return
        tid, slot = task
        if tid < 0:
            downloaded()  # a stop record: the next reader waiting for the permit reads the next one
            return
        path, size, footer = files[tid]
        footer = foot_cache.get(path, footer)
        try:
            conn.send(("start", tid))
        except (OSError, EOFError):
            _sweep_shm(prefix)
            return
        c0 = resource.getrusage(resource.RUSAGE_SELF)
        try:
            if slot not in slots:  # the ring grew after this reader started
                slots[slot] = map_slot(f"{prefix}slot{slot}")
            _TASK_SLOT = slots[slot]  # the slot this task writes (tests / debugging)
            stats, rec = Stages(), {}
            if waited is not None:
                rec["permit_wait"] = waited
            footers = {path: footer} if footer is not None else {}
            extra = {} if flt is not None else None
            fkw = {"extra_columns": flt_fields, "extra": extra} if flt is not None else {}
            dl = None
            if read_ahead:
                # the permit goes back as the file's last download lands
                dl = FileDownloads()
                fkw["downloads"] = dl
                threading.Thread(target=_release_when_landed, args=(dl, downloaded),
                                 name="permit-release", daemon=True).start()
            # With a filter the slot ends in a mask region: the read may only
            # write the vector region, so a block that does not fit (a file
            # that grew after start(), e.g. rewritten and re-read) fails the
            # room check loudly instead of spilling into the masks.
            if flt is None:
                out = slots[slot]
            else:
                if slot not in vec_regions:
                    mv = memoryview(slots[slot])[:kw["mask_offset"]]
                    vec_regions[slot] = (mv, buffer_address(mv))
                out = vec_regions[slot][0]
            # this process reads one file at a time: its Client's download counters over
            # the read are the file's
            fetch_before = native_fetch_stats()
            try:
                x = read_fn(fs, path, kw["column"], kw["dtype"], stats, size, kw["mode"],
                            kw["range_concurrency"], kw["range_bytes"], footers, rec=rec,
                            out=out, **fkw)
            finally:
                if dl is not None:
                    dl.finish()
                add_fetch_stats(stats, fetch_before)
            if footers.get(path) is not None:
                foot_cache[path] = footers[path]
            t = now()
            # decoded straight into the slot? (numpy resolves a memoryview
            # buffer to the mmap, so with a filter compare addresses)
            in_place = (x.base is out) if flt is None else \
                (x.__array_interface__["data"][0] == vec_regions[slot][1])
            if not in_place:  # not decoded into the slot (host widen)
                publish_to_slot(x, out, path)
            rec["publish_end"] = now()
            rec["publish"] = rec["publish_end"] - t
            if not read_ahead:
                downloaded()  # decoded and in its slot: the next download may start
            shape, dtype = x.shape, x.dtype.str
            n_rows = x.shape[0]
            del x
            if flt is not None:
                from bench.data.filters import reader as filtered
                table = extra.pop("table")
                if table.num_rows != n_rows:
                    raise RuntimeError(f"{path}: {table.num_rows} filter rows vs {n_rows} vectors")
                if evals is not None:
                    t_wait = now()
                    while not evals.acquire(timeout=PERMIT_POLL_S):
                        if os.getppid() != ppid:
                            _sweep_shm(prefix)
                            return
                    stats.add("filter_eval_wait", now() - t_wait)
                    eval_held[0] = True
                rec["filter_start"] = now()
                masks, info = filtered.evaluate(flt, table, stats, rec)
                del table
                if kw.get("filter_compact") is not None:
                    # gather / union: move the kept rows to the front of the
                    # slot's vector region (in place) and their file rows into
                    # its keep region; the reply's shape is the compacted block's
                    vec = np.ndarray(shape, np.dtype(dtype), buffer=out)
                    vec, masks, info, comp = filtered.compact_block(
                        kw["filter_compact"], vec, masks, info, stats, rec, in_place=True)
                    shape = vec.shape
                    del vec
                    t = now()
                    keep = comp.keep
                    if keep.nbytes > kw["keep_capacity"]:
                        raise RuntimeError(f"{path}: {len(keep)} kept rows exceed the slot's "
                                           "keep region (the file grew after start()?)")
                    if len(keep):
                        dst = np.ndarray(keep.shape, np.int64, buffer=slots[slot],
                                         offset=kw["keep_offset"])
                        np.copyto(dst, keep)
                        del dst
                    info["compact"] = (comp.mode, len(keep), comp.n_rows, comp.added)
                    del keep, comp
                    dt = now() - t
                    rec["filter_compact"] += dt
                    stats.add("filter_compact", dt)
                if not filtered.publish_masks(masks, slots[slot], kw["mask_offset"],
                                              kw["mask_capacity"], path, stats, rec):
                    info["masks_inline"] = np.ascontiguousarray(masks)  # overflow: in the reply
                rec["filter_end"] = now()
                if eval_held[0]:
                    eval_held[0] = False
                    evals.release()
                filtered.finish_timing(stats, rec)
                rec["filter_info"] = info
                del masks
            c1 = resource.getrusage(resource.RUSAGE_SELF)
            rec["cpu_user"] = c1.ru_utime - c0.ru_utime
            rec["cpu_sys"] = c1.ru_stime - c0.ru_stime
            reply = ("ok", tid, shape, dtype, stats.as_dict(), rec, footers.get(path))
        except BaseException as e:  # noqa: BLE001 - shipped to the parent
            reply = ("err", tid, e, traceback.format_exc())
        downloaded()  # the read failed before its file was decoded
        if eval_held[0]:   # the filter work failed
            eval_held[0] = False
            evals.release()
        try:
            _send_reply(conn, reply)
        except (OSError, EOFError):
            _sweep_shm(prefix)  # parent gone without its cleanup
            return


def _release_when_landed(dl, release):
    """A read-ahead reader's watcher: ``release()`` (its download permit) once every
    download of the file has landed (``FileDownloads.wait``; the native reads raise
    it from rust_fetch's threads, the GIL released while this waits)."""
    dl.wait()
    release()


def _send_reply(conn, reply):
    """``conn.send(reply)``; an exception that does not pickle is sent as a
    RuntimeError with its type and message (pipe errors propagate)."""
    try:
        conn.send(reply)
    except (OSError, EOFError):
        raise
    except Exception:  # noqa: BLE001 - unpicklable exception
        _, tid, e, tb = reply
        conn.send(("err", tid, RuntimeError(f"{type(e).__name__}: {e}"), tb))


_TASK_SLOT = None  # in a reader process: the ring slot mapping the current task writes


class ReaderDied(RuntimeError):
    """A reader process exited while it had a file in flight (or was handed
    one)."""


@contextlib.contextmanager
def _main_not_reimported():
    """Swap ``__main__`` for a bare module while the readers are spawned.

    spawn re-runs the parent's ``__main__`` in every child (as ``__mp_main__``):
    with the harness CLI as main that imports faiss (a GPU build on the node),
    torch, ... in every reader, for nothing. A reader needs only this module and
    its ``read_fn``'s. So a ``read_fn`` must live in an importable module
    (``__main__``'s functions cannot be pickled meanwhile)."""
    main = sys.modules.get("__main__")
    sys.modules["__main__"] = types.ModuleType("__main__")
    try:
        yield
    finally:
        if main is None:
            del sys.modules["__main__"]
        else:
            sys.modules["__main__"] = main


def ensure_pipe_room(fd, nbytes):
    """Make sure pipe ``fd`` can hold ``nbytes`` unread bytes; returns its capacity.

    Linux ``F_GETPIPE_SZ``, raised with ``F_SETPIPE_SZ`` if smaller; a clear
    ``OSError`` if it cannot grow. Returns None where it cannot be queried
    (not Linux; MAX_PREFETCH records are 16 KiB, below any default pipe)."""
    if _F_GETPIPE_SZ is None:
        return None
    have = fcntl.fcntl(fd, _F_GETPIPE_SZ)
    if have >= nbytes:
        return have
    try:
        return fcntl.fcntl(fd, _F_SETPIPE_SZ, nbytes)
    except OSError as e:
        raise OSError(e.errno, f"the reader task pipe holds {have} B, the {nbytes} B of "
                      f"tasks in flight need more and it cannot grow ({e.strerror}; "
                      "/proc/sys/fs/pipe-max-size, pipe-user-pages-soft): lower "
                      "--prefetch") from None


def _check_fd_room(n_slots):
    """Refuse up front when RLIMIT_NOFILE cannot hold the ring's fds (Python < 3.13).

    Before 3.13 every ring slot's mapping pins one fd in the run process and in
    each reader. A clear message here beats an EMFILE half-way through the
    ring; ``n_slots`` plus FD_MARGIN for everything else must fit."""
    if _MMAP_KW:
        return
    soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    need = n_slots + FD_MARGIN
    if soft != resource.RLIM_INFINITY and soft < need:
        raise OSError(errno.EMFILE,
                      f"the block ring's {n_slots} slots keep one file descriptor each "
                      f"per process before Python 3.13; RLIMIT_NOFILE is {soft}, need "
                      f">= {need}: raise it (ulimit -n) or lower --prefetch")


FD_MARGIN = 256  # fds for everything but the ring (pipes, sockets, files, libraries)


class _ProcReaders:
    """Manage reader processes, shared task pipe, reply pipes, and block ring.

    Readers pull tasks from a shared pipe using atomic writes, avoiding
    feeder threads, locks, and uneven work assignment.

    Ring slots are released only after consumption or after aborting
    all potential writers. Dead readers raise ReaderDied and are only
    respawned during start().

    Readers share a download semaphore. If any reader needs restarting,
    restart all readers with a fresh semaphore to recover lost permits.
    """

    def __init__(self, n, fs, read_fn, cpu_threads, io_threads, slot_bytes, n_slots,
                 files, kw, pin=None, downloads=None, evals=None):
        self.n, self.fs, self.read_fn = n, fs, read_fn
        self.downloads = downloads  # None: no split, each reader downloads and filters
        self.permit = None          # the split's shared semaphore (start)
        # read-ahead with a filter: filter builds at once (nova-bf's build threads); None
        # leaves them unbounded
        self.evals = evals
        self.eval_permit = None
        self.pin = pin  # --h2d pinned: _BlockRing registers its slots with it
        self.cpu_threads, self.io_threads = cpu_threads, io_threads
        self.slot_bytes, self.n_slots = slot_bytes, n_slots
        # tasks in flight at most: the window, plus the consumer's overlap slots (a bound)
        self.max_inflight = max(1, n_slots - 1)
        self.files, self.kw = files, kw  # tid -> (path, size, footer); read settings
        self.ctx = mp.get_context("spawn")
        self.procs = [None] * n   # (Process, Connection) per reader
        self.running = [None] * n  # per reader: the (tid, path) it said it started
        self.outstanding = {}     # tid -> path: submitted, no reply consumed yet
        self.chan = [None, None]  # the shared task pipe: (read end, write end)
        self._aborting = False
        self.prefix = f"{SHM_PREFIX}{os.getpid()}-{secrets.token_hex(4)}-"
        self.ring = None
        self.pa_threads = [(None, None)] * n  # per reader: what it reports (cpu, io)
        self.filter_setup = [None] * n  # per reader: seconds building its DuckFilter
        self._fin = weakref.finalize(self, _ProcReaders._shutdown, self.procs, self.chan,
                                     self.prefix)

    @property
    def busy(self):
        """reader -> the (tid, path) it is reading, for readers with a file."""
        return {i: t for i, t in enumerate(self.running) if t is not None}

    def start(self):
        """Create the ring and task pipe if needed, spawn missing readers, wait for each ``ready``.

        The ring is made on the first call, the pipe on the first call or after
        ``abort``. ``ready`` means the reader has imported its modules, sized
        its pools, warmed up and mapped the ring. Untimed when called before the
        passes (``ParquetSource.start``). Anything still in flight (a pass left
        open, or an abort cut short) is aborted first, so the pipe is empty and
        no old reader can still write a slot when a dead reader is replaced."""
        self.abort()  # no-op when idle
        reader_client_threads()  # a bad override fails here, not in every reader
        if self.ring is None:
            self.ring = _BlockRing(self.prefix, self.slot_bytes, self.n_slots, self.pin)
        if self.chan[0] is None:
            self.chan[:] = self.ctx.Pipe(duplex=False)
            # every in-flight task fits in the pipe at once, so submit's
            # blocking os.write never waits on a reader (see MAX_PREFETCH)
            ensure_pipe_room(self.chan[1].fileno(), self.max_inflight * _TASK.size)
        if self.downloads is not None and any(e is None or not e[0].is_alive()
                                              for e in self.procs):
            # a dead reader may have held a download permit: nothing would give it
            # back, so every reader starts again on a fresh semaphore
            self._stop_readers()
            self.permit = self.ctx.Semaphore(self.downloads)
            self.eval_permit = self.ctx.Semaphore(self.evals) if self.evals else None
        # what each process's Arrow IO split and pool sizes are worked out over: one
        # share per concurrent download (the split's extra processes repeat them). The
        # Clients are worked out over every process (reader_client_settings): each gets
        # nova-bf's decode threads and at least a download's share of its tokio threads;
        # the backlog is at least each process's share and at least what one reader
        # could fill of nova-bf's (reader_backlog_bytes), sized by the largest file's
        # column (its size when a footer is missing). Each process: at least what one
        # of nova-bf's readers can use of its Client
        per = self.downloads or self.n
        sizes = [foot.column_bytes if foot is not None else size
                 for _, size, foot in self.files]
        client = reader_client_settings(self.n, file_bytes=max(sizes) if sizes else None,
                                        downloads=per)
        new = []
        with _main_not_reimported():
            for i, slot in enumerate(self.procs):
                if slot is not None and slot[0].is_alive():
                    continue
                if slot is not None:
                    slot[1].close()
                parent, child = self.ctx.Pipe(duplex=True)
                p = self.ctx.Process(target=_reader_main, name=f"pq-reader-{i}", daemon=True,
                                     args=(self.chan[0], child, self.fs, self.read_fn,
                                           self.cpu_threads[i], self.io_threads[i], i % per,
                                           per, self.prefix, len(self.ring), self.files,
                                           self.kw, self.permit, self.eval_permit,
                                           client[i]))
                p.start()
                child.close()
                self.procs[i] = (p, parent)
                self.running[i] = None
                new.append(i)
        for i in new:
            p, conn = self.procs[i]
            ready = mpc.wait([conn, p.sentinel])
            if conn not in ready and not conn.poll():
                raise ReaderDied(f"reader process {p.pid} exited during start-up "
                                 f"(exit code {p.exitcode})")
            msg = conn.recv()
            assert msg[0] == "ready", msg
            self.pa_threads[i] = (msg[2], msg[3])
            self.filter_setup[i] = msg[4] if len(msg) > 4 else None

    def check_ready(self):
        """At the start of a pass: check every reader is up and idle, nothing in flight.

        Raises ``ReaderDied`` naming the reader otherwise. A pass never respawns
        one (spawn + imports + warm-up would land in its timed span); only
        ``start()``, untimed, does."""
        if self.outstanding or self._aborting or any(t is not None for t in self.running):
            raise ReaderDied(f"{len(self.outstanding)} file(s) still in flight from an earlier "
                             "pass (left open, or its abort was cut short): call start() "
                             "before the next pass")
        for r, e in enumerate(self.procs):
            if e is None:
                raise ReaderDied(f"reader {r} is not running (an earlier pass was aborted, "
                                 "which stops the readers): call start() before the next pass")
            p = e[0]
            if not p.is_alive():
                p.join(1)
                raise ReaderDied(f"reader process {p.pid} (reader {r}) died (exit code "
                                 f"{p.exitcode}) while idle between passes; start() "
                                 "respawns it, untimed")

    def submit(self, tid, path, slot):
        """Put task ``tid`` (``files[tid]``, read into ring ``slot``) on the shared task pipe.

        The first free reader takes it. A reader found dead here (it died while
        idle) raises ``ReaderDied`` naming it and ``path``. The write never
        blocks: ``start`` sized the pipe for every task that can be in flight
        (``max_inflight``), and more are refused here, since a blocked write with
        no reply being read would deadlock."""
        if len(self.outstanding) >= self.max_inflight:
            raise RuntimeError(f"{len(self.outstanding)} tasks already in flight, the "
                               f"task pipe was sized for {self.max_inflight}")
        for r, (p, _) in enumerate(self.procs):
            if not p.is_alive():
                p.join(1)
                was = f", while reading {self.running[r][1]}" if self.running[r] else ""
                raise ReaderDied(f"reader process {p.pid} (reader {r}) is gone (exit code "
                                 f"{p.exitcode}{was}); found while handing out {path}")
        os.write(self.chan[1].fileno(), _TASK.pack(tid, slot))
        self.outstanding[tid] = path

    def collect(self, results, timeout=None):
        """Wait for reader messages; store replies in ``results`` (tid -> message).

        Blocks until a reader says something (``timeout`` 0 never blocks: the
        --h2d-overlap poll), and notes which reader started which file. A reader
        that died raises ``ReaderDied`` at once, naming the file it was on,
        whichever file the consumer is waiting on (any reader may hold any queued
        file, so a death while idle is fatal too)."""
        waitables = {}
        for r, (p, conn) in enumerate(self.procs):
            waitables[conn] = r
            waitables[p.sentinel] = r
        for r in sorted({waitables[obj] for obj in mpc.wait(list(waitables), timeout)}):
            p, conn = self.procs[r]
            try:
                while conn.poll():
                    msg = conn.recv()
                    if msg[0] == "start":
                        self.running[r] = (msg[1], self.outstanding[msg[1]])
                        continue
                    self.running[r] = None
                    self.outstanding.pop(msg[1])
                    results[msg[1]] = msg
            except (EOFError, OSError):
                pass
            if not p.is_alive():
                p.join(1)
                if self.running[r] is not None:
                    raise ReaderDied(f"reader process {p.pid} died (exit code {p.exitcode}) "
                                     f"while reading {self.running[r][1]}")
                raise ReaderDied(f"reader process {p.pid} (reader {r}) died (exit code "
                                 f"{p.exitcode}) while idle or just starting a task (no "
                                 f"file named yet), {len(self.outstanding)} file(s) in flight")

    def abort(self):
        """Fast close: terminate every reader if anything is in flight.

        Applies when a task is in flight or an earlier abort was cut short:
        terminate every reader (a multi-GB S3 read is not waited for, and an
        idle one could pick up a record still in the pipe), reap them and drop
        the task pipe. With nothing in flight the readers stay up. The ring
        stays (the caller gives the aborted tasks' slots back). Re-entrant: the
        bookkeeping is cleared first and each reader is nulled only once
        reaped, so an abort interrupted half-way (Ctrl-C) is finished by the
        next one (``close`` calls it again)."""
        if self.outstanding or any(t is not None for t in self.running):
            self._aborting = True
        if not self._aborting:
            return
        self.outstanding.clear()
        self.running[:] = [None] * self.n
        self._stop_readers()
        for i, c in enumerate(self.chan):
            if c is not None:
                c.close()
                self.chan[i] = None
        self._aborting = False

    def _stop_readers(self):
        """Terminate and reap every live reader (each is nulled only once reaped)."""
        live = [(r, e) for r, e in enumerate(self.procs) if e is not None]
        for _, (p, _) in live:
            p.terminate()
        for r, (p, conn) in live:
            p.join(5)
            if p.is_alive():
                p.kill()
                p.join(5)
            conn.close()
            self.procs[r] = None

    def close(self):
        """Abort, stop the readers and unlink the ring."""
        self.abort()  # never wait for an in-flight read (no-op when idle)
        self._fin()
        if self.ring is not None:
            self.ring.close()

    @staticmethod
    def _shutdown(procs, chan, prefix):
        """Finalizer: send each reader a stop record, reap them, close the pipe, remove the ring.

        With the split, a reader reads its stop record only once it holds a download permit,
        and gives the permit back as it exits, so every reader still gets one."""
        live = [e for e in procs if e is not None]
        if chan[1] is not None:
            for _ in live:  # one stop record per reader
                try:
                    os.write(chan[1].fileno(), _TASK.pack(-1, -1))
                except (OSError, ValueError):
                    break
        for i, slot in enumerate(procs):
            if slot is None:
                continue
            p, conn = slot
            p.join(2)
            if p.is_alive():
                p.terminate()
                p.join(5)
            conn.close()
            procs[i] = None
        for i, c in enumerate(chan):
            if c is not None:
                c.close()
                chan[i] = None
        _sweep_shm(prefix)


def _block_itemsize(footer, dtype):
    """Bytes per value of the block ``read_file`` makes from a file with
    ``footer``: the host ``dtype`` if one is asked for, else the stored float
    width (anything else is widened to float32, see ``table_vectors``)."""
    if dtype is not None:
        return np.dtype(dtype).itemsize
    return {16: 2, 32: 4}.get(footer.value_bits, 4)


class ParquetSource:
    """Stream Parquet files in order using persistent reader processes.

    Readers decode into reusable shared-memory buffers without copying.
    Buffers are reused only after the consumer releases them.

    `prefetch=0` reads inline. Statistics reset each pass, reader failures
    stop the pipeline, and early termination requires closing the iterator.

    Optional filtering compacts matching rows while preserving file offsets.
    `reader_split` overlaps filtering with downloads by default, with
    concurrency and buffering determined by `reader_layout`.
    """

    def __init__(self, uri, column="embedding", prefetch=2, workers=None,
                 dtype=None, fs=None, files=None, read_mode="native",
                 range_concurrency=NATIVE_CONCURRENCY, range_scope="total",
                 range_bytes=NATIVE_PART_BYTES, pa_cpu_threads=0,
                 pa_io_threads=0, read_fn=None, reader_pool="split",
                 codec=None, pin=None, extra_slots=0,
                 filter_job=None, filter_compact=None, reader_split=True, read_ahead=None):
        if not 0 <= prefetch <= MAX_PREFETCH:
            raise ValueError(f"prefetch must be in [0, {MAX_PREFETCH}] (MAX_PREFETCH: "
                             "the reader task pipe and the block ring are sized for it)")
        if read_mode not in FILE_MODES:
            raise ValueError(f"read mode {read_mode!r} not in {FILE_MODES}")
        if reader_pool not in READER_POOLS:
            raise ValueError(f"reader pool {reader_pool!r} not in {READER_POOLS}")
        if fs is None or files is None:
            fs, files = list_parquet(uri)
        self.fs, self.files = fs, files
        self.column, self.dtype = column, dtype
        self.prefetch = prefetch
        self.workers = workers or default_workers()
        self.read_mode = read_mode
        self.read_mode_effective, self.column_share = resolve_read_mode(
            fs, files[0], column, read_mode)
        self.range_bytes = range_bytes
        # no more readers (and ring slots, see start) than files to read. Filtered reads
        # split each file's download from its filter (reader_layout); the read settings
        # (Arrow pools, GET budget, DuckDB threads) are per concurrent download either way
        # read-ahead: None follows $NOVA_BF_IO_READ_AHEAD (1 / 0 / auto), as nova-bf's
        # readers do; auto looks at the first file's filter columns (resolve_read_ahead)
        cols = list(filter_job.fields) if filter_job is not None else []
        first = None
        if prefetch and cols and (read_ahead if read_ahead is not None
                                  else read_ahead_setting()) == "auto":
            first = read_footer(fs, files[0].path, column)
        res = resolve_read_ahead(first, cols, read_ahead)
        self.read_ahead_setting, self.read_ahead_why = res["setting"], res["why"]
        # `read_ahead` is what the readers actually do: off with no reader processes, and
        # off with reader_split False (--no-reader-split: one reader process per download,
        # no second reader to take turns with), whatever the setting says
        self.read_ahead = res["on"] and prefetch > 0 and bool(reader_split)
        if res["on"] and prefetch and not reader_split:
            self.read_ahead_why = ("off: --no-reader-split (one reader process per download); "
                                   f"setting {res['setting']}: {res['why']}")
        if prefetch:
            self.downloads, self.readers, self.window = reader_layout(
                prefetch, self.workers, len(files),
                split=bool(reader_split) and filter_job is not None,
                read_ahead=self.read_ahead)
            if self.read_ahead and self.readers <= self.downloads:
                # reader_layout's fallback: too few files for a second reader per download
                self.read_ahead = False
                self.read_ahead_why = (f"off: {len(files)} file(s) for {self.downloads} "
                                       "download(s), no file left for a second reader; "
                                       f"setting {res['setting']}: {res['why']}")
        else:
            self.downloads, self.readers, self.window = 1, 1, 0
        self.range_concurrency = range_concurrency_for(self.downloads, range_concurrency,
                                                       range_scope)
        # what actually reads: reader processes, or inline (prefetch 0)
        self.reader = "process" if prefetch else "inline"
        if self.read_mode_effective == "native":
            native_import()  # fail now, not in the first read
        # sparse / multivector: blocks are packed byte arrays decoded, counted and sized
        # by the codec
        self.codec = codec
        if codec is not None and read_fn is None:
            read_fn = functools.partial(read_file, codec=codec)
        self.read_fn = read_fn
        # n/a for the inline reader; with one download full == split, so record it as split
        self.reader_pool = ("split" if self.downloads == 1 else reader_pool) \
            if self.reader == "process" else "n/a"
        cpu, io = reader_pool_threads(pa_cpu_threads, pa_io_threads, self.downloads,
                                      reader_pool)
        # one entry per process: the split's extra processes repeat the per-download sizes
        self.reader_pa_threads = ([cpu[i % len(cpu)] for i in range(self.readers)],
                                  [io[i % len(io)] for i in range(self.readers)])
        if self.reader == "process" and reader_pool == "split" \
                and 0 < pa_cpu_threads < self.downloads:
            warnings.warn(f"--cpu-thread-count {pa_cpu_threads} < {self.downloads} reader "
                          f"processes: each gets 1 decode thread, {self.downloads} in total",
                          stacklevel=2)
        # --h2d pinned page-locks the ring slots once; the inline reader has no ring
        if pin is not None and self.reader != "process":
            raise ValueError("pinned ring slots need reader processes (--prefetch > 0)")
        self.pin = pin
        # --h2d-overlap: the consumer holds two blocks (the one searched and
        # the next, uploading), so the ring gets one more slot and never grows
        self.extra_slots = int(extra_slots)
        # filtered search: readers also read and evaluate the filter columns; masks
        # travel in the block's slot
        self.filter_job = filter_job
        if filter_job is not None and codec is not None:
            raise ValueError("filtering a sparse corpus is not supported")
        # readers compact each block after filtering it; None = hand blocks over whole
        if filter_compact is not None and filter_job is None:
            raise ValueError("filter_compact needs a filter_job")
        self.filter_compact = filter_compact
        self._flt_pool = None                # the inline reader's DuckFilter (start())
        self._flt_lock = threading.Lock()
        self._mask_layout = None             # (offset, capacity) within a slot
        self._keep_layout = None             # (offset, capacity): compaction's keep rows
        self._procs = None
        self.footers = {}  # arrow mode: path -> Footer, read once per file
        if first is not None:
            self.footers[files[0].path] = first
        self.stats = Stages()
        self.footer_read_s = None  # start()'s footer read, seconds

    # -- process readers: lifecycle
    def read_footers(self):
        """Read every file's footer into ``footers`` (one small read per uncached file); returns it."""
        for ref in self.files:
            if ref.path not in self.footers:
                if ref.size == 0:
                    raise ValueError(f"{ref.path}: empty file")
                self.footers[ref.path] = read_footer(self.fs, ref.path, self.column)
        return self.footers

    def max_block_bytes(self):
        """Bytes of the largest block any file decodes to (rows x d x itemsize, from the footers).

        Footers not cached yet are read here. A file whose footer gives no
        dimension (not a plain list / fixed_size_list of floats) is skipped:
        its read fails on its own."""
        out, footers = 0, self.read_footers()
        for ref in self.files:
            foot = footers[ref.path]
            if self.codec is not None:
                out = max(out, self.codec.block_bytes(foot, self.dtype) or 0)
            elif foot.dim:
                out = max(out, foot.num_rows * foot.dim * _block_itemsize(foot, self.dtype))
        return max(1, out)

    def start(self):
        """Untimed set-up before the passes: read every footer (so no pass fetches one),
        then bring up the reader processes and the ring.

        ``footer_read_s`` is that footer read's wall time. It is reported in its own
        column, never added to the timed seconds."""
        t_foot = now()
        self.read_footers()
        self.footer_read_s = now() - t_foot
        if self.reader != "process":
            self._build_filter_pool()
            if self.read_mode_effective == "native" and self.files:
                native_warm_up(self.fs, self.files[0].path, self.range_concurrency,
                               self.range_bytes)
            return self
        if self._procs is None:
            _check_fd_room(min(self.window, len(self.files)) + 1 + self.extra_slots)
            kw = dict(column=self.column, dtype=self.dtype, mode=self.read_mode_effective,
                      range_concurrency=self.range_concurrency, range_bytes=self.range_bytes,
                      read_ahead=self.read_ahead)
            slot_bytes = self.max_block_bytes()
            if self.filter_job is not None:
                from bench.data.filters import reader as filtered
                max_rows = max(self.footers[r.path].num_rows for r in self.files)
                n_masks = self.filter_job.max_masks()
                # after the vectors: every possible mask of the largest file; when the
                # readers compact, then the kept rows' file row ids (filtered.slot_layout)
                slot_bytes, (offset, cap), keep = filtered.slot_layout(
                    slot_bytes, n_masks, max_rows, self.filter_compact is not None)
                self._mask_layout = (offset, cap)
                kw.update(filter_job=self.filter_job, mask_offset=offset, mask_capacity=cap)
                if keep is not None:
                    self._keep_layout = keep
                    kw.update(filter_compact=self.filter_compact, keep_offset=keep[0],
                              keep_capacity=keep[1])
            # one slot per file in flight, one for the block the consumer holds, plus the
            # consumer's overlap slots
            n_slots = min(self.window, len(self.files)) + 1 + self.extra_slots
            if self.filter_job is not None:
                # slots have room for every possible mask: refuse a ring that
                # would not fit in memory, rather than swap or fail mid-run
                avail = filtered.mem_available()
                if avail is not None and n_slots * slot_bytes > filtered.MASK_RING_MEM_FRAC * avail:
                    raise RuntimeError(
                        f"filtered ring: {n_slots} slots x {slot_bytes / 2**20:.0f} MiB "
                        f"(room for all {n_masks} possible masks of a {max_rows}-row file) "
                        f"> {filtered.MASK_RING_MEM_FRAC:.0%} of MemAvailable "
                        f"({avail / 2**30:.1f} GiB): use fewer readers (--prefetch)")
            self._procs = _ProcReaders(
                self.readers, self.fs, self.read_fn, *self.reader_pa_threads,
                slot_bytes=slot_bytes,
                n_slots=n_slots,
                files=[(r.path, r.size, self.footers.get(r.path)) for r in self.files], kw=kw,
                pin=self.pin, downloads=self.downloads if self.reader_split else None,
                # at most `downloads` filter evaluations at once, as nova-bf's io_workers
                # build threads, whenever filtered readers are split (read-ahead or not)
                evals=(self.downloads if self.reader_split and self.filter_job is not None
                       else None))
        self._procs.start()
        return self

    def _build_filter_pool(self):
        """Build the inline reader's one DuckFilter (own DuckDB connection), before the passes.

        Query prep and the self-checks then never fall inside a timed pass. The
        reader checks it out per file (``_read``)."""
        if self.filter_job is None or self._flt_pool is not None:
            return
        import queue
        with self._flt_lock:  # a pass without start(): several threads get here
            if self._flt_pool is not None:
                return
            pool = queue.SimpleQueue()
            t = now()
            pool.put(self.filter_job.build())
            self._flt_setup = now() - t
            self._flt_pool = pool

    _flt_setup = None

    @property
    def filter_setup_s(self):
        """Wall seconds the readers spent building their DuckFilter engines, at start-up.

        Covers query-side prep and, once per process, the Unicode self-checks,
        all outside every timed pass. Process readers build in parallel, so
        this is the slowest one. None: no filter, or not built yet."""
        if self._procs is not None:
            got = [v for v in self._procs.filter_setup if v is not None]
            return max(got) if got else None
        return self._flt_setup

    def close(self):
        """Stop the reader processes and unlink the ring (no-op for the inline reader)."""
        if self._procs is not None:
            self._procs.close()
            self._procs = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def reader_pa_threads_effective(self):
        """(cpu, io) Arrow pool sizes the reader processes report, each a list
        by reader (``pool_split_str`` makes the CSV form); (None, None) before
        they started, or for the inline reader."""
        if self._procs is None or any(c is None for c, _ in self._procs.pa_threads):
            return None, None
        cpu, io = zip(*self._procs.pa_threads)
        return list(cpu), list(io)

    @property
    def reader_split(self):
        """True when process readers take turns at the downloads, to overlap filtering or the
        end of a file with downloads (``reader_layout``)."""
        return self.reader == "process" and self.readers > self.downloads

    @property
    def rust_fetch_overlap(self):
        """Resolve effective filter-column overlap from NOVA_BF_RUST_FETCH_OVERLAP
        (auto follows resolved read-ahead). Enabled only for native dense reads
        with auxiliary filter columns, matching nova-bf's behavior."""
        return (self.read_mode_effective == "native" and self.codec is None
                and self.filter_job is not None and bool(list(self.filter_job.fields))
                and native_overlap_for(self.read_ahead))

    def client_decode(self):
        """The rust_fetch Client decode settings a reader process gets
        (``reader_decode_threads`` / ``reader_decode_settings``, as ``_ProcReaders.start``
        works them out; every process gets the same), or None for the inline reader
        (rust_fetch's own defaults)."""
        if self.reader != "process":
            return None
        file_bytes = reader_file_bytes(self.read_footers().values())
        s = dict(reader_client_settings(self.readers, file_bytes=file_bytes,
                                        downloads=self.downloads)[0])
        s.pop("threads", None)
        return s

    def client_threads(self):
        """The tokio threads the reader processes' rust_fetch Clients run with: (total, one
        entry per process: ``reader_tokio_threads``), or (None, None) for the inline reader
        (rust_fetch's defaults)."""
        if self.reader != "process":
            return None, None
        per = reader_tokio_threads(self.readers, self.downloads)
        return sum(per), per

    def decode_threads(self):
        """The rust_fetch decode threads the reader processes run with: (total, one entry
        per process), or (None, None) for the inline reader (rust_fetch's defaults)."""
        if self.reader != "process":
            return None, None
        per = reader_decode_threads(self.readers)
        return sum(per), per

    @property
    def shm_prefix(self):
        """Name prefix of this source's shared-memory segments, or None."""
        return self._procs.prefix if self._procs is not None else None

    @property
    def ring(self):
        """The shared-memory ring (process readers, once started) or None."""
        return self._procs.ring if self._procs is not None else None

    def _rows(self, x):
        return x.shape[0] if self.codec is None else self.codec.rows(x)

    def _read(self, ref):
        """Inline read of one file (plus filter / compaction); returns ``(x, rec)``."""
        rec = {}
        fn = self.read_fn or read_file  # looked up per call (tests patch it)
        kw = {}
        if self.filter_job is not None:
            kw.update(extra_columns=self.filter_job.fields, extra={})
        x = fn(self.fs, ref.path, self.column, self.dtype, self.stats,
               ref.size, self.read_mode_effective, self.range_concurrency,
               self.range_bytes, self.footers, rec=rec, **kw)
        if self.filter_job is not None:
            from bench.data.filters import reader as filtered
            self._build_filter_pool()  # no-op after start(); else built once, here
            table = kw["extra"].pop("table")
            if table.num_rows != self._rows(x):
                raise RuntimeError(f"{ref.path}: {table.num_rows} filter rows vs "
                                   f"{self._rows(x)} vectors")
            flt = self._flt_pool.get()
            try:
                rec["filter_start"] = now()
                masks, info = filtered.evaluate(flt, table, self.stats, rec)
            finally:
                self._flt_pool.put(flt)
            rec["filter_publish"] = 0.0
            if self.filter_compact is not None:
                # in place in this read's own array (a fresh copy if read-only)
                x, masks, info, rec["compact"] = filtered.compact_block(
                    self.filter_compact, x, masks, info, self.stats, rec)
            # after compaction, as the process readers stamp it: the trace's
            # filter window is eval + compaction
            rec["filter_end"] = now()
            filtered.finish_timing(self.stats, rec)
            rec["filter_block"] = filtered.block_from(info, masks)
        return x, rec

    def __iter__(self):
        self.stats = Stages()
        if self.reader == "process":
            return self._iter_processes()
        return self._iter_inline()

    def stream(self, n_files=None, pollable=False):
        """One pass like ``iter()``, over the first ``n_files`` files only.

        ``n_files`` None / 0 = all (used for --warmup-files). With ``pollable``
        the iterator also has ``poll()`` (``_Pollable``: the next block if
        already read, ``NOT_READY`` if not, never blocking); reader processes
        only, used for --h2d-overlap."""
        self.stats = Stages()
        files = self.files[:n_files] if n_files else self.files
        if not pollable:
            return self._iter_processes(files) if self.reader == "process" \
                else self._iter_inline(files)
        if self.reader != "process":
            raise ValueError("a pollable stream needs reader processes")
        return _Pollable(lambda ctl: self._iter_processes(files, ctl))

    def _iter_inline(self, files=None):
        files = self.files if files is None else files
        offset = 0
        for ref in files:
            x, rec = self._read(ref)
            comp = rec.pop("compact", None)
            n = self._rows(x) if comp is None else comp.n_rows  # the file's rows
            out = [Block(offset, x, ref.path, rec, rec.pop("filter_block", None), comp)]
            del comp
            del x  # the consumer's block only: see _iter_processes
            yield out.pop()
            offset += n

    def _iter_processes(self, files=None, ctl=None):
        files = self.files if files is None else files
        if self._procs is None:
            self.start()  # never started: the first pass brings the readers up
        procs, ring = self._procs, self._procs.ring
        # a reader that died between passes, or readers an abort stopped, are
        # not respawned here inside the timed pass (ReaderDied); start()
        # respawns them, untimed
        procs.check_ready()
        t_pass = now()
        offset = 0
        todo = enumerate(files)  # a prefix of self.files: tid = index in both
        inflight = deque()   # (tid, ref, slot) in file order, at most `window`
        results = {}

        def add(item):
            # take a free ring slot for the block and put the task on the shared
            # task pipe right away, so the first free reader starts it
            tid, ref = item
            inflight.append((tid, ref, ring.take()))
            procs.submit(tid, ref.path, inflight[-1][2])

        try:
            for item in todo:
                add(item)
                if len(inflight) == self.window:
                    break
            while inflight:
                tid, ref, slot = inflight[0]
                while tid not in results:
                    if ctl is not None and ctl.nonblock:
                        # _Pollable.poll(): look, never wait; NOT_READY hands
                        # control back with nothing consumed (the next call,
                        # poll or next, resumes right here)
                        procs.collect(results, 0)
                        if tid not in results:
                            yield NOT_READY
                            continue
                    else:
                        procs.collect(results)
                msg = results.pop(tid)
                inflight.popleft()
                if msg[0] == "err":
                    ring.put(slot)
                    raise msg[2] from _RemoteTraceback(msg[3])
                _, _, shape, dtype, wstats, rec, footer = msg
                waited = rec.pop("permit_wait", None)
                if waited is not None:
                    # the split: the reader's wait for its download permit, the part
                    # inside this pass (a wait that began earlier was idle time)
                    self.stats.add("reader_permit_wait",
                                   max(0.0, waited[1] - max(waited[0], t_pass)))
                t0 = now()
                # the slot is the array's now, free again once it is dropped
                fblock = comp = None
                info = rec.pop("filter_info", None)
                if info is not None:
                    from bench.data.filters import reader as filtered
                    # one base over the slot: the vectors (compacted by the
                    # reader under gather / union), the masks unless they
                    # overflowed into the reply, the compaction's keep rows
                    parts = [(0, shape, np.dtype(dtype))]
                    inline = info.pop("masks_inline", None)
                    if inline is None:
                        parts.append((self._mask_layout[0], (info["m"], info["nb"]), np.uint8))
                    cinfo = info.pop("compact", None)
                    if cinfo is not None:
                        parts.append((self._keep_layout[0], (cinfo[1],), np.int64))
                    got = ring.view_parts(slot, parts)
                    x = got[0]
                    fblock = filtered.block_from(info, inline if inline is not None else got[1])
                    if cinfo is not None:
                        comp = filtered.Compacted(cinfo[0], got[-1], cinfo[2], cinfo[3])
                    del got, inline
                else:
                    x = ring.view(slot, shape, np.dtype(dtype))
                rec["handoff"] = now() - t0
                _merge_stats(self.stats, wstats)
                for key, col in (("publish", "publish"), ("handoff", "handoff"),
                                 ("cpu_user", "worker_cpu_user"),
                                 ("cpu_sys", "worker_cpu_sys")):
                    self.stats.add(col, rec[key])
                if footer is not None:
                    self.footers[ref.path] = footer
                # submit only now that the head is read: `window` files in
                # flight at most, the head included
                nxt = next(todo, None)
                if nxt is not None:
                    add(nxt)
                n = self._rows(x) if comp is None else comp.n_rows  # the file's rows
                # yield a Block this frame holds no reference to, so the consumer's
                # ``del`` frees the slot in its own loop, not in the next ``next()``
                out = [Block(offset, x, ref.path, rec, fblock, comp)]
                del x, fblock, comp
                yield out.pop()
                offset += n
        except BaseException:
            # consumer-side error / close (GeneratorExit), a failed read, a dead
            # reader, Ctrl-C: don't wait for in-flight reads; kill all readers
            # (any may hold a queued task) and give the unconsumed tasks'
            # slots back
            try:
                procs.abort()
            finally:
                # give slots back even if the abort itself is interrupted
                # (Ctrl-C): any reader it left alive is killed by the next
                # start() / close() (abort is re-entrant) before a slot can be
                # handed out again
                for _, _, slot in inflight:
                    ring.put(slot)
            raise


class _NotReady:
    """Type of the NOT_READY sentinel."""

    def __repr__(self):
        return "NOT_READY"


# _Pollable.poll(): the next block has not been read yet
NOT_READY = _NotReady()


class _Pollable:
    """A pass over a ParquetSource (``stream(pollable=True)``) that can also be polled.

    ``poll()`` returns the next block if its reader has already replied (handed
    over exactly as ``next()`` would: the view, ``handoff``, the next task
    submitted), ``NOT_READY`` if not, and None at the end; it never blocks.
    ``next()`` blocks as usual. ``close()`` aborts like closing the generator.
    --h2d-overlap polls for block i+1 right before launching search i."""

    def __init__(self, make):
        self._ctl = types.SimpleNamespace(nonblock=False)
        self._gen = make(self._ctl)
        self._done = False

    def __iter__(self):
        return self

    def __next__(self):
        if self._done:
            raise StopIteration
        self._ctl.nonblock = False
        try:
            x = next(self._gen)
        except StopIteration:
            self._done = True
            raise
        assert x is not NOT_READY
        return x

    def poll(self):
        """The next block if already read, ``NOT_READY`` if not, None at the end."""
        if self._done:
            return None
        self._ctl.nonblock = True
        try:
            return next(self._gen)
        except StopIteration:
            self._done = True
            return None
        finally:
            self._ctl.nonblock = False

    def close(self):
        self._gen.close()


def rss_bytes(field="VmRSS", path="/proc/self/status"):
    """This process's ``VmRSS`` (or ``VmHWM``, its high-water mark) in bytes;
    None where /proc is missing."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


class InMemorySource:
    """The corpus decoded into host RAM, untimed: the ``--verify`` oracle's reload.

    ``load`` decodes with ``arrow``, independent of the native timed reads. Each file
    goes straight into its own page-aligned array in record batches, and Arrow's pool
    returns freed memory after every file, so the loaded corpus costs about 1x its
    blocks instead of growing with each read's transient."""

    def __init__(self, blocks):
        self.blocks = blocks
        self.stats = Stages()

    @classmethod
    def load(cls, uri, column="embedding", dtype=None, read_mode=ARROW, fs=None, files=None,
             batch_bytes=PRELOAD_BATCH_BYTES, codec=None):
        """Read every file (arrow by default) into a list of Blocks with running row offsets."""
        if fs is None or files is None:
            fs, files = list_parquet(uri)
        mode, _ = resolve_read_mode(fs, files[0], column, read_mode)
        blocks, offset = [], 0
        pool = pa.default_memory_pool()
        pool.release_unused()  # before a reload
        for ref in files:
            x = read_file(fs, ref.path, column, dtype, None, ref.size, mode,
                          batch_bytes=batch_bytes, codec=codec)
            blocks.append(Block(offset, x, ref.path))
            offset += x.shape[0] if codec is None else codec.rows(x)
            pool.release_unused()  # this file's transient, before the next one's
        return cls(blocks)

    # iterable of preloaded blocks for run_pass (used by CPU tests)
    def __iter__(self):
        return iter(self.blocks)

    def stream(self, n_files=None, pollable=False):
        """``iter()`` over the first ``n_files`` blocks (None / 0 = all); never
        pollable."""
        if pollable:
            raise ValueError("a pollable stream needs a ParquetSource with reader processes")
        return iter(self.blocks[:n_files] if n_files else self.blocks)
