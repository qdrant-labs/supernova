"""Native, GIL-free S3 / local range downloader that writes into caller buffers,
plus a dense-vector parquet fast path (`Client.dense_plan` / `read_dense`), a
sparse-vector one (`Client.sparse_plan` / `read_sparse`, which fetch the column's
chunks and decode them; `sparse_plan` / `decode_sparse` decode a file image already
in memory) and a multivector one (`Client.multivector_plan` / `read_multivector`;
`multivector_plan` / `decode_multivector` for an image)."""

from ._rust_fetch import (Client, CorruptParquet, DensePlan, InvalidData, Landed,
                          MultiVectorPlan, NonFiniteValues, SparsePlan, UnsupportedLayout,
                          __version__,
                          chunk_spans, decode_multivector_into, decode_sparse_into,
                          multivector_plan, point_ids_into, remap_sparse_count, remap_sparse_into,
                          sparse_plan)

__all__ = ["Client", "CorruptParquet", "DensePlan", "InvalidData", "Landed",
           "MultiVectorPlan", "NonFiniteValues", "SparsePlan", "UnsupportedLayout", "__version__", "chunk_spans",
           "decode_multivector", "decode_multivector_into", "decode_sparse",
           "decode_sparse_into", "multivector_plan", "multivector_plan_from_image",
           "point_ids_into", "read_dense", "read_multivector", "read_sparse", "remap_sparse_count",
           "remap_sparse_into",
           "sparse_plan",
           "sparse_plan_from_image"]


def _footer_of_image(image):
    """(raw thrift footer bytes, file size) of a file image."""
    mv = memoryview(image).cast("B")
    size = len(mv)
    if size < 12 or bytes(mv[size - 4:]) != b"PAR1":
        raise CorruptParquet("missing PAR1 footer magic")
    flen = int.from_bytes(bytes(mv[size - 8:size - 4]), "little")
    if flen + 12 > size:
        raise CorruptParquet(f"footer length {flen} exceeds file size {size}")
    return bytes(mv[size - 8 - flen:size - 8]), size


def sparse_plan_from_image(image, column, use_histograms=True):
    """`sparse_plan` for a file image (bytes-like / uint8 array holding at least the footer)."""
    footer, size = _footer_of_image(image)
    return sparse_plan(footer, column, size, use_histograms)


def multivector_plan_from_image(image, column):
    """`multivector_plan` for a file image (bytes-like / uint8 array holding at least the
    footer)."""
    footer, size = _footer_of_image(image)
    return multivector_plan(footer, column, size)


def _mv_arrays(plan, widen):
    import numpy as np

    vdt = np.dtype("float32" if widen else plan.value_dtype)
    return np.empty(plan.n_rows + 1, dtype=np.int64), np.empty(plan.value_bound, dtype=vdt)


def _mv_result(offsets, values, n_tok, dim):
    import numpy as np

    flat = values[:n_tok * dim].reshape(n_tok, dim) if n_tok else \
        np.zeros((0, 0), dtype=values.dtype)
    return offsets, flat


def decode_multivector(image, column, threads=0, widen=False, plan=None):
    """Decode multivector column `column` of a parquet file image into new arrays.

    Returns `(offsets, tokens, null_docs, empty_docs)`: offsets int64 (n_rows + 1,
    document starts in tokens), tokens `(n_tok, dim)` of the stored dtype (float32 with
    `widen`), a view of a `value_bound`-sized array; `(0, 0)` without tokens."""
    import numpy as np

    if plan is None:
        plan = multivector_plan_from_image(image, column)
    offsets, values = _mv_arrays(plan, widen)
    n_tok, dim, null_docs, empty_docs = decode_multivector_into(
        plan, image, offsets, values.view(np.uint8), widen, threads)
    return (*_mv_result(offsets, values, n_tok, dim), null_docs, empty_docs)


def read_multivector(client, url, column, size=None, chunks_in_flight=8, widen=False,
                     plan=None):
    """Fetch and decode multivector column `column` of parquet `url` into new arrays,
    fetching only that column's bytes (`Client.multivector_plan` +
    `Client.read_multivector_into`).

    Returns what `decode_multivector` returns. `plan`: one already made by
    `client.multivector_plan(url, column)` (then `size` is not used). Raises
    UnsupportedLayout when the column is not a layout the native decoder reproduces
    exactly -- the caller should fall back to pyarrow."""
    import numpy as np

    if plan is None:
        plan = client.multivector_plan(url, column, size)
    offsets, values = _mv_arrays(plan, widen)
    n_tok, dim, null_docs, empty_docs = client.read_multivector_into(
        plan, offsets, values.view(np.uint8), chunks_in_flight, widen)
    return (*_mv_result(offsets, values, n_tok, dim), null_docs, empty_docs)


def _csr_arrays(plan, indptr_dtype):
    """New (indptr, indices, values) arrays sized for `plan`: indices in their stored
    32-bit dtype (int32 for narrower stored types), values float32 / float16 as stored."""
    import numpy as np

    cap = plan.capacity
    indptr = np.empty(plan.n_rows + 1, dtype=indptr_dtype)
    idt = np.dtype(plan.index_dtype if plan.index_dtype in ("int32", "uint32") else "int32")
    return indptr, np.empty(cap, dtype=idt), np.empty(cap, dtype=plan.value_dtype)


def decode_sparse(image, column, threads=0, indptr_dtype="int64", plan=None):
    """Decode sparse column `column` of a parquet file image into new CSR arrays.

    Returns `(indptr, indices, values, n_cols, null_rows, null_lists)`: indptr of
    `indptr_dtype` (n_rows + 1), indices viewed as their stored 32-bit dtype
    (int32 for narrower stored types), values float32 / float16 as stored, both
    exactly nnz long (views of capacity-sized arrays)."""
    import numpy as np

    if plan is None:
        plan = sparse_plan_from_image(image, column)
    indptr, indices, values = _csr_arrays(plan, indptr_dtype)
    nnz, n_cols, null_rows, null_lists = decode_sparse_into(
        plan, image, indptr, indices.view(np.uint8), values.view(np.uint8), threads)
    return indptr, indices[:nnz], values[:nnz], n_cols, null_rows, null_lists


def read_sparse(client, url, column, size=None, chunks_in_flight=8, indptr_dtype="int64",
                plan=None):
    """Fetch and decode sparse column `column` of parquet `url` into new CSR arrays,
    fetching only that column's bytes (`Client.sparse_plan` + `Client.read_sparse_into`).

    Returns what `decode_sparse` returns. `plan`: one already made by
    `client.sparse_plan(url, column)` (then `size` is not used). Raises
    UnsupportedLayout when the column is not a layout the native decoder reproduces
    exactly -- the caller should fall back to pyarrow."""
    import numpy as np

    if plan is None:
        plan = client.sparse_plan(url, column, size)
    indptr, indices, values = _csr_arrays(plan, indptr_dtype)
    nnz, n_cols, null_rows, null_lists = client.read_sparse_into(
        plan, indptr, indices.view(np.uint8), values.view(np.uint8), chunks_in_flight)
    return indptr, indices[:nnz], values[:nnz], n_cols, null_rows, null_lists


def read_dense(client, url, column, size=None, chunks_in_flight=8, out=None,
               check_finite=False):
    """Decode top-level list column `column` of parquet `url` into a row-major
    `(n_rows, dim)` numpy array of its STORED dtype (float32 or float16, copied
    bit-for-bit), fetching only that column's bytes.

    `out`: optional preallocated C-contiguous array of the right shape and
    dtype to decode into (e.g. a pinned buffer); a new one is allocated if
    None. Raises UnsupportedLayout when the column is not a layout the native
    decoder reproduces exactly -- the caller should fall back to pyarrow.
    `check_finite`: raise NonFiniteValues if any decoded value is NaN/inf.
    """
    import numpy as np

    plan = client.dense_plan(url, column, size)
    if plan.n_rows == 0:
        return np.zeros((0, 0), dtype=np.float32)  # as pyarrow-based dense_to_2d
    shape, dtype = (plan.n_rows, plan.dim), np.dtype(plan.dtype)
    if out is None:
        out = np.empty(shape, dtype=dtype)
    elif out.shape != shape or out.dtype != dtype or not out.flags.c_contiguous:
        raise ValueError(f"out must be C-contiguous {dtype} {shape}, got {out.dtype} {out.shape}")
    if plan.nbytes:
        client.read_dense_into(plan, out.reshape(-1).view(np.uint8), chunks_in_flight,
                               check_finite=check_finite)
    return out
