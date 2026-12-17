# rust_fetch

A Rust-based I/O extension for nova-bf, built with `pyo3`, `object_store`, and `tokio`. It provides high-throughput corpus loading and Parquet decoding.

## Features

- **Concurrent reads:** Reads from S3 or local storage directly into caller-provided buffers, with retries, timeouts, cancellation, and object version consistency.
- **Native decoding:** Decodes FP16 and FP32 dense, sparse (CSR), and multi-vector columns.
- **Pipelined execution:** Overlaps downloads and decoding, with independent concurrency limits.
- **Buffer reuse:** Retains staging buffers to reduce memory allocation overhead.
- **Automatic fallback:** Uses PyArrow when the extension is unavailable or a Parquet layout is unsupported.

## Configuration

Native loading is enabled by default. Settings are specified in the nova-bf configuration's `params` block and can be overridden by environment variables.

| Parameter | Environment variable | Default | Description |
|---|---|---|---|
| `rust_fetch_dense` | `NOVA_BF_RUST_FETCH_DENSE` | `true` | Native dense loading. |
| `rust_fetch_sparse` | `NOVA_BF_RUST_FETCH_SPARSE` | `true` | Native sparse loading. |
| `rust_fetch_multivector` | `NOVA_BF_RUST_FETCH_MULTIVECTOR` | `true` | Native multi-vector loading. |
| `rust_fetch_columns` | `NOVA_BF_RUST_FETCH_COLUMNS` | `true` | Native downloads for other columns, decoded by PyArrow. |
| `rust_fetch_overlap` | `NOVA_BF_RUST_FETCH_OVERLAP` | `auto` | Load other columns alongside dense vectors. Automatically enabled with read-ahead. |
| `rust_fetch_concurrency` | `NOVA_BF_RUST_FETCH_CONC` | `128` | Concurrent ranged reads per process. |
| `rust_fetch_part_mib` | `NOVA_BF_RUST_FETCH_PART_MIB` | `16` | Ranged read size (MiB). |
| `rust_fetch_chunks` | `NOVA_BF_RUST_FETCH_CHUNKS` | `8` | Concurrent column-chunk downloads per file. |
| `rust_fetch_decode_threads` | `NOVA_BF_RUST_FETCH_DECODE_THREADS` | `auto` | Concurrent column-chunk decodes per process. |
| `rust_fetch_backlog_mib` | `NOVA_BF_RUST_FETCH_BACKLOG_MIB` | `1024` | Maximum downloaded data waiting for decoding (MiB). |
| `rust_fetch_staging_mib` | `NOVA_BF_RUST_FETCH_STAGING_MIB` | `auto` | Retained staging memory (MiB). Zero disables retention. |
| `rust_fetch_threads` | `NOVA_BF_RUST_FETCH_THREADS` | `auto` | Tokio worker threads (default cap: 16). |

Staging memory and decoding parallelism are automatically sized based on available CPUs, concurrency settings, and column-chunk sizes.

Resolved settings and decoding statistics are recorded under `rust_fetch` in the nova-bf run record. `Client.fetch_stats()` and `Client.decode_stats()` expose download and decoding diagnostics.

Stalled requests are retried automatically. Optional slow-request retries (`slow_factor`) are disabled by default because restarting downloads can waste bandwidth on saturated connections.

## API

```python
import rust_fetch

c = rust_fetch.Client(region=None, concurrency=64, part_size=16 << 20)

# Object metadata
size, etag = c.head("s3://bucket/key")

# Read directly into a caller-provided buffer
c.read_ranges_into(
    "s3://bucket/key", buf, [(src_off, length, dst_off)], if_match=etag
)

# Dense vectors
out = rust_fetch.read_dense(
    c, "s3://bucket/data.parquet", "embedding"
)

# Dense decoding with finite-value validation
plan = c.dense_plan("s3://bucket/data.parquet", "embedding")
c.read_dense_into(plan, dest, 8, check_finite=True)

# Sparse vectors (CSR)
indptr, indices, values, n_cols, null_rows, null_lists = rust_fetch.read_sparse(
    c, "s3://bucket/data.parquet", "sparse_embedding"
)

# Multi-vector: document offsets and token matrix
offsets, tokens, null_docs, empty_docs = rust_fetch.read_multivector(
    c, "s3://bucket/data.parquet", "multivector_embedding", widen=True
)
```

```python
# Point ids (md5 of "file_key:row", as nova_bf.ids.make_point_id) for encoded
# hits file_index * max_rows + row, 36 bytes each, into a uint8 buffer
out = np.empty(len(enc) * 36, np.uint8)
rust_fetch.point_ids_into(keys, enc, max_rows, out)
```

The `read_*_into` methods also accept a `Landed` signal, which indicates when downloads are complete while decoding may still be running. nova-bf uses this to start downloading the next file.

## Compatibility and limitations

- Linux only.
- Sparse decoding supports signed and unsigned 8-, 16-, and 32-bit indices, returned as 32-bit integers.
- Multi-vector decoding supports nested lists of FP16 or FP32 values with consistent token dimensions, including null and empty documents.
- Callers must validate the Arrow schema before native decoding.
- Clients are thread-safe but cannot be shared across forked processes.
- Active reads must complete or be cancelled before interpreter shutdown.
- Transport timeouts cannot interrupt local filesystem reads.

Unsupported Parquet layouts fall back to PyArrow in nova-bf or raise `NativeRefused` in the benchmark harness when using `--read-mode native`.

PyArrow remains responsible for corpus listing, query loading, schema validation, result writing, merging, and fallback decoding. Native decoding is tested for byte-identical results against PyArrow.

## Build and test

`make bf` builds and installs the extension alongside nova-bf and requires Cargo. `make test` runs both test suites.

To build and test manually from the repository root:

```bash
uv pip install -e python/nova-bf/rust_io

cargo test --manifest-path python/nova-bf/rust_io/Cargo.toml --no-default-features

uv run --directory python/nova-bf --extra dev --with ./rust_io pytest -q rust_io/tests
```

S3 tests require `RUST_FETCH_TEST_S3_ENDPOINT` to point to a MinIO instance.

To detect stale or unfetched staging-buffer reads during testing:

```bash
maturin develop --release --features python,pool-poison
```

## Source layout

| Path | Description |
|---|---|
| `src/core.rs` | Downloads and staging-buffer management. |
| `src/dense.rs` | Dense decoding. |
| `src/sparse.rs` | Sparse CSR decoding. |
| `src/multivector.rs` | Multi-vector decoding. |
| `src/point_ids.rs` | Bulk point-id hashing for hits without an id column. |
| `src/python.rs` | Python bindings. |
| `tests/` | Correctness and compatibility tests. |