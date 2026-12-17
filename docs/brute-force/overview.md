# Brute Force

`nova bf` computes exact top-*k* nearest neighbors for evaluating approximate vector search (e.g., recall@k). Distributed runs scan disjoint corpus shards and merge their partial top-*k* results.

![nova bf pipeline: read corpus batches, score on GPU, prune, and merge](../fig/nova_bf_general.png){ .center width="600" }

## Configuration

```yaml
corpus:
  path: s3://my-bucket/dataset/model
  dense_column: dense_embedding

queries:
  path: s3://my-bucket/dataset/model/queries.parquet
  dense_column: dense_embedding
  payload_fields: [text]

output:
  path: s3://my-bucket/dataset/model/eval

params:
  io_workers: 16

searches:
  - name: dense_all
    vector_type: dense
    metric: cosine
    k: 1000
```

Each `searches` entry defines an independent search. Compatible searches share corpus reads and computation. Configuration values support `${VAR}` and `${VAR:-default}` environment variable expansion.

### S3 access

S3 paths use the standard AWS credential chain by default. The `corpus`, `queries`, and `output` sections can independently override credentials through an optional `s3:` block.

```yaml
corpus:
  path: s3://public-bucket/corpus/?region=us-east-1
  s3:
    anonymous: true

output:
  path: s3://my-bucket/eval/
  s3:
    access_key_id: ${OUT_AWS_ACCESS_KEY_ID}
    secret_access_key: ${OUT_AWS_SECRET_ACCESS_KEY}
    session_token: ${OUT_AWS_SESSION_TOKEN}
```

Use either anonymous access or explicit credentials, not both. The session token is optional. Credentials should be passed through environment variables rather than stored in configuration files.

Environment variables are expanded before YAML parsing, including those in comments. Quote variables containing values that YAML may interpret as non-string types.

## Vector Types

| Type | Representation | Metrics |
| --- | --- | --- |
| `dense` | Dense vectors | Cosine, dot product, Euclidean |
| `sparse` | Index/value pairs | Cosine, dot product |
| `multivector` | Sequences of token vectors | ColBERT-style MaxSim |

## Filters

Filters restrict eligible corpus rows using Qdrant-style `must` (AND), `should` (OR), and `must_not` conditions.

```yaml
filter:
  must:
    - field: language
      match: eng
  should:
    - field: source
      match: [wiki, news]
  must_not:
    - field: cost
      range: {gte: 10}
```

Conditions cannot be nested. Each condition uses one filter type, and null values never match.

### Exact matches

`match` accepts a scalar or a list of alternatives.

```yaml
- field: language
  match: eng
- field: category_id
  match: [3, 7, 12]
```

### Ranges

`range` supports any combination of `gt`, `gte`, `lt`, and `lte`.

```yaml
- field: cost
  range: {gte: 1, lt: 10}
```

Range bounds are represented as FP64 values. Use exact matches for integer identifiers that exceed FP64's exact integer range (2^53).

Date fields must be declared under `corpus.date_fields`.

```yaml
corpus:
  date_fields:
    published_at: rfc3339
    crawl_day: "%Y%m%d"
    ingested_at: epoch_s

filter:
  must:
    - field: published_at
      range: {gte: "2013-01-01T00:00:00Z"}
```

### Text matches

`match_text` requires every word in the specified phrase to appear, in any order. Tokenization follows Qdrant 1.18.2's lowercase word tokenizer without stemming or stopword removal.

```yaml
- field: text
  match_text: chronic fatigue syndrome
```

### Per-query filters

Per-query conditions obtain filter values from query columns.

```yaml
filter:
  must:
    - field: tenant_id
      match_from_query: tenant_id
    - field: cost
      range_from_query: {lt: max_budget}
    - field: title
      match_text_from_query: search_phrase
```

Static and per-query conditions can be combined. Use separate conditions for literal and query-derived range bounds.

Corpus and query fields must have compatible types. Declare per-query date fields under `queries.date_fields`.

Per-query conditions are combined on the GPU. Text tokenization is performed on the CPU, with masks transferred to the GPU for combination. Large text-filter masks fall back to CPU combination when necessary.

## Running

### Single GPU

```bash
nova bf compute my_eval.yaml
```

### Distributed

```bash
nova bf compute my_eval.yaml --num-jobs 8 --job-rank $RANK
nova bf merge my_eval.yaml
```

`nova dist bf` can provision and execute distributed workers automatically.

Use `--max-files N` to test a configuration against a corpus subset. These results do not represent full-corpus ground truth.

### Kernel precompilation

To compile GPU kernels before running a search:

```bash
nova bf precompile my_eval.yaml
```

This populates Triton's kernel cache without scanning the corpus. A CUDA device is required.

## Output

Each search produces a Parquet file:

```text
{output.path}/bf_<queries-stem>_<name>_k<K>.parquet
```

| Column | Description |
| --- | --- |
| `query_id` | Query identifier |
| `hit_ids` | Ranked corpus IDs |
| `hit_scores` | Corresponding scores |

A manifest records the resolved configuration, hardware, code version, execution timings, and optimization statistics.

Kernel compilation and setup time are reported separately from scan and search time.

### IDs and ties

Corpus IDs must match those used when loading the vector database. By default, IDs are derived deterministically from file paths and row numbers. Alternatively, specify `corpus.id_column`.

Exact-score ties are resolved using corpus order (`ordinal`, default) or `corpus.id_column`.

## Input Validation

nova-bf validates inputs before or during execution to prevent invalid ground truth.

Unsupported inputs include:

- Non-finite vector values (`NaN` or infinity).
- Sparse vectors with mismatched index and value lengths.
- Missing filter columns or incompatible filter field types.
- List-valued corpus filter fields.
- Empty static match lists (`match: []`).

Errors identify the affected search, file, column, or rows where applicable.

## Performance and Tuning

nova-bf overlaps corpus downloads, CPU decoding, and GPU scoring. For efficient GPU search, corpus I/O often becomes the primary bottleneck.

### I/O

| Parameter | Default | Description |
| --- | --- | --- |
| `io_workers` | | Files processed concurrently. |
| `io_thread_count` | | PyArrow S3 fetch concurrency. |
| `io_ranged_get` | | Parallel range downloads for the PyArrow path. |
| `cpu_thread_count` | | CPU decoding and filtering threads. |
| `rust_fetch_dense` | `true` | Native dense decoding. |
| `rust_fetch_sparse` | `true` | Native sparse decoding. |
| `rust_fetch_multivector` | `true` | Native multivector decoding. |
| `rust_fetch_columns` | `true` | Native downloads of other columns. |
| `rust_fetch_concurrency` | `128` | Concurrent ranged reads. |
| `rust_fetch_part_mib` | `16` | Ranged read size in MiB. |
| `rust_fetch_chunks` | `8` | Concurrent column chunks per file. |
| `rust_fetch_staging_mib` | `auto` | Retained staging memory in MiB. |
| `rust_fetch_threads` | `auto` | Native reader runtime threads. |

The native Rust reader downloads and decodes supported vector columns directly into output buffers. Unsupported layouts fall back to PyArrow.

Increasing I/O concurrency can improve throughput but increases host memory usage. Setting `rust_fetch_staging_mib` to `0` disables staging-buffer retention.

### GPU batching

| Parameter | Default | Description |
| --- | --- | --- |
| `dense_batch_size` | `8192` | Dense corpus rows scored per slice. |
| `sparse_batch_size` | `8192` | Sparse corpus rows scored per slice. |
| `multivector_budget_mib` | `8192` | MaxSim score-block memory budget in MiB. |

Dense and sparse batch sizes above 8192 bypass the optimized Triton top-*k* selection kernel.

The multivector budget determines query and document tile sizes automatically based on token counts. It limits scoring scratch space, not total GPU memory usage.

### Sparse scoring

`sparse_kernel` controls sparse scoring:

- `auto` (default): use the Triton posting-list kernel when supported, with automatic fallback.
- `posting`: require the posting-list kernel.
- `cusparse`: use the cuSPARSE scoring path.

The posting-list kernel scores directly from per-token document lists. Under `auto`, kernel failures or failed correctness checks trigger fallback to cuSPARSE.

Different accumulation orders can produce small FP32 rounding differences and reorder near-tied candidates.

### Kernel precompilation

GPU kernels are compiled before the corpus scan to avoid compilation overhead during search.

| Environment variable | Description |
| --- | --- |
| `NOVA_BF_PRECOMPILE` | `full` (default) or `off`. |
| `NOVA_BF_PRECOMPILE_WORKERS` | Compilation threads (default 8). |
| `NOVA_BF_STRICT_NO_COMPILE` | Fail if a kernel must be compiled during the scan, when compilation monitoring is supported. |

Compilation time and any additional kernel builds during the scan are recorded in the manifest.

### Two-pass pruning

`two_pass` safely prunes candidates that cannot enter the top-*k*, reducing full-precision scoring work. Compatible searches share scoring passes.

`two_pass_rescore` selects the full-precision rescoring strategy:

| Mode | Description |
| --- | --- |
| `tiles` (default) | Rescore only potentially competitive query–corpus tiles. |
| `slice` | Rescore remaining queries against the full corpus slice. |
| `slice-padded` | Pad rescoring to preserve bitwise agreement with one-pass scoring. |

The `tiles` and `slice` modes preserve pruning correctness but may produce small FP32 rounding differences due to changes in accumulation order. Use `slice-padded` when bitwise agreement with one-pass scoring is required.

`slice-padded` engages only for groups containing at least 8192 query rows. Smaller groups use one-pass scoring.

`pipeline_pass_one` (default `true`) overlaps first-pass scoring of the next dense slice with host-side processing of the current slice, at the cost of additional GPU memory.

### Distributed threshold exchange

`threshold_exchange` (default `true`) shares running score thresholds between workers to improve pruning during distributed search.

| Parameter | Default | Description |
| --- | --- | --- |
| `threshold_exchange` | `true` | Enable distributed threshold sharing. |
| `threshold_exchange_refresh_s` | `5` | Peer update interval in seconds. |
| `threshold_exchange_fetch_concurrency` | `8` | Concurrent peer threshold downloads. |
| `trim_partials` | `true` | Remove local candidates below the global threshold before writing partial results. |

Workers require a shared output path. Threshold exchange is automatically disabled for single-worker runs.

Missing peer updates reduce pruning effectiveness but do not affect correctness. During merging, the applied thresholds are verified against the final results.

Partial-result trimming reduces distributed merge I/O by omitting candidates that cannot enter the global top-*k*.

When retrying a failed rank, use the original GPU, batching, and precision settings. If threshold verification fails, rerun the affected ranks with `threshold_exchange: false`.

### Precision

`allow_tf32` enables faster matrix multiplication at reduced precision. Keep it disabled when generating FP32 ground truth.