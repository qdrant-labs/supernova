# Shared-search ablation

Measures the performance benefit of executing multiple searches in a single corpus pass rather than separate passes through nova-bf.

## Experiments

| Configuration | Searches | Queries |
|---|---|---:|
| `configs/dense_100k.yaml` | Dense cosine | 100,000 |
| `configs/sparse_10k.yaml` | Sparse dot product | 10,000 |
| `configs/filtered_10k.yaml` | Per-query text and structured filters | 5,000 each |
| `configs/shared_all.yaml` | All four searches | 110,000 unique queries |

All searches use k=1000 and the same FineWeb-100M corpus (101 files).

The comparison is three separate corpus passes (dense, sparse, and filtered) versus one shared pass. Both filtered searches already share a pass in `filtered_10k`.

All configurations use identical corpus, query, and parameter settings. The driver verifies that each search is defined identically across configurations.

## Experimental protocol

- One GPU (NVIDIA A10G).
- Untimed two-file runs before the first round to compile and cache kernels.
- Each measured run uses a fresh process, an untimed one-file warmup, and a timed corpus scan.
- Timing uses LegClock, excluding output writes, and is cross-checked against nova-bf's internal search timer.

All configurations use the same I/O settings:

| Setting | Value |
|---|---:|
| Files in flight | 4 |
| Concurrent ranged GETs | 512 |
| GET size | 16 MiB |
| Read-ahead | On |

Other parameters follow the paper's benchmark configurations, with common values selected where configurations differ. Dense search settings follow the Pes2o-VE experiments.

## Validation

The driver validates each run using the benchmark timing checks and nova-bf's compute manifest. A run is rejected if:

- Timing records are missing, invalid, or inconsistent.
- The expected number of corpus files is not processed.
- Required native text scanning is not used.
- The run fails, times out, or produces an unreadable manifest.

PyArrow decoding fallbacks are recorded but do not invalidate a run. Rejected runs are excluded from reported medians.

## Running the experiments

Run from the staged repository on a node with the paper environment and native text scanner (`nova_textscan`) installed.

```bash
. env/activate.sh

export BENCH_READ=<fineweb-corpus-url>
export BENCH_WRITE=<output-url>
```

The full `ms_marco_shared_queries_fp32.parquet` file is required, containing both dense and sparse embeddings. Valid AWS credentials are required when using S3.

Validate configurations and commands:

```bash
python experiments/ablation/shared_search/run_ablation.py --dry-run
```

Run the full ablation:

```bash
bash env/paper_run.sh --run-dir ~/res/shared_ablation_env -- \
    python experiments/ablation/shared_search/run_ablation.py
```

### Useful options

| Option | Description |
|---|---|
| `--rounds N` | Number of measured rounds (default: 3). |
| `--configs ...` | Select configurations. |
| `--smoke` | Run only the shared configuration (8 files by default). |
| `--max-files N` | Limit corpus files. |
| `--warmup-round-files 0` | Disable pre-round warmups. |
| `--timeout S` | Override per-run time limits (0 = unlimited). |
| `--queries PATH` | Shared queries file. |
| `--io-workers` | Files in flight. |
| `--gets` | Concurrent ranged GETs. |
| `--part-mib` | Ranged read size. |
| `--read-ahead` | Read-ahead setting. |

## Results

Run directories are saved under `~/res/novabf_shared_ablation_<UTC>/` and contain configurations, logs, timing records, validation results, and scoring counters.

Generate a summary with:

```bash
python experiments/ablation/shared_search/summarize.py \
    ~/res/novabf_shared_ablation_<UTC>
```

The summary reports:

- Per-round and median search and end-to-end runtimes.
- Shared-search speedup (sum of separate medians / shared median).
- Scoring paths and pruning counters.
- Rejected runs and their reasons.
- Shared versus separate top-k IDs and score comparisons.

Use `--reverify` to repeat validation before summarizing.

## Interpretation

Shared search reduces redundant corpus reads, decoding, and computation. It also allows filtered searches to share dense scoring operations with unfiltered searches, making them eligible for two-pass pruning.

The measured speedup therefore captures the combined benefits of shared execution, not just reduced I/O.

Different scoring paths and matrix sizes may produce small floating-point differences and reorder near-tied results. These differences are reported but do not automatically invalidate runs. Missing or empty outputs are treated as errors.