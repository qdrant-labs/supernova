# Pruning ablation

Measures the performance impact of nova-bf's pruning mechanisms. Each search modality runs with and without pruning, keeping all other settings identical.

## Experiments

| Modality | Corpus | Queries | Pruning parameter | On | Off |
|---|---|---:|---|---|---|
| Dense | FineWeb-100M | 100,000 | `two_pass` | `auto` | `off` |
| Sparse | FineWeb-100M | 10,000 | `sparse_block_skip` | `on` | `off` |
| Multi-vector | PubMed-MV (300k docs) | 10,000 | `multivector_prune` | `fp16` | `off` |

All searches use k=1000. Dense uses cosine similarity, sparse uses dot product, and multi-vector uses MaxSim.

The ON configurations match the corresponding shared-search ablation or paper configurations. The driver verifies that each OFF configuration differs only in its pruning parameter.

## Pruning mechanisms

- **Dense:** Uses an FP16 screening pass with certified error bounds to avoid unnecessary FP32 rescoring.
- **Sparse:** Uses block-max bounds to skip 64-document sub-blocks that cannot reach the running top-k.
- **Multi-vector:** Uses FP16 MaxSim upper bounds to eliminate query-document pairs before exact FP32 scoring.

Running-threshold optimizations in top-k selection remain enabled in all variants because they reduce selection work rather than scoring work.

Threshold exchange and filter-based file skipping are not applicable to these experiments.

## Experimental protocol

- One GPU (NVIDIA A10G).
- Untimed two-file runs before the first round to compile and cache kernels.
- Each measured run uses a fresh process, an untimed one-file warmup, and a timed corpus scan.
- Timing uses LegClock, excluding output writes, and is cross-checked against nova-bf's internal search timer.

Both variants of each modality use identical I/O settings, the same ones as that modality's
main paper experiment:

| Setting | Dense | Sparse | Multi-vector |
|---|---:|---:|---:|
| Files in flight | 4 | 8 | 4 |
| Concurrent ranged GETs | 512 | 512 | 512 |
| GET size | 16 MiB | 16 MiB | 16 MiB |
| Read-ahead | On | On | Off |
| Corpus files | 101 | 101 | 100 |
| Paper experiment | `experiments/dense/pes2o.yaml` | `experiments/sparse/fineweb.yaml` | `experiments/multivector/pubmed.yaml` |

Dense uses the config from the larger-file dense setting (Pes2o): FineWeb's files are of similar size, and Coyo's
many small files need far more files in flight. `--io-workers N` overrides the files in flight
for every modality.

## Validation

The driver validates each run using the benchmark timing checks and nova-bf's compute manifest. A run is rejected if:

- The configuration, timing, or processed file count is incorrect.
- Pruning occurs in an OFF run or never engages in an ON GPU run.
- Required GPU kernels fail or fall back to another implementation.
- Top-k selection optimizations are disabled or unrelated pruning mechanisms engage.
- The run fails, times out, or produces an unreadable manifest.

Normal adaptive pruning decisions are permitted. PyArrow decoding fallbacks are recorded but do not invalidate a run.

Rejected runs are excluded from reported medians.

## Running the experiments

Run from the staged repository on a node with the paper environment installed. The node must have access to both corpora, their query files, and the output location.

```bash
. env/activate.sh

export BENCH_READ=<fineweb-corpus-url>
export BENCH_READ_MV=<pubmed-mv-corpus-url>
export BENCH_WRITE=<output-url>
```

Use the full FineWeb queries file, including sparse embeddings, and the 10,000-query PubMed-MV file. Custom paths can be supplied through `--queries` and `--mv-queries`.


Validate configurations and commands without running:

```bash
python experiments/ablation/pruning/run_ablation.py --dry-run
```

Run dense and sparse:

```bash
bash env/paper_run.sh --run-dir ~/res/pruning_env -- \
    python experiments/ablation/pruning/run_ablation.py \
    --modalities dense sparse
```

Run multi-vector:

```bash
bash env/paper_run.sh --run-dir ~/res/pruning_env_mv -- \
    python experiments/ablation/pruning/run_ablation.py \
    --modalities mv
```

Run these as separate jobs when using temporary AWS credentials to avoid credential expiration.

### Sparse at 100,000 queries

At 10,000 queries the sparse scan is limited by S3 bandwidth, so block skip cannot shorten it. Scaling the queries makes scoring the bottleneck and shows what block skip saves. The 100,000 queries are the 10,000 sparse queries repeated 10 times with new ids (copy `r`'s `query_id` is the original + `r` × 1,000,000,000), so every copy of a query has the same top-k. It is a scaling experiment, not a benchmark of 100,000 distinct queries.

Write the queries file from the full FineWeb queries file, into the stage's `data/`:

```bash
python bench/prep/prep_queries_fineweb_sparse_100k.py \
    data/ms_marco_shared_queries_fp32.parquet data/ms_marco_sparse_100k_queries.parquet
```

Then run the sparse pair on it:

```bash
bash env/paper_run.sh --run-dir ~/res/pruning_env_sparse100k -- \
    python experiments/ablation/pruning/run_ablation.py \
    --modalities sparse --sparse-100k
```

`--sparse-100k` uses `data/ms_marco_sparse_100k_queries.parquet` (or `--queries PATH`), checks it holds exactly 100,000 `dense_sparse` rows, doubles the sparse runs' time limits, and names the run directory `novabf_pruning_ablation_sparse100k_<stamp>`. The configs are the same `sparse_on.yaml` / `sparse_off.yaml`. Expect each pass to spend several minutes after the scan writing 100,000 queries' results; that write is outside the timed search.

### Useful options

| Option | Description |
|---|---|
| `--modalities dense sparse mv` | Select search modalities. |
| `--rounds N` | Number of measured rounds (default: 3). |
| `--max-files N` | Limit FineWeb files. |
| `--mv-max-files N` | Limit PubMed-MV files (0 = all). |
| `--warmup-round-files 0` | Disable pre-round warmups. |
| `--timeout S` | Override per-run time limits (0 = unlimited). |
| `--queries PATH` | FineWeb queries file. |
| `--sparse-100k` | Sparse only: run on the 100,000-query file (see above). |
| `--mv-queries PATH` | PubMed-MV queries file. |
| `--dry-run` | Validate configurations without executing. |

Small corpus subsets are useful for testing but may underestimate pruning speedups because pruning becomes more effective as running top-k thresholds tighten.

## Results

Run directories are saved under `~/res/novabf_pruning_ablation_<UTC>/` and contain configurations, logs, timing records, validation results, and pruning counters.

Generate a summary with:

```bash
python experiments/ablation/pruning/summarize.py \
    ~/res/novabf_pruning_ablation_<UTC>
```

The summary reports:

- Per-round and median search and end-to-end runtimes.
- Pruning speedup (OFF median / ON median).
- Pruning engagement and effectiveness counters.
- Rejected runs and their reasons.
- ON/OFF top-k IDs and score comparisons.

Scores may differ slightly due to floating-point accumulation order, potentially reordering near-tied results.