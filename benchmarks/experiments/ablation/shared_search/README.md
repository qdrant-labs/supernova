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
