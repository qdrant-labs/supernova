# Pruning ablation

Measures the performance impact of nova-bf's pruning mechanisms. Each search modality runs with and without pruning, keeping all other settings identical.

## Experiments

| Modality | Corpus | Queries | Pruning parameter | On | Off |
|---|---|---:|---|---|---|
| Dense | FineWeb-100M | 100,000 | `two_pass` | `auto` | `off` |
| Sparse | FineWeb-100M | 10,000 | `sparse_block_skip` | `on` | `off` |
| Multi-vector | PubMed-MV (300k docs) | 10,000 | `multivector_prune` | `fp16` | `off` |

All searches use k=1000. Dense uses cosine similarity, sparse uses dot product, and multi-vector uses MaxSim.

## Pruning mechanisms

- **Dense:** Uses an FP16 screening pass with certified error bounds to avoid unnecessary FP32 rescoring.
- **Sparse:** Uses block-max bounds to skip 64-document sub-blocks that cannot reach the running top-k.
- **Multi-vector:** Uses FP16 MaxSim upper bounds to eliminate query-document pairs before exact FP32 scoring.

## Experimental protocol

- One GPU (NVIDIA A10G).
- Untimed two-file runs before the first round to compile and cache kernels.
- Each measured run uses a fresh process, an untimed one-file warmup, and a timed corpus scan.
- Timing uses LegClock, excluding output writes, and is cross-checked against nova-bf's internal search timer.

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