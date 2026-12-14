# Strong scaling

Measures how nova-bf's search performance scales as GPUs are added while keeping the corpus and queries fixed.

## Experimental configuration

| Setting | Value |
|---|---|
| Corpus | FineWeb, first 1008 files (1,003,142,655 rows, ~1B) |
| GPUs | 1, 2, 4, 8, 16; optionally 32 |
| Node | AWS g5.8xlarge (1 A10G, 32 vCPUs, 128 GiB RAM, 25 Gbps) |
| Region | us-east-1 |
| Configuration | `shared_all_scaling.yaml` |
| Partitioning | Strided file assignment |
| Threshold exchange | Enabled for distributed runs |
| Rounds | Configurable (default: 1) |

All four searches execute in a single corpus pass:

| Search | Queries |
|---|---:|
| Dense cosine | 100,000 |
| Sparse dot product | 10,000 |
| Per-query text filter | 5,000 |
| Per-query structured filter | 5,000 |

All searches use k=1000 and the shared-search ablation's parameters.

## Corpus partitioning

The corpus is fixed at 1008 files (the first 1005 reach 1B rows; 1008 is the nearest count divisible by 16) so every rank receives the same number of files at each GPU count up to 16. The optional 32-GPU point would need 1024 files (1,019,980,365 rows).

`list-corpus` generates `corpus_files.json`, recording the exact file list and row count. The configuration restricts the corpus to these files before partitioning, ensuring every GPU count searches the same data.

Rank `r` of `N` processes files whose global index satisfies `index % N == r`.

The single-GPU configuration uses a standard single-worker run without partitioning, threshold exchange, or merging.

## Experimental protocol

Each GPU count runs as a SkyPilot multi-node cluster, using one GPU per node.

- Every node uses the same software environment and repository revision.
- Shared libraries are prewarmed before benchmarking.
- Each rank runs in a fresh process with an untimed one-file warmup.
- A start barrier synchronizes all ranks immediately before the timed scan.
- Distributed ranks exchange running top-k thresholds through S3.
- After all ranks finish, rank 0 merges their partial results.

Warmup outputs are written to local disk and deleted before the timed run.

## Metrics

| Metric | Definition |
|---|---|
| Search time | Slowest rank's search time (primary metric). |
| Time to result | Time from the synchronized scan start until final outputs are written, including partial writes and merging. |
| Merge time | Runtime of the distributed merge. |
| Speedup | T(1) / T(N). |
| Parallel efficiency | Speedup / N. |
| Rank imbalance | Slowest rank's runtime / median rank runtime. |
| Peak RSS | Peak host memory usage per rank. |

Node provisioning, environment setup, process startup, warmup, query loading, kernel compilation, and barrier waiting are excluded from search time and time to result.

Search time excludes output writes; time to result includes them.

When multiple rounds are available, median runtimes are reported.

## Validation

The summary checks:

- Successful completion of every rank.
- Every corpus file is processed exactly once.
- Total processed rows match the fixed corpus.
- Identical code and software environments across nodes.
- Rank start times are within 0.5 seconds of the shared start time.
- Threshold exchange is enabled for distributed runs and discovers all peers.
- Download and threshold exchange errors.
- Peak host memory usage and timing consistency.

Each distributed run's final top-k results are compared against the single-GPU output. Small floating-point differences caused by different scoring shapes are reported rather than treated as automatic failures.

## Running the experiments

### Requirements

- Paper benchmark environment.
- SkyPilot and AWS credentials with access to the corpus and output location.
- Native text scanner (`nova_textscan`).
- Full `ms_marco_shared_queries_fp32.parquet`, including both dense and sparse embeddings.
- Sufficient AWS GPU instance quota.

Configure corpus and output paths under `[novabf_scaling]` in `experiments/local_paths.env`.

Run all commands from `benchmarks/`.

### Prepare the corpus

```bash
python experiments/scaling/launch_scaling.py list-corpus
```

Validate launch configurations and estimate resource requirements:

```bash
python experiments/scaling/launch_scaling.py launch --dry-run

python experiments/scaling/launch_scaling.py estimate --rounds 1
```

### Launch

Launch each GPU count separately using the same repository commit:

```bash
python experiments/scaling/launch_scaling.py launch --n 1 \
    --creds-expire <UTC-expiration>
```

Repeat for 2, 4, 8, and 16 GPUs.

Refresh temporary AWS credentials before each launch and ensure the instance quota covers the requested node count. Each node requires 32 vCPUs.

### Collect results

```bash
python experiments/scaling/launch_scaling.py fetch \
    --launch-id <launch-id>
```

Clusters automatically terminate five minutes after the job completes.

### Generate summary

```bash
python experiments/scaling/summarize.py results/scaling/
```

The summary combines results across GPU counts and rounds, reports scaling metrics and validation results, and compares final search outputs.

### Local testing

Test single-worker and distributed execution on a small synthetic CPU corpus:

```bash
python experiments/scaling/local_check.py
```

## Files

| File | Description |
|---|---|
| `shared_all_scaling.yaml` | Search configuration. |
| `launch_scaling.py` | Corpus preparation, resource estimates, job launching, and result collection. |
| `rank_run.py` | Per-node execution, synchronization, validation, and merging. |
| `novabf_rank.py` | Per-rank nova-bf benchmark runner. |
| `scaling_common.py` | Shared configuration and distributed execution helpers. |
| `summarize.py` | Scaling metrics, diagnostics, and correctness comparisons. |
| `local_check.py` | Local distributed correctness test. |
| `corpus_files.json` | Generated fixed corpus file list and row count. |

## Notes

- Host memory usage is bounded by the running top-k results, files in flight, and working buffers. Explicit corpus ID columns are disabled to avoid retaining corpus-wide ID arrays.
- Verify peak memory usage using the shared-search ablation before launching the full scaling experiment.
- Equal file counts do not guarantee equal workloads because