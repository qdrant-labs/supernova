# Strong scaling

Measures how nova-bf's search performance scales as GPUs are added while keeping the corpus and queries fixed.

## Experimental configuration

| Setting | Value |
|---|---|
| Corpus | FineWeb, first 1008 files (1,003,142,655 rows) |
| GPUs | 1, 2, 4, 8, 16 |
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

The corpus contains 1008 files, allowing equal file counts across ranks at every tested GPU count.

`list-corpus` generates `corpus_files.json`, recording the exact file list and row count. The corpus is restricted to these files before partitioning.

Rank `r` of `N` processes files whose global index satisfies `index % N == r`.

Single-GPU runs use standard single-worker execution without partitioning, threshold exchange, or merging.

## Experimental protocol

Each GPU count runs as either one SkyPilot multi-node cluster or multiple independent single-node clusters.

- Every node uses the same software environment and repository revision.
- Shared libraries are prewarmed before benchmarking.
- Each rank runs in a fresh process with an untimed one-file warmup.
- A start barrier synchronizes all ranks immediately before the timed scan.
- Distributed ranks exchange running top-k thresholds through S3.
- Rank 0 merges partial results after all ranks finish.

Warmup outputs are written to local disk and deleted before the timed scan.

## Metrics

| Metric | Definition |
|---|---|
| Search time | Slowest rank's search time (primary metric). |
| Time to result | Synchronized scan start to final output completion, including partial writes and merging. |
| Merge time | Distributed merge runtime. |
| Speedup | T(1) / T(N). |
| Parallel efficiency | Speedup / N. |
| Rank imbalance | Slowest rank / median rank runtime. |
| Peak RSS | Peak host memory usage per rank. |

Provisioning, environment setup, process startup, warmup, query loading, kernel compilation, and barrier waiting are excluded from search time and time to result.

Median runtimes are reported when multiple rounds are available.

## Validation

The summary checks:

- Successful completion of every rank.
- Complete corpus coverage without duplicate files.
- Consistent code and software environments.
- Rank start times within 0.5 seconds of the shared start.
- Threshold exchange participation and errors.
- S3 download errors, memory usage, and timing consistency.

Distributed top-k results are compared against the single-GPU output. Small floating-point differences caused by different scoring shapes are reported but do not automatically invalidate runs.

## Running the experiments

### Requirements

- Paper benchmark environment and native text scanner (`nova_textscan`).
- SkyPilot and valid AWS credentials.
- Full `ms_marco_shared_queries_fp32.parquet`, including dense and sparse embeddings.
- Sufficient AWS instance quota.

Configure corpus and output paths under `[novabf_scaling]` in `experiments/local_paths.env`.

Run all commands from `benchmarks/`.

### Prepare the corpus

```bash
python experiments/scaling/launch_scaling.py list-corpus
```

Preview launch configurations and estimate resource requirements:

```bash
python experiments/scaling/launch_scaling.py launch --dry-run
python experiments/scaling/launch_scaling.py estimate --rounds 1
```

### Launch a multi-node cluster

```bash
python experiments/scaling/launch_scaling.py launch --n 4 \
    --creds-expire <UTC-expiration>
```

Launch each GPU count separately using the same repository commit. Refresh temporary AWS credentials before each launch.

### Incremental launches

When AWS cannot provision all requested nodes simultaneously, `--incremental` launches independent single-node clusters that participate in the same distributed run.

```bash
python experiments/scaling/launch_scaling.py launch --incremental --n 8 \
    --creds-expire <UTC-expiration> --retry-until-up
```

All ranks share the same configuration, staged code, launch ID, and S3 output prefix. Nodes may occupy different availability zones but synchronize through the same S3 barrier.

The launcher manages provisioning retries, assembly deadlines, credential expiration, failure propagation, and verified cluster teardown.

Keep the launcher running in a persistent terminal session, such as `tmux`.

| Option | Description |
|---|---|
| `--max-concurrent-launches` | Concurrent provisioning attempts (default: 8). |
| `--assembly-deadline-min` | Base assembly deadline (default: 60 minutes). |
| `--retry-until-up` | Retry failed provisioning attempts. |
| `--keep` | Retain nodes after a successful run. |
| `--keep-on-failure` | Also retain eligible nodes after failures. |
| `--adopt` | Reuse specified existing clusters. |
| `--adopt-from` | Reuse retained clusters from a previous launch. |
| `--restart-api-server` | Restart SkyPilot's API server to refresh credentials. |

Every incremental rank verifies its staged code hash and records its toolchain and memory state. Both fresh and adopted nodes drop the page cache and compact memory before warmup.

### Manage clusters

```bash
python experiments/scaling/launch_scaling.py status --launch-id <id>
python experiments/scaling/launch_scaling.py watch --launch-id <id>
python experiments/scaling/launch_scaling.py teardown --launch-id <id>
python experiments/scaling/launch_scaling.py release --launch-id <id>
```

Use `teardown` to cancel provisioning and terminate clusters. Killing a SkyPilot client alone does not cancel its provisioning request.

Retained clusters continue incurring costs until released, adopted, or automatically terminated.

### Collect and summarize results

```bash
python experiments/scaling/launch_scaling.py fetch --launch-id <id>
python experiments/scaling/summarize.py results/scaling/
```

Both launch modes produce the same result layout. The summary combines GPU counts and rounds, reports scaling metrics, and compares final search outputs.

### Local testing

Test single-worker and distributed execution on a synthetic CPU corpus:

```bash
python experiments/scaling/local_check.py
```

Test synchronization with a delayed rank:

```bash
python experiments/scaling/local_check.py --stagger-s 45
```

## Files

| File | Description |
|---|---|
| `shared_all_scaling.yaml` | Search configuration. |
| `launch_scaling.py` | Corpus preparation, launch management, and result collection. |
| `incremental.py` | Incremental provisioning, node reuse, and teardown. |
| `rank_run.py` | Per-node execution, synchronization, and merging. |
| `novabf_rank.py` | Per-rank benchmark runner. |
| `scaling_common.py` | Shared distributed execution helpers. |
| `summarize.py` | Scaling metrics, validation, and correctness comparisons. |
| `local_check.py` | Local distributed correctness tests. |
| `corpus_files.json` | Generated corpus file list and row count. |

## Notes

- Host memory usage is bounded by running top-k results, files in flight, and working buffers. Explicit corpus ID columns are disabled to avoid retaining corpus-wide ID arrays.
- Verify peak memory usage using the shared-search ablation before running the scaling experiment.
- Equal file counts do not guarantee equal workloads because file sizes and pruning effectiveness vary.
- Run incremental launches separately to avoid competing for instance quotas.
- Restart SkyPilot's API server after refreshing credentials.