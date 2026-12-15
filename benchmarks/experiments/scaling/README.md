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

Experiments run on either a SkyPilot multi-node cluster or a reusable pool of independent single-node clusters.

- Every node uses the same software environment and repository revision.
- Shared libraries are prewarmed before benchmarking.
- Each rank runs in a fresh process with an untimed one-file warmup.
- A start barrier synchronizes all ranks before the timed scan.
- Distributed ranks exchange running top-k thresholds through S3.
- Rank 0 merges partial results after all ranks finish.

Warmup outputs are written to local disk and deleted before the timed scan.

## Metrics

| Metric | Definition |
|---|---|
| Search time | Slowest rank's search time. |
| Time to result | Synchronized scan start to final output completion, including partial writes and merging. |
| Merge time | Distributed merge runtime. |
| Speedup | T(1) / T(N). |
| Parallel efficiency | Speedup / N. |
| Rank imbalance | Slowest rank / median rank runtime. |
| Peak RSS | Peak host memory usage per rank. |

Provisioning, environment setup, process startup, warmup, query loading, kernel compilation, and barrier waiting are excluded from both search time and time to result. Search time also excludes output writes.

Median runtimes are reported when multiple rounds are available.

## Validation

The summary checks:

- Successful rank completion and complete corpus coverage.
- Consistent code and software environments.
- Rank start times within 0.5 seconds of the shared start.
- Threshold exchange participation and errors.
- S3 download errors, memory usage, and timing consistency.

Distributed top-k results are compared against the single-GPU output. Small floating-point differences are reported but do not automatically invalidate runs.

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

### Multi-node cluster

```bash
python experiments/scaling/launch_scaling.py launch --n 4 \
    --creds-expire <UTC-expiration>
```

Launch each GPU count separately using the same repository commit. Refresh temporary AWS credentials before each launch.

Clusters automatically terminate after the configured idle period (default: five minutes).

### SSH pool

When AWS cannot provision all nodes simultaneously, `pool.py` provisions independent single-node clusters and reuses them across experiments. Nodes execute rank jobs over SSH and synchronize through the same S3 barrier.

**Pool runs require active supervision. Nodes have no SkyPilot autostop.** A local backstop process attempts to terminate all instances at its configured deadline or 15 minutes before its credentials expire, whichever comes first.

Create a pool:

```bash
python experiments/scaling/pool.py up --nodes 16 \
    --creds-expire <UTC-expiration>
```

Run experiments using the same pool:

```bash
python experiments/scaling/pool.py run --n 8 \
    --files experiments/scaling/corpus_files.json \
    --queries s3://<bucket>/<path>/ms_marco_shared_queries_fp32.parquet

python experiments/scaling/pool.py status
```

Repeat for other GPU counts after the previous run completes.

Pool nodes reuse builds when the staged code and installed packages match. Each rank verifies its stage hash, records its toolchain, drops the page cache, and compacts memory before warmup.

### Pool management

| Command | Description |
|---|---|
| `up` | Provision or resume a pool. |
| `run` | Start an experiment on N available nodes. |
| `status` | Report node state, progress, and projected completion. |
| `cancel` | Stop the current experiment without terminating nodes. |
| `creds` | Refresh credentials and restart the backstop. |
| `down` | Terminate all pool instances and verify cleanup. |
| `stray` | List remaining live instances across all pools. |

Useful options:

| Option | Description |
|---|---|
| `--pool ID` | Select a specific pool. |
| `--deadline-h H` | Set the backstop deadline relative to the current time. |
| `--deadline TIME` | Set an absolute backstop deadline. |
| `--nodes` | Select specific nodes for an experiment. |
| `--start-window-min` | Allow for differences in rank startup times. |

Refresh credentials before starting experiments that would exceed their remaining lifetime. Running jobs retain the credentials they started with.

Always terminate the pool explicitly after the experiments:

```bash
python experiments/scaling/pool.py down
python experiments/scaling/pool.py stray
```

Verify that no instances remain. If cleanup cannot be confirmed, the backstop remains armed where possible.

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
| `pool.py` | Reusable SSH node pool and lifecycle management. |
| `sky_ec2.py` | SkyPilot and EC2 helpers, credential and quota checks. |
| `rank_run.py` | Per-node execution, synchronization, and merging. |
| `novabf_rank.py` | Per-rank benchmark runner. |
| `scaling_common.py` | Shared distributed execution helpers. |
| `summarize.py` | Scaling metrics, validation, and correctness comparisons. |
| `local_check.py` | Local distributed correctness tests. |
| `corpus_files.json` | Generated, git-ignored corpus manifest. |

## Notes

- Explicit corpus ID columns are disabled to avoid retaining corpus-wide ID arrays.
- Verify peak memory usage using the shared-search ablation before running the scaling experiment.
- Equal file counts do not guarantee equal workloads because file sizes and pruning effectiveness vary.
- Restart SkyPilot's API server after refreshing credentials.