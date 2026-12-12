# Experiments

Each experiment defines a dataset, search parameters, and the systems to
compare. Use `bench run <file>` to run locally or `bench launch <file>`
to run on a GPU node.

## Layout

| Folder | Description |
|---|---|
| `dense/` | Dense vector search |
| `sparse/` | Sparse vector search |
| `multivector/` | Multi-vector search (MaxSim) |
| `filtered/` | Structured and text-filtered search |
| `novabf/` | nova-bf configurations |
| `ablation/` | nova-bf-only ablations run by their own driver (not `bench run`) |
| `scaling/` | nova-bf strong scaling, 1-16 GPU nodes (32 later), on a multi-node SkyPilot cluster by its own driver (not `bench run`) |
| `stalls_fx50/` | nova-bf CPU-stall diagnosis on `structured_fixed50` (FineWeb-100M): knob variants vs a repeated baseline, each a `bench run` with per-thread samplers, analysed against fixed rules by its own driver |

The ablations (each directory has its configs, a driver with `--dry-run`, `summarize.py` and a
README with node staging, commands and cost):

| Ablation | What it measures |
|---|---|
| `ablation/shared_search/` | one shared corpus pass for four searches vs three separate passes (FineWeb-100M) |
| `ablation/pruning/` | pruning on vs off per modality: dense two-pass fp16 screen and sparse block skip (FineWeb-100M), multivector fp16 prune (PubMed-MV) |

Data locations are written as `${READ}` and `${WRITE}`.

These files are the record of each experiment's final settings, for anyone recreating the
runs. Tests use their own copies in `tests/fixtures/experiments/`; only `tests/test_real_experiments.py`
reads these, to check that each loads and validates (never which values it holds).

## Experimental Workflow

1. **Verify correctness.** Run each system on a small subset and
   compare its results against an exact float64 reference.

   ```bash
   bench run <file> --set subset.files=4 --set protocol.rounds=1 --set checks.exact_scan=true
   ```

   `bench verify RUN_DIR [--exact-scan]` re-runs the checks on a finished run.

2. **Tune configurations.** Sweep configuration parameters on a subset
   of the dataset to identify the fastest correct settings for each system.

   ```bash
   bench sweep <sweep file> --pick
   ```

   Record the selected settings in the experiment file.

3. **Run the experiment.** Launch the benchmark using the selected
   configurations.

   ```bash
   bench launch <file>
   ```

   Each experiment runs three rounds with rotated system ordering,
   fresh processes, and an untimed warmup. Results are verified,
   and median performance is reported.
