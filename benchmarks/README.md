# benchmarks

A benchmarking framework for comparing vector search systems under a common experimental protocol. The framework provides consistent timing, correctness verification, parameter tuning, distributed experiment execution, and reproducible environments.

## Commands

```bash
# Run an experiment
bench run experiments/<name>.yaml

# Sweep parameters and select the best valid configuration
bench sweep experiments/sweeps/<name>.yaml --pick

# Read-only I/O tune (dense, sparse, multivector): reads alone over an io grid vs the
# network ceiling, prints the shared `io:` change (on a node: bench launch EXPERIMENT --job tune)
bench tune experiments/<name>.yaml

# Tune files in flight and DuckDB threads for each filtered search variant.
# Default grid: files in flight 4/8/16 x DuckDB threads auto/2, auto, auto*2, where auto
# is the harness default at each setting; integers also work. Quote `auto*N` in a shell.
# Measures reading, filter evaluation, compaction, and mask generation.
# nova-bf tunes read concurrency separately without filter evaluation.
# Reports per-stage timings, memory failures, and recommended per_search settings.
bench tune experiments/filtered/text.yaml
bench tune experiments/filtered/structured.yaml -- --variant structured_fixed:gather \
    --filter-threads auto 'auto*2' 2
    
# Run an experiment on SkyPilot
bench launch experiments/<name>.yaml

# Cold first boot: only the e2e leg (needs an `e2e:` block) on a fresh node, with no disk
# prewarm and the environment check moved to after the leg (`bench run --e2e-only` locally).
# The cluster must not exist yet; the summary flags a node that was not fresh (other launches'
# stages or results on it, or up for over 2 h when the leg started)
bench launch experiments/<name>.yaml --cluster <new name> --no-prewarm --e2e-only

# Verify the experimental environment
bench check

# Process an existing run
bench summarize RUN_DIR
bench plot RUN_DIR
bench verify RUN_DIR [--exact-scan]
```

Use `--set KEY=VALUE` to override experiment settings, `--dev` for local CPU development, and `--dry-run` to inspect a SkyPilot launch.

Several `bench launch --no-wait --cluster C` launches can share one node: SkyPilot queues their jobs, and each job runs its own staged code and private paths, copied to `~/stages/<launch ID>` on the node when it is submitted. Results from every launch go to the shared `~/res`; `bench launch --sync LAUNCH_DIR` collects only that launch's runs.

## Experimental Workflow

1. **Validate:** Run each system on a small subset with exhaustive correctness checks.
2. **Tune:** Sweep system-specific search and I/O parameters. Select configurations that satisfy correctness requirements.
3. **Benchmark:** Run all systems on the full dataset using the selected configurations.

Experiments are defined in YAML files under `experiments/`.

## Timing

All systems follow the same timing protocol, implemented in `bench/timing.py`:

- A fresh process for each system and round.
- One untimed file warmup followed by one timed pass.
- Three rounds by default, with system execution order rotated between rounds.
- Median runtime reported using a common timing interface (`LegClock`).

## Correctness

The framework supports correctness verification for dense, sparse, multi-vector, and filtered search, with tolerances that account for float32 rounding: the default compares the systems' reported scores with each other, and the heavier modes compare them with float64 reference scores.

Three verification modes are supported (`checks.mode`):

- **Light (the default):** Validates returned IDs on every query and compares the systems' reported scores with each other within float32 tolerance, from the result files alone (no corpus reads, no float64). A disagreement marks the query as disputed for both systems.
- **Disputed:** Also checks filter compliance on every query, and rescores the rows the systems disagree on in float64.
- **Exhaustive (`checks.mode: exhaustive` or `checks.exact_scan: true`):** Also computes exhaustive float64 ground truth for a reproducible sample of queries (1,000 by default, or all queries).

Light and disputed verification cannot detect errors shared by all systems. Exhaustive verification addresses this limitation for the selected queries.

Verification is performed on first-round results, with failures recorded in `checks.json`. Exhaustive reference results are cached and reused across compatible experiments and sweeps.

## Repository Layout

| Directory | Description |
|---|---|
| `experiments/` | Experiment configurations and parameter sweeps |
| `bench/` | Experiment execution, timing, verification, and reporting |
| `baselines/` | Modifications to third-party libraries |
| `env/` | Pinned software environment and SkyPilot configuration |
| `tests/` | CPU correctness and integration tests |
| `results/` | Experiment records, verification results, and summaries |

## Environment

```bash
pip install -e .

# Activate and verify the pinned environment
. env/activate.sh
bench check

# Inspect the environment without enforcing requirements
bench check --report-only
```

The framework records experiment configurations, software versions, and code revisions to support reproducibility.

## Tests

Tests run on CPU and do not require cloud resources.

```bash
# Fast development tests
python -m pytest -q -n 6 -m "not slow" tests

# Full correctness and integration suite
python -m pytest -q -n 6 tests
```

Run the full suite before committing changes or launching GPU experiments.