# Benchmark environment

All paper benchmarks (nova-bf, FAISS, cuVS, PyLate, and SPARe) use a shared conda environment, `paper`. This directory contains the build recipe, version pins, environment checks, and lock files.

## Build the environment

On an AWS g5.8xlarge (NVIDIA A10G) with Linux and NVIDIA driver 580.159.04:

```bash
bash benchmarks/env/build.sh
. benchmarks/env/activate.sh
python benchmarks/env/check.py --versions benchmarks/env/versions.env
```

The check must report `PINNED STACK OK`. Building takes approximately one hour, primarily for cuVS.

Individual build steps (`patches`, `conda`, `cuvs`, `shim`, `faiss`, `pip`, `check`, `freeze`) can be run separately. `PAR` controls compilation parallelism (approximately 5 GiB per job), and `REBUILD_ENV=1` replaces an environment built from different pins.

## Run benchmarks

```bash
bash benchmarks/env/paper_run.sh --run-dir ~/res/my_run -- bench run benchmarks/experiments/...
```

The wrapper activates the environment, verifies the software stack, and records the code hash and GPU state.

## Files

| File | Description |
|---|---|
| `versions.env` | Software versions, build pins, and patch hashes. |
| `build.sh` | Builds the environment. |
| `check.py` | Verifies software versions, builds, patches, hardware, and loaded CUDA libraries. |
| `activate.sh` | Activates the environment and configures library paths. |
| `paper_run.sh` | Benchmark execution wrapper. |
| `code_sha.py` | Hashes benchmark and nova-bf code, including uncommitted changes. |
| `node.yaml` | SkyPilot node configuration. |
| `*.lock.*` | Records installed packages, environment checks, GPU, and driver. |
| `cuvs_build_env.generated.yaml` | Environment specification used to build cuVS. |

cuVS patches are stored in `../baselines/cuvs/patches/`.

## Reproducibility

The build pins and verifies the core benchmark stack:

- Python 3.12, CUDA 13.2, and PyTorch 2.15.0.
- FAISS 1.16.0 and cuVS 26.10.00 (with pinned patches).
- PyLate 1.6.0 and SPARe (pinned commits).
- CUDA runtime and math libraries, NumPy, PyArrow, and DuckDB.
- GPU model, driver version, and instance type.

All engines use the CUDA libraries distributed with PyTorch, as verified by `check.py`. Full version pins are in `versions.env`.

Other dependencies, toolchains, and the base operating system are not fully pinned. Consequently, rebuilding reproduces the pinned software stack but does not guarantee byte-identical binaries.

The lock files record the original installed environment. The `freeze` build step regenerates these files; compare them against the committed versions to identify differences after a rebuild.

nova-bf and the benchmark harness are installed in editable mode from the repository. Each run records their code hash and the environment hash.