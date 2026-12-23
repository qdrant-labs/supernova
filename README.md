<p align="center">
  <img src="docs/fig/supernova_logo.svg" alt="supernova" width="380">
</p>

# supernova

Generate vector benchmarks, load them into vector databases, and
load-test the result — at scale.

## Install

Requirements: [uv](https://docs.astral.sh/uv/), and [Rust](https://rustup.rs/)
(`cargo`) for the `load` / `storm` tools.

```bash
make all        # nova dispatcher + embed + load + storm + dist
```

Or install just what you need:

```bash
make cli        # the `nova` dispatcher only (zero deps, instant)
make embed      # nova embed   (heavy: torch, sentence-transformers)
make load       # nova load    (Rust binary)
make storm      # nova storm    (Rust binary)
make dist       # nova dist    (SkyPilot orchestration; controller-side)
```

Make sure your tool dirs are on `PATH` so `nova` can find the sub-tools:

```bash
export PATH="$HOME/.cargo/bin:$PATH"          # Rust binaries (nova-load, nova-storm)
# and your uv/pip user-scripts dir for nova / nova-embed, e.g.
export PATH="$HOME/.local/bin:$PATH"
```

Verify:

```bash
nova --help     # lists every nova-* tool found on PATH
```

## Quickstart

```bash
# 1. Embed a dataset → parquet
nova embed configs/embedder/test.yaml

# 2. Load the parquet into Qdrant
nova load run configs/loader/test.yaml

# 3. Load-test the collection
nova storm configs/storm/test.yaml
```

Every run is driven by a YAML config; `${VAR}` / `${VAR:-default}` references are
expanded from the environment. See the [docs](#docs) for each tool's config.

### Distributed

Each tool partitions its own work, so a fleet is N copies with a rank — the rank
is the only thing that differs between workers:

```bash
nova embed configs/embedder/test.yaml --num-jobs 50 --job-rank $RANK
# load splits into prepare (once) / load (per worker) / finalize (once):
nova load prepare configs/loader/test.yaml
nova load load    configs/loader/test.yaml --num-jobs 50 --job-rank $RANK
nova load finalize configs/loader/test.yaml
```

You can run that yourself on any fleet, or let **`nova dist`** drive SkyPilot for
you (`make dist` to install it). It provisions a pool and submits the ranked jobs.
Compute (resources + how a worker installs the tool) has sensible built-in
defaults, so it works with no extra files:

```bash
nova dist embed configs/embedder/test.yaml --num-jobs 50
nova dist load  configs/loader/test.yaml  --num-jobs 50
nova dist load  configs/loader/test.yaml  --finalize        # after workers finish
nova dist storm configs/storm/test.yaml   --num-jobs 10
```

To override, drop a `~/.nova/skypilot/<tool>.yaml` or pass `--resources my.yaml`
— merged by key over the defaults, so you can change just `setup:` (e.g. a dev
build) and keep the default resources. Add `--dry-run` to inspect the generated
pool/job YAMLs without launching. Templates live in `configs/skypilot/`.

## Docs

```bash
make docs       # serve at http://localhost:8000
```

Start with **Getting Started → Installation**, then the per-tool
sections and the **Reference**.

## Citing our work

```
@misc{ockerman2026supernovascalingvectorsearch,
      title={Supernova: Scaling Vector Search Evaluation to 10 Billion Vectors}, 
      author={Seth Ockerman and Nathan LeRoy and Athos Georgiou and Marco Vasquez and Seth Wolfgang and Kyle Chard and Matthieu Dorier and Ian Foster and Amal Gueroudji and Robert Latham and Tanwi Mallick and Alexis Musaelyan and Brian O'Grady and Song Young Oh and Robert Ross and Robert Underwood and Shivaram Venkataraman},
      year={2026},
      eprint={2612.37646},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2612.37646}, 
}
```
