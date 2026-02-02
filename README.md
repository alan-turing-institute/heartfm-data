# HeartFM


## Installation

First you need to have `uv` installed:
```
python -m pip install --upgrade pip
pip install uv
```
Then you can install the dependencies and run the pretraining script:

```
# create a new uv environment with Python 3.12
uv venv  --python 3.12

# sync dependencies from pyproject.toml
uv sync

# activate the environment
source .venv/bin/activate

# run scripts
uv run python heartfm/benchmark.py --config configs/benchmarks/vit.yaml --only vit_mae_mm

# run tests
uv run pytest -v
```

## Usage

Benchmark examples:
```bash
# ViT MAE benchmark via the unified runner
python -m heartfm.benchmark --config configs/benchmarks/vit.yaml --only vit_mae_mm

# Cinema benchmark via the same interface
python -m heartfm.benchmark --config configs/benchmarks/cinema.yaml --only cinema_mae_mm
```

Hydra-based workflows can still be layered on top of `BenchmarkSuite`, but new experiments should prefer the direct runner so all datasets/models share the same pipeline hooks.

## Legacy cleanup plan

The following scripts are being retired now that `BenchmarkSuite` handles training/benchmarking. Ongoing work:

1. **Migrate reusable logic**
   - `heartfm/data.py` → dataset builders under `heartfm/datasets/`
   - `heartfm/loss.py`, `heartfm/mae_model.py`, MAE utilities → `heartfm/models/vit_mae/`
   - `heartfm/utils.py` → split between `heartfm/core/config.py` and model/dataset modules
2. **Update references/tests** to use the new modules exclusively, then remove the legacy files (`vit_pretrain.py`, `vit_pretrain_hydra.py`, etc.).
3. **Verify via pytest** once the refactor lands; legacy scripts remain only until parity is confirmed.

## Legacy utilities

The former standalone scripts (`heartfm/vit_pretrain.py`, legacy utils in `heartfm/utils.py`) are retained only for reference and will be removed once all flows move through `BenchmarkSuite`.
