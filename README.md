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
uv run python heartfm/vit_pretrain.py --config-name <vit-config-name> data.root= /path/to/mnm

# run tests
uv run pytest -v
```
