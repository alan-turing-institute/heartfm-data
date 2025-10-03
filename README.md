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
uv run python scripts/pretrain_acdc.py

# run tests
uv run pytest -v
```
