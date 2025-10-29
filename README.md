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
uv run python scripts/vit_pretrain.py --data-root /path/to/mnm --epochs 50 --batch-size 256 --mask-patch--ratio 0.75

# run tests
uv run pytest -v
```
