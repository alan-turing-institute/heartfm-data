# HeartFM data preprocessing

Data processing utilities for cardiac MRI datasets. These scripts are used to preproccess raw datasets as they are
downloaded from their respective websites (without any modifications). Outputs are saved in a standarised format for
use in downstream ML pipelines.

Preprocessing scripts are developed at the dataset level. Some script are heavily inspired by the [Cinema](https://github.com/mathpluscode/CineMA) data preprocessing pipeline.

The format is the following (`<pid>` refers to patient id) :
- `<output>/<dataset>/<split>/<pid>/` contains processed ED/ES frames (if available) and a 4D (all frames) volume.

## Installation

From the repo root. Using uv:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .
```

Run tests:

```bash
pytest tests/ -v
```


## MnM preprocessing

Download: The M&Ms Challenge (2020/2021) dataset is available at [https://www.ub.edu/mnms/](https://www.ub.edu/mnms/).

```bash
heartfm-data --dataset mnms --config configs/mnms.yaml
```

The config file should specify the input and output paths. Configs can be YAML or JSON.

Output lands in `<output>/mnms/processed/<split>/<pid>/` with metadata CSVs per split.
Per case, ED/ES frames are saved separately and a 4D (all frames) volume is saved as `{pid}_sax_all.nii.gz` (and label `{pid}_sax_all_gt.nii.gz`).

Optional CLI flags (override config values):
- `--input` to override input path
- `--output` to override output path
- `--spacing 1.0 1.0 10` to override target spacing

Information on expected input/output formats and the preprocessing steps can be found in the [MNMS_PROCESSING_README.md](docs/MNMS_PROCESSING_README.md)).
