# HeartFM

Data processing utilities for cardiac MRI datasets. These scripts are used to preproccess raw datasets as they are 
downloaded from their respective websites (without any modifications). Outputs are saved in a standarised format for 
use in downstream ML pipelines.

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
heartfm-data preprocess --dataset mnms \
  --input ${MNMS_INPUT_ROOT}/OpenDataset \
  --output ${MNMS_OUTPUT_ROOT}/processed
```

Output lands in `<output>/mnms/processed/<split>/<pid>/` with metadata CSVs per split.
Per case, ED/ES frames are saved separately and a 4D (all frames) volume is saved as `{pid}_sax_all.nii.gz` (and label `{pid}_sax_all_gt.nii.gz`).

Config file:

```bash
heartfm-data preprocess mnms --config configs/mnms.yaml
```

CLI flags override values from the config file. Configs can be YAML or JSON.

Optional:
- `--spacing 1.0 1.0 10` to override target spacing

Expected MnM input layout:
- `<input>/Training/` contains `Labeled/` and `Unlabeled/` cases; preprocessing uses only `Labeled/`.
- `<input>/Training/Labeled/<pid>/<pid>_sa.nii.gz`
- `<input>/Training/Labeled/<pid>/<pid>_sa_gt.nii.gz`
- `<input>/Validation/<pid>/<pid>_sa.nii.gz`
- `<input>/Validation/<pid>/<pid>_sa_gt.nii.gz`
- `<input>/Testing/<pid>/<pid>_sa.nii.gz`
- `<input>/Testing/<pid>/<pid>_sa_gt.nii.gz`
- `<input>/211230_M&Ms_Dataset_information_diagnosis_opendataset.csv` (required; provides ED/ES indices and metadata)

