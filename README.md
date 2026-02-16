# HeartFM

Data processing utilities for cardiac MRI datasets.

## Installation

From the repo root. Using uv:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e .
```

## MnM preprocessing

```bash
heartfm-data preprocess mnms \
  --input /Users/crangelsmith/Projects/heartfm-data/OpenDataset \
  --output /Users/crangelsmith/Projects/HeartFM/processed
```

Output lands in `<output>/mnms/processed/<split>/<pid>/` with metadata CSVs per split.
`manifest.jsonl` is written at `<output>/mnms/processed/`.

Config file:

```bash
heartfm-data preprocess mnms --config configs/mnms.yaml
```

CLI flags override values from the config file. Configs can be YAML or JSON.

Optional:
- `--spacing 1.0 1.0 10` to override target spacing
- `--no-reorient` is accepted but ignored for MnM (SimpleITK pipeline)

Expected MnM input layout:
- `<input>/Training/Labeled/<pid>/<pid>_sa.nii.gz`
- `<input>/Training/Labeled/<pid>/<pid>_sa_gt.nii.gz`
- `<input>/Validation/<pid>/<pid>_sa.nii.gz`
- `<input>/Validation/<pid>/<pid>_sa_gt.nii.gz`
- `<input>/Testing/<pid>/<pid>_sa.nii.gz`
- `<input>/Testing/<pid>/<pid>_sa_gt.nii.gz`
- `<input>/211230_M&Ms_Dataset_information_diagnosis_opendataset.csv`
