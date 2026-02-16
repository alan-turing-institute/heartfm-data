import argparse
import json
from pathlib import Path
from typing import Any, Dict

import yaml

from heartfm_data.datasets.mnms import preprocess_mnms


def _add_mnms_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML/JSON config file for MnM preprocessing",
    )
    parser.add_argument(
        "--input",
        required=False,
        type=Path,
        help="Path to the MnM OpenDataset root",
    )
    parser.add_argument(
        "--output",
        required=False,
        type=Path,
        help="Output root where processed data will be written",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to MnM metadata CSV",
    )
    parser.add_argument(
        "--spacing",
        nargs=3,
        type=float,
        default=None,
        metavar=("SX", "SY", "SZ"),
        help="Resample to target spacing",
    )
    parser.add_argument(
        "--no-reorient",
        action="store_true",
        default=None,
        help="Keep original orientation (default is reorient to RAS)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Overwrite existing outputs",
    )


def _load_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    if path.suffix.lower() in {".json"}:
        return json.loads(path.read_text())

    if path.suffix.lower() in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text()) or {}

    raise ValueError(f"Unsupported config format for: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="preprocess",
        description="Preprocess cardiac MRI datasets for HeartFM"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["mnms"],
        help="Dataset to preprocess (currently only 'mnms' is supported)",
    )

    _add_mnms_args(parser)

    args = parser.parse_args()

    if args.dataset == "mnms":
        config: Dict[str, Any] = {}
        if args.config:
            config = _load_config(args.config)

        input_root = args.input or config.get("input_root")
        output_root = args.output or config.get("output_root")
        csv_path = args.csv if args.csv is not None else config.get("csv_path")
        spacing = args.spacing if args.spacing is not None else config.get("spacing")

        if args.no_reorient is None:
            no_reorient = config.get("no_reorient")
            if no_reorient is None and "reorient" in config:
                no_reorient = not bool(config.get("reorient"))
        else:
            no_reorient = args.no_reorient

        if args.overwrite is None:
            overwrite = bool(config.get("overwrite", False))
        else:
            overwrite = args.overwrite

        if input_root is None or output_root is None:
            raise SystemExit("--input and --output are required (directly or via --config).")

        preprocess_mnms(
            input_root=Path(input_root),
            output_root=Path(output_root),
            csv_path=Path(csv_path) if csv_path else None,
            reorient=not bool(no_reorient),
            spacing=tuple(spacing) if spacing else None,
            overwrite=overwrite,
        )


if __name__ == "__main__":
    main()
