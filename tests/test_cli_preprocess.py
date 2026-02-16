import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk  # noqa: N813

import heartfm_data.cli as cli


def _write_case(split_dir: Path, pid: str) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    case_dir = split_dir / pid
    case_dir.mkdir(parents=True, exist_ok=True)

    image_arr = np.zeros((2, 4, 4, 4), dtype=np.float32)
    label_arr = np.zeros((2, 4, 4, 4), dtype=np.uint8)

    # Mark LV label (1 -> mapped to LV_LABEL=3) in both frames.
    label_arr[0, 2, 2, 2] = 1
    label_arr[1, 1, 1, 1] = 1

    image = sitk.GetImageFromArray(image_arr)
    label = sitk.GetImageFromArray(label_arr)
    image.SetSpacing((2.0, 2.0, 5.0, 1.0))
    label.SetSpacing((2.0, 2.0, 5.0, 1.0))

    sitk.WriteImage(image, str(case_dir / f"{pid}_sa.nii.gz"))
    sitk.WriteImage(label, str(case_dir / f"{pid}_sa_gt.nii.gz"))


def _write_metadata_csv(path: Path, pid: str) -> None:
    path.write_text(
        "\n".join(
            [
                "Unnamed: 0,External code,Pathology,VendorName,Vendor,Centre,ED,ES,Age,Sex,Height,Weight",
                f"0,{pid},Normal,VendorA,VendorA,C1,0,1,30,M,170,70",
            ]
        )
    )


def test_mnms_preprocess_cli_end_to_end(tmp_path, monkeypatch):
    input_root = tmp_path / "OpenDataset"
    _write_metadata_csv(
        input_root / "211230_M&Ms_Dataset_information_diagnosis_opendataset.csv",
        pid="001",
    )

    _write_case(input_root / "Training" / "Labeled", "001")
    _write_case(input_root / "Validation", "001")
    _write_case(input_root / "Testing", "001")

    output_root = tmp_path / "processed"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "heartfm-data",
            "preprocess",
            "mnms",
            "--input",
            str(input_root),
            "--output",
            str(output_root),
        ],
    )

    cli.main()

    processed_root = output_root / "mnms" / "processed"
    assert (processed_root / "train" / "001" / "001_sax_ed.nii.gz").exists()
    assert (processed_root / "train" / "001" / "001_sax_ed_gt.nii.gz").exists()
    assert (processed_root / "train" / "001" / "001_sax_es.nii.gz").exists()
    assert (processed_root / "train" / "001" / "001_sax_es_gt.nii.gz").exists()

    assert (processed_root / "val" / "001" / "001_sax_ed.nii.gz").exists()
    assert (processed_root / "test" / "001" / "001_sax_ed.nii.gz").exists()

    manifest_path = processed_root / "manifest.jsonl"
    lines = [line for line in manifest_path.read_text().splitlines() if line.strip()]
    assert len(lines) == 3
*** End Patch"}}
