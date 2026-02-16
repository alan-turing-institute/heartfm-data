import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk  # noqa: N813

import heartfm_data.preprocess as cli


def _write_case(split_dir: Path, pid: str) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    case_dir = split_dir / pid
    case_dir.mkdir(parents=True, exist_ok=True)

    # Create separate 3D images for ED and ES frames, then combine them
    # SimpleITK GetImageFromArray expects (Z, Y, X) for 3D
    ed_arr = np.zeros((10, 200, 200), dtype=np.float32)  # (Z, Y, X)
    es_arr = np.zeros((10, 200, 200), dtype=np.float32)
    ed_label_arr = np.zeros((10, 200, 200), dtype=np.uint8)
    es_label_arr = np.zeros((10, 200, 200), dtype=np.uint8)

    # Mark LV label in the middle of the volume
    ed_label_arr[4:6, 90:110, 90:110] = 1
    es_label_arr[4:6, 90:110, 90:110] = 1

    # Create 3D SimpleITK images
    ed_image = sitk.GetImageFromArray(ed_arr)
    es_image = sitk.GetImageFromArray(es_arr)
    ed_label = sitk.GetImageFromArray(ed_label_arr)
    es_label = sitk.GetImageFromArray(es_label_arr)

    # Compose into 4D images by joining time frames
    image = sitk.JoinSeries([ed_image, es_image])
    label = sitk.JoinSeries([ed_label, es_label])

    # Set spacing: (spacing_x, spacing_y, spacing_z, spacing_t)
    image.SetSpacing((1.0, 1.0, 1.0, 1.0))
    label.SetSpacing((1.0, 1.0, 1.0, 1.0))

    # Write to disk
    sitk.WriteImage(image, str(case_dir / f"{pid}_sa.nii.gz"))
    sitk.WriteImage(label, str(case_dir / f"{pid}_sa_gt.nii.gz"))


def _write_metadata_csv(path: Path, pid: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
            "preprocess",
            "--dataset",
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

