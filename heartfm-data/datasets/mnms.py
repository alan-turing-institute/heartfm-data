"""Inspired by https://github.com/mathpluscode/CineMA/tree/main/cinema/data/mnms"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk  # noqa: N813
from tqdm import tqdm

from heartfm_data.sitk_utils import (
    cast_to_uint8,
    clip_and_normalise_intensity_3d,
    get_binary_mask_bounding_box,
    get_center_crop_size_from_bbox,
    resample_spacing_3d,
)

logger = logging.getLogger(__name__)

LV_LABEL = 3
MYO_LABEL = 2
RV_LABEL = 1

MNMS_SPACING = (1.0, 1.0, 10.0)
MNMS_SAX_SLICE_SIZE = (192, 192)
MNMS_LABEL_MAP = {1: LV_LABEL, 2: MYO_LABEL, 3: RV_LABEL}


@dataclass
class MnmsCase:
    pid: str
    split: str
    image_path: Path
    label_path: Path
    ed_index: int
    es_index: int


def ejection_fraction(edv: float, esv: float) -> float:
    return (edv - esv) / edv * 100.0


def _load_metadata(csv_path: Path) -> pd.DataFrame:
    meta_df = pd.read_csv(csv_path, dtype={"External code": str}).iloc[:, 1:]
    meta_df = meta_df.rename(
        columns={
            "External code": "pid",
            "Pathology": "pathology",
            "VendorName": "vendor_name",
            "Vendor": "vendor",
            "Centre": "center",
            "ED": "ed_index",
            "ES": "es_index",
            "Age": "age",
            "Sex": "sex",
            "Height": "height",
            "Weight": "weight",
        },
        errors="raise",
    )
    int_columns = ["ed_index", "es_index", "age"]
    meta_df[int_columns] = meta_df[int_columns].astype(int)
    return meta_df


def _preprocess_pid(
    image_path: Path,
    label_path: Path,
    ed_index: int,
    es_index: int,
    out_dir: Path,
    spacing: Tuple[float, float, float],
) -> Dict[str, str | int | float]:
    pid = label_path.parent.name

    image = sitk.ReadImage(str(image_path))
    label = sitk.ReadImage(str(label_path), outputPixelType=sitk.sitkUInt8)

    ed_image = image[:, :, :, ed_index]
    ed_label = label[:, :, :, ed_index]
    es_image = image[:, :, :, es_index]
    es_label = label[:, :, :, es_index]

    ed_label = sitk.ChangeLabel(ed_label, MNMS_LABEL_MAP)
    es_label = sitk.ChangeLabel(es_label, MNMS_LABEL_MAP)

    data: Dict[str, str | int | float] = {"pid": pid}
    orig_sax_spacing = image.GetSpacing()[:-1]
    data["orig_sax_spacing_x"] = orig_sax_spacing[0]
    data["orig_sax_spacing_y"] = orig_sax_spacing[1]
    data["orig_sax_spacing_z"] = orig_sax_spacing[2]

    ed_image = resample_spacing_3d(ed_image, is_label=False, target_spacing=spacing)
    ed_label = resample_spacing_3d(ed_label, is_label=True, target_spacing=spacing)
    es_image = resample_spacing_3d(es_image, is_label=False, target_spacing=spacing)
    es_label = resample_spacing_3d(es_label, is_label=True, target_spacing=spacing)

    ed_label_arr = np.transpose(sitk.GetArrayFromImage(ed_label))
    n_slices = ed_label_arr.shape[-1]
    data["n_slices"] = n_slices
    bbox_min, bbox_max = get_binary_mask_bounding_box(mask=ed_label_arr == LV_LABEL)
    crop_lower, crop_upper = get_center_crop_size_from_bbox(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        current_size=ed_label.GetSize(),
        target_size=(*MNMS_SAX_SLICE_SIZE, n_slices),
    )

    ed_image = sitk.Crop(ed_image, crop_lower, crop_upper)
    ed_label = sitk.Crop(ed_label, crop_lower, crop_upper)
    es_image = sitk.Crop(es_image, crop_lower, crop_upper)
    es_label = sitk.Crop(es_label, crop_lower, crop_upper)

    data["edv"] = sitk.GetArrayFromImage(ed_label).sum() * np.prod(spacing) / 1000.0
    data["esv"] = sitk.GetArrayFromImage(es_label).sum() * np.prod(spacing) / 1000.0
    data["ef"] = ejection_fraction(edv=float(data["edv"]), esv=float(data["esv"]))

    ed_image = clip_and_normalise_intensity_3d(ed_image, intensity_range=None)
    es_image = clip_and_normalise_intensity_3d(es_image, intensity_range=None)

    out_dir = out_dir / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    ed_image_path = out_dir / f"{pid}_sax_ed.nii.gz"
    ed_label_path = out_dir / f"{pid}_sax_ed_gt.nii.gz"
    es_image_path = out_dir / f"{pid}_sax_es.nii.gz"
    es_label_path = out_dir / f"{pid}_sax_es_gt.nii.gz"
    all_image_path = out_dir / f"{pid}_sax_all.nii.gz"
    all_label_path = out_dir / f"{pid}_sax_all_gt.nii.gz"

    sitk.WriteImage(image=cast_to_uint8(ed_image), fileName=ed_image_path, useCompression=True)
    sitk.WriteImage(image=ed_label, fileName=ed_label_path, useCompression=True)
    sitk.WriteImage(image=cast_to_uint8(es_image), fileName=es_image_path, useCompression=True)
    sitk.WriteImage(image=es_label, fileName=es_label_path, useCompression=True)

    processed_frames = []
    processed_labels = []
    for t in range(image.GetSize()[-1]):
        frame_image = image[:, :, :, t]
        frame_label = label[:, :, :, t]

        frame_label = sitk.ChangeLabel(frame_label, MNMS_LABEL_MAP)

        frame_image = resample_spacing_3d(frame_image, is_label=False, target_spacing=spacing)
        frame_label = resample_spacing_3d(frame_label, is_label=True, target_spacing=spacing)

        frame_image = sitk.Crop(frame_image, crop_lower, crop_upper)
        frame_label = sitk.Crop(frame_label, crop_lower, crop_upper)

        frame_image = clip_and_normalise_intensity_3d(frame_image, intensity_range=None)

        processed_frames.append(cast_to_uint8(frame_image))
        processed_labels.append(frame_label)

    image_4d = sitk.JoinSeries(processed_frames)
    label_4d = sitk.JoinSeries(processed_labels)
    image_4d.SetSpacing((*spacing, 1.0))
    label_4d.SetSpacing((*spacing, 1.0))

    sitk.WriteImage(image=image_4d, fileName=all_image_path, useCompression=True)
    sitk.WriteImage(image=label_4d, fileName=all_label_path, useCompression=True)

    return data


def _collect_cases(meta_df: pd.DataFrame, split_dir: Path, split: str) -> List[MnmsCase]:
    cases: List[MnmsCase] = []
    for _, row in meta_df.iterrows():
        pid = str(row["pid"])
        label_path = split_dir / pid / f"{pid}_sa_gt.nii.gz"
        image_path = split_dir / pid / f"{pid}_sa.nii.gz"
        if not image_path.exists():
            logger.error("Image for %s not found: %s", pid, image_path)
            continue
        if not label_path.exists():
            logger.error("Label for %s not found: %s", pid, label_path)
            continue
        cases.append(
            MnmsCase(
                pid=pid,
                split=split,
                image_path=image_path,
                label_path=label_path,
                ed_index=int(row["ed_index"]),
                es_index=int(row["es_index"]),
            )
        )
    return cases


def preprocess_mnms(
    input_root: Path,
    output_root: Path,
    csv_path: Optional[Path] = None,
    spacing: Optional[Tuple[float, float, float]] = None,
    overwrite: bool = False,
) -> None:
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    output_dataset_root = output_root / "mnms" / "processed"
    output_dataset_root.mkdir(parents=True, exist_ok=True)

    if csv_path is None:
        csv_path = input_root / "211230_M&Ms_Dataset_information_diagnosis_opendataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    meta_df = _load_metadata(csv_path)
    target_spacing = spacing if spacing is not None else MNMS_SPACING

    split_map = {
        "train": input_root / "Training" / "Labeled",
        "val": input_root / "Validation",
        "test": input_root / "Testing",
    }

    manifest_path = output_dataset_root / "manifest.jsonl"
    with manifest_path.open("w") as manifest_file:
        for split, split_dir in split_map.items():
            if not split_dir.exists():
                logger.warning("Split directory not found: %s", split_dir)
                continue

            cases = _collect_cases(meta_df, split_dir, split)
            if not cases:
                continue

            data_lst = []
            for case in tqdm(cases, desc=f"mnms-{split}"):
                out_dir = output_dataset_root / split
                out_dir.mkdir(parents=True, exist_ok=True)

                out_pid_dir = out_dir / case.pid
                if out_pid_dir.exists() and not overwrite:
                    continue

                try:
                    data = _preprocess_pid(
                        image_path=case.image_path,
                        label_path=case.label_path,
                        ed_index=case.ed_index,
                        es_index=case.es_index,
                        out_dir=out_dir,
                        spacing=target_spacing,
                    )
                except RuntimeError:
                    logger.exception("Failed to preprocess %s.", case.pid)
                    continue

                data_lst.append(data)

                record = {
                    "pid": case.pid,
                    "split": split,
                    "ed_index": case.ed_index,
                    "es_index": case.es_index,
                    "image_ed": str(out_dir / case.pid / f"{case.pid}_sax_ed.nii.gz"),
                    "label_ed": str(out_dir / case.pid / f"{case.pid}_sax_ed_gt.nii.gz"),
                    "image_es": str(out_dir / case.pid / f"{case.pid}_sax_es.nii.gz"),
                    "label_es": str(out_dir / case.pid / f"{case.pid}_sax_es_gt.nii.gz"),
                    "image_all": str(out_dir / case.pid / f"{case.pid}_sax_all.nii.gz"),
                    "label_all": str(out_dir / case.pid / f"{case.pid}_sax_all_gt.nii.gz"),
                }
                manifest_file.write(json.dumps(record) + "\n")

            data_df = pd.DataFrame(data_lst)
            meta_split = meta_df.merge(data_df, on="pid")
            meta_split = meta_split.sort_values("pid")
            meta_df_path = output_dataset_root / f"{split}_metadata.csv"
            meta_split.to_csv(meta_df_path, index=False)
