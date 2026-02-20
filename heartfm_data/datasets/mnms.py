"""Inspired by https://github.com/mathpluscode/CineMA/tree/main/cinema/data/mnms"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk  # noqa: N813
from tqdm import tqdm

from heartfm_data.processing_log import ProcessingLog
from heartfm_data.sitk_utils import (
    cast_to_uint8,
    clip_and_normalise_intensity_3d,
    ejection_fraction,
    get_binary_mask_bounding_box,
    get_center_crop_size_from_bbox,
    resample_spacing_3d,
)

logger = logging.getLogger(__name__)

LV_LABEL: int = 3
MYO_LABEL: int = 2
RV_LABEL: int = 1

MNMS_SPACING: Tuple[float, float, float] = (1.0, 1.0, 10.0)
MNMS_SAX_SLICE_SIZE: Tuple[int, int] = (192, 192)
MNMS_LABEL_MAP: Dict[int, int] = {1: LV_LABEL, 2: MYO_LABEL, 3: RV_LABEL}


@dataclass
class MnmsCase:
    pid: str
    split: str
    image_path: Path
    label_path: Path
    ed_index: int
    es_index: int


def _load_metadata(csv_path: Path) -> pd.DataFrame:
    """Load and standardize M&Ms dataset metadata from CSV.

    Reads the metadata CSV, renames columns to standardized names,
    and converts indices and age to integers.

    Args:
        csv_path: Path to the metadata CSV file

    Returns:
        DataFrame with standardized column names and data types

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        KeyError: If required columns are missing
    """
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
    spacing: Tuple[float, float, float] = MNMS_SPACING,
    slice_size: Tuple[int, int] = MNMS_SAX_SLICE_SIZE,
) -> Dict[str, str | int | float]:
    """Process a single cardiac case from raw to preprocessed format.

    Performs the following steps:
    1. Load 4D cardiac images and segmentation labels
    2. Extract end-diastole (ED) and end-systole (ES) frames
    3. Remap label values to standardized anatomy labels
    4. Resample to target spacing (1x1x10 mm)
    5. Calculate bounding box and crop to focus on heart region
    6. Compute cardiac metrics: EDV, ESV, and ejection fraction
    7. Normalize intensities and save preprocessed files
    8. Create 4D time series with all cardiac frames

    Args:
        image_path: Path to 4D cardiac image NIfTI file
        label_path: Path to 4D segmentation label NIfTI file
        ed_index: Frame index for end-diastole phase
        es_index: Frame index for end-systole phase
        out_dir: Output directory for preprocessed files
        spacing: Target voxel spacing (x, y, z) in mm
        slice_size: Size of the SAX slices in pixels

    Returns:
        Dictionary with computed metrics:
        - pid: Patient ID
        - edv: End-diastolic volume (mL)
        - esv: End-systolic volume (mL)
        - ef: Ejection fraction (%)
        - n_slices: Number of cardiac slices
        - orig_sax_spacing_*: Original spacing values

    Raises:
        RuntimeError: If image dimensions are invalid or processing fails
    """
    pid = label_path.parent.name

    # load
    image = sitk.ReadImage(str(image_path))  # (x, y, z, t)
    label = sitk.ReadImage(str(label_path), outputPixelType=sitk.sitkUInt8)

    ed_image = image[:, :, :, ed_index]
    ed_label = label[:, :, :, ed_index]
    es_image = image[:, :, :, es_index]
    es_label = label[:, :, :, es_index]

    # unify labels
    ed_label = sitk.ChangeLabel(ed_label, MNMS_LABEL_MAP)
    es_label = sitk.ChangeLabel(es_label, MNMS_LABEL_MAP)

    # resample
    data: Dict[str, str | int | float] = {"pid": pid}
    orig_sax_spacing = image.GetSpacing()[:-1]  # (x, y, z)
    data["orig_sax_spacing_x"] = orig_sax_spacing[0]
    data["orig_sax_spacing_y"] = orig_sax_spacing[1]
    data["orig_sax_spacing_z"] = orig_sax_spacing[2]

    ed_image = resample_spacing_3d(ed_image, is_label=False, target_spacing=spacing)
    ed_label = resample_spacing_3d(ed_label, is_label=True, target_spacing=spacing)
    es_image = resample_spacing_3d(es_image, is_label=False, target_spacing=spacing)
    es_label = resample_spacing_3d(es_label, is_label=True, target_spacing=spacing)

    # crop based on ed_label, crop ED/ES the same way
    ed_label_arr = np.transpose(sitk.GetArrayFromImage(ed_label))  # (x, y, z)
    n_slices = ed_label_arr.shape[-1]
    data["n_slices"] = n_slices
    bbox_min, bbox_max = get_binary_mask_bounding_box(
        mask=ed_label_arr == LV_LABEL
    )  # crop to center of LV
    crop_lower, crop_upper = get_center_crop_size_from_bbox(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        current_size=ed_label.GetSize(),
        target_size=(*slice_size, n_slices),
    )

    ed_image = sitk.Crop(ed_image, crop_lower, crop_upper)
    ed_label = sitk.Crop(ed_label, crop_lower, crop_upper)
    es_image = sitk.Crop(es_image, crop_lower, crop_upper)
    es_label = sitk.Crop(es_label, crop_lower, crop_upper)

    # calculate EDV, ESV, EF, HFrEF (EF < 40%)
    data["edv"] = (
        sitk.GetArrayFromImage(ed_label).sum() * np.prod(spacing) / 1000.0
    )  # ml = 1000 mm^3
    data["esv"] = (
        sitk.GetArrayFromImage(es_label).sum() * np.prod(spacing) / 1000.0
    )  # ml = 1000 mm^3
    data["ef"] = ejection_fraction(edv=float(data["edv"]), esv=float(data["esv"]))

    # normalise intensity
    ed_image = clip_and_normalise_intensity_3d(ed_image, intensity_range=None)
    es_image = clip_and_normalise_intensity_3d(es_image, intensity_range=None)

    # out
    out_dir = out_dir / pid
    out_dir.mkdir(parents=True, exist_ok=True)
    ed_image_path = out_dir / f"{pid}_sax_ed.nii.gz"
    ed_label_path = out_dir / f"{pid}_sax_ed_gt.nii.gz"
    es_image_path = out_dir / f"{pid}_sax_es.nii.gz"
    es_label_path = out_dir / f"{pid}_sax_es_gt.nii.gz"
    all_image_path = out_dir / f"{pid}_sax_all.nii.gz"
    all_label_path = out_dir / f"{pid}_sax_all_gt.nii.gz"

    sitk.WriteImage(
        image=cast_to_uint8(ed_image), fileName=ed_image_path, useCompression=True
    )
    sitk.WriteImage(image=ed_label, fileName=ed_label_path, useCompression=True)
    sitk.WriteImage(
        image=cast_to_uint8(es_image), fileName=es_image_path, useCompression=True
    )
    sitk.WriteImage(image=es_label, fileName=es_label_path, useCompression=True)

    processed_frames = []
    processed_labels = []
    for t in range(image.GetSize()[-1]):
        frame_image = image[:, :, :, t]
        frame_label = label[:, :, :, t]

        frame_label = sitk.ChangeLabel(frame_label, MNMS_LABEL_MAP)

        frame_image = resample_spacing_3d(
            frame_image, is_label=False, target_spacing=spacing
        )
        frame_label = resample_spacing_3d(
            frame_label, is_label=True, target_spacing=spacing
        )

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

    logger.info(
        "Processed %s: EDV=%.1f mL, ESV=%.1f mL, EF=%.1f%%, %d slices",
        pid,
        data["edv"],
        data["esv"],
        data["ef"],
        data["n_slices"],
    )

    return data


def _extract_metrics_from_files(
    pid: str, out_pid_dir: Path, spacing: Tuple[float, float, float]
) -> Dict[str, str | int | float] | None:
    """Extract cardiac metrics from already-processed output files.

    Reads the ED label file to compute EDV, ESV, and EF for cases that have
    already been processed. This is useful for skipped cases when rerunning
    preprocessing with overwrite=False.

    Args:
        pid: Patient ID
        out_pid_dir: Output directory containing processed files
        spacing: Voxel spacing used during preprocessing

    Returns:
        Dictionary with computed metrics (edv, esv, ef, n_slices),
        or None if required files don't exist

    Raises:
        RuntimeError: If reading files fails
    """
    ed_label_path = out_pid_dir / f"{pid}_sax_ed_gt.nii.gz"
    es_label_path = out_pid_dir / f"{pid}_sax_es_gt.nii.gz"

    if not ed_label_path.exists() or not es_label_path.exists():
        logger.warning("Cannot extract metrics for %s: label files missing", pid)
        return None

    try:
        ed_label = sitk.ReadImage(str(ed_label_path))
        es_label = sitk.ReadImage(str(es_label_path))

        ed_label_arr = sitk.GetArrayFromImage(ed_label)
        es_label_arr = sitk.GetArrayFromImage(es_label)

        n_slices = ed_label.GetSize()[-1]

        edv = ed_label_arr.sum() * np.prod(spacing) / 1000.0
        esv = es_label_arr.sum() * np.prod(spacing) / 1000.0
        ef = ejection_fraction(edv=float(edv), esv=float(esv))

        data: Dict[str, str | int | float] = {
            "pid": pid,
            "edv": edv,
            "esv": esv,
            "ef": ef,
            "n_slices": n_slices,
        }

        logger.debug(
            "Extracted metrics for %s (skipped): EDV=%.1f, ESV=%.1f, EF=%.1f%%",
            pid,
            edv,
            esv,
            ef,
        )

        return data
    except Exception as e:
        logger.error("Failed to extract metrics for %s: %s", pid, str(e))
        return None


def _collect_cases(
    meta_df: pd.DataFrame, split_dir: Path, split: str
) -> List[MnmsCase]:
    """Collect and validate all patient cases in a dataset split directory.

    Scans the split directory to find valid patient image and label files.
    Logs errors for missing files and returns only valid cases.

    Args:
        meta_df: DataFrame containing metadata for all patients
        split_dir: Path to the split directory (e.g., Training/Labeled, Validation)
        split: Name of the split (train, val, or test) for metadata

    Returns:
        List of MnmsCase objects with valid file paths and ED/ES indices
    """
    cases: List[MnmsCase] = []
    for _, row in meta_df.iterrows():
        pid = str(row["pid"])
        label_path = split_dir / pid / f"{pid}_sa_gt.nii.gz"
        image_path = split_dir / pid / f"{pid}_sa.nii.gz"
        if not image_path.exists():
            # this is testing all combinations of splits and cases, so some cases won't be
            # present in all splits - just skip
            continue
        if not label_path.exists():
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
    slice_size: Optional[Tuple[int, int]] = None,
    overwrite: bool = False,
) -> None:
    """Preprocess the entire M&Ms dataset across all splits.

    Orchestrates the preprocessing pipeline for train/val/test splits.
    Loads metadata, validates input files, processes each case, and
    generates per-split metadata CSV files with computed cardiac metrics.

    Args:
        input_root: Root directory containing dataset splits
                   Expected structure: Training/Labeled, Validation, Testing
        output_root: Root directory for preprocessed output
                    Output structure: output_root/mnms/{train,val,test}/
        csv_path: Path to metadata CSV file. If None, looks for default
                 M&Ms CSV in input_root
        spacing: Target voxel spacing (x, y, z) in mm. Defaults to (1, 1, 10)
        overwrite: If True, reprocess cases even if output exists. Default False
        slice_size: Size of the SAX slices in pixels. Defaults to (192, 192)

    Returns:
        None. Writes preprocessed images and metadata CSVs to output_root/mnms/

    Raises:
        FileNotFoundError: If input root or metadata CSV doesn't exist
    """
    input_root = input_root.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    output_dataset_root = output_root / "mnms"
    output_dataset_root.mkdir(parents=True, exist_ok=True)

    if csv_path is None:
        csv_path = (
            input_root / "211230_M&Ms_Dataset_information_diagnosis_opendataset.csv"
        )
    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}")

    meta_df = _load_metadata(csv_path)

    split_map = {
        "train": input_root / "Training" / "Labeled",
        "val": input_root / "Validation",
        "test": input_root / "Testing",
    }

    for split, split_dir in split_map.items():
        if not split_dir.exists():
            logger.warning("Split directory not found: %s", split_dir)
            continue

        cases = _collect_cases(meta_df, split_dir, split)
        if not cases:
            continue

        target_spacing = spacing if spacing is not None else MNMS_SPACING
        target_slice_size = (
            slice_size if slice_size is not None else MNMS_SAX_SLICE_SIZE
        )

        # Initialize processing log for this split
        proc_log = ProcessingLog(split=split)

        data_lst = []
        for case in tqdm(cases, desc=f"mnms-{split}"):
            out_dir = output_dataset_root / split
            out_dir.mkdir(parents=True, exist_ok=True)

            out_pid_dir = out_dir / case.pid
            if out_pid_dir.exists() and not overwrite:
                # Extract metrics from already-processed files
                data = _extract_metrics_from_files(
                    case.pid, out_pid_dir, target_spacing
                )
                if data is not None:
                    data_lst.append(data)
                    proc_log.add_success(case.pid, status="skipped (metrics extracted)")
                else:
                    proc_log.add_failure(
                        case.pid,
                        reason="Output exists but metrics extraction failed (files missing/corrupted)",
                    )
                continue

            try:
                data = _preprocess_pid(
                    image_path=case.image_path,
                    label_path=case.label_path,
                    ed_index=case.ed_index,
                    es_index=case.es_index,
                    out_dir=out_dir,
                    spacing=target_spacing,
                    slice_size=target_slice_size,
                )
                data_lst.append(data)
                proc_log.add_success(case.pid, status="processed")

            except Exception as e:
                proc_log.add_failure(case.pid, reason=str(e))

        # Print and save processing summary
        proc_log.print_summary()
        proc_log.save_report(output_dataset_root)

        data_df = pd.DataFrame(data_lst)
        meta_split = meta_df.merge(data_df, on="pid")
        meta_split = meta_split.sort_values("pid")
        meta_df_path = output_dataset_root / f"{split}_metadata.csv"
        logger.info(
            "Saving %s split metadata with %d cases to %s",
            split,
            len(meta_split),
            meta_df_path,
        )
        meta_split.to_csv(meta_df_path, index=False)
        logger.info("Completed preprocessing for %s split", split)
