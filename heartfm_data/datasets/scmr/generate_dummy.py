import os
import uuid
import random
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs" / "scmr_dummy"

N_STUDIES = 3
N_SERIES = 5
N_FILES = 10
SEED = 42

RNG = random.Random(SEED)


def _make_pixel_array(rows: int = 128, cols: int = 128) -> np.ndarray:
    """Create a simple synthetic MR-like image."""
    yy, xx = np.mgrid[0:rows, 0:cols]
    cx, cy = cols / 2.0, rows / 2.0
    radius = min(rows, cols) * 0.25
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    circle = (dist < radius).astype(np.float32)
    noise = np.random.default_rng(SEED).normal(0, 0.05, size=(rows, cols)).astype(np.float32)
    image = (0.2 + 0.8 * circle + noise).clip(0, 1)
    return (image * 4095).astype(np.uint16)


def _build_file_meta() -> FileMetaDataset:
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = MRImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()
    return meta


def _write_dicom(filepath: Path, study_idx: int, series_idx: int, instance_idx: int, study_uid: str, series_uid: str) -> None:
    rows, cols = 128, 128
    pixel_array = _make_pixel_array(rows, cols)

    ds = FileDataset(str(filepath), {}, file_meta=_build_file_meta(), preamble=b"\0" * 128)
    ds.is_little_endian = True
    ds.is_implicit_VR = False

    # IDs and grouping
    ds.SOPClassUID = MRImageStorage
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID = study_uid
    ds.SeriesInstanceUID = series_uid
    ds.Modality = "MR"

    # Visualizer-consumed attributes
    ds.SeriesDescription = f"Series_{series_idx}"
    ds.InstanceNumber = instance_idx
    ds.TriggerTime = float((instance_idx - 1) * 40)
    ds.SliceLocation = float(series_idx * 5.0)
    ds.PixelSpacing = [1.25, 1.25]

    # Minimal required patient/study fields
    ds.PatientName = f"Dummy^{study_idx:02d}"
    ds.PatientID = f"DUMMY_{study_idx:02d}"
    ds.StudyID = str(study_idx)
    ds.StudyDate = "20260101"
    ds.SeriesDate = "20260101"
    ds.AcquisitionDate = "20260101"
    ds.AcquisitionTime = f"{8 + (instance_idx % 10):02d}{(instance_idx * 3) % 60:02d}00"
    ds.StudyInstanceUID = study_uid

    # Pixel data metadata
    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    ds.HighBit = 11
    ds.BitsStored = 12
    ds.BitsAllocated = 16
    ds.PixelData = pixel_array.tobytes()

    ds.save_as(str(filepath), write_like_original=False)


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for s in range(1, N_STUDIES + 1):
    study_dir = OUTPUT_DIR / f"study_{s:02d}"
    dicom_dir = study_dir / "dicom"
    dicom_dir.mkdir(parents=True, exist_ok=True)

    study_uid = generate_uid()

    for se in range(1, N_SERIES + 1):
        series_dir = dicom_dir / f"Series_{se}"
        series_dir.mkdir(parents=True, exist_ok=True)

        series_uid = generate_uid()

        for f in range(1, N_FILES + 1):
            uid = "MR." + str(uuid.uuid4()).replace("-", "")
            filename = f"{uid}.dcm"
            filepath = series_dir / filename

            _write_dicom(
                filepath=filepath,
                study_idx=s,
                series_idx=se,
                instance_idx=f,
                study_uid=study_uid,
                series_uid=series_uid,
            )

print(f"Dummy DICOM dataset created at: {OUTPUT_DIR}")
