"""
Extract study information from DICOM files and create a spreadsheet.

This script scans through DICOM studies and extracts:
- Folder name (study directory)
- DICOM Patient ID
- DICOM Patient Name
- Date of scan

The output is saved as a CSV file for easy linking with reports.
"""

import csv
from pathlib import Path
from typing import Dict, List

import pydicom

# Base directory containing the DICOM studies
BASE_DIR = Path(__file__).resolve().parents[3] / "outputs" / "scmr_dummy"
OUTPUT_FILE = BASE_DIR / "study_metadata.csv"


def find_all_dicoms(study_dir: Path) -> List[Path]:
    """
    Find all DICOM files in a study directory.

    Args:
        study_dir: Path to the study directory

    Returns:
        List of DICOM file paths
    """
    dicom_dir = study_dir / "dicom"
    if not dicom_dir.exists():
        return []

    return sorted(dicom_dir.rglob("MR*"))


def extract_dicom_info(study_dir: Path, dicom_file: Path) -> Dict[str, str]:
    """
    Extract metadata from a single DICOM file.

    Args:
        study_dir: Path to the study directory
        dicom_file: Path to a DICOM file

    Returns:
        Dictionary containing DICOM metadata
    """
    ds = pydicom.dcmread(str(dicom_file))

    patient_id = getattr(ds, "PatientID", "N/A")
    patient_name = str(getattr(ds, "PatientName", "N/A"))
    study_date = getattr(ds, "StudyDate", "N/A")
    study_uid = getattr(ds, "StudyInstanceUID", "N/A")

    if study_date != "N/A" and len(study_date) == 8:
        study_date = f"{study_date[:4]}-{study_date[4:6]}-{study_date[6:]}"

    return {
        "Study (folder name)": study_dir.name,
        "PatientID": patient_id,
        "PatientName": patient_name,
        "StudyDate": study_date,
        "StudyUID": study_uid,
    }


def main():
    """Main function to extract study information and create spreadsheet."""

    if not BASE_DIR.exists():
        print(f"Error: Base directory does not exist: {BASE_DIR}")
        print("Please run generate_dummy.py first to create the dummy dataset.")
        return

    # Collect all study directories
    study_dirs = sorted([d for d in BASE_DIR.iterdir() if d.is_dir()])

    if not study_dirs:
        print(f"No study directories found in {BASE_DIR}")
        return

    print(f"Found {len(study_dirs)} study directories")
    print(f"Extracting metadata...")

    # Extract information from each DICOM file (duplicates preserved)
    study_info_list: List[Dict[str, str]] = []

    for study_dir in study_dirs:
        dicom_files = find_all_dicoms(study_dir)
        if not dicom_files:
            print(f"Warning: No DICOM files found in {study_dir.name}")
            continue

        for dicom_file in dicom_files:
            try:
                info = extract_dicom_info(study_dir, dicom_file)
                study_info_list.append(info)
            except Exception as e:
                print(f"Error reading DICOM file {dicom_file}: {e}")

    # Keep only unique rows across all output fieldnames while preserving first-seen order
    if study_info_list:
        fieldnames = ["Study (folder name)", "PatientID", "PatientName", "StudyDate", "StudyUID"]
        seen = set()
        unique_rows: List[Dict[str, str]] = []

        for row in study_info_list:
            key = tuple(row.get(field, "") for field in fieldnames)
            if key not in seen:
                seen.add(key)
                unique_rows.append(row)

        study_info_list = unique_rows

    # Write to CSV
    if study_info_list:
        fieldnames = ["Study (folder name)", "PatientID", "PatientName", "StudyDate", "StudyUID"]

        with open(OUTPUT_FILE, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(study_info_list)

        print(f"\n✓ Study metadata saved to: {OUTPUT_FILE}")
        print(f"  Total DICOM files: {len(study_info_list)}")
    else:
        print("\nNo study information could be extracted.")


if __name__ == "__main__":
    main()

