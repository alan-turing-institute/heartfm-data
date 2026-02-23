# M&Ms Dataset Processing Guide

## Overview

This guide explains how the M&Ms (Multi-Center, Multi-Vendor, Multi-Disease) cardiac MRI dataset is preprocessed using the `mnms.py` module. The preprocessing pipeline standardizes raw medical images from multiple vendors and centers into a consistent format suitable for machine learning.

## What is the M&Ms Dataset?

The M&Ms dataset consists of cardiac MRI scans (Short-Axis or SAX views) with segmentation labels for three cardiac structures:
- **LV (Left Ventricle)**: The main pumping chamber
- **MYO (Myocardium)**: The heart muscle wall
- **RV (Right Ventricle)**: The right pumping chamber

Each patient scan typically contains:
- **Multiple time frames** spanning the entire cardiac cycle (systole to diastole)
- **Multiple slices** through the heart (short-axis views)
- **Ground-truth segmentation labels** for each frame

## Dataset Structure

Expected input directory structure:
```
input_root/
├── Training/
│   └── Labeled/
│       ├── A0S9V9/
│       │   ├── A0S9V9_sa.nii.gz           (4D image: 512×512×slices×frames)
│       │   └── A0S9V9_sa_gt.nii.gz        (4D labels: 512×512×slices×frames)
│       ├── A1D0Q7/
│       │   ├── A1D0Q7_sa.nii.gz
│       │   └── A1D0Q7_sa_gt.nii.gz
│       └── ... (more patients)
├── Validation/
│   ├── B2E1F3/
│   │   ├── B2E1F3_sa.nii.gz
│   │   └── B2E1F3_sa_gt.nii.gz
│   └── ... (more patients)
├── Testing/
│   ├── C3G2H1/
│   │   ├── C3G2H1_sa.nii.gz
│   │   └── C3G2H1_sa_gt.nii.gz
│   └── ... (more patients)
└── 211230_M&Ms_Dataset_information_diagnosis_opendataset.csv
```

## Processing Pipeline

### Step 1: Load Metadata (CSV)

**What it does:**
- Reads the M&Ms metadata CSV file containing patient demographics and clinical information
- Standardizes column names to a consistent format
- Converts ED/ES indices and age to integers

**Example columns:**
```
pid, pathology, vendor_name, vendor, center, ed_index, es_index, age, sex, height, weight
A0S9V9, DCM, SIEMENS, SIEMENS, BER, 5, 13, 62, M, 175, 82
```

**Key info extracted:**
- `pid`: Patient ID
- `ed_index`: Frame index for end-diastole (heart at rest)
- `es_index`: Frame index for end-systole (heart contracted)

### Step 2: Validate Input Files

**What it does:**
- Scans each dataset split directory (train/val/test)
- Checks that both image and label files exist for each patient
- Logs errors for missing files and skips invalid cases

**Files expected per patient:**
- `{pid}_sa.nii.gz`: 4D cardiac image
- `{pid}_sa_gt.nii.gz`: 4D segmentation labels

### Step 3: Load and Extract Critical Frames

**What it does:**
For each patient, loads the 4D data and extracts two specific frames:

1. **End-Diastole (ED)**: Heart at rest, maximum volume
2. **End-Systole (ES)**: Heart contracted, minimum volume

These frames are clinically important for measuring heart function.

**Example:**
```
Raw image shape: (512, 512, 8 slices, 20 frames)
Extract frame 5 → ED image: (512, 512, 8)
Extract frame 13 → ES image: (512, 512, 8)
```

### Step 4: Remap Labels to Standard Anatomy

**What it does:**
Different vendors use different label conventions. This step remaps to a standardized system:

| Original Label | Standard Label | Structure |
|---|---|---|
| 1 | 1 | Right Ventricle (RV) |
| 2 | 2 | Myocardium (MYO) |
| 3 | 3 | Left Ventricle (LV) |

This ensures all downstream processing uses consistent label values regardless of vendor.

### Step 5: Resample to Target Spacing

**What it does:**
Medical images from different vendors have different physical dimensions (voxel spacing). This step standardizes spacing to:

**Target spacing: (1.0 mm, 1.0 mm, 10.0 mm)** in x, y, z directions

**Why this matters:**
- Different vendors scan with different slice thicknesses (5mm to 15mm)
- Consistent spacing ensures ML models see comparable data
- Interpolation is used for continuous images (linear)
- Nearest-neighbor is used for discrete labels (no interpolation)

**Example:**
```
Original spacing: (1.5 mm, 1.5 mm, 8.0 mm)
Resample to: (1.0 mm, 1.0 mm, 10.0 mm)
New dimensions adjusted accordingly
```

### Step 6: Calculate Bounding Box and Crop

**What it does:**
1. Finds the bounding box around the left ventricle (LV)
2. Crops to focus on the heart region, removing background
3. Centers the crop at target size: **192×192 pixels**

**Why this matters:**
- Removes unnecessary background
- Reduces data size (512×512 → 192×192)
- ML models process only relevant cardiac tissue
- Consistent crop location across all patients

**Example:**
```
Original image: 512×512×8 slices
LV bounding box: x=[100:400], y=[150:350], z=[all]
Center crop: 192×192 around LV center
Result: 192×192×8 slices
```

### Step 7: Compute Cardiac Metrics

**What it does:**
Calculates clinically important metrics:

**1. End-Diastolic Volume (EDV)**
- Counts voxels in LV label at ED frame
- Formula: `voxel_count × voxel_volume`
- Unit: mL

**2. End-Systolic Volume (ESV)**
- Counts voxels in LV label at ES frame
- Unit: mL

**3. Ejection Fraction (EF)**
- Formula: `(EDV - ESV) / EDV × 100%`
- Unit: percentage (%)
- Normal range: 50-70%
- Clinical indicator of heart function

**Example:**
```
EDV = 150 mL (heart full of blood)
ESV = 60 mL (heart after contraction)
EF = (150 - 60) / 150 × 100 = 60%
```

### Step 8: Normalize Image Intensities

**What it does:**
- Clips extreme intensity values (outliers)
- Normalizes image intensity to 0-1 range

**Why this matters:**
- Different scanners have different intensity ranges
- Normalization stabilizes ML model training
- Reduces sensitivity to scanner-specific artifacts

### Step 9: Save Preprocessed Files

**What it does:**
Saves multiple versions of preprocessed data:

#### Individual Frames (ED and ES)
```
{pid}_sax_ed.nii.gz        - End-diastole image (192×192×8)
{pid}_sax_ed_gt.nii.gz     - End-diastole labels (192×192×8)
{pid}_sax_es.nii.gz        - End-systole image (192×192×8)
{pid}_sax_es_gt.nii.gz     - End-systole labels (192×192×8)
```

#### Complete Cardiac Cycle (All Frames)
```
{pid}_sax_all.nii.gz       - Full sequence (192×192×8×T, T=num frames)
{pid}_sax_all_gt.nii.gz    - Full sequence labels (192×192×8×T)
```

**Output structure:**
```
output_root/mnms/
├── train/
│   ├── A0S9V9/
│   │   ├── A0S9V9_sax_ed.nii.gz
│   │   ├── A0S9V9_sax_ed_gt.nii.gz
│   │   ├── A0S9V9_sax_es.nii.gz
│   │   ├── A0S9V9_sax_es_gt.nii.gz
│   │   ├── A0S9V9_sax_all.nii.gz
│   │   └── A0S9V9_sax_all_gt.nii.gz
│   └── ... (more patients)
├── val/
│   └── ... (validation split)
├── test/
│   └── ... (test split)
├── train_metadata.csv
├── val_metadata.csv
└── test_metadata.csv
```

### Step 10: Generate Metadata CSV

**What it does:**
Creates a CSV file per split containing all computed metrics and metadata:

**Example output (train_metadata.csv):**
```
pid,pathology,vendor_name,vendor,center,ed_index,es_index,age,sex,height,weight,edv,esv,ef,n_slices,orig_sax_spacing_x,orig_sax_spacing_y,orig_sax_spacing_z
A0S9V9,DCM,SIEMENS,SIEMENS,BER,5,13,62,M,175,82,145.2,62.8,56.8,8,1.5,1.5,8.0
A1D0Q7,NOR,SIEMENS,SIEMENS,BER,6,14,55,F,168,65,178.5,72.1,59.6,9,1.4,1.4,8.0
```

**Computed columns:**
- `edv`: End-diastolic volume (mL)
- `esv`: End-systolic volume (mL)
- `ef`: Ejection fraction (%)
- `n_slices`: Number of cardiac slices
- `orig_sax_spacing_*`: Original spacing values before preprocessing

## Processing Parameters

### Default Configuration
```python
MNMS_SPACING = (1.0, 1.0, 10.0)    # Target voxel spacing (mm)
MNMS_SAX_SLICE_SIZE = (192, 192)   # Target image dimensions
```

## Quality Checks

After preprocessing, verify your output:

### 1. Check File Count
```bash
find output_root/mnms/train -name "*.nii.gz" | wc -l
# Should be: 6 × num_patients (3 pairs × 2 types each)
```

### 2. Check Metadata CSV
```python
import pandas as pd

meta = pd.read_csv("output_root/mnms/train_metadata.csv")
print(f"Cases: {len(meta)}")
print(f"EDV range: {meta['edv'].min():.1f} - {meta['edv'].max():.1f} mL")
print(f"EF range: {meta['ef'].min():.1f} - {meta['ef'].max():.1f}%")
print(f"NaN EF count: {meta['ef'].isna().sum()}")
```

### 3. Visualize Sample
```python
import nibabel as nib
import matplotlib.pyplot as plt

# Load preprocessed image
img = nib.load("output_root/mnms/train/A0S9V9/A0S9V9_sax_ed.nii.gz")
data = img.get_fdata()

# Show middle slice
plt.imshow(data[:, :, 4], cmap='gray')
plt.title("A0S9V9 ED Frame, Middle Slice")
plt.show()
```

## References

- M&Ms Dataset: https://www.ub.edu/mnms/
- NIfTI Format: https://nifti.nimh.nih.gov/
- SimpleITK (processing library): https://simpleitk.org/

## File Reference

**Main Processing Module:**
- `heartfm-data/datasets/mnms.py`: Core preprocessing logic

**Utility Functions:**
- `heartfm-data/sitk_utils.py`: Image resampling, normalization, cropping
