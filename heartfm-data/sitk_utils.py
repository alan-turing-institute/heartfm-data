from __future__ import annotations

from typing import Tuple

import numpy as np
import SimpleITK as sitk  # noqa: N813


def resample_spacing_3d(
    image: sitk.Image, is_label: bool, target_spacing: Tuple[float, float, float]
) -> sitk.Image:
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    original_origin = image.GetOrigin()

    if len(original_spacing) != 3 or len(target_spacing) != 3:
        raise ValueError(
            "This function supports 3D images only. "
            f"Original spacing {original_spacing} and target spacing {target_spacing} should have 3 elements."
        )

    resample_target_size = tuple(
        int(np.round(orig_sh * orig_sp / trg_sp))
        for orig_sh, orig_sp, trg_sp in zip(
            original_size, original_spacing, target_spacing
        )
    )
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear

    transform = sitk.Transform()
    target_origin = [
        x + 0.5 * (target_spacing[i] - original_spacing[i])
        for i, x in enumerate(original_origin)
    ]
    target_direction = image.GetDirection()

    return sitk.Resample(
        image,
        size=resample_target_size,
        transform=transform,
        interpolator=interpolator,
        outputOrigin=target_origin,
        outputSpacing=target_spacing,
        outputDirection=target_direction,
        defaultPixelValue=0,
        outputPixelType=image.GetPixelID(),
        useNearestNeighborExtrapolator=False,
    )


def clip_and_normalise_intensity_3d(
    image: sitk.Image,
    intensity_range: Tuple[float, float] | None,
) -> sitk.Image:
    if len(image.GetSize()) != 3:
        raise ValueError(
            f"This function supports 3D images only. Image size {image.GetSize()} should have 3 elements."
        )

    if intensity_range is None:
        image_array = sitk.GetArrayFromImage(image)
        intensity_range = (
            float(np.percentile(image_array, 0.95)),
            float(np.percentile(image_array, 99.5)),
        )

    image = sitk.Clamp(
        image,
        lowerBound=intensity_range[0],
        upperBound=intensity_range[1],
    )

    image = sitk.Normalize(image)
    image = sitk.RescaleIntensity(image, outputMinimum=0, outputMaximum=1)
    return image


def get_invalid_bounding_box(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ndim_spatial = len(mask.shape)
    bbox_min = -np.ones(ndim_spatial, np.int32)
    bbox_max = -np.ones(ndim_spatial, np.int32)
    return bbox_min, bbox_max


def get_valid_binary_mask_bounding_box(
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ndim_spatial = len(mask.shape)
    bbox_min = []
    bbox_max = []
    for axes_to_reduce in range(ndim_spatial):
        axes = tuple(i for i in range(ndim_spatial) if i != axes_to_reduce)
        mask_reduced = np.amax(mask, axis=axes)
        bbox_min_axis = int(np.argmax(mask_reduced))
        bbox_max_axis = int(mask_reduced.shape[0] - np.argmax(np.flip(mask_reduced)))
        bbox_min.append(bbox_min_axis)
        bbox_max.append(bbox_max_axis)
    return np.stack(bbox_min), np.stack(bbox_max)


def get_binary_mask_bounding_box(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if mask.dtype != np.bool_:
        mask = mask > 0

    if np.any(mask):
        return get_valid_binary_mask_bounding_box(mask)
    return get_invalid_bounding_box(mask)


def get_center_crop_size_from_1d_bbox(
    bbox_min: int,
    bbox_max: int,
    current_length: int,
    target_length: int,
) -> tuple[int, int]:
    if bbox_min < 0 or bbox_max > current_length:
        raise ValueError("Label index out of range.")

    if current_length <= target_length:
        return 0, 0

    label_center = (bbox_max - 1 + bbox_min) / 2.0
    bbox_lower = int(np.ceil(label_center - target_length / 2.0))
    bbox_upper = bbox_lower + target_length
    bbox_lower = max(bbox_lower, 0)
    if bbox_upper > current_length:
        bbox_lower -= bbox_upper - current_length
    crop_lower = bbox_lower
    crop_upper = current_length - target_length - crop_lower
    return crop_lower, crop_upper


def get_center_crop_size_from_bbox(
    bbox_min: tuple[int, ...] | np.ndarray,
    bbox_max: tuple[int, ...] | np.ndarray,
    current_size: tuple[int, ...],
    target_size: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    crop_lower = []
    crop_upper = []
    for i, current_length in enumerate(current_size):
        crop_lower_i, crop_upper_i = get_center_crop_size_from_1d_bbox(
            bbox_min=int(bbox_min[i]),
            bbox_max=int(bbox_max[i]),
            current_length=current_length,
            target_length=target_size[i],
        )
        crop_lower.append(crop_lower_i)
        crop_upper.append(crop_upper_i)
    return tuple(crop_lower), tuple(crop_upper)


def cast_to_uint8(image: sitk.Image) -> sitk.Image:
    return sitk.Cast(image * 255, sitk.sitkUInt8)
