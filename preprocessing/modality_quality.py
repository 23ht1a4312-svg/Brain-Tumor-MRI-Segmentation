
import numpy as np


def assess_mri_quality(image):
    """
    Calculate basic quality indicators for an MRI volume.
    These indicators are not clinical quality scores.
    """

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 3:
        raise ValueError("MRI image must be a 3D volume.")

    finite_mask = np.isfinite(image)

    if not np.any(finite_mask):
        raise ValueError("MRI contains no valid numerical values.")

    valid_image = image[finite_mask]

    nonzero_ratio = np.count_nonzero(valid_image) / valid_image.size

    mean_intensity = float(np.mean(valid_image))
    std_intensity = float(np.std(valid_image))

    return {
        "shape": image.shape,
        "finite_voxel_percentage": round(
            float(np.mean(finite_mask) * 100), 2
        ),
        "nonzero_voxel_percentage": round(
            float(nonzero_ratio * 100), 2
        ),
        "mean_intensity": round(mean_intensity, 4),
        "standard_deviation": round(std_intensity, 4),
        "valid_data": bool(std_intensity > 0)
    }


if __name__ == "__main__":

    print("MRI MODALITY QUALITY TEST")
    print("-" * 35)

    sample_image = np.random.rand(
        64, 64, 64
    ).astype(np.float32)

    results = assess_mri_quality(sample_image)

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\nQuality assessment test completed.")