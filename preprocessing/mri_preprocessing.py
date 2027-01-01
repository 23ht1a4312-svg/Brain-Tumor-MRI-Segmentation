
import numpy as np
import torch
import torch.nn.functional as F


def normalize_mri(image):
    """
    Apply Z-score normalization to a 3D MRI volume.
    Background voxels are kept at zero.
    """

    image = image.astype(np.float32)

    nonzero = image != 0

    if not np.any(nonzero):
        return image

    mean = image[nonzero].mean()
    std = image[nonzero].std()

    image[nonzero] = (
        image[nonzero] - mean
    ) / (std + 1e-8)

    return image


def resize_mri(image, target_size=(64, 64, 64)):
    """
    Resize a 3D MRI volume using trilinear interpolation.
    """

    tensor = torch.from_numpy(
        image.astype(np.float32)
    ).unsqueeze(0).unsqueeze(0)

    resized = F.interpolate(
        tensor,
        size=target_size,
        mode="trilinear",
        align_corners=False
    )

    return resized.squeeze(0).squeeze(0).numpy()


def resize_mask(mask, target_size=(64, 64, 64)):
    """
    Resize segmentation mask using nearest-neighbour interpolation.
    """

    tensor = torch.from_numpy(
        mask.astype(np.float32)
    ).unsqueeze(0).unsqueeze(0)

    resized = F.interpolate(
        tensor,
        size=target_size,
        mode="nearest"
    )

    return resized.squeeze(0).squeeze(0).numpy().astype(
        np.int64
    )


def preprocess_mri(image, target_size=(64, 64, 64)):
    """
    Normalize and resize one MRI modality.
    """

    image = normalize_mri(image)

    image = resize_mri(
        image,
        target_size
    )

    return torch.from_numpy(
        image.astype(np.float32)
    )


def preprocess_label(mask, target_size=(64, 64, 64)):
    """
    Resize segmentation labels without changing class IDs.
    """

    mask = resize_mask(
        mask,
        target_size
    )

    return torch.from_numpy(mask)


if __name__ == "__main__":

    print("Testing 3D MRI preprocessing...")

    sample_mri = np.random.rand(
        128, 128, 128
    ).astype(np.float32)

    sample_mask = np.random.randint(
        0, 4, (128, 128, 128)
    ).astype(np.int64)

    processed_image = preprocess_mri(sample_mri)

    processed_mask = preprocess_label(sample_mask)

    print("\nPreprocessing test successful!")

    print("MRI shape:", processed_image.shape)
    print("Mask shape:", processed_mask.shape)
    print("MRI data type:", processed_image.dtype)
    print("Mask data type:", processed_mask.dtype)
