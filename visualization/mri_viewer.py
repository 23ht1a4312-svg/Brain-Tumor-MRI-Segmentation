import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt


def load_mri_image(file_path):
    """
    Load a NIfTI MRI image.
    """
    image = nib.load(file_path)
    image_data = image.get_fdata()

    return image_data


def display_mri_slice(image_data, slice_index=None):
    """
    Display a 2D MRI slice from a 3D MRI volume.
    """

    if image_data.ndim != 3:
        raise ValueError("Expected a 3D MRI volume.")

    if slice_index is None:
        slice_index = image_data.shape[2] // 2

    if not 0 <= slice_index < image_data.shape[2]:
        raise ValueError("Invalid slice index.")

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.imshow(
        image_data[:, :, slice_index].T,
        cmap="gray",
        origin="lower"
    )

    ax.set_title(f"MRI Slice: {slice_index}")
    ax.axis("off")

    return fig