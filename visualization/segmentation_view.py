
import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt


def load_nifti(file_path):

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    image = nib.load(file_path)

    return image.get_fdata(), image


def display_segmentation(
    mri_image,
    segmentation_mask,
    slice_index=None
):

    if mri_image.ndim != 3:
        raise ValueError("MRI image must be 3D.")

    if segmentation_mask.ndim != 3:
        raise ValueError("Segmentation mask must be 3D.")

    if mri_image.shape != segmentation_mask.shape:
        raise ValueError(
            "MRI and segmentation shapes must match."
        )

    if slice_index is None:
        slice_index = mri_image.shape[2] // 2

    if not 0 <= slice_index < mri_image.shape[2]:
        raise ValueError("Invalid slice index.")

    mri_slice = mri_image[:, :, slice_index]

    mask_slice = segmentation_mask[:, :, slice_index]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10)
    )

    # Original MRI
    axes[0, 0].imshow(
        np.rot90(mri_slice),
        cmap="gray"
    )

    axes[0, 0].set_title("Original MRI")
    axes[0, 0].axis("off")

    # Complete tumour overlay
    axes[0, 1].imshow(
        np.rot90(mri_slice),
        cmap="gray"
    )

    axes[0, 1].imshow(
        np.ma.masked_where(
            mask_slice == 0,
            mask_slice
        ),
        cmap="jet",
        alpha=0.5,
        vmin=1,
        vmax=3,
        interpolation="nearest"
    )

    axes[0, 1].set_title("Predicted Tumour Segmentation")
    axes[0, 1].axis("off")

    # Tumour core regions (classes 1 and 3)
    core_mask = np.isin(
        mask_slice,
        [1, 3]
    )

    axes[1, 0].imshow(
        np.rot90(mri_slice),
        cmap="gray"
    )

    axes[1, 0].imshow(
        np.rot90(
            np.ma.masked_where(
                ~core_mask,
                core_mask
            )
        ),
        cmap="autumn",
        alpha=0.6
    )

    axes[1, 0].set_title("Predicted Tumour Core")
    axes[1, 0].axis("off")

    # Enhancing tumour (class 3)
    enhancing_mask = mask_slice == 3

    axes[1, 1].imshow(
        np.rot90(mri_slice),
        cmap="gray"
    )

    axes[1, 1].imshow(
        np.rot90(
            np.ma.masked_where(
                ~enhancing_mask,
                enhancing_mask
            )
        ),
        cmap="spring",
        alpha=0.7
    )

    axes[1, 1].set_title("Predicted Enhancing Tumour")
    axes[1, 1].axis("off")

    plt.suptitle(
        f"Brain Tumour Segmentation - Slice {slice_index}",
        fontsize=15
    )

    plt.tight_layout()

    return fig


def main():

    patient_folder = (
        "dataset/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/"
        "BraTS-GLI-00000-000"
    )

    prediction_path = (
        "outputs/predicted_segmentation.nii.gz"
    )

    # Load FLAIR MRI.
    flair_path = os.path.join(
        patient_folder,
        "BraTS-GLI-00000-000-t2f.nii.gz"
    )

    print("Loading original MRI...")

    mri_image, reference = load_nifti(
        flair_path
    )

    print("Loading predicted segmentation...")

    segmentation_mask, prediction_image = load_nifti(
        prediction_path
    )

    if not np.allclose(
        reference.affine,
        prediction_image.affine
    ):

        raise ValueError(
            "MRI and prediction spatial orientations do not match."
        )

    if mri_image.shape != segmentation_mask.shape:

        raise ValueError(
            "MRI and prediction dimensions do not match."
        )

    print("MRI shape:", mri_image.shape)

    print("Prediction shape:", segmentation_mask.shape)

    print(
        "Predicted classes:",
        np.unique(segmentation_mask)
    )

    # Select a slice containing predicted tumour if possible.
    tumour_slices = np.where(
        np.any(segmentation_mask > 0, axis=(0, 1))
    )[0]

    if len(tumour_slices) > 0:

        slice_index = int(
            tumour_slices[len(tumour_slices) // 2]
        )

    else:

        slice_index = mri_image.shape[2] // 2

    print("Displaying slice:", slice_index)

    figure = display_segmentation(
        mri_image,
        segmentation_mask,
        slice_index
    )

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    figure.savefig(
        "outputs/segmentation_visualization.png",
        dpi=200,
        bbox_inches="tight"
    )

    print(
        "Visualization saved:",
        "outputs/segmentation_visualization.png"
    )

    plt.show()


if __name__ == "__main__":

    main()