
import os
import numpy as np
import nibabel as nib


def save_segmentation(
    segmentation,
    reference_nifti,
    output_path
):
    """
    Save a predicted segmentation mask as a NIfTI file.

    The reference MRI provides the spatial affine and header.
    """

    segmentation = np.asarray(segmentation)

    if segmentation.ndim != 3:
        raise ValueError(
            "Segmentation must be a 3D volume."
        )

    if not isinstance(reference_nifti, nib.spatialimages.SpatialImage):
        raise TypeError(
            "Reference must be a loaded NIfTI image."
        )

    if segmentation.shape != reference_nifti.shape[:3]:
        raise ValueError(
            "Segmentation and reference MRI dimensions must match."
        )

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True
    )

    segmentation = segmentation.astype(np.uint8)

    output_image = nib.Nifti1Image(
        segmentation,
        reference_nifti.affine,
        reference_nifti.header
    )

    nib.save(output_image, output_path)

    print("Segmentation saved successfully!")
    print("Output:", output_path)


if __name__ == "__main__":

    print("SEGMENTATION EXPORT TEST")

    sample_data = np.zeros(
        (64, 64, 64),
        dtype=np.uint8
    )

    sample_data[20:40, 20:40, 20:40] = 1

    reference = nib.Nifti1Image(
        np.zeros((64, 64, 64), dtype=np.float32),
        np.eye(4)
    )

    save_segmentation(
        sample_data,
        reference,
        "outputs/test_segmentation.nii.gz"
    )

    print("Export test completed!")
