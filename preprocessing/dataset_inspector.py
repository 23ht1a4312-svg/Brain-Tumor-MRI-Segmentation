
import os
import nibabel as nib
import numpy as np

from collections import Counter

DATASET_DIR = "dataset"

MRI_EXTENSIONS = (".nii", ".nii.gz")


def inspect_dataset():

    print("=" * 50)
    print("BRATS DATASET INSPECTION")
    print("=" * 50)

    if not os.path.exists(DATASET_DIR):
        print("Dataset folder does not exist.")
        return

    nifti_files = []

    for root, dirs, files in os.walk(DATASET_DIR):

        for filename in files:

            if filename.lower().endswith(MRI_EXTENSIONS):

                nifti_files.append(
                    os.path.join(root, filename)
                )

    if not nifti_files:

        print("No NIfTI files found.")
        print("Dataset may still be downloading or extracting.")
        return

    print("\nTotal NIfTI files:", len(nifti_files))

    print("\nFirst 20 files:")

    for path in nifti_files[:20]:
        print(os.path.relpath(path, DATASET_DIR))

    print("\nInspecting MRI dimensions and labels...")

    for path in nifti_files[:10]:

        print("\nFile:", os.path.basename(path))

        try:

            image = nib.load(path)

            print("Shape:", image.shape)
            print("Voxel spacing:", image.header.get_zooms()[:3])

            if "-seg" in os.path.basename(path).lower():

                data = np.asanyarray(image.dataobj)

                print(
                    "Segmentation labels:",
                    np.unique(data)
                )

        except Exception as error:

            print("Unable to inspect:", error)

    print("\n" + "=" * 50)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    inspect_dataset()