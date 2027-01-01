import os
import nibabel as nib
import numpy as np

DATASET_DIR = "validation_dataset"

def main():

    print("=" * 50)
    print("BRATS VALIDATION DATASET INSPECTION")
    print("=" * 50)

    nifti_files = []

    for root, dirs, files in os.walk(DATASET_DIR):
        for filename in files:
            if filename.endswith((".nii", ".nii.gz")):
                nifti_files.append(os.path.join(root, filename))

    print("\nTotal NIfTI files:", len(nifti_files))

    segmentation_files = [
        path for path in nifti_files
        if "-seg" in os.path.basename(path).lower()
    ]

    print("Segmentation files:", len(segmentation_files))

    print("\nFirst 15 files:")

    for path in nifti_files[:15]:
        print(os.path.relpath(path, DATASET_DIR))

    if segmentation_files:

        print("\nInspecting segmentation labels:")

        image = nib.load(segmentation_files[0])
        data = np.asanyarray(image.dataobj)

        print("Example segmentation:", os.path.basename(segmentation_files[0]))
        print("Shape:", data.shape)
        print("Labels:", np.unique(data))

    else:

        print("\nNo segmentation masks found.")
        print("Validation data may contain MRI scans without ground-truth labels.")

    print("\nInspection completed.")

if __name__ == "__main__":
    main()