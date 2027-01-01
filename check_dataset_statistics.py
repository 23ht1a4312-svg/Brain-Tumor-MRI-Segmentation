import os
import glob

import nibabel as nib
import numpy as np

DATASET_DIR = "dataset"

MAX_PATIENTS = 20

LABEL_NAMES = {
    0: "Background",
    1: "Tumour class 1",
    2: "Tumour class 2",
    3: "Tumour class 3"
}


def find_segmentation_files(dataset_dir):

    files = []

    for root, dirs, filenames in os.walk(dataset_dir):

        matches = [
            name for name in filenames
            if name.endswith("-seg.nii.gz")
        ]

        for name in matches:
            files.append(os.path.join(root, name))

    return sorted(files)


def main():

    print("=" * 60)
    print("BRATS DATASET STATISTICS")
    print("=" * 60)

    segmentation_files = find_segmentation_files(
        DATASET_DIR
    )

    if not segmentation_files:

        print("No segmentation files found.")
        return

    print("\nTotal labelled patients:", len(segmentation_files))

    selected_files = segmentation_files[:MAX_PATIENTS]

    print("Patients being inspected:", len(selected_files))

    total_counts = {
        label: 0 for label in LABEL_NAMES
    }

    for index, file_path in enumerate(selected_files):

        print(
            f"\nInspecting patient {index + 1}/"
            f"{len(selected_files)}"
        )

        segmentation = nib.load(file_path).get_fdata()

        labels, counts = np.unique(
            segmentation,
            return_counts=True
        )

        patient_counts = dict(zip(labels.astype(int), counts))

        for label in LABEL_NAMES:

            count = int(patient_counts.get(label, 0))

            total_counts[label] += count

            print(
                f"{LABEL_NAMES[label]}: {count:,} voxels"
            )

    print("\n" + "=" * 60)
    print("COMBINED STATISTICS")
    print("=" * 60)

    total_voxels = sum(total_counts.values())

    for label, count in total_counts.items():

        percentage = (
            100.0 * count / total_voxels
            if total_voxels > 0 else 0
        )

        print(
            f"{LABEL_NAMES[label]}: "
            f"{count:,} voxels "
            f"({percentage:.4f}%)"
        )

    print("\nStatistics inspection completed.")


if __name__ == "__main__":
    main()