import os
import numpy as np
import nibabel as nib

DATASET_DIR = "dataset"

LABELS = [0, 1, 2, 3]

NAMES = {
    0: "Background",
    1: "Tumour class 1",
    2: "Tumour class 2",
    3: "Tumour class 3"
}


def main():

    print("=" * 65)
    print("FULL BRATS DATASET STATISTICS")
    print("=" * 65)

    patient_files = []

    for root, dirs, files in os.walk(DATASET_DIR):

        for filename in files:

            if filename.endswith("-seg.nii.gz"):

                patient_files.append(
                    os.path.join(root, filename)
                )

    patient_files.sort()

    print("\nTotal patients:", len(patient_files))

    patient_counts = {
        label: [] for label in LABELS
    }

    total_counts = {
        label: 0 for label in LABELS
    }

    for index, file_path in enumerate(patient_files):

        segmentation = nib.load(file_path).get_fdata()

        labels, counts = np.unique(
            segmentation.astype(np.uint8),
            return_counts=True
        )

        counts_dict = dict(zip(labels, counts))

        for label in LABELS:

            count = int(counts_dict.get(label, 0))

            patient_counts[label].append(count)

            total_counts[label] += count

        if (index + 1) % 100 == 0:

            print(
                f"Processed {index + 1}/"
                f"{len(patient_files)} patients"
            )

    print("\n" + "=" * 65)
    print("OVERALL VOXEL DISTRIBUTION")
    print("=" * 65)

    total_voxels = sum(total_counts.values())

    for label in LABELS:

        count = total_counts[label]

        percentage = (
            100 * count / total_voxels
            if total_voxels else 0
        )

        print(
            f"{NAMES[label]}: "
            f"{count:,} voxels "
            f"({percentage:.4f}%)"
        )

    print("\n" + "=" * 65)
    print("PATIENT-LEVEL CLASS DISTRIBUTION")
    print("=" * 65)

    for label in [1, 2, 3]:

        values = np.array(
            patient_counts[label]
        )

        print(f"\n{NAMES[label]}")

        print(
            "Patients containing class:",
            int(np.sum(values > 0))
        )

        print(
            "Patients without class:",
            int(np.sum(values == 0))
        )

        print(
            "Average voxels per patient:",
            round(float(np.mean(values)), 2)
        )

        print(
            "Minimum voxels:",
            int(np.min(values))
        )

        print(
            "Maximum voxels:",
            int(np.max(values))
        )

        print(
            "Median voxels:",
            round(float(np.median(values)), 2)
        )

    print("\nFull dataset inspection completed.")


if __name__ == "__main__":
    main()