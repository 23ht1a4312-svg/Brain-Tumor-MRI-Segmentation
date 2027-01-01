import os
import numpy as np
import nibabel as nib
import torch

from predict import (
    prepare_mri,
    load_model,
    PATCH_SIZE,
    STRIDE,
    DEVICE
)


PATIENT_FOLDER = (
    "dataset/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData/"
    "BraTS-GLI-00061-001"
)

SEGMENTATION_FILE = os.path.join(
    PATIENT_FOLDER,
    "BraTS-GLI-00061-001-seg.nii.gz"
)

OUTPUT_FILE = "outputs/experiment2_probability_analysis.txt"


def get_starts(size):

    if size < PATCH_SIZE:
        return [0]

    starts = list(
        range(0, size - PATCH_SIZE + 1, STRIDE)
    )

    last = size - PATCH_SIZE

    if starts[-1] != last:
        starts.append(last)

    return starts


def describe_probabilities(name, values):

    print(f"\n{name}")

    print("Voxel count:", values.size)

    print("Mean:", round(float(values.mean()), 6))

    print("Median:", round(float(np.median(values)), 6))

    print(
        "25th percentile:",
        round(float(np.percentile(values, 25)), 6)
    )

    print(
        "75th percentile:",
        round(float(np.percentile(values, 75)), 6)
    )

    for threshold in [0.25, 0.50, 0.75, 0.90]:

        percentage = np.mean(values > threshold) * 100

        print(
            f"Above {threshold}: {percentage:.2f}%"
        )


def main():

    os.makedirs("outputs", exist_ok=True)

    print("Loading MRI...")

    images, _ = prepare_mri(PATIENT_FOLDER)

    print("Loading model...")

    model = load_model()

    _, depth, height, width = images.shape

    padded = np.pad(
        images,
        (
            (0, 0),
            (0, max(0, PATCH_SIZE - depth)),
            (0, max(0, PATCH_SIZE - height)),
            (0, max(0, PATCH_SIZE - width))
        ),
        mode="constant"
    )

    shape = padded.shape[1:]

    probability_sum = np.zeros(
        (4,) + shape,
        dtype=np.float32
    )

    weight_sum = np.zeros(
        shape,
        dtype=np.float32
    )

    starts_d = get_starts(shape[0])
    starts_h = get_starts(shape[1])
    starts_w = get_starts(shape[2])

    total = len(starts_d) * len(starts_h) * len(starts_w)

    print("Total patches:", total)

    patch_number = 0

    with torch.inference_mode():

        for d in starts_d:

            for h in starts_h:

                for w in starts_w:

                    patch_number += 1

                    patch = padded[
                        :,
                        d:d + PATCH_SIZE,
                        h:h + PATCH_SIZE,
                        w:w + PATCH_SIZE
                    ]

                    tensor = torch.from_numpy(
                        patch.copy()
                    ).unsqueeze(0).to(DEVICE)

                    logits, _, _ = model(tensor)

                    probabilities = torch.softmax(
                        logits,
                        dim=1
                    )[0].cpu().numpy()

                    probability_sum[
                        :,
                        d:d + PATCH_SIZE,
                        h:h + PATCH_SIZE,
                        w:w + PATCH_SIZE
                    ] += probabilities

                    weight_sum[
                        d:d + PATCH_SIZE,
                        h:h + PATCH_SIZE,
                        w:w + PATCH_SIZE
                    ] += 1

                    if patch_number % 5 == 0:
                        print(
                            f"Processed {patch_number}/{total}"
                        )

    probability_sum /= np.maximum(
        weight_sum[None, ...],
        1
    )

    probability_sum = probability_sum[
        :,
        :depth,
        :height,
        :width
    ]

    del model

    print("\nLoading ground truth...")

    ground_truth = nib.load(
        SEGMENTATION_FILE
    ).get_fdata().astype(np.uint8)

    if ground_truth.shape != (depth, height, width):
        raise ValueError("Ground-truth and MRI dimensions differ.")

    tumour_probability = probability_sum[1:].sum(axis=0)

    actual_tumour = ground_truth > 0
    actual_background = ground_truth == 0

    predicted = np.argmax(
        probability_sum,
        axis=0
    )

    report = []

    report.append("EXPERIMENT 2: PROBABILITY DIAGNOSTIC")
    report.append("Patient: BraTS-GLI-00061-001")
    report.append("")

    report.append(
        f"Actual tumour voxels: {np.sum(actual_tumour)}"
    )

    report.append(
        f"Actual background voxels: {np.sum(actual_background)}"
    )

    report.append(
        f"Predicted tumour voxels: {np.sum(predicted > 0)}"
    )

    report.append("")

    regions = {
        "INSIDE GROUND-TRUTH TUMOUR": actual_tumour,
        "OUTSIDE GROUND-TRUTH TUMOUR": actual_background
    }

    for region_name, mask in regions.items():

        values = tumour_probability[mask]

        report.append(region_name)

        report.append(
            f"Voxel count: {values.size}"
        )

        report.append(
            f"Mean tumour probability: {values.mean():.6f}"
        )

        report.append(
            f"Median tumour probability: {np.median(values):.6f}"
        )

        for threshold in [0.25, 0.50, 0.75, 0.90]:

            percentage = np.mean(values > threshold) * 100

            report.append(
                f"Above {threshold}: {percentage:.2f}%"
            )

        report.append("")

    for class_id in [1, 2, 3]:

        values = probability_sum[class_id]

        report.append(f"CLASS {class_id}")

        report.append(
            f"Mean probability: {values.mean():.6f}"
        )

        report.append(
            f"Predicted voxels: {np.sum(predicted == class_id)}"
        )

        report.append(
            f"Ground-truth voxels: {np.sum(ground_truth == class_id)}"
        )

        report.append("")

    output = "\n".join(report)

    print("\n" + output)

    with open(OUTPUT_FILE, "w") as file:
        file.write(output)

    print("\nReport saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()