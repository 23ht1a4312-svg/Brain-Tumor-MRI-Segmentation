import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt
)


def dice_score(prediction, ground_truth):
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    pred_count = np.sum(prediction)
    gt_count = np.sum(ground_truth)

    if pred_count == 0 and gt_count == 0:
        return None

    intersection = np.sum(prediction & ground_truth)

    return (2.0 * intersection) / (pred_count + gt_count)


def sensitivity_score(prediction, ground_truth):
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    true_positive = np.sum(prediction & ground_truth)
    false_negative = np.sum(~prediction & ground_truth)

    denominator = true_positive + false_negative

    if denominator == 0:
        return None

    return true_positive / denominator


def specificity_score(prediction, ground_truth):
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    true_negative = np.sum(~prediction & ~ground_truth)
    false_positive = np.sum(prediction & ~ground_truth)

    denominator = true_negative + false_positive

    if denominator == 0:
        return None

    return true_negative / denominator


def hd95_score(prediction, ground_truth, spacing):
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    pred_count = np.sum(prediction)
    gt_count = np.sum(ground_truth)

    if pred_count == 0 and gt_count == 0:
        return 0.0

    if pred_count == 0 or gt_count == 0:
        return None

    structure = np.ones((3, 3, 3), dtype=bool)

    pred_surface = prediction & ~binary_erosion(
        prediction,
        structure=structure,
        border_value=0
    )

    gt_surface = ground_truth & ~binary_erosion(
        ground_truth,
        structure=structure,
        border_value=0
    )

    distance_to_gt = distance_transform_edt(
        ~gt_surface,
        sampling=spacing
    )

    distance_to_pred = distance_transform_edt(
        ~pred_surface,
        sampling=spacing
    )

    distances_pred_to_gt = distance_to_gt[pred_surface]
    distances_gt_to_pred = distance_to_pred[gt_surface]

    all_distances = np.concatenate([
        distances_pred_to_gt,
        distances_gt_to_pred
    ])

    return float(np.percentile(all_distances, 95))


def format_metric(value):
    if value is None:
        return "N/A"

    if not np.isfinite(value):
        return "N/A"

    return f"{value:.5f}"


def evaluate_region(prediction, ground_truth, spacing, region_name):
    dice = dice_score(prediction, ground_truth)
    hd95 = hd95_score(prediction, ground_truth, spacing)
    sensitivity = sensitivity_score(prediction, ground_truth)
    specificity = specificity_score(prediction, ground_truth)

    return {
        "region": region_name,
        "dice": dice,
        "hd95": hd95,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "predicted_voxels": int(np.sum(prediction)),
        "ground_truth_voxels": int(np.sum(ground_truth))
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate brain tumour MRI segmentation."
    )

    parser.add_argument(
        "--prediction",
        required=True,
        help="Path to predicted segmentation NIfTI file."
    )

    parser.add_argument(
        "--ground-truth",
        required=True,
        help="Path to ground-truth segmentation NIfTI file."
    )

    args = parser.parse_args()

    prediction_path = Path(args.prediction)
    ground_truth_path = Path(args.ground_truth)

    if not prediction_path.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {prediction_path}"
        )

    if not ground_truth_path.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {ground_truth_path}"
        )

    print("\nLoading prediction and ground truth...")

    prediction_img = nib.load(str(prediction_path))
    ground_truth_img = nib.load(str(ground_truth_path))

    prediction = np.asarray(
        prediction_img.dataobj
    ).astype(np.int16)

    ground_truth = np.asarray(
        ground_truth_img.dataobj
    ).astype(np.int16)

    if prediction.shape != ground_truth.shape:
        raise ValueError(
            "Prediction and ground-truth shapes do not match."
        )

    if not np.allclose(
        prediction_img.affine,
        ground_truth_img.affine,
        atol=1e-4
    ):
        raise ValueError(
            "Prediction and ground-truth affine matrices do not match."
        )

    valid_labels = {0, 1, 2, 3}

    if not set(np.unique(prediction)).issubset(valid_labels):
        raise ValueError("Prediction contains unexpected labels.")

    if not set(np.unique(ground_truth)).issubset(valid_labels):
        raise ValueError("Ground truth contains unexpected labels.")

    spacing = nib.affines.voxel_sizes(
        ground_truth_img.affine
    )

    print(f"Volume shape: {prediction.shape}")
    print(f"Voxel spacing: {spacing}")
    print(f"Prediction labels: {np.unique(prediction)}")
    print(f"Ground-truth labels: {np.unique(ground_truth)}")

    # BraTS tumour regions:
    # WT = labels 1, 2, 3
    # TC = labels 1, 3
    # ET = label 3

    regions = {
        "Whole Tumour (WT)": ([1, 2, 3]),
        "Tumour Core (TC)": ([1, 3]),
        "Enhancing Tumour (ET)": ([3])
    }

    results = []

    for region_name, labels in regions.items():

        prediction_mask = np.isin(prediction, labels)
        ground_truth_mask = np.isin(ground_truth, labels)

        result = evaluate_region(
            prediction_mask,
            ground_truth_mask,
            spacing,
            region_name
        )

        results.append(result)

    report_lines = []

    report_lines.append(
        "BRAIN TUMOUR SEGMENTATION EVALUATION"
    )
    report_lines.append("=" * 60)

    report_lines.append(
        f"Prediction: {prediction_path}"
    )
    report_lines.append(
        f"Ground truth: {ground_truth_path}"
    )

    report_lines.append(
        f"Volume shape: {prediction.shape}"
    )
    report_lines.append(
        f"Voxel spacing: {spacing}"
    )

    report_lines.append("")
    report_lines.append("=" * 60)

    for result in results:

        report_lines.append("")
        report_lines.append(result["region"])
        report_lines.append("-" * 40)

        report_lines.append(
            f"Dice Score: {format_metric(result['dice'])}"
        )

        report_lines.append(
            f"HD95 (mm): {format_metric(result['hd95'])}"
        )

        report_lines.append(
            f"Sensitivity: {format_metric(result['sensitivity'])}"
        )

        report_lines.append(
            f"Specificity: {format_metric(result['specificity'])}"
        )

        report_lines.append(
            f"Predicted Voxels: {result['predicted_voxels']}"
        )

        report_lines.append(
            f"Ground Truth Voxels: {result['ground_truth_voxels']}"
        )

    report_lines.append("")
    report_lines.append("=" * 60)

    report = "\n".join(report_lines)

    print("\n" + report)

    output_directory = Path("outputs")
    output_directory.mkdir(exist_ok=True)

    prediction_name = prediction_path.stem

    if prediction_name.endswith(".nii"):
        prediction_name = prediction_name[:-4]

    report_path = (
        output_directory /
        f"{prediction_name}_evaluation.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\nEvaluation report saved successfully:")
    print(report_path)


if __name__ == "__main__":
    main()