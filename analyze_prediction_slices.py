import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# File paths
patient = "BraTS-GLI-00061-001"

base = Path("dataset/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData") / patient

flair_path = base / f"{patient}-t2f.nii.gz"
gt_path = base / f"{patient}-seg.nii.gz"
pred_path = Path("outputs/experiment2_00061_prediction.nii.gz")

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

# Load data
print("Loading MRI, ground truth and prediction...")

flair = nib.load(str(flair_path)).get_fdata()
ground_truth = nib.load(str(gt_path)).get_fdata()
prediction = nib.load(str(pred_path)).get_fdata()

if flair.shape != ground_truth.shape or flair.shape != prediction.shape:
    raise ValueError("Volume shapes do not match.")

# Whole tumour masks
gt_wt = np.isin(ground_truth, [1, 2, 3])
pred_wt = np.isin(prediction, [1, 2, 3])

# Approximate MRI support mask.
# This is not a medically validated brain mask.
brain_support = np.isfinite(flair) & (flair > 0)

# Slice-by-slice measurements
results = []

for z in range(flair.shape[2]):

    gt_count = int(np.sum(gt_wt[:, :, z]))
    pred_count = int(np.sum(pred_wt[:, :, z]))

    outside_count = int(
        np.sum(pred_wt[:, :, z] & ~brain_support[:, :, z])
    )

    intersection = int(
        np.sum(gt_wt[:, :, z] & pred_wt[:, :, z])
    )

    denominator = gt_count + pred_count

    dice = (
        2 * intersection / denominator
        if denominator > 0 else np.nan
    )

    results.append({
        "Slice": z,
        "Ground_Truth_WT": gt_count,
        "Predicted_WT": pred_count,
        "Predicted_Outside_MRI_Support": outside_count,
        "Dice": dice
    })

df = pd.DataFrame(results)

# Save CSV
csv_path = output_dir / "experiment2_slice_analysis.csv"
df.to_csv(csv_path, index=False)

print("\nSLICE ANALYSIS SUMMARY")
print("=" * 60)

print("Total ground-truth WT voxels:", int(df["Ground_Truth_WT"].sum()))
print("Total predicted WT voxels:", int(df["Predicted_WT"].sum()))
print(
    "Predicted voxels outside approximate MRI support:",
    int(df["Predicted_Outside_MRI_Support"].sum())
)

print("\nSlices with the highest predicted tumour volume:")
print(
    df.sort_values("Predicted_WT", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\nSlices containing the most ground-truth tumour:")
print(
    df.sort_values("Ground_Truth_WT", ascending=False)
    .head(10)
    .to_string(index=False)
)

# Plot 1: Tumour volume by slice
plt.figure(figsize=(14, 6))

plt.plot(
    df["Slice"],
    df["Ground_Truth_WT"],
    label="Ground Truth WT"
)

plt.plot(
    df["Slice"],
    df["Predicted_WT"],
    label="Predicted WT"
)

plt.xlabel("Axial Slice")
plt.ylabel("Tumour Voxels")
plt.title("Ground Truth vs Experiment 2 Prediction")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "experiment2_slice_volume.png",
    dpi=200
)

# Plot 2: Slice-wise Dice
plt.figure(figsize=(14, 5))

plt.plot(df["Slice"], df["Dice"])

plt.xlabel("Axial Slice")
plt.ylabel("Dice Score")
plt.title("Experiment 2 Slice-wise WT Dice")
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "experiment2_slice_dice.png",
    dpi=200
)

plt.show()

print("\nAnalysis completed.")
print("CSV saved:", csv_path)
print("Volume graph saved: outputs/experiment2_slice_volume.png")
print("Dice graph saved: outputs/experiment2_slice_dice.png")