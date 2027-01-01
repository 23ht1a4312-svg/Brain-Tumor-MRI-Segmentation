import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Patient and file paths
patient = "BraTS-GLI-00061-001"

base = Path("dataset/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData") / patient

flair_path = base / f"{patient}-t2f.nii.gz"
ground_truth_path = base / f"{patient}-seg.nii.gz"
prediction_path = Path("outputs/experiment2_00061_prediction.nii.gz")

SLICE = 77

# Check files
for path in [flair_path, ground_truth_path, prediction_path]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

print("Loading MRI and segmentation files...")

flair_img = nib.load(str(flair_path))
gt_img = nib.load(str(ground_truth_path))
pred_img = nib.load(str(prediction_path))

flair = flair_img.get_fdata()
ground_truth = gt_img.get_fdata()
prediction = pred_img.get_fdata()

# Check dimensions
if flair.shape != ground_truth.shape or flair.shape != prediction.shape:
    raise ValueError("MRI, ground truth and prediction shapes do not match.")

if not np.allclose(flair_img.affine, gt_img.affine):
    raise ValueError("MRI and ground truth affine matrices do not match.")

if not np.allclose(flair_img.affine, pred_img.affine):
    raise ValueError("MRI and prediction affine matrices do not match.")

if SLICE >= flair.shape[2]:
    raise ValueError("Selected slice is outside the volume.")

# Extract same slice from all volumes
mri_slice = np.rot90(flair[:, :, SLICE])
gt_slice = np.rot90(ground_truth[:, :, SLICE])
pred_slice = np.rot90(prediction[:, :, SLICE])

# Display range
nonzero = mri_slice[mri_slice > 0]

if len(nonzero) > 0:
    vmin, vmax = np.percentile(nonzero, [1, 99])
else:
    vmin, vmax = 0, 1

# Create three-panel comparison
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Original MRI
axes[0].imshow(mri_slice, cmap="gray", vmin=vmin, vmax=vmax)
axes[0].set_title("Original FLAIR MRI")

# Ground truth overlay
axes[1].imshow(mri_slice, cmap="gray", vmin=vmin, vmax=vmax)

gt_wt = np.isin(gt_slice, [1, 2, 3])
gt_tc = np.isin(gt_slice, [1, 3])
gt_et = gt_slice == 3

axes[1].contourf(
    gt_wt.astype(float),
    levels=[0.5, 1.5],
    colors=["red"],
    alpha=0.35
)

axes[1].contour(
    gt_tc.astype(float),
    levels=[0.5],
    colors=["yellow"],
    linewidths=1.5
)

axes[1].contour(
    gt_et.astype(float),
    levels=[0.5],
    colors=["cyan"],
    linewidths=1.5
)

axes[1].set_title("Ground Truth Segmentation")

# Model prediction overlay
axes[2].imshow(mri_slice, cmap="gray", vmin=vmin, vmax=vmax)

pred_wt = np.isin(pred_slice, [1, 2, 3])
pred_tc = np.isin(pred_slice, [1, 3])
pred_et = pred_slice == 3

axes[2].contourf(
    pred_wt.astype(float),
    levels=[0.5, 1.5],
    colors=["red"],
    alpha=0.35
)

axes[2].contour(
    pred_tc.astype(float),
    levels=[0.5],
    colors=["yellow"],
    linewidths=1.5
)

axes[2].contour(
    pred_et.astype(float),
    levels=[0.5],
    colors=["cyan"],
    linewidths=1.5
)

axes[2].set_title("Experiment 2 Prediction")

for ax in axes:
    ax.axis("off")

fig.suptitle(
    f"Brain Tumour Segmentation Comparison - Slice {SLICE}",
    fontsize=15
)

plt.tight_layout()

output_path = Path("outputs/experiment2_ground_truth_comparison.png")
plt.savefig(output_path, dpi=200, bbox_inches="tight")

print(f"\nComparison image saved to: {output_path}")

plt.show()