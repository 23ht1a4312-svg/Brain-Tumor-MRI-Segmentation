import os
import argparse
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from models.hybrid_swin_unet import HybridSwinUNet3D


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_CHECKPOINT = "checkpoints/experiment2_best_model.pth"

PATCH_SIZE = 64
STRIDE = 48

MODALITY_SUFFIXES = {
    "T1": "-t1n.nii.gz",
    "T1CE": "-t1c.nii.gz",
    "T2": "-t2w.nii.gz",
    "FLAIR": "-t2f.nii.gz"
}

DEVICE = torch.device("cpu")


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_image(image):

    image = image.astype(np.float32)

    nonzero = image != 0

    if np.any(nonzero):

        mean = image[nonzero].mean()
        std = image[nonzero].std()

        image[nonzero] = (
            image[nonzero] - mean
        ) / (std + 1e-8)

    return image


# ============================================================
# FIND MRI FILES
# ============================================================

def find_modalities(patient_folder):

    modality_files = {}

    for modality, suffix in MODALITY_SUFFIXES.items():

        matches = [
            os.path.join(patient_folder, name)
            for name in os.listdir(patient_folder)
            if name.endswith(suffix)
        ]

        if len(matches) != 1:

            raise FileNotFoundError(
                f"Expected exactly one {modality} file, "
                f"but found {len(matches)}."
            )

        modality_files[modality] = matches[0]

    return modality_files


# ============================================================
# LOAD FOUR MRI MODALITIES
# ============================================================

def prepare_mri(patient_folder):

    modality_files = find_modalities(patient_folder)

    images = []

    reference_image = None
    reference_shape = None

    for modality in ["T1", "T1CE", "T2", "FLAIR"]:

        file_path = modality_files[modality]

        nifti_image = nib.load(file_path)

        image_data = nifti_image.get_fdata().astype(
            np.float32
        )

        if reference_shape is None:

            reference_shape = image_data.shape
            reference_image = nifti_image

        else:

            if image_data.shape != reference_shape:

                raise ValueError(
                    "MRI modality dimensions do not match."
                )

            if not np.allclose(
                nifti_image.affine,
                reference_image.affine,
                atol=1e-4
            ):

                raise ValueError(
                    "MRI modality affine matrices do not match."
                )

        image_data = normalize_image(image_data)

        images.append(image_data)

    images = np.stack(images, axis=0)

    return images, reference_image


# ============================================================
# GENERATE PATCH POSITIONS
# ============================================================

def get_patch_starts(volume_size):

    if volume_size < PATCH_SIZE:

        return [0]

    starts = list(
        range(
            0,
            volume_size - PATCH_SIZE + 1,
            STRIDE
        )
    )

    last_start = volume_size - PATCH_SIZE

    if starts[-1] != last_start:

        starts.append(last_start)

    return starts


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(checkpoint_path):

    checkpoint_path = Path(checkpoint_path)

    print("\nLoading segmentation model...")

    if not checkpoint_path.is_file():

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = HybridSwinUNet3D().to(DEVICE)

    checkpoint = torch.load(
        str(checkpoint_path),
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:

        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    experiment_name = checkpoint.get(
        "experiment_name",
        checkpoint_path.stem
    )

    print("Checkpoint:", checkpoint_path)
    print("Experiment:", experiment_name)

    print(
        "Trained epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    print(
        "Validation Dice:",
        checkpoint.get("validation_dice", "Unknown")
    )

    print("Model loaded successfully.")

    return model


# ============================================================
# INTERNAL SLIDING WINDOW INFERENCE
# ============================================================

def _sliding_window_inference(model, images):

    _, depth, height, width = images.shape

    pad_d = max(0, PATCH_SIZE - depth)
    pad_h = max(0, PATCH_SIZE - height)
    pad_w = max(0, PATCH_SIZE - width)

    padded_images = np.pad(
        images,
        (
            (0, 0),
            (0, pad_d),
            (0, pad_h),
            (0, pad_w)
        ),
        mode="constant"
    )

    padded_shape = padded_images.shape[1:]

    d_starts = get_patch_starts(padded_shape[0])
    h_starts = get_patch_starts(padded_shape[1])
    w_starts = get_patch_starts(padded_shape[2])

    total_patches = (
        len(d_starts)
        * len(h_starts)
        * len(w_starts)
    )

    print("\nFull MRI volume:", images.shape)
    print("Patches required:", total_patches)

    accumulated_logits = np.zeros(
        (4,) + padded_shape,
        dtype=np.float32
    )

    accumulated_weights = np.zeros(
        padded_shape,
        dtype=np.float32
    )

    patch_number = 0

    start_time = time.time()

    with torch.inference_mode():

        for d in d_starts:

            for h in h_starts:

                for w in w_starts:

                    patch_number += 1

                    patch = padded_images[
                        :,
                        d:d + PATCH_SIZE,
                        h:h + PATCH_SIZE,
                        w:w + PATCH_SIZE
                    ]

                    input_tensor = torch.from_numpy(
                        patch.copy()
                    ).unsqueeze(0).to(DEVICE)

                    predictions, modality_weights, boundary_attention = model(
                        input_tensor
                    )

                    logits = predictions[0].cpu().numpy()

                    accumulated_logits[
                        :,
                        d:d + PATCH_SIZE,
                        h:h + PATCH_SIZE,
                        w:w + PATCH_SIZE
                    ] += logits

                    accumulated_weights[
                        d:d + PATCH_SIZE,
                        h:h + PATCH_SIZE,
                        w:w + PATCH_SIZE
                    ] += 1.0

                    if (
                        patch_number % 5 == 0
                        or patch_number == total_patches
                    ):

                        print(
                            f"Processed {patch_number}/"
                            f"{total_patches} patches"
                        )

                    del input_tensor
                    del predictions
                    del modality_weights
                    del boundary_attention

    accumulated_weights = np.maximum(
        accumulated_weights,
        1.0
    )

    accumulated_logits /= accumulated_weights[
        np.newaxis, :, :, :
    ]

    elapsed_time = time.time() - start_time

    print(
        "\nInference time:",
        round(elapsed_time, 2),
        "seconds"
    )

    return accumulated_logits, (depth, height, width)


# ============================================================
# NORMALISED PREDICTIVE ENTROPY
# ============================================================

def calculate_uncertainty(logits):

    """
    Calculate normalised predictive entropy.

    Output:
        0 = lower predictive uncertainty
        1 = higher predictive uncertainty

    This is an uncertainty estimate, not calibrated confidence.
    """

    logits = logits.astype(np.float32)

    # Numerically stable softmax.
    shifted_logits = logits - np.max(
        logits,
        axis=0,
        keepdims=True
    )

    exp_logits = np.exp(shifted_logits)

    probabilities = exp_logits / np.maximum(
        np.sum(
            exp_logits,
            axis=0,
            keepdims=True
        ),
        1e-8
    )

    # Entropy across the four segmentation classes.
    entropy = -np.sum(
        probabilities * np.log(
            np.maximum(probabilities, 1e-8)
        ),
        axis=0
    )

    # Normalise by log(number of classes).
    uncertainty = entropy / np.log(4.0)

    uncertainty = np.clip(
        uncertainty,
        0.0,
        1.0
    ).astype(np.float32)

    return uncertainty


# ============================================================
# SLIDING WINDOW PREDICTION
# ============================================================

def sliding_window_prediction(model, images):

    """
    Original prediction interface.
    Returns only the segmentation mask.
    """

    accumulated_logits, original_shape = (
        _sliding_window_inference(model, images)
    )

    predicted_mask = np.argmax(
        accumulated_logits,
        axis=0
    ).astype(np.uint8)

    depth, height, width = original_shape

    predicted_mask = predicted_mask[
        :depth,
        :height,
        :width
    ]

    return predicted_mask


# ============================================================
# PREDICTION WITH UNCERTAINTY
# ============================================================

def sliding_window_prediction_with_uncertainty(
    model,
    images
):

    """
    Returns:
        predicted_mask: uint8 segmentation
        uncertainty_map: float32 map from 0 to 1
    """

    accumulated_logits, original_shape = (
        _sliding_window_inference(model, images)
    )

    predicted_mask = np.argmax(
        accumulated_logits,
        axis=0
    ).astype(np.uint8)

    uncertainty_map = calculate_uncertainty(
        accumulated_logits
    )

    depth, height, width = original_shape

    predicted_mask = predicted_mask[
        :depth,
        :height,
        :width
    ]

    uncertainty_map = uncertainty_map[
        :depth,
        :height,
        :width
    ]

    print("\nUncertainty analysis:")

    print(
        "Mean uncertainty:",
        round(float(np.mean(uncertainty_map)), 4)
    )

    print(
        "Maximum uncertainty:",
        round(float(np.max(uncertainty_map)), 4)
    )

    print(
        "High uncertainty voxels (>0.75):",
        int(np.sum(uncertainty_map > 0.75))
    )

    return predicted_mask, uncertainty_map


# ============================================================
# SAVE SEGMENTATION
# ============================================================

def save_prediction(
    predicted_mask,
    reference_image,
    output_path
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_image = nib.Nifti1Image(
        predicted_mask,
        reference_image.affine,
        reference_image.header
    )

    output_image.set_data_dtype(np.uint8)

    nib.save(
        output_image,
        str(output_path)
    )

    print("\nSegmentation saved:", output_path)


# ============================================================
# SAVE UNCERTAINTY MAP
# ============================================================

def save_uncertainty_map(
    uncertainty_map,
    reference_image,
    output_path
):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_image = nib.Nifti1Image(
        uncertainty_map.astype(np.float32),
        reference_image.affine,
        reference_image.header
    )

    output_image.set_data_dtype(np.float32)

    nib.save(
        output_image,
        str(output_path)
    )

    print("\nUncertainty map saved:", output_path)


# ============================================================
# MAIN PREDICTION
# ============================================================

def predict(
    patient_folder,
    output_path,
    checkpoint_path
):

    experiment_name = Path(checkpoint_path).stem

    print("=" * 60)
    print("FULL-VOLUME BRAIN TUMOUR SEGMENTATION")
    print("Model:", experiment_name)
    print("=" * 60)

    print("\nPatient:", os.path.basename(patient_folder))
    print("\nLoading MRI modalities...")

    images, reference_image = prepare_mri(
        patient_folder
    )

    print("MRI shape:", images.shape)

    model = load_model(checkpoint_path)

    print("\nStarting sliding-window inference...")

    predicted_mask, uncertainty_map = (
        sliding_window_prediction_with_uncertainty(
            model,
            images
        )
    )

    save_prediction(
        predicted_mask,
        reference_image,
        output_path
    )

    uncertainty_path = str(
        Path(output_path).with_name(
            Path(output_path).stem.replace(
                ".nii",
                ""
            ) + "_uncertainty.nii.gz"
        )
    )

    save_uncertainty_map(
        uncertainty_map,
        reference_image,
        uncertainty_path
    )

    print("\nPredicted labels:")
    print(np.unique(predicted_mask))

    print("\nVoxel counts:")

    for class_id in [0, 1, 2, 3]:

        count = np.sum(
            predicted_mask == class_id
        )

        print(
            f"Class {class_id}: {count}"
        )

    del model

    print("\nPREDICTION COMPLETED SUCCESSFULLY.")


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Full-volume brain tumour MRI segmentation"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Patient MRI folder"
    )

    parser.add_argument(
        "--output",
        default="outputs/prediction.nii.gz",
        help="Output segmentation file"
    )

    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help="Path to trained model checkpoint"
    )

    args = parser.parse_args()

    if not os.path.isdir(args.input):

        raise NotADirectoryError(
            f"Patient folder not found: {args.input}"
        )

    predict(
        args.input,
        args.output,
        args.checkpoint
    )