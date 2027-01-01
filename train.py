import os
import time
import random
import gc
import json

import numpy as np
import torch

from torch.utils.data import DataLoader

from preprocessing.dataset_loader import BraTSDataset
from models.hybrid_swin_unet import HybridSwinUNet3D
from loss import CombinedSegmentationLoss


# ==========================================
# EXPERIMENT 4 CONFIGURATION
# ==========================================

DATASET_DIR = "dataset"
SPLIT_FILE = "dataset_split.json"
CHECKPOINT_DIR = "checkpoints"

PATCH_SIZE = (64, 64, 64)

BATCH_SIZE = 1
EPOCHS = 3

LEARNING_RATE = 0.0001

NUM_WORKERS = 0

RANDOM_SEED = 42

TRAINING_PATIENT_LIMIT = 10
VALIDATION_PATIENT_LIMIT = 5

PATCHES_PER_PATIENT = 4

EXPERIMENT_NAME = "experiment4"

# Experiment 4 sampling configuration
BACKGROUND_PROBABILITY = 0.50


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==========================================
# LOAD DATASET SPLIT
# ==========================================

def load_dataset_split():

    if not os.path.exists(SPLIT_FILE):

        raise FileNotFoundError(
            f"Dataset split file not found: {SPLIT_FILE}"
        )

    with open(SPLIT_FILE, "r") as file:

        split = json.load(file)

    training = split["training"]
    validation = split["validation"]
    testing = split["testing"]

    if (
        set(training) & set(validation)
        or set(training) & set(testing)
        or set(validation) & set(testing)
    ):

        raise ValueError(
            "Dataset split contains overlapping patients."
        )

    if (
        len(training) != 1000
        or len(validation) != 125
        or len(testing) != 126
    ):

        raise ValueError(
            "Unexpected dataset split sizes."
        )

    for patient in training + validation + testing:

        if not os.path.isdir(patient):

            raise FileNotFoundError(
                f"Patient folder not found: {patient}"
            )

    print("\nDATASET SPLIT VERIFIED")

    print("Training:", len(training))
    print("Validation:", len(validation))
    print("Testing:", len(testing))

    return training, validation, testing


# ==========================================
# VALIDATION DICE
# ==========================================

def calculate_dice(predictions, targets):

    predictions = torch.argmax(
        predictions,
        dim=1
    )

    if targets.ndim == 5:

        targets = targets.squeeze(1)

    dice_scores = []

    for class_id in [1, 2, 3]:

        predicted_mask = predictions == class_id
        target_mask = targets == class_id

        intersection = (
            predicted_mask & target_mask
        ).sum().float()

        predicted_count = predicted_mask.sum().float()
        target_count = target_mask.sum().float()

        denominator = predicted_count + target_count

        if denominator.item() == 0:

            continue

        dice = (
            2.0 * intersection / denominator
        )

        dice_scores.append(dice.item())

    if not dice_scores:

        return float("nan")

    return float(np.mean(dice_scores))


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("BRAIN TUMOUR SEGMENTATION - EXPERIMENT 4")
    print("Balanced Background and Tumour Patch Sampling")
    print("=" * 60)

    os.makedirs(
        CHECKPOINT_DIR,
        exist_ok=True
    )

    set_seed(RANDOM_SEED)

    torch.set_num_threads(4)

    device = torch.device("cpu")

    print("\nDevice:", device)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Patches per patient:", PATCHES_PER_PATIENT)

    print(
        "Background probability:",
        BACKGROUND_PROBABILITY
    )

    print(
        "Tumour probability:",
        1.0 - BACKGROUND_PROBABILITY
    )

    print(
        "Loss: Generalized Dice + Weighted CE + Boundary"
    )

    # ======================================
    # DATASET SPLIT
    # ======================================

    (
        training_patients,
        validation_patients,
        testing_patients
    ) = load_dataset_split()

    train_patients_for_run = training_patients[
        :TRAINING_PATIENT_LIMIT
    ]

    validation_patients_for_run = validation_patients[
        :VALIDATION_PATIENT_LIMIT
    ]

    print("\nEXPERIMENT 4 SUBSET")

    print(
        "Training patients:",
        len(train_patients_for_run)
    )

    print(
        "Validation patients:",
        len(validation_patients_for_run)
    )

    print("Testing patients used: 0")

    # ======================================
    # TRAINING DATASET
    # ======================================

    print("\nLoading training dataset...")

    train_dataset = BraTSDataset(
        dataset_dir=DATASET_DIR,
        patch_size=PATCH_SIZE,
        training=True,
        patient_folders=train_patients_for_run,
        patches_per_patient=PATCHES_PER_PATIENT,
        background_probability=BACKGROUND_PROBABILITY
    )

    # ======================================
    # VALIDATION DATASET
    # ======================================

    print("\nLoading validation dataset...")

    validation_dataset = BraTSDataset(
        dataset_dir=DATASET_DIR,
        patch_size=PATCH_SIZE,
        training=False,
        patient_folders=validation_patients_for_run
    )

    # ======================================
    # DATA LOADERS
    # ======================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    print("\nTraining batches per epoch:", len(train_loader))
    print("Validation batches:", len(validation_loader))

    # ======================================
    # MODEL
    # ======================================

    print("\nCreating Hybrid Swin Transformer U-Net...")

    model = HybridSwinUNet3D().to(device)

    criterion = CombinedSegmentationLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("Model created successfully.")

    # ======================================
    # TRAINING
    # ======================================

    best_dice = -1.0

    for epoch in range(EPOCHS):

        epoch_start = time.time()

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch + 1}/{EPOCHS}")
        print("=" * 60)

        model.train()

        training_loss = 0.0
        training_batches = 0

        for batch_index, batch in enumerate(train_loader):

            images = batch["image"].to(device)
            masks = batch["label"].to(device)

            optimizer.zero_grad()

            predictions, modality_weights, boundary_attention = model(
                images
            )

            loss, loss_details = criterion(
                predictions,
                masks
            )

            loss.backward()

            optimizer.step()

            training_loss += loss.item()
            training_batches += 1

            print(
                f"Training batch "
                f"{batch_index + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

            del images
            del masks
            del predictions
            del loss
            del loss_details

            gc.collect()

        average_training_loss = (
            training_loss / training_batches
        )

        # ==================================
        # VALIDATION
        # ==================================

        model.eval()

        validation_loss = 0.0
        validation_dice_scores = []

        with torch.no_grad():

            for batch in validation_loader:

                images = batch["image"].to(device)
                masks = batch["label"].to(device)

                predictions, _, _ = model(images)

                loss, loss_details = criterion(
                    predictions,
                    masks
                )

                dice = calculate_dice(
                    predictions,
                    masks
                )

                validation_loss += loss.item()

                if not np.isnan(dice):

                    validation_dice_scores.append(dice)

                del images
                del masks
                del predictions
                del loss
                del loss_details

        average_validation_loss = (
            validation_loss / len(validation_loader)
        )

        average_validation_dice = (
            float(np.mean(validation_dice_scores))
            if validation_dice_scores
            else 0.0
        )

        epoch_time = time.time() - epoch_start

        # ==================================
        # RESULTS
        # ==================================

        print("\nEPOCH RESULTS")

        print(
            "Training Loss:",
            round(average_training_loss, 5)
        )

        print(
            "Validation Loss:",
            round(average_validation_loss, 5)
        )

        print(
            "Validation Mean Class Dice:",
            round(average_validation_dice, 5)
        )

        print(
            "Epoch Time:",
            round(epoch_time, 2),
            "seconds"
        )

        # ==================================
        # SAVE CHECKPOINT
        # ==================================

        checkpoint = {

            "epoch": epoch + 1,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "training_loss": average_training_loss,

            "validation_loss": average_validation_loss,

            "validation_dice": average_validation_dice,

            "random_seed": RANDOM_SEED,

            "training_patients": train_patients_for_run,

            "validation_patients": validation_patients_for_run,

            "patches_per_patient": PATCHES_PER_PATIENT,

            "background_probability": BACKGROUND_PROBABILITY,

            "experiment_name": EXPERIMENT_NAME,

            "loss_configuration": (
                "Generalized Dice + Weighted Cross Entropy "
                "+ Boundary Loss"
            ),

            "note": (
                "Experiment 4. Limited CPU experiment. "
                "Not a final research result."
            )
        }

        latest_path = os.path.join(
            CHECKPOINT_DIR,
            "experiment4_latest_checkpoint.pth"
        )

        torch.save(
            checkpoint,
            latest_path
        )

        if average_validation_dice > best_dice:

            best_dice = average_validation_dice

            best_path = os.path.join(
                CHECKPOINT_DIR,
                "experiment4_best_model.pth"
            )

            torch.save(
                checkpoint,
                best_path
            )

            print("\nBest checkpoint saved:", best_path)

        print("\nLatest checkpoint saved:", latest_path)

        gc.collect()

    # ======================================
    # COMPLETED
    # ======================================

    print("\n" + "=" * 60)
    print("EXPERIMENT 4 COMPLETED")

    print(
        "Best validation Dice:",
        round(best_dice, 5)
    )

    print(
        "Note: Limited CPU experiment, not clinical performance."
    )

    print("=" * 60)

    del model
    del optimizer
    del criterion

    gc.collect()


if __name__ == "__main__":

    main()