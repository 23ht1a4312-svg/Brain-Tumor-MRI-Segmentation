
import torch
import os


# Project directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


# Device configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# MRI configuration
MODALITIES = ["T1", "T1CE", "T2", "FLAIR"]

INPUT_CHANNELS = 4

NUM_CLASSES = 4

PATCH_SIZE = (64, 64, 64)


# Training configuration
BATCH_SIZE = 1

LEARNING_RATE = 1e-4

EPOCHS = 50

WEIGHT_DECAY = 1e-5


# Loss configuration
DICE_WEIGHT = 1.0

CE_WEIGHT = 1.0

BOUNDARY_WEIGHT = 0.2


# Checkpoint configuration
CHECKPOINT_NAME = "best_model.pth"

CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    CHECKPOINT_NAME
)


# Random seed
RANDOM_SEED = 42


if __name__ == "__main__":

    print("Project configuration loaded!")

    print("Device:", DEVICE)

    print("MRI modalities:", MODALITIES)

    print("Input channels:", INPUT_CHANNELS)

    print("Number of classes:", NUM_CLASSES)

    print("Patch size:", PATCH_SIZE)

    print("Batch size:", BATCH_SIZE)

    print("Learning rate:", LEARNING_RATE)

    print("Epochs:", EPOCHS)
