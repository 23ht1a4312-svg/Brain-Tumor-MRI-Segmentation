import os
import random
import json

DATASET_DIR = "dataset"
OUTPUT_FILE = "dataset_split.json"

RANDOM_SEED = 42

TRAIN_RATIO = 0.80
VALIDATION_RATIO = 0.10
TEST_RATIO = 0.10


def find_patients():

    patients = []

    for root, dirs, files in os.walk(DATASET_DIR):

        if any(
            filename.endswith("-seg.nii.gz")
            for filename in files
        ):

            patients.append(root)

    return sorted(patients)


def main():

    print("=" * 60)
    print("CREATING PATIENT-LEVEL DATASET SPLIT")
    print("=" * 60)

    patients = find_patients()

    random.Random(RANDOM_SEED).shuffle(patients)

    total = len(patients)

    train_end = int(total * TRAIN_RATIO)

    validation_end = train_end + int(
        total * VALIDATION_RATIO
    )

    training = patients[:train_end]

    validation = patients[train_end:validation_end]

    testing = patients[validation_end:]

    split = {
        "seed": RANDOM_SEED,
        "training": training,
        "validation": validation,
        "testing": testing
    }

    with open(OUTPUT_FILE, "w") as file:

        json.dump(split, file, indent=4)

    print("\nTotal patients:", total)
    print("Training patients:", len(training))
    print("Validation patients:", len(validation))
    print("Testing patients:", len(testing))

    print("\nSplit saved to:", OUTPUT_FILE)

    print("\nDataset splitting completed successfully.")


if __name__ == "__main__":
    main()