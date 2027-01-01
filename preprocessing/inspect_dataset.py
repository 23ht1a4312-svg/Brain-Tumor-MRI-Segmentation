
import os

DATASET_DIR = "dataset"


def inspect_dataset():

    print("BRA TS DATASET INSPECTION")
    print("=" * 40)

    if not os.path.exists(DATASET_DIR):
        print("Dataset folder does not exist.")
        return

    for root, dirs, files in os.walk(DATASET_DIR):

        level = root.replace(
            DATASET_DIR, ""
        ).count(os.sep)

        indent = " " * 4 * level

        print(f"{indent}{os.path.basename(root)}/")

        sub_indent = " " * 4 * (level + 1)

        for file in files[:15]:
            print(f"{sub_indent}{file}")

        if level >= 2:
            dirs[:] = []


if __name__ == "__main__":
    inspect_dataset()