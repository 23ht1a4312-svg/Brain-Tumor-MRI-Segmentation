import torch
import glob
import os

files = glob.glob("checkpoints/*.pth")

for file_path in files:

    print("\n" + "=" * 60)
    print("FILE:", os.path.basename(file_path))
    print("=" * 60)

    try:
        checkpoint = torch.load(
            file_path,
            map_location="cpu",
            weights_only=False
        )

        if isinstance(checkpoint, dict):

            print("Checkpoint keys:", list(checkpoint.keys()))

            for key, value in checkpoint.items():

                if key in (
                    "model_state_dict",
                    "state_dict",
                    "optimizer_state_dict"
                ):
                    continue

                print(f"{key}: {str(value)[:500]}")

        else:
            print("Checkpoint type:", type(checkpoint))

    except Exception as error:
        print("ERROR:", error)