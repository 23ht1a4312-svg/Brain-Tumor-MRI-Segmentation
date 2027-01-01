import os
import torch


def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    file_path="checkpoints/latest_checkpoint.pth"
):

    os.makedirs(
        os.path.dirname(file_path) or ".",
        exist_ok=True
    )

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss
    }

    torch.save(
        checkpoint,
        file_path
    )

    print(f"Checkpoint saved: {file_path}")


def load_checkpoint(
    model,
    optimizer=None,
    file_path="checkpoints/best_model.pth",
    device="cpu"
):

    if not os.path.exists(file_path):

        raise FileNotFoundError(
            f"Checkpoint not found: {file_path}"
        )

    checkpoint = torch.load(
        file_path,
        map_location=device
    )

    if "model_state_dict" not in checkpoint:

        raise KeyError(
            "Checkpoint does not contain model weights."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    if (
        optimizer is not None
        and "optimizer_state_dict" in checkpoint
    ):

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    print("\nCheckpoint loaded successfully.")

    print(
        "Epoch:",
        checkpoint.get("epoch", "Unknown")
    )

    print(
        "Validation Dice:",
        checkpoint.get("validation_dice", "Not available")
    )

    return checkpoint


if __name__ == "__main__":

    print("Checkpoint management module ready.")