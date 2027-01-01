
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Generalized Dice loss for multi-class 3D segmentation.
    Classes absent from the target patch are excluded
    from inverse-volume weighting.
    """

    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):

        probabilities = torch.softmax(predictions, dim=1)

        num_classes = predictions.shape[1]

        if targets.ndim == 5:
            targets = targets.squeeze(1)

        targets = targets.long()

        targets_one_hot = F.one_hot(
            targets,
            num_classes=num_classes
        )

        targets_one_hot = targets_one_hot.permute(
            0, 4, 1, 2, 3
        ).float()

        # Exclude background.
        probabilities = probabilities[:, 1:]
        targets_one_hot = targets_one_hot[:, 1:]

        dimensions = (0, 2, 3, 4)

        intersection = torch.sum(
            probabilities * targets_one_hot,
            dim=dimensions
        )

        target_volume = torch.sum(
            targets_one_hot,
            dim=dimensions
        )

        denominator_per_class = torch.sum(
            probabilities + targets_one_hot,
            dim=dimensions
        )

        # Give weight only to classes present in the target.
        present_classes = target_volume > 0

        class_weights = torch.where(
            present_classes,
            1.0 / (target_volume.square() + self.smooth),
            torch.zeros_like(target_volume)
        )

        numerator = 2.0 * torch.sum(
            class_weights * intersection
        )

        denominator = torch.sum(
            class_weights * denominator_per_class
        )

        dice_score = (
            numerator + self.smooth
        ) / (
            denominator + self.smooth
        )

        return 1.0 - dice_score


class BoundaryLoss(nn.Module):
    """
    Boundary-aware gradient loss.
    """

    def forward(self, predictions, targets):

        probabilities = torch.softmax(predictions, dim=1)

        if targets.ndim == 5:
            targets = targets.squeeze(1)

        targets_one_hot = F.one_hot(
            targets.long(),
            num_classes=predictions.shape[1]
        )

        targets_one_hot = targets_one_hot.permute(
            0, 4, 1, 2, 3
        ).float()

        probabilities = probabilities[:, 1:]
        targets_one_hot = targets_one_hot[:, 1:]

        boundary_loss = 0.0

        for dimension in (2, 3, 4):

            predicted_gradient = torch.diff(
                probabilities,
                dim=dimension
            )

            actual_gradient = torch.diff(
                targets_one_hot,
                dim=dimension
            )

            boundary_loss += F.l1_loss(
                predicted_gradient,
                actual_gradient
            )

        return boundary_loss / 3.0


class CombinedSegmentationLoss(nn.Module):
    """
    Generalized Dice + weighted Cross-Entropy + Boundary loss.
    """

    def __init__(
        self,
        dice_weight=1.0,
        ce_weight=1.0,
        boundary_weight=0.2
    ):

        super().__init__()

        self.dice_loss = DiceLoss()
        self.boundary_loss = BoundaryLoss()

        self.register_buffer(
            "class_weights",
            torch.tensor(
                [0.10, 1.0, 1.0, 1.0],
                dtype=torch.float32
            )
        )

        self.dice_weight = dice_weight
        self.ce_weight = ce_weight
        self.boundary_weight = boundary_weight

    def forward(self, predictions, targets):

        if targets.ndim == 5:
            targets = targets.squeeze(1)

        targets = targets.long()

        dice = self.dice_loss(
            predictions,
            targets
        )

        cross_entropy = F.cross_entropy(
            predictions,
            targets,
            weight=self.class_weights
        )

        boundary = self.boundary_loss(
            predictions,
            targets
        )

        total_loss = (
            self.dice_weight * dice
            + self.ce_weight * cross_entropy
            + self.boundary_weight * boundary
        )

        return total_loss, {
            "dice_loss": dice.item(),
            "cross_entropy_loss": cross_entropy.item(),
            "boundary_loss": boundary.item(),
            "total_loss": total_loss.item()
        }


if __name__ == "__main__":

    print("Testing corrected segmentation loss...")

    predictions = torch.randn(
        1, 4, 32, 32, 32,
        requires_grad=True
    )

    # Deliberately exclude one tumour class.
    targets = torch.randint(
        0, 3, (1, 32, 32, 32)
    )

    criterion = CombinedSegmentationLoss()

    loss, details = criterion(
        predictions,
        targets
    )

    loss.backward()

    print("\nLoss test successful!")
    print("Gradient calculation successful!")

    for name, value in details.items():
        print(f"{name}: {value:.4f}")

    print("\nCorrected loss function is working.")
