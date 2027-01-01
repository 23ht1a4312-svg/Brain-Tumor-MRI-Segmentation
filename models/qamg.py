import torch
import torch.nn as nn


class QualityAwareModalityGating(nn.Module):

    def __init__(self, channels=4):
        super().__init__()

        self.quality_network = nn.Sequential(
            nn.Linear(channels, 16),
            nn.ReLU(),
            nn.Linear(16, channels)
        )

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        Input shape:
        [batch, 4, height, width]

        Four channels represent:
        T1, T1CE, T2 and FLAIR.
        """

        # Estimate modality quality using image statistics
        quality = x.mean(dim=(2, 3))

        # Calculate modality weights
        weights = self.softmax(
            self.quality_network(quality)
        )

        # Apply weights to MRI modalities
        weights = weights.unsqueeze(-1).unsqueeze(-1)

        output = x * weights

        return output, weights
    