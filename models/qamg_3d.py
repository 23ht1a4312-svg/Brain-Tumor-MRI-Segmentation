
import torch
import torch.nn as nn


class QualityAwareModalityGating3D(nn.Module):

    def __init__(self, channels=4):
        super().__init__()

        self.quality_network = nn.Sequential(
            nn.Linear(channels, 16),
            nn.ReLU(),
            nn.Linear(16, channels)
        )

        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):

        quality = x.mean(dim=(2, 3, 4))

        weights = self.softmax(
            self.quality_network(quality)
        )

        weights = weights.view(
            x.shape[0], x.shape[1], 1, 1, 1
        )

        output = x * weights

        return output, weights
