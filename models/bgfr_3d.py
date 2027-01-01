
import torch
import torch.nn as nn


class BoundaryGuidedFeatureRefinement3D(nn.Module):

    def __init__(self, channels=384):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.InstanceNorm3d(channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, 1, 1),
            nn.Sigmoid()
        )

        self.refinement = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.InstanceNorm3d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        attention = self.attention(x)

        refined = x * attention

        output = self.refinement(refined + x)

        return output, attention
