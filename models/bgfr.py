import torch
import torch.nn as nn


class BoundaryGuidedFeatureRefinement(nn.Module):

    def __init__(self, channels=32):
        super().__init__()

        self.boundary_attention = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

        self.refinement = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        # Generate boundary attention map
        attention = self.boundary_attention(x)

        # Highlight important spatial features
        refined_features = x * attention

        # Refine features
        output = self.refinement(refined_features + x)

        return output, attention
    