import os
import sys

sys.path.append(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
import torch
import torch.nn as nn


from monai.networks.nets import SwinUNETR

from models.qamg_3d import QualityAwareModalityGating3D
from models.bgfr_3d import BoundaryGuidedFeatureRefinement3D


class ConvBlock3D(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.InstanceNorm3d(out_channels),
            nn.GELU(),

            nn.Conv3d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.InstanceNorm3d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.block(x)


class HybridSwinUNet3D(nn.Module):

    def __init__(self, in_channels=4, num_classes=4):

        super().__init__()

        # Quality-Aware Modality Gating
        self.qamg = QualityAwareModalityGating3D(
            channels=in_channels
        )

        # Swin Transformer encoder
        self.swin = SwinUNETR(
            in_channels=in_channels,
            out_channels=num_classes,
            feature_size=24,
            use_checkpoint=False
        )

        # Boundary-Guided Feature Refinement
        self.bgfr = BoundaryGuidedFeatureRefinement3D(
            channels=384
        )

        # U-Net decoder
        self.up3 = nn.ConvTranspose3d(384, 192, 2, 2)
        self.dec3 = ConvBlock3D(384, 192)

        self.up2 = nn.ConvTranspose3d(192, 96, 2, 2)
        self.dec2 = ConvBlock3D(192, 96)

        self.up1 = nn.ConvTranspose3d(96, 48, 2, 2)
        self.dec1 = ConvBlock3D(96, 48)

        self.up0 = nn.ConvTranspose3d(48, 24, 2, 2)
        self.dec0 = ConvBlock3D(48, 24)

        # Final full-resolution refinement
        self.final_up = nn.ConvTranspose3d(
            24, 16, 2, 2
        )

        self.input_conv = ConvBlock3D(4, 16)

        self.final_conv = ConvBlock3D(32, 16)

        self.output = nn.Conv3d(
            16, num_classes, kernel_size=1
        )

    def forward(self, x):

        # Step 1: Modality gating
        x, modality_weights = self.qamg(x)

        # Step 2: Extract Swin Transformer features
        features = self.swin.swinViT(
            x,
            self.swin.normalize
        )

        f0, f1, f2, f3, f4 = features

        # Step 3: Boundary refinement
        bottleneck, boundary_attention = self.bgfr(f4)

        # Step 4: U-Net decoder
        d3 = self.up3(bottleneck)
        d3 = self.dec3(torch.cat([d3, f3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, f2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, f1], dim=1))

        d0 = self.up0(d1)
        d0 = self.dec0(torch.cat([d0, f0], dim=1))

        # Step 5: Restore original MRI resolution
        final_features = self.final_up(d0)

        input_features = self.input_conv(x)

        final_features = torch.cat(
            [final_features, input_features],
            dim=1
        )

        final_features = self.final_conv(final_features)

        segmentation = self.output(final_features)

        return segmentation, modality_weights, boundary_attention


if __name__ == "__main__":

    print("Testing Hybrid Swin U-Net...")

    model = HybridSwinUNet3D()

    model.eval()

    test_input = torch.randn(1, 4, 64, 64, 64)

    with torch.no_grad():

        segmentation, weights, attention = model(test_input)

    print("\nHybrid Model Test Successful!")

    print("Input:", test_input.shape)
    print("Segmentation:", segmentation.shape)
    print("Modality weights:", weights.shape)
    print("Boundary attention:", attention.shape)
