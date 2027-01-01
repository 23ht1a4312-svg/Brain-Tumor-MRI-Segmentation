
import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR


class SwinFeatureExtractor(nn.Module):

    def __init__(self, in_channels=4, feature_size=24):

        super().__init__()

        self.swin = SwinUNETR(
            in_channels=in_channels,
            out_channels=4,
            feature_size=feature_size,
            use_checkpoint=False
        )

    def forward(self, x):

        hidden_states = self.swin.swinViT(
            x,
            self.swin.normalize
        )

        return hidden_states


if __name__ == "__main__":

    model = SwinFeatureExtractor()
    model.eval()

    test_input = torch.randn(1, 4, 64, 64, 64)

    with torch.no_grad():

        features = model(test_input)

    print("Swin Feature Extraction Successful!")

    for index, feature in enumerate(features):

        print(
            f"Feature {index}:",
            feature.shape
        )
