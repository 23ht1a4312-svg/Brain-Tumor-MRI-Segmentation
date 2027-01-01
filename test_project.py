
import torch

from models.hybrid_swin_unet import HybridSwinUNet3D
from preprocessing.mri_preprocessing import preprocess_mri
from loss import CombinedSegmentationLoss
from evaluation import evaluate_segmentation

print("=" * 45)
print("BRAIN TUMOUR PROJECT INTEGRATION TEST")
print("=" * 45)

# 1. Test preprocessing
print("\n1. Testing preprocessing...")

import numpy as np

sample = np.random.rand(64, 64, 64).astype(np.float32)
processed = preprocess_mri(sample)

print("Preprocessing:", processed.shape)

# 2. Test model
print("\n2. Testing Hybrid Swin U-Net...")

model = HybridSwinUNet3D()
model.eval()

image = torch.randn(1, 4, 64, 64, 64)

with torch.no_grad():
    prediction, weights, attention = model(image)

print("Prediction shape:", prediction.shape)
print("Modality weights:", weights.shape)
print("Boundary attention:", attention.shape)

# 3. Test loss
print("\n3. Testing loss function...")

target = torch.randint(0, 4, (1, 64, 64, 64))

criterion = CombinedSegmentationLoss()
loss, details = criterion(prediction, target)

print("Loss:", round(loss.item(), 4))

# 4. Test evaluation
print("\n4. Testing evaluation...")

predicted_mask = torch.argmax(prediction, dim=1)

results = evaluate_segmentation(
    predicted_mask[0].numpy(),
    target[0].numpy()
)

print("Evaluation completed.")
print("Classes evaluated:", len(results))

print("\n" + "=" * 45)
print("INTEGRATION TEST COMPLETED")
print("=" * 45)