"""
uv run python cuda/tests/test_preprocessing.py
"""

import torch  # noqa: I001
import openpi_cuda
import numpy as np

print("Testing openpi_cuda.preprocess_image...")

# Create a test image (channels-last format: [H, W, C])
H, W = 480, 640
img_channels_last = torch.randint(0, 256, (H, W, 3), dtype=torch.uint8, device="cuda")

print(f"Input shape (channels-last): {img_channels_last.shape}")
print(f"Input dtype: {img_channels_last.dtype}")

# Test preprocessing
output = openpi_cuda.preprocess_image(
    img_channels_last, target_h=224, target_w=224, input_channels_first=False, output_channels_first=False
)

print(f"Output shape: {output.shape}")
print(f"Output dtype: {output.dtype}")
print(f"Output min: {output.min().item():.4f}")
print(f"Output max: {output.max().item():.4f}")
print(f"Output mean: {output.mean().item():.4f}")

# Verify output is in expected range [-1, 1]
assert output.shape == (224, 224, 3), f"Wrong shape: {output.shape}"
assert output.dtype == torch.float32, f"Wrong dtype: {output.dtype}"
assert output.min() >= -1.0, f"Min value {output.min()} < -1.0"
assert output.max() <= 1.0, f"Max value {output.max()} > 1.0"

print("✓ All tests passed!")

# Test channels-first format
img_channels_first = torch.randint(0, 256, (3, H, W), dtype=torch.uint8, device="cuda")
output_cf = openpi_cuda.preprocess_image(
    img_channels_first, target_h=224, target_w=224, input_channels_first=True, output_channels_first=True
)

print(f"\nChannels-first output shape: {output_cf.shape}")
assert output_cf.shape == (3, 224, 224), f"Wrong shape: {output_cf.shape}"
print("✓ Channels-first test passed!")
