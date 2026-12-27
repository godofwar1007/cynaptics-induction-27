"""The model, the label list and the preprocessing.

Training (train.py) and inference (predictor.py) both import from this file,
so an image is prepared in exactly the same way in both places.
"""
import numpy as np
import torch
from torch import nn

# The 26 labels from Section 3 of the problem statement, in the same order.
# The model's output number i stands for LABELS[i].
LABELS = [
    "abhinandan_bhawan", "athletic_track", "campus_temple", "central_dining_hall",
    "central_workshop", "citc", "cricket_ground", "ev_shed", "guest_house",
    "health_centre", "hostel", "kendriya_vidyalaya", "lake", "lhc", "lrc",
    "main_gate", "mandapam", "nalanda", "outdoor_courts", "outlets", "pod",
    "shaded_walkway", "sic", "sports_complex", "suvidha_bhawan", "swimming_pool",
]

# Every image is resized to IMAGE_SIZE x IMAGE_SIZE before it reaches the model.
# If you change this, change input_size in manifest.yaml too.
IMAGE_SIZE = 64


def preprocess(image):
    """Turn one PIL image of any size into a float tensor of shape (3, 64, 64)."""
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    pixels = np.asarray(image, dtype=np.float32) / 255.0   # (H, W, 3), values 0..1
    pixels = (pixels - 0.5) / 0.5                          # values -1..1
    return torch.from_numpy(pixels).permute(2, 0, 1)       # (3, H, W)


class TinyCNN(nn.Module):
    """Three convolution blocks, then one linear layer. About 25,000 parameters."""

    def __init__(self, num_classes=len(LABELS)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 64 -> 32
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32 -> 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16 -> 8
        )
        self.pool = nn.AdaptiveAvgPool2d(1)      # average each of the 64 feature maps to one number
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)
