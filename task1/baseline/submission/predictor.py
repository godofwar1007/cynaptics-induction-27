"""The interface the evaluation server calls. See Section 7 of the problem statement."""
from pathlib import Path

import torch

from src.model import LABELS, TinyCNN, preprocess


class Predictor:
    def __init__(self, weights_dir: str, device: str):
        # Called once. Build the model, load the trained weights, move it to the device.
        self.device = device
        self.model = TinyCNN()
        state = torch.load(Path(weights_dir) / "model.pt", map_location=device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device).eval()

    @torch.inference_mode()
    def predict(self, images: list) -> list[str]:
        # images: a list of RGB PIL images at their original size.
        # Returns one label string per image, in the same order.
        batch = torch.stack([preprocess(image) for image in images]).to(self.device)
        scores = self.model(batch)                      # (number of images, 26)
        return [LABELS[i] for i in scores.argmax(dim=1).tolist()]
