"""Baseline example for Task 1: the whole flow in one file.

    1. Pull the starter dataset from the Hugging Face Hub
    2. Read the image list and split it into training and validation
    3. Train a very small CNN from scratch
    4. Save the weights into submission/ and test the package the way the server will

Run it from this folder:

    python train.py
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
SUBMISSION = HERE / "submission"

# The model, labels and preprocessing live inside the submission package,
# because the server needs them too. Training imports the same code.
sys.path.insert(0, str(SUBMISSION))
from predictor import Predictor  # noqa: E402
from src.model import IMAGE_SIZE, LABELS, TinyCNN, preprocess  # noqa: E402

DATASET_REPO = "Kedar-15418/Cynaptics_Spring_Inductions_2027"
SEED = 0
VAL_FRACTION = 0.2
BATCH_SIZE = 32
LEARNING_RATE = 1e-3


# ---------------------------------------------------------------- 1. pull

def download_dataset():
    """Download the dataset repository into data/ and return the image folder."""
    folder = snapshot_download(DATASET_REPO, repo_type="dataset", local_dir=HERE / "data")
    return Path(folder) / "starter_dataset"


# ------------------------------------------------------------- 2. process

def read_manifest(root):
    """manifest.csv lists every image and its label. Return (path, label index) pairs."""
    samples = []
    with (root / "manifest.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] not in LABELS:
                raise ValueError(f"Unknown label in manifest.csv: {row['label']}")
            samples.append((root / row["file"], LABELS.index(row["label"])))
    return samples


def split(samples):
    """Hold out about 20% of each class for validation.

    Some classes have only one or two images. Those stay entirely in training,
    so the model sees every class at least once.
    """
    by_class = defaultdict(list)
    for sample in samples:
        by_class[sample[1]].append(sample)

    rng = random.Random(SEED)
    train, val = [], []
    for label in sorted(by_class):
        items = by_class[label]
        rng.shuffle(items)
        n_val = round(len(items) * VAL_FRACTION) if len(items) >= 3 else 0
        val += items[:n_val]
        train += items[n_val:]
    return train, val


class CampusImages(Dataset):
    """Loads one image at a time and prepares it for the model."""

    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        tensor = preprocess(Image.open(path))
        if self.augment and random.random() < 0.5:
            tensor = tensor.flip(-1)    # mirror left to right
        return tensor, label


# --------------------------------------------------------------- 3. train

def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            correct += (predictions == labels).sum().item()
            total += len(labels)
    return correct / max(total, 1)


def train(train_samples, val_samples, epochs, device):
    train_loader = DataLoader(CampusImages(train_samples, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(CampusImages(val_samples), batch_size=BATCH_SIZE)

    model = TinyCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            loss = loss_fn(model(images), labels)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            running_loss += loss.item() * len(labels)
        print(f"epoch {epoch:2d}/{epochs}  "
              f"train loss {running_loss / len(train_samples):.3f}  "
              f"val accuracy {accuracy(model, val_loader, device):.1%}")
    return model


# ------------------------------------------------------------ 4. assemble

def assemble(model, val_samples, device):
    """Save the weights into the package, then use the package as the server does."""
    weights_dir = SUBMISSION / "weights"
    weights_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), weights_dir / "model.pt")

    # The server builds Predictor(weights_dir, device) once and then calls
    # predict() with batches of PIL images. Do the same on the validation images.
    predictor = Predictor(str(weights_dir), device)
    images = [Image.open(path).convert("RGB") for path, _ in val_samples]
    predictions = predictor.predict(images)

    assert isinstance(predictions, list) and len(predictions) == len(images), "need one label per image"
    assert all(label in LABELS for label in predictions), "every label must come from LABELS"
    correct = sum(p == LABELS[label] for p, (_, label) in zip(predictions, val_samples))
    print(f"\nPredictor check passed: {len(predictions)} labels for {len(images)} images, "
          f"{correct / len(images):.1%} correct on validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Fix the seeds so that a second run gives the same split and the same training.
    random.seed(SEED)
    torch.manual_seed(SEED)

    root = download_dataset()
    samples = read_manifest(root)
    train_samples, val_samples = split(samples)
    print(f"{len(samples)} images: {len(train_samples)} for training, {len(val_samples)} for validation")
    print(f"training a {IMAGE_SIZE}x{IMAGE_SIZE} model on {args.device}\n")

    model = train(train_samples, val_samples, args.epochs, args.device)
    assemble(model, val_samples, args.device)

    print(f"\nThe package is ready in {SUBMISSION}")
    print("Check it with the starter kit before you submit. From the starter kit folder:\n")
    print(f"    CLASSES='{json.dumps(LABELS)}' \\\n    python check_submission.py {SUBMISSION}")


if __name__ == "__main__":
    main()
