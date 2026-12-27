<img src="../../assets/task1-baseline-banner.svg" alt="Task 1 baseline: Campus Location Classification" width="100%">

<p align="center">
  <a href="https://huggingface.co/datasets/Kedar-15418/Cynaptics_Spring_Inductions_2027"><img src="../../assets/buttons/dataset.svg" alt="Starter dataset" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/student/starter_kit.zip"><img src="../../assets/buttons/starter-kit.svg" alt="Starter kit" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/guide"><img src="../../assets/buttons/guide.svg" alt="Guide" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/submit"><img src="../../assets/buttons/submit.svg" alt="Submit" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/leaderboard"><img src="../../assets/buttons/leaderboard.svg" alt="Leaderboard" width="19%"></a>
</p>

**Baseline example** · [Problem statement](../README.md) · [All inductions](../../README.md)

## 1. Overview

A complete, working example of Task 1 from start to finish. It pulls the starter dataset from the Hugging Face Hub, prepares the images, trains a very small CNN from scratch, and produces a submission package that follows the contract in [Section 7 of the problem statement](../README.md#7-submission-guidelines).

<table>
<tr>
<td>

<img src="../../assets/labels/important.svg" alt="Important" height="32">

The model is deliberately tiny and scores poorly: about **25%** on its own validation split after 20 epochs. The example exists to show how the pieces connect, so that you can spend your time on the data and the model. The organiser baseline is allowed as a starting point for your own work.

</td>
</tr>
</table>

## 2. Running the Example

Use Python 3.12, the version the evaluation server runs.

```bash
pip install -r requirements.txt
```

```bash
python train.py
```

The first run downloads the dataset (221 images, about 92 MB) into `data/`. Training takes two to three minutes on a laptop CPU. Use `--epochs` to change the number of epochs and `--device` to choose the device.

## 3. The Four Stages

`train.py` runs four stages in order, and each stage is one function.

**1. Pull.** `download_dataset` fetches the dataset repository from the Hub. The images arrive in one folder per location, with a `manifest.csv` that lists every image and its label.

**2. Process.** `read_manifest` turns the manifest into a list of image paths and label numbers. `split` holds out about 20% of each class for validation, with a fixed seed so the split is the same on every run. Classes with fewer than three images stay entirely in training. Each image is resized to 64x64 and scaled to the range -1 to 1 by `preprocess`.

**3. Train.** `train` fits `TinyCNN` (three convolution layers and one linear layer, about 25,000 parameters) with Adam and cross-entropy loss, and prints the validation accuracy after every epoch. The only augmentation is a random left-to-right flip.

**4. Assemble.** `assemble` saves the weights to `submission/weights/model.pt`. It then loads the package the way the server does, through `Predictor(weights_dir, device)`, calls `predict` on the validation images, and checks that it returns exactly one valid label per image.

## 4. The Submission Package

```text
submission/
├── manifest.yaml       # framework, weights path, input size, description
├── predictor.py        # the Predictor class the server calls
├── requirements.txt    # packages the server installs
├── src/
│   └── model.py        # labels, preprocessing and the model
└── weights/
    └── model.pt        # written by train.py
```

`src/model.py` is used by both `train.py` and `predictor.py`. Keeping the preprocessing in one place means an image is prepared the same way during training and during evaluation. A mismatch here is a common cause of a model that validates well and scores badly.

## 5. Before You Submit

Run the checker from the [starter kit](https://cynaptics-iitindore.vercel.app/induction/student/starter_kit.zip) on the `submission` folder. `train.py` prints the full command, with all 26 labels filled in, when it finishes.

<table>
<tr>
<td>

<img src="../../assets/labels/warning.svg" alt="Warning" height="32">

The checker's demo uses three colour classes. Pass the real labels through `CLASSES`, as the printed command does. Without it, a correct package fails the check with `UNKNOWN_LABEL`.

</td>
</tr>
</table>

## 6. Next Steps

- Collect more data. Several classes in the starter dataset have one to three images.
- Look at validation accuracy per class and at the images the model gets wrong.
- Try a larger input size, a deeper network, batch normalisation, dropout and stronger augmentation.
- Record every experiment in `experiments.md`, as the problem statement asks.
