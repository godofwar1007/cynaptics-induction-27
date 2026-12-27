<img src="../assets/task1-banner.svg" alt="Task 1: Campus Location Classification" width="100%">

<p align="center">
  <a href="https://huggingface.co/datasets/Kedar-15418/Cynaptics_Spring_Inductions_2027"><img src="../assets/buttons/dataset.svg" alt="Starter dataset" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/student/starter_kit.zip"><img src="../assets/buttons/starter-kit.svg" alt="Starter kit" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/guide"><img src="../assets/buttons/guide.svg" alt="Guide" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/submit"><img src="../assets/buttons/submit.svg" alt="Submit" width="19%"></a>
  <a href="https://cynaptics-iitindore.vercel.app/induction/leaderboard"><img src="../assets/buttons/leaderboard.svg" alt="Leaderboard" width="19%"></a>
</p>

**Deadline: 12th January, EOD** · [All inductions](../README.md)

## 1. Problem Statement

Build an image classification model that recognises locations on the IIT Indore campus. Given a single photograph, your model must identify which of the **26 predefined campus locations** it shows and return the corresponding location label.

You will receive a labelled starter dataset containing campus photographs and their location labels. Use this dataset to develop a model that can correctly classify previously unseen images, including photographs taken from different viewpoints or under different lighting conditions.

<table>
<tr>
<td>

<img src="../assets/labels/important.svg" alt="Important" height="32">

Only **CNN-based neural networks** are allowed, and all models must be **trained from scratch**, without using pretrained weights in any form.

</td>
</tr>
</table>

The complete list of location labels and the required prediction format are provided in [Section 3](#3-location-labels-and-prediction-format).

## 2. Provided Resources

The following resources will be provided for this task:

- **Labelled starter dataset:** A collection of campus images with their corresponding location labels. The dataset is provided as is. Participants are expected to inspect and prepare the data and create their own training and validation split. The starter dataset is available on [Hugging Face](https://huggingface.co/datasets/Kedar-15418/Cynaptics_Spring_Inductions_2027).

- **Starter kit:** A template submission package and a local checker to test your submission format before you submit (see [Section 7](#7-submission-guidelines)). It can be downloaded from the [induction platform](https://cynaptics-iitindore.vercel.app/induction).

- **Baseline example:** A small working example of the whole flow, in [`baseline/`](baseline/README.md). It pulls the starter dataset from Hugging Face, trains a very small CNN from scratch and produces a submission package in the required format.

A **hidden test set** will be retained by the organisers for evaluation and will not be shared with participants.

## 3. Location Labels and Prediction Format

Your model should classify each image into one of the following 26 labels:

| No. | Location label | No. | Location label |
| ---: | --- | ---: | --- |
| 1 | `abhinandan_bhawan` | 14 | `lhc` |
| 2 | `athletic_track` | 15 | `lrc` |
| 3 | `campus_temple` | 16 | `main_gate` |
| 4 | `central_dining_hall` | 17 | `mandapam` |
| 5 | `central_workshop` | 18 | `nalanda` |
| 6 | `citc` | 19 | `outdoor_courts` |
| 7 | `cricket_ground` | 20 | `outlets` |
| 8 | `ev_shed` | 21 | `pod` |
| 9 | `guest_house` | 22 | `shaded_walkway` |
| 10 | `health_centre` | 23 | `sic` |
| 11 | `hostel` | 24 | `sports_complex` |
| 12 | `kendriya_vidyalaya` | 25 | `suvidha_bhawan` |
| 13 | `lake` | 26 | `swimming_pool` |

### Prediction requirements

You may use multiple models to make predictions, but your final submission must return **exactly one label per image**, as a string written exactly as listed in the table above, in the same order as the images. Any other output fails the submission. The submission interface is described in [Section 7](#7-submission-guidelines).

## 4. Guidelines

You have been given a starter dataset to begin your training runs. However, the starter dataset alone is not enough to achieve good accuracy on the test set, so you should explore other sources from which you can collect more data and add it to your dataset. Data curation is an integral part of this task, so give it proper attention.

Start with a baseline CNN architecture and keep improving on it by trying out different CNN-based architectures and experimenting with different training techniques. Study the cases where your model currently fails, and try to improve its performance on those classes through better data, a better architecture, or both.

Record every experiment you perform, including the one you finally submit. For each experiment, provide a detailed analysis of the failure cases and explain how you addressed them. These experiments and analyses should be documented in `experiments.md` in your submission. You must also submit the final dataset on which your submitted model was trained.

## 5. Rules

1. **Only CNN-based neural network architectures are allowed.** Other model families, such as vision transformers, may not be used.

2. **You must train your CNN from scratch, without using pretrained weights of any kind.** You are not allowed to fine-tune any pretrained classification model for this task. **Use of pretrained models is not allowed.**

3. You are allowed to add more data beyond the starter dataset provided to you, and you are free to change the starter dataset, including cleaning, relabelling and augmenting it. You must clearly state every change and addition you have made to the dataset, and submit the final dataset on which you trained your model. **Your training must be reproducible** using the final dataset you submit (fix the random seed if required).

4. **Do not attempt to access or collect the hidden test set or its labels.** Any such attempt will lead to disqualification.

5. **Do not share your code or results with other participants.** You are free to discuss training strategies and ideas for improving your model, but you must not share code with each other. If multiple participants are found to have identical submissions, a penalty will be imposed on them.

6. Do not be discouraged by your rank on the leaderboard. The leaderboard is there only to show you how far others have improved their models. Its purpose is to motivate you to try different training and data-curation methods to improve your accuracy.

## 6. Evaluation

Submissions are evaluated on a **hidden test set** of campus images held by the organisers. The test images and their labels are not shared at any point. Use your own validation split from the starter dataset to measure progress.

### How a submission is evaluated

1. You upload your submission package (see [Submission Guidelines](#7-submission-guidelines)) through the [induction platform](https://cynaptics-iitindore.vercel.app/induction/submit) or the `cynaptics` CLI.
2. The server validates the package, installs the packages listed in `requirements.txt` into a fresh environment, and loads your model once through `Predictor(weights_dir, device)`.
3. The hidden test images are passed to `predict(images)` in batches, as RGB PIL images at their original resolution. Your code must return exactly one label per image, in the same order.
4. Your predictions are compared with the ground-truth labels, and your score is posted to the leaderboard.

### Metric

The leaderboard ranks submissions by **top-1 accuracy** on the hidden test set: the percentage of test images whose predicted label matches the true label.

<table>
<tr>
<td>

<img src="../assets/labels/warning.svg" alt="Warning" height="32">

If `predict` returns a label that is not one of the classes, or a list whose length differs from the number of images, the run stops and the submission fails with no score. `predict` must return exactly one label per image, as a string, in the same order as the images. Any other output fails the submission.

</td>
</tr>
</table>

### Leaderboard

The leaderboard goes live on 4th January, so there is time to learn and experiment before the competition picks up.

- The leaderboard shows your best-scoring accepted submission.
- Avoid tuning your model to the leaderboard; use your own validation split for model selection.

### Runtime environment and limits

| Item | Limit |
|---|---|
| Hardware | Single GPU, up to 16 GB memory (passed to you as `device`) |
| Python | 3.12 |
| Total run time | 15 minutes for the full test set, including model loading |
| Network access | None during evaluation |
| Temporary files | Only under `/tmp` |
| Accepted submissions | 3 per rolling 24 hours, one in progress at a time |

A submission that fails to import, load, run within the limits, or return valid labels is marked as failed and receives no score. Failures caused by your code still count towards your submission quota. Resubmitting an identical package is rejected without using your quota.

## 7. Submission Guidelines

### Submission package

Submit a single `submission.zip` with the following structure:

```text
submission.zip
├── manifest.yaml
├── predictor.py
├── requirements.txt
├── weights/
└── src/          # optional
```

| File | Requirement |
|---|---|
| `manifest.yaml` | Must follow `manifest.schema.json`. Fields: `schema_version: 1`, `framework` (`pytorch`, `tensorflow` or `onnx`), `weights` (a path inside `weights/`), `input_size` (`[height, width]`), and `description` (at most 500 characters). |
| `predictor.py` | Defines the `Predictor` class described below. |
| `requirements.txt` | Every package your code needs. Pin versions where possible. |
| `weights/` | Your trained weights only (`.pt`, `.pth`, `.ckpt`, `.safetensors`, `.onnx`, `.h5`, `.keras` or `.bin`). |
| `src/` | Optional helper modules, such as your model definition. |

**Package limits:** 300 MB compressed, 1,500 MB uncompressed, 500 MB of weights, and at most 200 entries (files and folders). The package must not contain datasets, notebooks, nested archives, symbolic links or absolute paths. Allowed file types are source code (`.py`), configuration and text files (`.txt`, `.yaml`, `.yml`, `.json`, `.md`), and the weight formats listed above.

### Predictor interface

```python
class Predictor:
    def __init__(self, weights_dir: str, device: str):
        # Load your model once from weights_dir and move it to device.
        ...

    def predict(self, images: list) -> list[str]:
        # images: a list of RGB PIL images at their original size.
        # Return one label from Section 3 per image, in the same order.
        ...
```

- Do all preprocessing (resizing, normalisation and so on) inside `predict`.
- Use the `device` you are given. Make no network calls.
- Return plain label strings, exactly as listed in [Section 3](#3-location-labels-and-prediction-format).

### Before you submit

1. Download and extract the [starter kit](https://cynaptics-iitindore.vercel.app/induction/student/starter_kit.zip) from the [induction platform](https://cynaptics-iitindore.vercel.app/induction).
2. Run the checker on your submission folder, and again on the final zip. Set the campus labels first, otherwise the checker uses its three sample labels and a correct package fails with `UNKNOWN_LABEL`:
   ```bash
   export CLASSES='[
   "abhinandan_bhawan","athletic_track","campus_temple",
   "central_dining_hall","central_workshop","citc","cricket_ground",
   "ev_shed","guest_house","health_centre","hostel","kendriya_vidyalaya",
   "lake","lhc","lrc","main_gate","mandapam","nalanda","outdoor_courts",
   "outlets","pod","shaded_walkway","sic","sports_complex",
   "suvidha_bhawan","swimming_pool"]'
   python check_submission.py submission
   ```
   On Windows, use PowerShell and replace `export CLASSES=` with `$env:CLASSES =`.

   The checker tests the package format, the `Predictor` interface, and estimated memory and run time on your CPU. A passing check does not guarantee a score; your official result comes from the hidden GPU evaluation.
3. Submit through the platform, or from the terminal after installing the `cynaptics` CLI as described in the [platform guide](https://cynaptics-iitindore.vercel.app/induction/guide):
   ```bash
   cynaptics login
   cynaptics init
   cynaptics submit ./submission
   cynaptics leaderboard
   ```

### Report and dataset

Alongside your final model, submit the following:

- **`experiments.md`:** a record of every experiment you ran, including the submitted one. For each experiment, include:
  - the data used (sources, size, class distribution, and any cleaning or relabelling)
  - the architecture and training setup (optimiser, learning rate, epochs, augmentation, image size and seed)
  - validation accuracy, overall and per class
  - an analysis of the failure cases (which classes and image types fail, and why)
  - what you changed in response, and whether it helped
- **Final dataset:** the exact dataset your submitted model was trained on, with a file listing every image and its label and stating which images came from the starter dataset and which you added (with their sources).
- **Training code:** the code needed to reproduce your submitted weights from the final dataset, with the random seed fixed.

`experiments.md` and the training code may go in the submission package. **Do not put the dataset in the package**: submit it as a link (Google Drive or Hugging Face) in `experiments.md`. Submission format: `[TBD]`.

### Final submission

Your **best-scoring accepted submission** on the leaderboard is treated as your final model. Your report, dataset and training code must correspond to that submission. If the organisers cannot reproduce your submitted results from your dataset and code, the submission may be disqualified.
