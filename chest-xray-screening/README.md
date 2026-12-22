# Chest X-ray Pneumonia Screening

**GitHub:** [@william7608](https://github.com/william7608)  
**Repository:** [Computer-vision](https://github.com/william7608/Computer-vision)

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/pytorch-DenseNet--121-ee4c2c)
![ROC AUC](https://img.shields.io/badge/ROC%20AUC-0.971-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Status](https://img.shields.io/badge/status-study%20project-yellow)

**A triage assistant, not a diagnostician.** Picture a radiologist opening a worklist of 50
pediatric chest X-rays at the end of a long shift, in the order they happened to arrive.
This model doesn't read the images for them — it reorders the queue, so the two or three
children most likely to have pneumonia surface first instead of last. It scores each X-ray
and shows, with an occlusion map, which patch of lung the model actually looked at — so a
clinician skimming the queue can sanity-check *why* a case was bumped up, not just trust a
number blindly.

> **Study project. Not a medical device. Do not use it to diagnose anyone.**

![demo](docs/demo.gif)

## Result

**ROC AUC 0.971 (95% interval 0.956-0.984) on the 624 official test X-rays.** At the screening
threshold it flags 99.5% of the pneumonia cases (388 of 390), and clears 64.5% of the healthy ones.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python predict.py samples/*.jpg --out results
```

It prints a score per image and writes each X-ray next to its occlusion map.

| Command | What it does |
|---|---|
| `python get_data.py` | Download the dataset (1.2 GB) |
| `pip install -r requirements-train.txt pytest` | Extra packages for training, evaluation and the tests |
| `python train.py` | Train (about 5 minutes on an RTX 4070 laptop GPU) |
| `python evaluate.py` | Reproduce the tables below |
| `python make_demo.py` | Rebuild the GIF |
| `python -m pytest tests` | Unit tests |

## Pipeline

```mermaid
flowchart LR
    A[Raw chest X-ray] --> B[Pad to square<br/>+ contrast stretch]
    B --> C[DenseNet-121<br/>frozen backbone]
    C --> D[Fine-tune<br/>all layers]
    D --> E{Score ≥ 0.15?}
    E -- yes --> F[🔺 Flag for<br/>priority review]
    E -- no --> G[Clear]
    F --> H[Occlusion map<br/>highlights evidence]
```

1. **Prepare:** pad to a square instead of cropping, so no part of a lung is lost, resize to
   224 x 224 and stretch the contrast between the 1st and 99th percentile.
2. **Frozen backbone:** DenseNet-121 pretrained on ImageNet with a new one-output layer.
3. **Fine-tuning** of all layers. The augmentation uses small rotations, zoom, exposure and
   sharpness, but no mirroring, because the heart sits on one side.
4. **Class imbalance:** 74% of the training images show pneumonia, so the loss weights the
   healthy class up.
5. **Threshold for screening:** the score that catches 98% of the pneumonia cases in the
   validation set, fixed before the test set was opened.
6. **Occlusion map:** a grey square slides over the image. Where the score drops, the
   covered area mattered.

## Evaluation

| Model | ROC AUC (95% interval) | Threshold | Sensitivity | Specificity | Precision | F1 |
|---|---|---|---|---|---|---|
| frozen backbone | 0.954 (0.935-0.970) | 0.21 | 99.5% | 39.7% | 73.3% | 0.844 |
| **fine-tuned** | **0.971 (0.956-0.984)** | 0.15 | 99.5% | 64.5% | 82.4% | 0.901 |
| fine-tuned, usual 0.5 | same | 0.50 | 98.5% | 79.5% | 88.9% | 0.934 |

| Fine-tuned, screening threshold | not flagged | flagged |
|---|---|---|
| normal | 151 | 83 |
| pneumonia | 2 | 388 |

By cause of the pneumonia, which the file names give:

| Type | Images | Flagged | AUC against normal |
|---|---|---|---|
| bacterial | 242 | 99.2% | 0.973 |
| viral | 148 | 100.0% | 0.968 |

![curves](docs/curves.png)

**How the data was split.** Training has several X-rays per patient. The validation set is made of
784 images from patients who are not in the training part. The official validation folder
has only 16 images and is not used. The test folder is the official one.

**Limits**

- Validation AUC was 0.999 and test AUC 0.971. The test images differ from the training
  images, and one of every three healthy children is flagged at the screening threshold.
  An X-ray from another hospital or scanner would probably do worse.
- 170 patient numbers occur in both the training and the test folder. The dataset does not say
  whether they are the same children. On the 304 test images whose number never occurs in
  training the AUC is 0.969, so the result does not depend on it.
- The occlusion maps do not always stay inside the lungs. In some samples covering the black
  border or a shoulder also moves the score, which is a sign that the network partly
  uses how the picture was taken.
- All images show children aged one to five from one hospital in Guangzhou. 62% of the test set
  has pneumonia, far more than in any real screening, so the precision above does not carry over.
- The score is not a calibrated probability.

## Project structure

```
xray/
  data.py     parquet reader, split by patient
  model.py    DenseNet-121, preparation, occlusion map
  report.py   one X-ray in, score and overlay out
predict.py  get_data.py  train.py  evaluate.py  make_demo.py
models/densenet121.pt   14 MB, half precision
samples/                seven test images, two of which the model gets wrong
```

## What I learned

Accuracy alone would have hidden the real choice in this project. Moving the threshold from
0.50 to 0.15 lowers the accuracy from 91% to 86%, but it misses two patients instead of six.
Chasing the leaderboard number (accuracy) and chasing the actual job (don't miss a sick
child) pointed in opposite directions, and only one of them is the right thing to optimize
for a screening tool. That's a more useful lesson than the AUC number itself: the metric you
report is a design decision, not just an evaluation.

## Where this could go next

These are explicitly *not done* — they're the honest next steps if I kept working on this:

- **Stratify by severity, not just normal/pneumonia.** The dataset's bacterial/viral split
  already hints at this; a severity-graded readout (mild / moderate / severe) would be a
  far more clinically useful signal than a single score, and a better test of whether the
  model has learned something real about the disease rather than just the imaging source.
- **Grad-CAM alongside the occlusion map.** Occlusion is slow and coarse; a Grad-CAM overlay
  computed in one forward/backward pass would let the two interpretability methods check
  each other — if they disagree about where the evidence is, that's worth knowing before
  trusting either one.
- **A browser demo.** Wrapping `report.py` in a small Gradio app (upload an X-ray, see the
  score, the flag/clear verdict, and the occlusion overlay) would make this something a
  non-technical reviewer can try in 30 seconds instead of reading a table.
- **External validation.** Everything here is one hospital, one scanner, children aged 1–5.
  The single most important unanswered question is how much of that 0.971 AUC survives a
  trip to a different hospital.

## Data credits

D. Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep
Learning*, Cell, 2018. Images: [Mendeley Data](https://data.mendeley.com/datasets/rscbjbr9sj/2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), anonymised by the authors. The files in
`samples/` and the GIF are resized copies from its test set and are not covered by the MIT licence.

## Repository

Maintained in [william7608/Computer-vision](https://github.com/william7608/Computer-vision).

## Built with

Python · PyTorch · OpenCV · scikit-learn — CSE381 Computer Vision, MSA University
(Capstone catalog project #18: Medical Imaging Screening Classifier)
