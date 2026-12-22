# Tomato Leaf Disease Classifier

**GitHub:** [william7608](https://github.com/william7608)  
**Repository:** [Computer-vision](https://github.com/william7608/Computer-vision)

Names the disease on a tomato leaf from one photo: nine diseases or healthy. Tomato is a
major crop in Egypt, and several of these diseases call for opposite treatments, so an
early hint from a phone photo is useful. The project compares a classical baseline with
transfer learning, and lab photos with photos taken in real fields.

![demo](docs/demo.gif)

## Result

**97.9% on lab photos and 75% on field photos** (3,639 and 69 test photos, ten classes).
The same network trained on lab photos alone scores 98.4% in the lab and only 25% in the field.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860, pick an example or upload a leaf. The app shows the
probabilities and a Grad-CAM heat map of the area that decided the answer. Below 70%
confidence it says that it is not sure.

| Command | What it does |
|---|---|
| `python predict.py samples/*.jpg --out results` | Same thing from the command line |
| `python get_data.py` | Download PlantVillage and PlantDoc (2.3 GB) |
| `python train.py` | Train all models (16 minutes on an RTX 4070 laptop GPU) |
| `python evaluate.py` | Reproduce the tables below |
| `python make_demo.py` | Rebuild the GIF |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

`app.py` is a plain Gradio file, so it can be pushed to a Hugging Face Space as it is.

## Pipeline

1. **Baseline:** an HSV colour histogram and local binary patterns at three scales (158
   numbers per photo), classified with k-nearest neighbours.
2. **Frozen backbone:** MobileNetV2 pretrained on ImageNet, only the last layer is trained.
3. **Fine-tuning:** all layers, small learning rate. The augmentation changes rotation, crop,
   light, colour balance and sharpness, because those separate a phone from a lab camera.
4. **Field photos:** the final model also trains on 677 PlantDoc photos, each shown four
   times per epoch against 12,000 lab photos.

## Creative extras

`leaf/creative.py` turns a prediction into something a farmer or extension
worker can read in seconds, reusing the app's own 70% "not sure" cutoff for
colour-coding. No model logic here, just presentation.

- **Diagnosis card** — one shareable card: leaf photo, bilingual (EN/AR)
  disease name, a green/yellow/amber confidence bar, and a one-line note.
  Arabic needs an Arabic-capable TTF (e.g. Noto Naskh Arabic) passed via
  `--arabic-font`; without one it's skipped rather than showing tofu boxes.

  ```bash
  python -m leaf.creative card --photo samples/leaf1.jpg \
    --disease "Early Blight" --disease-ar "لفحة مبكرة" \
    --confidence 0.93 --out docs/card.jpg
  ```

- **Field report** — a contact-sheet grid of several diagnosed leaves from
  one field walk, each labelled with disease + confidence, so a scouting
  pass produces one shareable summary image instead of several.

  ```bash
  python -m leaf.creative field-report --out docs/field_report.jpg \
    --entry samples/leaf1.jpg "Early Blight" 0.93 \
    --entry samples/leaf2.jpg "Healthy" 0.99
  ```

## Evaluation

| Model | Lab photos (PlantVillage) | macro F1 | Field photos (PlantDoc) | 95% interval |
|---|---|---|---|---|
| Colour + texture + kNN | 94.4% | 0.931 | 13.0% | 6%-22% |
| MobileNetV2, frozen backbone | 94.6% | 0.934 | 24.6% | 14%-35% |
| MobileNetV2, fine-tuned on lab photos | **98.4%** | 0.982 | 24.6% | 14%-35% |
| MobileNetV2, lab + field photos (final) | 97.9% | 0.976 | **75.4%** | 65%-86% |

In the lab, transfer learning beats the baseline by 4 points. In the field the first
three models are close to useless, and more lab training does not change that. Every lab
photo shows one leaf on a grey table, so the networks never learned to ignore a background.

![confusion](docs/confusion.png)

**How the data was split.** PlantVillage contains several photos of the same leaf. I used the
official split, which groups them, found five leaves that still appeared on both sides and
removed them from training. The validation set is cut by leaf as well.

**Limits**

- 69 field photos is a small test set, hence the wide interval. Five of them are also in
  PlantDoc's training folder. Without them the accuracy is 75.0% (48 of 64).
- PlantDoc was collected from the web. Some of its photos are slides with text, and some
  labels are questionable.
- It has no target spot and almost no spider mites, so for those two there is no field result.
- When the final model is at least 70% confident it is right on 89% of the field photos,
  otherwise on 62%. The app uses that limit for its warning.
- No photo comes from an Egyptian field. That is the first thing to add before using it here.
- The treatment lines in the app are general advice, not an agronomist's opinion.

## Project structure

```
leaf/
  data.py        file lists, splits by leaf
  classical.py   colour histogram and local binary patterns
  model.py       MobileNetV2, Grad-CAM
  report.py      prediction in words
  creative.py    shareable diagnosis card + field-scouting contact sheet
app.py  predict.py  get_data.py  train.py  evaluate.py  make_demo.py
models/field.pt       final model, 4.6 MB
models/finetuned.pt   lab photos only, for comparison
samples/              seven PlantDoc test photos, one of them misread
```

## What I learned

A test set from the same source as the training set says little about real use: 98% in the
lab turned into 25% in the field. Adding fewer than 700 real photos helped far more than
any change to the network.

## Data credits

- PlantVillage: D. Hughes and M. Salathé, *An open access repository of images on plant health*,
  2015, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- PlantDoc: D. Singh et al., *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD
  2020, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photos in `samples/` and in the GIF
  are from its test set, resized, and are not covered by the MIT licence.

## Built with

Python · PyTorch · OpenCV · scikit-learn · Gradio — CSE381 Computer Vision, MSA University

## Repository

This project is included in [william7608/Computer-vision](https://github.com/william7608/Computer-vision).
(Capstone catalog project #13: Egyptian Crop Leaf-Disease Classifier)
