# Deepfake / Face-Swap Frame Detector

Decides whether a video of a face is **real or manipulated** (deepfake, face-swap,
face reenactment). It samples frames, finds and crops the face in each one, scores
every face with a transfer-learned CNN, and combines the frame scores into one
video verdict. Grad-CAM and occlusion maps show *where* on the face the model found
its evidence. A classical Fourier-spectrum baseline is included, so the CNN's gain
is measured against a simpler model rather than just claimed.

**Why:** face-swap videos are cheap to make and are used for fraud, impersonation
and misinformation. Detection is an active research problem and the department's
deepfake-detection research theme. This project builds the standard pipeline end to
end and evaluates it honestly: identity-disjoint splits, video-level metrics and
balanced accuracy on imbalanced data.


![demo](assets/demo.gif)

## Result

**On an identity-disjoint DFDC subset, EfficientNet-B0 reaches 0.79 frame AUC and 0.82 video AUC, against about 0.46 for a classical FFT-spectrum baseline (roughly chance).**

| Model | Frame AUC | Frame bal. acc | Video AUC (mean prob) | Video bal. acc (majority vote) |
|---|---|---|---|---|
| CNN (EfficientNet-B0) | 0.793 | 0.699 | 0.821 | 0.661 |
| CNN (EfficientNet-B0), val-tuned thr=0.48 | 0.793 | 0.628 | 0.821 | 0.589 |
| Baseline (FFT spectrum + logistic regression) | 0.463 | 0.485 | 0.464 | 0.536 |

> **How the DFDC run was done:** attaching the competition to a Kaggle notebook forces an old Python 3.6 environment. I copied `train_sample_videos` into a helper notebook's output and used that as the input of the training notebook (`DATA_ROOT` in the setup cell), which runs on the current environment.

> **Setup:** trained on a subset of the DFDC sample (50 videos per class, 6 frames per video, 1 head epoch + 2 fine-tune epochs) because of time limits. The test set is identity-disjoint but small (14 videos, 66 frames), so the numbers are noisy and should be read as indicative, not final. The validation-tuned threshold did not help here, most likely because the validation set was tiny.

![ROC curves](assets/roc.png)
![Frame-level confusion matrix](assets/confusion_frame.png)
![Video-level confusion matrix](assets/confusion_video.png)

### What the CNN looks at (Grad-CAM, real DFDC faces)
![Explain grid](assets/explain_grid.png)
Until the real-data run is done, the design choices are compared on controllable
synthetic data: see [Benchmarks](#benchmarks-synthetic-data-cpu-only) below.

## How it works

```mermaid
flowchart LR
    V[video] --> S[sample N frames<br/>evenly]
    S --> D[face detection<br/>YuNet / Haar]
    D --> C[square crop<br/>+30% margin, 224 px]
    C --> M[CNN<br/>ImageNet backbone + new head]
    M --> P[P fake per frame]
    P --> A[video verdict<br/>majority vote]
    M --> X[Grad-CAM +<br/>occlusion map]
```

| Stage | What | Course link |
|---|---|---|
| Frame sampling + face crop | evenly spaced frames; OpenCV YuNet detector (Haar cascade fallback); if a frame has no detection, the previous box is reused | Weeks 1–4 |
| Classical baseline | azimuthally averaged log power spectrum (up-sampling in face-swap pipelines leaves a high-frequency signature) + YCrCb colour statistics → logistic regression / SVM / kNN. Optional extra cues (`--features`): noise residual, error-level analysis, JPEG blockiness, LBP texture | Weeks 4, 11 |
| CNN | EfficientNet-B0 (or MobileNetV2 / ResNet). Stage 1: frozen backbone, train the head. Stage 2: unfreeze the last 3 blocks at a 10× lower LR | Week 12 |
| Video verdict | majority vote over frames, plus mean probability for AUC; eight alternative rules incl. temporal ones (`temporal.py`) | Week 11 |
| Decision threshold | tuned on the validation split (maximises balanced accuracy), stored in the checkpoint | Week 11 |
| Evaluation | confusion matrix, precision/recall, balanced accuracy, ROC-AUC at frame **and** video level | Week 11 |
| Explainability | Grad-CAM on the last conv stage + occlusion sensitivity map | Week 12 |

### Evaluation choices
- **Identity-disjoint split.** In DFDC, every fake is made from an original video of
  the same actor. Splitting frames or videos at random puts that actor's face in both
  train and test, and accuracy goes up for the wrong reason. Here, each fake is grouped
  with its original (in FF++, each source/target pair forms one group), and whole groups
  are assigned to train, val or test.
- **Class imbalance.** DFDC has about 5 fakes per real video, so a model that always
  answers "fake" already gets ~83% accuracy. Training uses a class-balanced sampler, and
  results are reported as balanced accuracy and ROC-AUC rather than plain accuracy.
- **Model selection** uses validation *video-level* AUC, because the output is one verdict per video.

## How to run

Python 3.12+ (see `requirements.txt`).

```bash
git clone https://github.com/william7608/Computer-vision
cd Computer-vision
pip install -r requirements.txt
pytest -q                                                   # ~1-2 min, 270+ tests on synthetic data (CPU)
python main.py prepare --dataset dfdc --root /path/to/train_sample_videos --out data/dfdc
python main.py baseline --manifest data/dfdc/manifest.csv --out runs/baseline            # add --features all for more cues
python main.py train    --manifest data/dfdc/manifest.csv --out runs/effnet
python main.py evaluate --manifest data/dfdc/manifest.csv --checkpoint runs/effnet/best.pt --baseline-preds runs/baseline/test_predictions.csv --out runs/effnet/eval
python main.py predict  my_clip.mp4 --checkpoint runs/effnet/best.pt --panel
python app.py --checkpoint runs/effnet/best.pt              # web demo on http://127.0.0.1:7860
```

**No GPU?** Open `notebooks/train_kaggle.ipynb` on Kaggle (free GPU) and *Run all*. It
runs the same commands and packages the results into `results.zip`.

## Beyond the baseline

Three additions go further than the standard pipeline, each answering a weakness
the experiments below exposed:

1. **More classical cues, ablated one by one** (`forensics.py`). Besides the Fourier
   spectrum the baseline can use a noise-residual profile, Error Level Analysis,
   JPEG 8x8 blockiness and LBP micro-texture (`--features fft | noise | ela | blocks | lbp | forensic | all`).
2. **Temporal video rules** (`temporal.py`). The CNN scores each frame alone, so the
   frame-to-video step is a design choice. Nine rules are compared (`mean`, `median`,
   `vote`, `max`, `topk`, `trimmed`, `weighted`, plus two that use frame *order*:
   `streak` = longest run of consecutive suspicious frames, `window_peak` = highest
   3-frame moving average). `evaluate` writes the comparison to `aggregators.md`;
   `predict` reports `peak_window_prob` and `longest_suspicious_run`.
3. **Validation-tuned threshold.** AUC only measures ranking. In the benchmarks an
   EfficientNet ranked videos perfectly (video AUC 1.00) yet scored 0.50 balanced accuracy
   at the default 0.5 cut. `train` now stores the cut that maximises balanced accuracy on
   the validation split, `evaluate` reports both rows, and `predict` / the demo use it
   (old checkpoints fall back to 0.5).

## Benchmarks (synthetic data, CPU only)

`benchmarks/run_benchmarks.py` compares components with several values each. It uses
a **synthetic** up-sampling cue whose strength and share of manipulated frames can be
dialled (real deepfake data cannot be bundled), CNNs start from **random weights**,
and everything runs on one CPU core. So these results compare *design choices*; they
are **not** deepfake-detection accuracy. Full tables: [`benchmarks/results/REPORT.md`](benchmarks/results/REPORT.md).

```bash
python benchmarks/run_benchmarks.py baselines   # cues x classifiers x cue strength
python benchmarks/run_benchmarks.py robustness  # JPEG / blur / rescale / noise at test time
python benchmarks/run_benchmarks.py aggregation # nine video rules x partial fakes x #frames
python benchmarks/run_benchmarks.py cnn         # ResNet-18 vs MobileNetV2 vs EfficientNet-B0
python benchmarks/run_benchmarks.py detectors   # Haar face detector on a real photo
python benchmarks/run_benchmarks.py explain     # Grad-CAM vs occlusion, known ground truth
python benchmarks/run_benchmarks.py report      # rebuild REPORT.md and figures
```

**What the numbers say** (details and spreads in the report):

| Question | Finding |
|---|---|
| Which classical cue? | On the faintest cue (strength 0.05) frame AUC is 0.79 for the FFT spectrum, 0.72 for noise residual, 0.61 for LBP, 0.55 for ELA and 0.50 (chance) for blockiness. Combining everything gives 0.82. The blockiness cue carries no information on this data, which the ablation makes visible. |
| Which classifier? | Logistic regression beat SVM and kNN on the small, hard settings. An RBF-SVM on all features fell *below* chance (0.40 frame AUC) from overfitting: more features need more data. |
| Frames or video? | Aggregating frames lifts weak detectors a lot: the FFT + colour baseline goes from frame AUC 0.79 to video AUC 0.99 at the same strength. |
| Robustness | Trained on clean data, the ResNet-18 kept 0.97 / 0.93 frame AUC at JPEG quality 30 / 15, where the FFT baseline was at 0.65 / 0.84 and the noise and LBP cues fell to chance or *below* it at several quality levels (they flip and call fakes real). Blur at sigma >= 1 pushed the CNN and all spectral/texture baselines to chance or below (only the weak ELA cue kept a little signal). Under down-up rescaling only the spectral baselines survived the mild 0.75x case (0.97) while the CNN fell to 0.41; both operations resemble the up-sampling the detectors learned as the fake trace. |
| Video rule | With a weak frame model and a fake manipulated in only 25 % of 16 frames, `window_peak` reached video AUC 0.83 vs 0.78 for the mean (0.91 vs 0.85 with 32 frames). The trade-off: on fully manipulated fakes it is slightly worse (0.97 vs 1.00). Peak-style rules need their own threshold, since at a fixed 0.5 cut they also fire on real videos. |
| CNN architecture | From random init, ResNet-18 learned the cue perfectly, EfficientNet-B0 ranked it well (frame AUC 0.98), MobileNetV2 stayed at chance in the same 6-epoch budget. This says nothing about pretrained use, which only the Kaggle run can test. |
| Threshold | EfficientNet balanced accuracy: 0.50 at the 0.5 cut, 1.00 at the validation-tuned cut (AUC unchanged). |
| Face detector | Haar found the face down to ~35 % scale and ~20° tilt, but missed at 30°+ and tiny sizes, and returned a wrong box for some `detect_max_side` values, so "detected" is not "correct" (IoU is checked). One photo only, illustrative. |
| Explanations | With a red patch at a known place, occlusion put 95 % of its heat on the patch (22x chance), Grad-CAM on the coarse last stage only 1.9x, below a plain centre prior (2.9x). Showing both, as the demo does, is justified. |

![baselines](assets/bench_baselines.png)
![robustness](assets/bench_robustness.png)
![aggregation](assets/bench_aggregation.png)

## Testing

```bash
pytest -q                          # everything
pytest -q tests/test_components.py # per-component sweeps (every architecture, seeds, sizes, edge cases)
```

* `test_pipeline.py` - end-to-end on synthetic videos: prepare, baseline, train, evaluate, explain, predict, plus a guard that the CNN learns an obvious cue.
* `test_components.py` - each module over several values: output shape for all four architectures, freezing depth and Grad-CAM/occlusion on three of them, crop margins and border cases, group-split leakage over 5 seeds x 3 fractions, class-balanced sampler at 3 imbalance levels, metrics edge cases, CLI parsing, every feature set through a save/load cycle, validation threshold.
* `test_forensics_temporal.py` - the new cues and the nine aggregation rules (bounds, monotonicity, hand-computed values, order dependence).
* `test_app.py` - the Gradio demo builds and `analyse` handles photo, video, no input and missing checkpoint.

The tests were also checked by *mutation*: six deliberate bugs (leaky split, off-by-one streak, wrong balanced accuracy, ignored crop margin, sign-flipped ELA, unbalanced sampler) are each caught by at least one test.

## Data

No data is committed to this repo. Supported layouts (`--dataset`):

| `--dataset` | Source | Access |
|---|---|---|
| `dfdc` | [Deepfake Detection Challenge](https://www.kaggle.com/c/deepfake-detection-challenge) (Kaggle). Any folder with `metadata.json` + mp4s | accept the competition rules on Kaggle |
| `ffpp` | [FaceForensics++](https://github.com/ondyari/FaceForensics), `--compression c23 --methods Deepfakes FaceSwap ...` | request via the authors' form, non-commercial research use |
| `folder` | your own `real/` and `fake/` folders of videos, images, or per-video frame folders | — |

## Project structure

```
deepfake_detector/
  faces.py       frame sampling, YuNet/Haar face detection, square cropping
  data.py        dataset listers (DFDC / FF++ / folder), face extraction, group-aware split
  dataset.py     PyTorch dataset, augmentations, class-balanced sampler
  baseline.py    spectrum + colour (+ optional forensic) features, scikit-learn classifiers
  forensics.py   noise residual, error-level analysis, JPEG blockiness, LBP
  temporal.py    nine frame-to-video rules (incl. order-aware ones) and their comparison
  model.py       transfer-learning models, freezing, checkpoints
  train.py       two-stage training loop
  inference.py   batch + single-file prediction
  metrics.py     frame/video metrics, ROC + confusion plots, results table
  explain.py     Grad-CAM, occlusion maps, explanation panels
benchmarks/      reproducible experiments + REPORT.md (synthetic data, CPU)
main.py          CLI: prepare | split | baseline | train | evaluate | explain | predict
app.py           Gradio demo (Hugging Face Spaces ready)
notebooks/       Kaggle training notebook
tests/           end-to-end, per-component, new-module and demo-app tests
assets/          benchmark figures
```

## Limitations
- Detectors trained on one dataset often lose much of their accuracy on fakes from
  newer generation methods. Treat the output as a course demo, not forensic evidence.
- Each frame is still classified on its own. Frame *order* is used only when frame scores
  are combined (`streak`, `window_peak`); flicker between frames is not modelled by the CNN.
- The benchmark numbers use a synthetic cue and untrained-from-scratch CNNs. T...they compare design choices, not real-world accuracy. The real DFDC result above comes from a small subset (14 test videos); FF++ has not been run.
- Face detection fails on profile views and very small faces. Those frames are skipped.

## What I learned

A simple frequency-based baseline (FFT spectrum + logistic regression) performed at about chance level (0.46 AUC), while a pretrained EfficientNet-B0 fine-tuned for only three epochs reached roughly 0.8 AUC (0.79 per frame, 0.82 per video), so learned features matter a lot for deepfake detection. Because the test set had only 14 videos and the split is by identity, the accuracy numbers moved a lot with every single video, which taught me that evaluation design and small-sample noise matter as much as the model, and that these results are indicative rather than final.
## Built with
Python · PyTorch · torchvision · OpenCV · scikit-learn · Gradio. CSE381 Computer Vision, MSA University.
