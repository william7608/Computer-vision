# Requirements checklist

Audit of this repo against the two course documents: **CSE381 Student Portfolio & GitHub Guide**
and **CSE381 Capstone Project Catalog, Project 15 (Deepfake / Face-Swap Frame Detector)**.

✅ = done and verified   ⬜ = not done yet (what is needed is written next to it)

Status of the last audit: **277 tests pass** (10 original + 267 added), the demo app builds and
runs, every pinned requirement resolves.

---

## A. Repository checklist (Portfolio Guide, "give this to students verbatim")

| | Requirement | Evidence / what is missing |
|---|---|---|
| ✅ | README: one-paragraph description of WHAT and WHY | top of `README.md` |
| ⬜ | README: screenshot or short GIF of it running | placeholder at `assets/demo.gif`. Needs a real recording of `python app.py` (~20 s). Benchmark figures and a Grad-CAM example from synthetic data are already in `assets/`, but they are not the app |
| ✅ | README: "How to run" section | 3–5 commands asked for; this pipeline has more stages, all listed. Every pinned package resolves (`pip --dry-run`), and `pytest` passes. A fresh `git clone` itself could not be tried |
| ⬜ | README: key result in one line | needs the Kaggle run (see D1). Format is already prepared in the README |
| ✅ | `requirements.txt` with exact versions | all 12 pins resolve (checked) |
| ✅ | `.gitignore` excludes datasets, `__pycache__`, `.ipynb_checkpoints`, large media | also model weights, `runs/`, `data/`, videos, `.env`, `kaggle.json` |
| ✅ | Code in at least 2 files, not one notebook | package of 12 modules + `main.py` + `app.py` |
| ✅ | `LICENSE` | MIT |
| ✅ | No committed API keys, passwords or personal data | scanned all files; the Kaggle notebook reads its GitHub token from Kaggle Secrets at run time, nothing is stored |

## B. README template sections

| | Section | Status |
|---|---|---|
| ✅ | Title + description | |
| ⬜ | `![demo](demo.gif)` | see A, needs a recording |
| ⬜ | Result (metric in one line) | table present but values are "–" until the real-data run |
| ✅ | How to run | |
| ⬜ | What I learned (2 sentences, **your own words**) | left as a TODO on purpose: it has to be your reflection |
| ✅ | Built with | |

## C. Catalog, Project 15 requirements

| | Requirement | Evidence / what is missing |
|---|---|---|
| ✅ | Face detection / cropping (classical or pretrained) | YuNet (pretrained) with Haar (classical) fallback in `faces.py`. Haar tested on a real photo (scale, tilt, brightness, blur, JPEG). **YuNet could not be tested here:** its model download host is blocked in my sandbox; it needs a normal internet connection |
| ✅ | Transfer-learned CNN, real vs fake (code) | `model.py`, `train.py`: EfficientNet-B0 / MobileNetV2 / ResNet-18/50, two-stage freeze → fine-tune |
| ⬜ | …trained on a public deepfake dataset | needs the Kaggle run (D1). Tests and benchmarks use synthetic data and random weights, so the ImageNet advantage is untested |
| ✅ | Frame-level, then video-level (majority vote) prediction | `metrics.py`, `inference.py`; now also eight alternative rules (`temporal.py`) |
| ✅ | Check dataset licensing / access terms | README "Data" table (DFDC rules acceptance; FF++ request form, non-commercial) |
| ✅ | Stretch: Grad-CAM / occlusion map | `explain.py`; now also **measured** against a known manipulation location (occlusion 22× chance, Grad-CAM 1.9×) |
| ✅ | Classical baseline vs CNN comparison (code) | FFT-spectrum baseline + `evaluate --baseline-preds`. ⬜ the real-data numbers come with D1 |
| ✅ | Honest evaluation (identity-disjoint split, imbalance) | group-aware split tested over 5 seeds × 3 fractions; balanced accuracy and AUC reported |

## D. Still to do (cannot be done from here)

| | Task | How |
|---|---|---|
| ⬜ D1 | Real-data training run | open `notebooks/train_kaggle.ipynb` on Kaggle (free GPU), attach the DFDC competition, *Run all*, then paste `runs/<arch>/eval/results.md`, `roc.png` and `explain_grid.png` into the README |
| ⬜ D2 | Record the demo GIF | `python app.py --checkpoint runs/effnet/best.pt`, record ~20 s, save as `assets/demo.gif`, replace the comment in the README |
| ⬜ D3 | Write "What I learned" | 2 sentences, your own words |
| ⬜ D4 | Commit and push the new files | `git add . && git commit -m "Add forensic cues, temporal rules, tests, benchmarks" && git push` |
| ⬜ D5 | (Optional, Milestone 3 / catalog) Free Hugging Face Space | `app.py` is Spaces-ready; needs a trained checkpoint |
| ⬜ D6 | (Optional) LinkedIn post, 2–3 sentences + GIF | after D2 |

---

## E. Creativity (5 marks): what was added beyond the standard pipeline

| New | Where | Why it is more than a restyle |
|---|---|---|
| Four extra classical forensic cues, ablated one by one | `forensics.py`, `baseline.py --features` | the baseline was spectrum-only; now noise residual, error-level analysis, JPEG blockiness, LBP are separate switchable cues, and the ablation shows which ones carry signal (blockiness: none) |
| Nine frame-to-video rules incl. order-aware `streak` and `window_peak` | `temporal.py` | answers the README's own limitation "temporal cues are not modelled"; measured on partial fakes (AUC 0.83 vs 0.78 for the mean) |
| Validation-tuned decision threshold stored in the checkpoint | `metrics.best_threshold`, `train.py`, `main.py`, `app.py` | found by the benchmark: EfficientNet had AUC 1.00 but 0.50 balanced accuracy at the 0.5 cut; tuned cut gives 1.00 |
| Controllable synthetic benchmark (cue strength, share of manipulated frames) | `benchmarks/synthetic.py` | real data cannot be bundled; this lets every design choice be tested on easy and hard cases |
| Explanation-quality test with ground truth and trivial baselines | `run_benchmarks.py explain` | most projects show Grad-CAM pictures; this scores them against a known location, with random and centre-prior references |

## F. Testing with different values, and comparisons

277 tests: `test_pipeline.py` 10, `test_components.py` 156, `test_forensics_temporal.py` 106, `test_app.py` 5.
Mutation check: 6 deliberately broken versions of the code are each caught by a test.

| Experiment (`benchmarks/run_benchmarks.py`) | Values compared |
|---|---|
| `baselines` | 8 feature sets × 3 classifiers × 4 cue strengths × 3 seeds (288 fits) |
| `robustness` | 5 baselines + CNN × 16 test conditions (JPEG 95…15, blur, down-up rescale, noise) × 3 seeds |
| `aggregation` | 9 video rules × 4 shares of manipulated frames × 4 frame counts × 5 seeds |
| `cnn` | ResNet-18 vs MobileNetV2 vs EfficientNet-B0 vs FFT baseline; ResNet-18 at 3 cue strengths |
| `detectors` | Haar face detector under 6 scales, 6 tilts, 5 gammas, 4 blurs, 4 JPEG qualities, 4 `detect_max_side` values |
| `explain` | Grad-CAM vs occlusion vs centre prior vs random, 40 test fakes |

Tables and figures: `benchmarks/results/REPORT.md`, `assets/bench_*.png`.

## G. Known notes (not blocking)

* The benchmark data are **synthetic** and CNNs start from **random weights** (the ImageNet download is blocked in my sandbox). They compare design choices, not real deepfake accuracy.
* `SVC(probability=True)` gives a deprecation warning in scikit-learn 1.9+ and is removed in 1.11. Harmless with the pinned 1.10.0; replace with `CalibratedClassifierCV` if you ever unpin.
* `torch.load(..., weights_only=False)` is used for checkpoints: only load checkpoints you trained or trust.
* Haar needs real faces; the synthetic test faces are found with the `center` detector backend.
