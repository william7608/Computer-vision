"""Experiments that compare the project's components with different values.

    python benchmarks/run_benchmarks.py baselines     # feature sets x classifiers x cue strength
    python benchmarks/run_benchmarks.py robustness    # JPEG / blur / rescale / noise at test time
    python benchmarks/run_benchmarks.py aggregation   # nine video-level rules x partial fakes x #frames
    python benchmarks/run_benchmarks.py cnn           # resnet18 vs mobilenet_v2 vs efficientnet_b0
    python benchmarks/run_benchmarks.py detectors     # Haar face detector on a real photo
    python benchmarks/run_benchmarks.py explain       # Grad-CAM vs occlusion vs priors, known ground truth
    python benchmarks/run_benchmarks.py report        # rebuild REPORT.md + figures from the CSVs

Each command writes a CSV to ``benchmarks/results/``. Everything runs on CPU on
synthetic data (see synthetic.py); it compares *components*, it does not measure
real deepfake accuracy. CNNs start from random weights because the ImageNet
weights need a download - the pretrained gain can only be measured on Kaggle.
"""

from __future__ import annotations

import os

os.environ.setdefault("TQDM_DISABLE", "1")  # keep the console readable

import argparse  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.synthetic import DEGRADATIONS, build_dataset, degrade, make_pair, make_patch_dataset  # noqa: E402
from deepfake_detector import baseline as B  # noqa: E402
from deepfake_detector.faces import FaceDetector, sample_frame_indices  # noqa: E402
from deepfake_detector.metrics import full_report  # noqa: E402
from deepfake_detector.temporal import AGGREGATORS, compare_aggregators  # noqa: E402

warnings.filterwarnings("ignore")
RES = ROOT / "benchmarks" / "results"
ASSETS = ROOT / "assets"
RES.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(exist_ok=True)


def _csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RES / f"{name}.csv", index=False)
    print(f"-> {RES / (name + '.csv')}  ({len(df)} rows)")


def _read(df: pd.DataFrame, root: Path) -> list[np.ndarray]:
    return [cv2.imread(str(root / p)) for p in df["path"]]


def _cue_matrices(imgs: list[np.ndarray], only=None) -> dict[str, np.ndarray]:
    """Compute every cue once per image; feature sets are column-concatenations of these."""
    return {c: np.stack([fn(im) for im in imgs]) for c, fn in B._CUES.items() if only is None or c in only}


def _features(cues: dict[str, np.ndarray], feature_set: str) -> np.ndarray:
    return np.hstack([cues[c] for c in B.FEATURE_SETS[feature_set]])


def _reports(df_part: pd.DataFrame, prob: np.ndarray, thr: float | None = None) -> dict:
    """AUCs and video balanced accuracy at 0.5; with ``thr`` also at a validation-tuned cut."""
    rep = full_report(df_part.assign(prob=prob))
    out = {"frame_auc": rep["frame"]["roc_auc"], "video_auc": rep["video_mean_prob"]["roc_auc"],
           "video_bal_acc": rep["video_majority_vote"]["balanced_accuracy"]}
    if thr is not None:
        out["video_bal_acc_tuned"] = full_report(df_part.assign(prob=prob), thr)["video_majority_vote"]["balanced_accuracy"]
    return out


# --------------------------------------------------------------------------- #
# 1. classical baselines: which cues, which classifier, how subtle a cue?
# --------------------------------------------------------------------------- #
def exp_baselines(seeds=(0, 1, 2), strengths=(0.05, 0.1, 0.2, 0.5), n_pairs=60, n_frames=8, size=96):
    rows = []
    for strength in strengths:
        for seed in seeds:
            with tempfile.TemporaryDirectory() as d:
                _, df = build_dataset(d, n_pairs, n_frames, size, strength, seed=seed)
                cues = _cue_matrices(_read(df, Path(d)))
            tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
            y = df.label.to_numpy()
            for fs in B.FEATURE_SETS:
                X = _features(cues, fs)
                for kind in ("logreg", "svm", "knn"):
                    model = B.make_classifier(kind).fit(X[tr], y[tr])
                    rows.append({"strength": strength, "seed": seed, "features": fs, "clf": kind,
                                 **_reports(df[te], model.predict_proba(X[te])[:, 1])})
            print(f"baselines: strength={strength} seed={seed} done", flush=True)
    _csv(pd.DataFrame(rows), "baselines")


# --------------------------------------------------------------------------- #
# helpers for CNN training through the project's own pipeline
# --------------------------------------------------------------------------- #
def _train_cnn(manifest: Path, out: Path, arch: str, size: int, epochs: int = 6, seed: int = 0):
    from deepfake_detector.model import load_checkpoint
    from deepfake_detector.train import TrainConfig, train

    cfg = TrainConfig(arch=arch, pretrained=False, size=size, batch_size=32, epochs_head=1,
                      epochs_finetune=epochs, unfreeze_last=99, lr_head=1e-3, lr_finetune=1e-3,
                      patience=6, workers=0, amp=False, seed=seed)
    t0 = time.time()
    best = train(manifest, out, cfg, device=__import__("torch").device("cpu"))
    secs = time.time() - t0
    model, meta = load_checkpoint(best, "cpu")
    return model, meta, secs


def _cnn_probs(model, imgs: list[np.ndarray], size: int, chunk: int = 64) -> np.ndarray:
    from deepfake_detector.inference import predict_crops
    return np.concatenate([predict_crops(model, imgs[i:i + chunk], size) for i in range(0, len(imgs), chunk)])


# --------------------------------------------------------------------------- #
# 2. robustness: train on clean crops, test on degraded ones
# --------------------------------------------------------------------------- #
def exp_robustness(seeds=(0, 1, 2), strength=0.3, n_pairs=60, n_frames=8, size=96, with_cnn=True):
    rows = []
    sets = ("fft_color", "noise", "ela", "lbp", "all")
    for seed in seeds:
        with tempfile.TemporaryDirectory() as d:
            manifest, df = build_dataset(d, n_pairs, n_frames, size, strength, seed=seed)
            imgs = _read(df, Path(d))
            tr, te = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
            y = df.label.to_numpy()
            cues = _cue_matrices([im for im, m in zip(imgs, tr) if m])
            models = {fs: B.make_classifier("logreg").fit(_features(cues, fs), y[tr]) for fs in sets}
            cnn = None
            if with_cnn and seed == seeds[0]:
                cnn, _, secs = _train_cnn(manifest, Path(d) / "cnn", "resnet18", size, epochs=6, seed=seed)
                print(f"robustness: CNN trained in {secs:.0f}s", flush=True)
            test_imgs = [im for im, m in zip(imgs, te) if m]
            dte = df[te]
            for kind, level in DEGRADATIONS:
                deg = [degrade(im, kind, level, seed=i) for i, im in enumerate(test_imgs)]
                dcues = _cue_matrices(deg)
                for fs in sets:
                    rows.append({"train_strength": strength, "seed": seed, "model": f"baseline:{fs}",
                                 "degradation": kind, "level": level, **_reports(dte, models[fs].predict_proba(_features(dcues, fs))[:, 1])})
                if cnn is not None:
                    rows.append({"train_strength": strength, "seed": seed, "model": "CNN:resnet18",
                                 "degradation": kind, "level": level, **_reports(dte, _cnn_probs(cnn, deg, size))})
        print(f"robustness: seed={seed} done", flush=True)
    out = RES / "robustness.csv"
    new = pd.DataFrame(rows)
    if out.exists():  # keep runs made at other training strengths
        old = pd.read_csv(out)
        new = pd.concat([old[old.train_strength != strength], new], ignore_index=True)
    _csv(new, "robustness")


# --------------------------------------------------------------------------- #
# 3. video-level aggregation vs partial manipulation and number of frames
# --------------------------------------------------------------------------- #
def exp_aggregation(seeds=range(5), feature_set="noise", strength=0.1, fracs=(1.0, 0.5, 0.25, 0.1),
                    n_list=(4, 8, 16, 32), n_test_pairs=30, size=96, n_long=32):
    rows, frame_rows = [], []
    for seed in seeds:
        with tempfile.TemporaryDirectory() as d:
            _, df = build_dataset(d, 60, 8, size, strength, seed=seed)
            tr = (df.split == "train").to_numpy()
            need = B.FEATURE_SETS[feature_set]
            cues = _cue_matrices([im for im, m in zip(_read(df, Path(d)), tr) if m], need)
        model = B.make_classifier("logreg").fit(_features(cues, feature_set), df.label.to_numpy()[tr])
        for frac in fracs:
            recs = []
            for g in range(n_test_pairs):
                real, fake, mask = make_pair(10_000_000 + seed * 1000 + g, n_long, size, strength, frac)
                for label, frames in ((0, real), (1, fake)):
                    imgs = [cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])[1], 1) for f in frames]
                    p = model.predict_proba(_features(_cue_matrices(imgs, need), feature_set))[:, 1]
                    recs += [{"video_id": f"{label}_{g}", "label": label, "t": t, "prob": float(q),
                              "manip": bool(label and mask[t])} for t, q in enumerate(p)]
            allf = pd.DataFrame(recs)
            m = allf[allf.manip | (allf.label == 0)]
            frame_rows.append({"seed": seed, "frac": frac, "frame_auc_on_manipulated":
                               roc_auc_score(m.label, m.prob)})
            for n in n_list:
                keep = set(sample_frame_indices(n_long, n))
                sub = allf[allf.t.isin(keep)].assign(path=lambda x: x.video_id + "/" + x.t.map("{:05d}".format) + ".jpg")
                for _, r in compare_aggregators(sub).iterrows():
                    rows.append({"seed": seed, "frac": frac, "n_frames": n, "method": r.method,
                                 "video_auc": r.video_auc, "video_bal_acc": r.video_bal_acc})
        print(f"aggregation: seed={seed} done", flush=True)
    _csv(pd.DataFrame(rows), "aggregation")
    _csv(pd.DataFrame(frame_rows), "aggregation_frame_auc")


# --------------------------------------------------------------------------- #
# 4. CNN architectures (random init) vs the classical baseline, easy -> hard cue
# --------------------------------------------------------------------------- #
def exp_cnn(archs=("resnet18", "mobilenet_v2", "efficientnet_b0"), strengths=(1.0, 0.3, 0.1),
            n_pairs=40, n_frames=8, size=96, seed=0, append=True):
    from deepfake_detector.model import count_params

    out_csv = RES / "cnn_archs.csv"
    rows = pd.read_csv(out_csv).to_dict("records") if (append and out_csv.exists()) else []
    for strength in strengths:
        with tempfile.TemporaryDirectory() as d:
            manifest, df = build_dataset(d, n_pairs, n_frames, size, strength, seed=seed)
            te = df[df.split == "test"]
            cues_tr = _cue_matrices(_read(df[df.split == "train"], Path(d)))
            cues_te = _cue_matrices(_read(te, Path(d)))
            va = df[df.split == "val"]
            cues_va = _cue_matrices(_read(va, Path(d)))
            base = B.make_classifier("logreg").fit(_features(cues_tr, "fft_color"), df[df.split == "train"].label)
            from deepfake_detector.metrics import best_threshold
            base_thr = best_threshold(va.label, base.predict_proba(_features(cues_va, "fft_color"))[:, 1])
            rows = [r for r in rows if not (r["model"] == "baseline:fft_color" and r["strength"] == strength)]
            rows.append({"model": "baseline:fft_color", "strength": strength, "params_total": 0,
                         "train_sec": 0.0, "infer_ms": 0.0,
                         **_reports(te, base.predict_proba(_features(cues_te, "fft_color"))[:, 1], base_thr)})
            for arch in archs:
                model, meta, secs = _train_cnn(manifest, Path(d) / arch, arch, size, epochs=6, seed=seed)
                imgs = _read(te, Path(d))
                t0 = time.time()
                prob = _cnn_probs(model, imgs, size)
                infer_ms = 1000 * (time.time() - t0) / len(imgs)
                rows = [r for r in rows if not (r["model"] == f"CNN:{arch}" and r["strength"] == strength)]
                rows.append({"model": f"CNN:{arch}", "strength": strength, "params_total": count_params(model)[1],
                             "train_sec": round(secs, 1), "infer_ms": round(infer_ms, 1),
                             **_reports(te, prob, meta.get("threshold"))})
                print(f"cnn: {arch} strength={strength}: {rows[-1]}", flush=True)
    _csv(pd.DataFrame(rows), "cnn_archs")


# --------------------------------------------------------------------------- #
# 5. face detector on a real photograph under controlled changes
# --------------------------------------------------------------------------- #
def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a.area + b.area - inter + 1e-9)


def exp_detectors():
    from skimage import data

    img = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    det = FaceDetector("haar")
    ref = det.detect(img)
    rows = []

    def record(kind, level, frame, to_ref, target=None):
        """``target`` = where the true face is in ``frame`` (defaults to the reference box)."""
        target = target or ref
        t0 = time.time()
        box = det.detect(frame)
        ms = 1000 * (time.time() - t0)
        box = to_ref(box) if box is not None else None
        iou = round(_iou(box, target), 3) if box else 0.0
        rows.append({"transform": kind, "level": level, "detected": box is not None, "iou_vs_truth": iou,
                     "correct": iou >= 0.5, "ms": round(ms, 1)})

    ident = lambda b: b  # noqa: E731
    for s in (1.0, 0.75, 0.5, 0.35, 0.25, 0.15):
        record("scale", s, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), lambda b, s=s: b.scaled(1 / s))
    for a in (0, 10, 20, 30, 45, 90):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        cx, cy = M @ np.array([ref.x + ref.w / 2, ref.y + ref.h / 2, 1.0])   # where the face went
        moved = type(ref)(cx - ref.w / 2, cy - ref.h / 2, ref.w, ref.h)
        record("rotation_deg", a, cv2.warpAffine(img, M, (w, h)), ident, moved)
    for g in (0.3, 0.6, 1.0, 1.8, 3.0):
        lut = (255 * (np.arange(256) / 255.0) ** g).astype(np.uint8)
        record("gamma", g, cv2.LUT(img, lut), ident)
    for s in (0, 2, 4, 8):
        record("blur_sigma", s, cv2.GaussianBlur(img, (0, 0), s) if s else img, ident)
    for q in (90, 50, 20, 5):
        record("jpeg_quality", q, cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1), ident)
    for side in (160, 320, 640, 1280):  # detect_max_side: speed vs. recall on a 4x up-sized photo
        big = cv2.resize(img, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        d2 = FaceDetector("haar", detect_max_side=side)
        t0 = time.time()
        b = d2.detect(big)
        iou = round(_iou(b.scaled(1 / 2.5), ref), 3) if b else 0.0
        rows.append({"transform": "detect_max_side", "level": side, "detected": b is not None,
                     "iou_vs_truth": iou, "correct": iou >= 0.5, "ms": round(1000 * (time.time() - t0), 1)})
    _csv(pd.DataFrame(rows), "detectors")


# --------------------------------------------------------------------------- #
# 6. does Grad-CAM actually point at the manipulation? (known patch location)
# --------------------------------------------------------------------------- #
def exp_explain(size=96, patch=20, seed=0, n_eval=40):
    from deepfake_detector.explain import grad_cam, occlusion_map

    with tempfile.TemporaryDirectory() as d:
        manifest, df = make_patch_dataset(d, n_videos=40, n_frames=6, size=size, patch=patch, seed=seed)
        boxes = pd.read_csv(Path(d) / "boxes.csv").set_index("path")
        model, _, secs = _train_cnn(manifest, Path(d) / "cnn", "resnet18", size, epochs=8, seed=seed)
        test = df[(df.split == "test") & (df.label == 1)].head(n_eval)
        imgs = _read(test, Path(d))
        p = _cnn_probs(model, imgs, size)
        print(f"explain: CNN trained in {secs:.0f}s; mean P(fake) on test fakes = {p.mean():.2f}", flush=True)
        yy, xx = np.mgrid[0:size, 0:size]
        centre_prior = np.exp(-(((yy - size / 2) ** 2 + (xx - size / 2) ** 2) / (2 * (size / 5) ** 2))).astype(np.float32)
        rng = np.random.default_rng(seed)
        rows = []
        for path, img, prob in zip(test.path, imgs, p):
            if prob < 0.5:
                continue  # explain only what the model actually flags
            b = boxes.loc[path]
            inside = np.zeros((size, size), bool)
            inside[int(b.y):int(b.y + b.h), int(b.x):int(b.x + b.w)] = True
            tol = np.zeros_like(inside)
            tol[max(0, int(b.y) - 8):int(b.y + b.h) + 8, max(0, int(b.x) - 8):int(b.x + b.w) + 8] = True
            maps = {"grad_cam": grad_cam(model, img, size)[0],
                    "occlusion": occlusion_map(model, img, size, patch=16, stride=8)[0],
                    "centre_prior": centre_prior, "random": rng.random((size, size)).astype(np.float32)}
            for name, heat in maps.items():
                heat = heat - heat.min()
                rows.append({"method": name,
                             "pointing_hit": bool(tol[np.unravel_index(heat.argmax(), heat.shape)]),
                             "energy_in_patch": float(heat[inside].sum() / (heat.sum() + 1e-9)),
                             "area_share": float(inside.mean())})
        _csv(pd.DataFrame(rows), "explain")
        # one picture of the first few explanations for the README
        from deepfake_detector.explain import explanation_panel
        panels = [explanation_panel(model, im, size) for im, pr in zip(imgs[:4], p[:4])]
        cv2.imwrite(str(ASSETS / "explain_grid_synthetic.png"), np.concatenate(panels, axis=0))


# --------------------------------------------------------------------------- #
COMMANDS = {"baselines": exp_baselines, "robustness": exp_robustness, "aggregation": exp_aggregation,
            "cnn": exp_cnn, "detectors": exp_detectors, "explain": exp_explain}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=[*COMMANDS, "report"])
    ap.add_argument("--seeds", type=int, default=None, help="number of random seeds (default depends on experiment)")
    ap.add_argument("--archs", nargs="*", default=None, help="cnn: subset of architectures")
    ap.add_argument("--strengths", nargs="*", type=float, default=None, help="cnn/baselines: cue strengths")
    ap.add_argument("--no-cnn", action="store_true", help="robustness: skip the CNN")
    a = ap.parse_args(argv)
    kw = {}
    if a.cmd in ("baselines", "robustness", "aggregation") and a.seeds:
        kw["seeds"] = range(a.seeds)
    if a.cmd == "cnn":
        if a.archs:
            kw["archs"] = tuple(a.archs)
        if a.strengths:
            kw["strengths"] = tuple(a.strengths)
    if a.cmd == "baselines" and a.strengths:
        kw["strengths"] = tuple(a.strengths)
    if a.cmd == "robustness" and a.no_cnn:
        kw["with_cnn"] = False
    if a.cmd == "robustness" and a.strengths:
        kw["strength"] = a.strengths[0]
    if a.cmd == "report":
        from benchmarks.report import build_report
        build_report()
    else:
        COMMANDS[a.cmd](**kw)


if __name__ == "__main__":
    main()
