"""Classical baseline: frequency-spectrum features + a linear/kNN classifier.

Generators and face-swap blending up-sample images, which leaves periodic
artifacts that show up as an unusual high-frequency tail in the Fourier
spectrum (Durall et al., CVPR 2020, "Watch your up-convolution"). The feature
is the azimuthally averaged log power spectrum of the grey face crop - a 1-D
curve of energy vs. spatial frequency - so the whole baseline is plain NumPy +
scikit-learn, no deep learning.

Other cues (noise residual, error-level analysis, JPEG blockiness, LBP texture;
see ``forensics.py``) can be switched on with ``feature_set`` so each one can be
ablated. The default, ``"fft_color"``, is the original two-cue baseline.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from .forensics import blockiness, ela_stats, lbp_hist, noise_residual_stats, to_gray


def radial_spectrum(gray: np.ndarray, size: int = 128, n_bins: int | None = None) -> np.ndarray:
    """Azimuthally averaged log-magnitude spectrum of a square grey image."""
    g = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    g *= np.outer(np.hanning(size), np.hanning(size)).astype(np.float32)  # reduce edge leakage
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    c = size // 2
    yy, xx = np.indices(mag.shape)
    r = np.hypot(yy - c, xx - c).astype(int)
    n_bins = n_bins or c
    r = np.clip(r, 0, n_bins - 1)
    sums = np.bincount(r.ravel(), weights=mag.ravel(), minlength=n_bins)
    counts = np.bincount(r.ravel(), minlength=n_bins)
    prof = sums / np.maximum(counts, 1)
    return prof / (prof.max() + 1e-8)  # scale-invariant shape of the curve


def color_stats(bgr: np.ndarray) -> np.ndarray:
    """Mean/std per YCrCb channel - blending often leaves a skin-tone seam."""
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).reshape(-1, 3).astype(np.float32) / 255.0
    return np.concatenate([ycc.mean(0), ycc.std(0)])


# name -> function(BGR crop) -> 1-D feature vector
_CUES = {
    "fft": lambda bgr: radial_spectrum(to_gray(bgr)),
    "color": color_stats,
    "noise": lambda bgr: noise_residual_stats(to_gray(bgr)),
    "ela": ela_stats,
    "blocks": lambda bgr: blockiness(to_gray(bgr)),
    "lbp": lambda bgr: lbp_hist(to_gray(bgr)),
}

# feature_set -> the cues it concatenates (``fft_color`` is the original baseline)
FEATURE_SETS = {
    "fft": ("fft",),
    "fft_color": ("fft", "color"),
    "noise": ("noise",),
    "ela": ("ela",),
    "blocks": ("blocks",),
    "lbp": ("lbp",),
    "forensic": ("noise", "ela", "blocks", "lbp"),
    "all": ("fft", "color", "noise", "ela", "blocks", "lbp"),
}
DEFAULT_FEATURES = "fft_color"


def feature_vector(bgr: np.ndarray, feature_set: str = DEFAULT_FEATURES) -> np.ndarray:
    """Feature vector of one in-memory BGR face crop."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {list(FEATURE_SETS)}")
    return np.concatenate([_CUES[c](bgr) for c in FEATURE_SETS[feature_set]]).astype(np.float32)


def features_for(paths, root: str | Path, feature_set: str = DEFAULT_FEATURES) -> np.ndarray:
    root = Path(root)
    feats = []
    for p in tqdm(paths, desc=f"{feature_set} features", leave=False):
        bgr = cv2.imread(str(root / p))
        if bgr is None:
            raise IOError(f"Cannot read face crop: {root / p}")
        feats.append(feature_vector(bgr, feature_set))
    return np.stack(feats)


def make_classifier(kind: str = "logreg"):
    if kind == "logreg":
        clf = LogisticRegression(max_iter=5000, class_weight="balanced")
    elif kind == "svm":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced", C=3.0)
    elif kind == "knn":
        clf = KNeighborsClassifier(n_neighbors=15, weights="distance")
    else:
        raise ValueError("kind must be logreg | svm | knn")
    return make_pipeline(StandardScaler(), clf)


def train_baseline(df: pd.DataFrame, root: str | Path, kind: str = "logreg",
                   max_train: int | None = 20000, seed: int = 42, feature_set: str = DEFAULT_FEATURES):
    train = df[df["split"] == "train"]
    if max_train and len(train) > max_train:  # SVM/kNN scale badly; subsample per class
        k = max_train // 2
        train = pd.concat([d.sample(min(len(d), k), random_state=seed) for _, d in train.groupby("label")])
    X = features_for(train["path"], root, feature_set)
    model = make_classifier(kind).fit(X, train["label"].values)
    model.feature_set = feature_set  # remembered so predict_baseline() uses the same cues
    return model


def predict_baseline(model, df: pd.DataFrame, root: str | Path) -> np.ndarray:
    fs = getattr(model, "feature_set", DEFAULT_FEATURES)
    return model.predict_proba(features_for(df["path"], root, fs))[:, 1]


def save(model, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path: str | Path):
    return joblib.load(path)
