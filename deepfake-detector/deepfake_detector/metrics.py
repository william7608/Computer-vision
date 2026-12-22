"""Frame- and video-level metrics and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)


def binary_metrics(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    y_pred = (prob >= threshold).astype(int)
    out = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fake": precision_score(y_true, y_pred, zero_division=0),
        "recall_fake": recall_score_safe(y_true, y_pred, 1),
        "recall_real": recall_score_safe(y_true, y_pred, 0),
        "f1_fake": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    # Balanced accuracy is the honest single number when classes are skewed
    # (DFDC is ~5 fakes per real video).
    out["balanced_accuracy"] = (out["recall_fake"] + out["recall_real"]) / 2
    out["roc_auc"] = roc_auc_score(y_true, prob) if len(set(y_true)) == 2 else float("nan")
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def recall_score_safe(y_true, y_pred, cls: int) -> float:
    mask = y_true == cls
    return float((y_pred[mask] == cls).mean()) if mask.any() else float("nan")


def best_threshold(y_true, prob) -> float:
    """Score cut that maximises balanced accuracy (Youden's J = TPR - FPR).

    AUC only measures *ranking*; the 0.5 cut can sit far from where the classes
    separate (a model can rank videos perfectly and still call all of them
    fake). Tune this on the validation split and keep it for test/inference.
    """
    y = np.asarray(y_true).astype(int)
    if len(set(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, np.asarray(prob, dtype=float))
    t = float(thr[int(np.argmax(tpr - fpr))])
    return min(max(t, 0.0), 1.0) if np.isfinite(t) else 0.5  # not rounded: rounding up could drop a sample


def aggregate_videos(frames: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Frame predictions (video_id, label, prob) -> one row per video.

    * ``vote``      - fraction of frames called fake (majority vote if >= 0.5)
    * ``mean_prob`` - average fake probability
    """
    g = frames.assign(is_fake=(frames["prob"] >= threshold).astype(float)).groupby("video_id")
    return pd.DataFrame({
        "label": g["label"].first(),
        "n_frames": g["prob"].size(),
        "vote": g["is_fake"].mean(),
        "mean_prob": g["prob"].mean(),
    }).reset_index()


def full_report(frames: pd.DataFrame, threshold: float = 0.5) -> dict:
    videos = aggregate_videos(frames, threshold)
    return {
        "frame": binary_metrics(frames["label"], frames["prob"], threshold),
        "video_majority_vote": binary_metrics(videos["label"], videos["vote"], 0.5),
        "video_mean_prob": binary_metrics(videos["label"], videos["mean_prob"], threshold),
    }


def plot_confusion(cm, path: str | Path, title: str = "Confusion matrix") -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["real", "fake"])
    ax.set_yticks([0, 1], ["real", "fake"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_roc(curves: dict[str, tuple], path: str | Path) -> None:
    """``curves``: name -> (y_true, prob)."""
    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    for name, (y, p) in curves.items():
        if len(set(np.asarray(y).astype(int))) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set_xlabel("false positive rate (real called fake)")
    ax.set_ylabel("true positive rate (fakes caught)")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def results_table(reports: dict[str, dict]) -> str:
    """Markdown table: model -> key numbers at frame and video level."""
    head = ("| Model | Frame AUC | Frame bal. acc | Video AUC (mean prob) "
            "| Video bal. acc (majority vote) |\n|---|---|---|---|---|")
    rows = []
    for name, r in reports.items():
        rows.append(
            f"| {name} | {r['frame']['roc_auc']:.3f} | {r['frame']['balanced_accuracy']:.3f} "
            f"| {r['video_mean_prob']['roc_auc']:.3f} | {r['video_majority_vote']['balanced_accuracy']:.3f} |"
        )
    return "\n".join([head, *rows])
