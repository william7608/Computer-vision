"""From per-frame fake probabilities to one video score - and which rule is best.

The CNN scores each frame on its own, so the *video* decision is a separate
design choice. Majority vote is the textbook rule, but it assumes a fake is
manipulated in most of its frames. Real fakes are often partial (a swapped face
only for part of the clip, or lost by the detector in some frames), and then a
vote dilutes the evidence. This module provides several rules that all return a
score in [0, 1] (higher = more likely fake), so they can be compared on equal
terms with :func:`compare_aggregators`.

====================  =======================================================
``mean``              average probability (the AUC rule used in ``train.py``)
``median``            robust to a few wild frames
``vote``              fraction of frames at or above the threshold
``max``               single most suspicious frame (very sensitive, noisy)
``topk``              mean of the k most suspicious frames
``trimmed``           mean after dropping the lowest and highest 20 %
``weighted``          mean weighted by how confident each frame is
``streak``            longest run of consecutive suspicious frames / n
``window_peak``       highest 3-frame moving average (a local, smoothed peak)
====================  =======================================================

``streak`` and ``window_peak`` use the *order* of the frames, which is the
temporal cue the per-frame CNN does not see: a manipulation persists across
neighbouring frames, an isolated false alarm does not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AGGREGATORS = ("mean", "median", "vote", "max", "topk", "trimmed", "weighted", "streak", "window_peak")


def longest_run(mask) -> int:
    """Length of the longest run of True in a 1-D boolean sequence."""
    best = cur = 0
    for v in np.asarray(mask, dtype=bool):
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def moving_average(x, window: int = 3) -> np.ndarray:
    """Centred moving average; the window shrinks at the ends instead of padding."""
    x = np.asarray(x, dtype=float)
    if window <= 1 or len(x) == 0:
        return x.copy()
    half = window // 2
    return np.array([x[max(0, i - half): i + half + 1].mean() for i in range(len(x))])


def video_score(probs, method: str = "mean", threshold: float = 0.5, k: int = 3) -> float:
    """Collapse one video's frame probabilities (in temporal order) to a score in [0, 1]."""
    p = np.asarray(probs, dtype=float)
    if p.size == 0:
        return float("nan")
    if method == "mean":
        return float(p.mean())
    if method == "median":
        return float(np.median(p))
    if method == "vote":
        return float((p >= threshold).mean())
    if method == "max":
        return float(p.max())
    if method == "topk":
        return float(np.sort(p)[-min(k, p.size):].mean())
    if method == "trimmed":
        s = np.sort(p)
        cut = int(0.2 * p.size)
        return float(s[cut: p.size - cut].mean()) if p.size - 2 * cut > 0 else float(s.mean())
    if method == "weighted":
        w = np.abs(p - 0.5) * 2 + 1e-3
        return float((w * p).sum() / w.sum())
    if method == "streak":
        return longest_run(p >= threshold) / p.size
    if method == "window_peak":
        return float(moving_average(p, 3).max())
    raise ValueError(f"method must be one of {AGGREGATORS}")


def aggregate_with(frames: pd.DataFrame, method: str = "mean", threshold: float = 0.5) -> pd.DataFrame:
    """``frames`` has video_id, label, prob (and, ideally, a sortable ``path``)."""
    if "path" in frames.columns:  # zero-padded frame index in the file name = time order
        frames = frames.sort_values(["video_id", "path"], kind="stable")
    rows = [{"video_id": vid, "label": int(g["label"].iloc[0]),
             "score": video_score(g["prob"].to_numpy(), method, threshold)}
            for vid, g in frames.groupby("video_id", sort=False)]
    return pd.DataFrame(rows, columns=["video_id", "label", "score"])


def compare_aggregators(frames: pd.DataFrame, methods=AGGREGATORS, threshold: float = 0.5) -> pd.DataFrame:
    """One row per rule: video ROC-AUC and balanced accuracy at a 0.5 score cut."""
    out = []
    for m in methods:
        v = aggregate_with(frames, m, threshold)
        y, s = v["label"].to_numpy(), v["score"].to_numpy()
        two_classes = len(set(y)) == 2
        pred = s >= 0.5
        recalls = [(pred[y == c] == bool(c)).mean() for c in (0, 1) if (y == c).any()]
        out.append({"method": m, "n_videos": len(v),
                    "video_auc": round(float(roc_auc_score(y, s)), 4) if two_classes else float("nan"),
                    "video_bal_acc": round(float(np.mean(recalls)), 4)})
    return pd.DataFrame(out)


def to_markdown(df: pd.DataFrame) -> str:
    """Tiny dependency-free DataFrame -> markdown table."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)
