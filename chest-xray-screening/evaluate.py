"""Test-set report: ROC AUC, confusion matrix, precision/recall, and results by type of pneumonia.

    python evaluate.py --data data
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from xray.data import kind, patient

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def counts(y, pred):
    return ((pred & (y == 1)).sum(), (~pred & (y == 1)).sum(), (pred & (y == 0)).sum(), (~pred & (y == 0)).sum())


def interval(y, p, fn, n=2000):
    """95% bootstrap interval over the test images."""
    rng, vals = np.random.default_rng(0), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5])


def plots(y, runs, out):
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for (name, p, _), c in zip(runs, ("#8a8a8a", "#1f6fb4")):
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        ax[1].plot(rc, pr, color=c, lw=2, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    _, p, t = runs[-1]
    tp, fn, fp, tn = counts(y, p >= t)
    ax[0].plot(fp / (fp + tn), tp / (tp + fn), "o", color="#1f6fb4", ms=8)
    ax[0].annotate("chosen threshold", (fp / (fp + tn), tp / (tp + fn)), (0.35, 0.8), arrowprops={"arrowstyle": "-", "color": "#555"})
    ax[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC curve")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", ylim=(0.5, 1.02))
    for a in ax:
        a.legend(frameon=False, loc="lower left" if a is ax[1] else "lower right")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    d = np.load(Path(args.data) / "predictions.npz")
    y, names = d["y"], d["names"]
    runs = [("frozen backbone", d["frozen_p"], float(d["frozen_t"])), ("fine-tuned", d["finetuned_p"], float(d["finetuned_t"]))]
    print(f"test set: {len(y)} images, {y.mean():.0%} pneumonia\n")
    print("| Model | ROC AUC (95% CI) | Threshold | Sensitivity | Specificity | Precision | F1 | Accuracy |\n|---|---|---|---|---|---|---|---|")
    for name, p, t in runs:
        for label, th in (("", t), (", at 0.5", 0.5)):
            tp, fn, fp, tn = counts(y, p >= th)
            lo, hi = interval(y, p, roc_auc_score)
            print(f"| {name}{label} | {roc_auc_score(y, p):.3f} ({lo:.3f}-{hi:.3f}) | {th:.2f} | {tp / (tp + fn):.1%} | {tn / (tn + fp):.1%} | "
                  f"{tp / (tp + fp):.1%} | {2 * tp / (2 * tp + fp + fn):.3f} | {(tp + tn) / len(y):.1%} |")
    _, p, t = runs[-1]
    tp, fn, fp, tn = counts(y, p >= t)
    print(f"\n| | predicted normal | predicted pneumonia |\n|---|---|---|\n| normal | {tn} | {fp} |\n| pneumonia | {fn} | {tp} |")
    kinds = np.array([kind(n, l) for n, l in zip(names, y)])
    print("\n| Type | Images | Flagged as pneumonia | AUC against normal |\n|---|---|---|---|")
    for k in ("normal", "bacterial", "viral"):
        s = kinds == k
        auc = "" if k == "normal" else f"{roc_auc_score(y[s | (y == 0)], p[s | (y == 0)]):.3f}"
        print(f"| {k} | {s.sum()} | {(p[s] >= t).mean():.1%} | {auc} |")
    seen = {patient(n) for n in d["train_names"]}
    new = np.array([patient(n) not in seen for n in names])
    print(f"\npatient numbers that never occur in the training files: {new.sum()} images, AUC {roc_auc_score(y[new], p[new]):.3f}")
    Path("docs").mkdir(exist_ok=True)
    plots(y, runs, "docs/curves.png")


if __name__ == "__main__":
    main()
