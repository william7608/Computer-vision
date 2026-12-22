"""Tables and plots from the saved test predictions of train.py.

    python evaluate.py --data data
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from leaf.data import TITLES

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = [("classical", "Colour + texture + kNN"), ("frozen", "MobileNetV2, frozen backbone"),
          ("finetuned", "MobileNetV2, fine-tuned on lab photos"), ("field", "MobileNetV2, lab + field photos")]


def interval(ok, n=2000):
    """95% bootstrap interval of an accuracy."""
    rng = np.random.default_rng(0)
    return np.percentile([ok[rng.integers(0, len(ok), len(ok))].mean() for _ in range(n)], [2.5, 97.5])


def matrix(ax, y, p, title):
    C = confusion_matrix(y, p, labels=range(10))
    share = C / np.maximum(C.sum(1, keepdims=True), 1)
    ax.imshow(share, cmap="Greens", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if C[i, j]:
                ax.text(j, i, C[i, j], ha="center", va="center", fontsize=7, color="white" if share[i, j] > 0.6 else "#222")
    ax.set_xticks(range(10), TITLES, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(10), TITLES, fontsize=7)
    ax.set(xlabel="Predicted", ylabel="Real", title=title)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    d = np.load(Path(ap.parse_args().data) / "predictions.npz")
    print(f"lab test {len(d['y_lab'])} photos, field test {len(d['y_field'])} photos\n")
    print("| Model | Lab photos (PlantVillage) | macro F1 | Field photos (PlantDoc) | 95% interval |\n|---|---|---|---|---|")
    for key, name in MODELS:
        lab, field = d[f"{key}_lab"].argmax(1), d[f"{key}_field"].argmax(1)
        ok = field == d["y_field"]
        lo, hi = interval(ok)
        print(f"| {name} | {(lab == d['y_lab']).mean():.1%} | {f1_score(d['y_lab'], lab, average='macro'):.3f} | {ok.mean():.1%} | {lo:.0%}-{hi:.0%} |")
    print("\nAll 746 field photos, which is fair only for models that never trained on any:")
    for key, name in MODELS[:3]:
        print(f"  {name}: {(d[f'{key}_field_all'].argmax(1) == d['y_field_all']).mean():.1%}")
    p, y = d["field_field"], d["y_field"]
    conf, ok = p.max(1), p.argmax(1) == y
    print("\nConfidence of the final model on field photos:")
    for t in (0.0, 0.5, 0.7, 0.9):
        print(f"  at least {t:.1f}: {(conf >= t).sum()} of {len(y)} photos, {ok[conf >= t].mean():.0%} right")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6))
    matrix(ax[0], d["y_lab"], d["field_lab"].argmax(1), "Final model, lab photos")
    matrix(ax[1], y, p.argmax(1), "Final model, field photos")
    fig.tight_layout()
    Path("docs").mkdir(exist_ok=True)
    fig.savefig("docs/confusion.png", dpi=120)


if __name__ == "__main__":
    main()
