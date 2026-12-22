"""
ocr/confusion.py

Produces a real per-letter confusion matrix from the trained model, instead of
a single rolled-up accuracy number. Useful for spotting which letters get mixed
up (the README already calls out zah/tah, dad/sad, thal/zain as dot-only
confusions — this script lets you verify that claim with numbers instead of
eyeballing it, and catch anything else that's hiding in the average).

ASSUMED INTEGRATION POINTS (adjust imports to match your actual module names):
  - ocr.data.load_test_set(dataset: str) -> list of (image, true_label)
      dataset is "ahcd" or "hijja", matching get_data.py's output.
  - ocr.model.load_model(path: str) -> model object with .predict(image) -> label
  - ocr.alphabet.LETTERS -> ordered list of the 28 letter labels, matching the
      label order your model was trained on.

If your real module names differ, only the three lines marked "# ADAPT" need
to change — the rest of the logic (building the matrix, writing CSV, drawing
the heatmap) does not depend on your internals.

Usage:
    python -m ocr.confusion --model models/joint.pt --dataset ahcd --out results/confusion

Outputs:
    <out>.csv   raw counts, true label (row) x predicted label (col)
    <out>.png   heatmap, darker = more confusions (diagonal excluded from color
                scaling so it doesn't wash out the off-diagonal errors)
    Top-10 confused pairs printed to stdout, sorted by count.
"""
import argparse
import csv
import sys
from collections import Counter

import numpy as np


def build_confusion_matrix(model, test_set, letters):
    """
    model: object with .predict(image) -> predicted letter label (str)
    test_set: iterable of (image, true_label)
    letters: ordered list of all possible letter labels

    Returns an (N, N) numpy array of counts, N = len(letters).
    """
    index = {letter: i for i, letter in enumerate(letters)}
    n = len(letters)
    matrix = np.zeros((n, n), dtype=int)

    unknown_true = 0
    unknown_pred = 0
    for image, true_label in test_set:
        pred_label = model.predict(image)  # ADAPT if your model's call differs
        if true_label not in index:
            unknown_true += 1
            continue
        if pred_label not in index:
            unknown_pred += 1
            continue
        matrix[index[true_label], index[pred_label]] += 1

    if unknown_true or unknown_pred:
        print(
            f"warning: {unknown_true} true labels and {unknown_pred} predicted "
            f"labels fell outside the known alphabet and were skipped",
            file=sys.stderr,
        )
    return matrix


def write_csv(matrix, letters, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + letters)
        for i, row_label in enumerate(letters):
            writer.writerow([row_label] + matrix[i].tolist())


def write_heatmap(matrix, letters, out_path):
    """Draws the matrix with matplotlib. Diagonal is excluded from the color
    scale so a handful of very-correct letters don't flatten the color range
    for everything else."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    off_diag = matrix.copy().astype(float)
    np.fill_diagonal(off_diag, np.nan)
    vmax = np.nanmax(off_diag) if np.nanmax(off_diag) > 0 else 1

    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(matrix, cmap="Reds", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(letters)))
    ax.set_yticks(range(len(letters)))
    ax.set_xticklabels(letters, rotation=90, fontsize=8)
    ax.set_yticklabels(letters, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Letter confusion matrix (diagonal excluded from color scale)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="count (off-diagonal scale)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def top_confusions(matrix, letters, top_n=10):
    pairs = Counter()
    for i, true_label in enumerate(letters):
        for j, pred_label in enumerate(letters):
            if i != j and matrix[i, j] > 0:
                pairs[(true_label, pred_label)] = matrix[i, j]
    return pairs.most_common(top_n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="path to a .pt model file")
    parser.add_argument("--dataset", choices=["ahcd", "hijja"], required=True)
    parser.add_argument("--out", required=True, help="output path prefix (no extension)")
    args = parser.parse_args()

    # ADAPT: swap these two imports/calls for your real module paths if different
    from ocr.model import load_model
    from ocr.data import load_test_set
    from ocr.alphabet import LETTERS

    model = load_model(args.model)
    test_set = load_test_set(args.dataset)

    matrix = build_confusion_matrix(model, test_set, LETTERS)
    write_csv(matrix, LETTERS, args.out + ".csv")
    write_heatmap(matrix, LETTERS, args.out + ".png")

    total = matrix.sum()
    correct = np.trace(matrix)
    print(f"Accuracy on {args.dataset}: {correct}/{total} = {correct / total:.4f}")
    print("\nTop confused pairs (true -> predicted : count):")
    for (true_label, pred_label), count in top_confusions(matrix, LETTERS):
        print(f"  {true_label} -> {pred_label} : {count}")


if __name__ == "__main__":
    main()
