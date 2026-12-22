"""Letter accuracy, the most confused letters, and whole-word reading.

    python evaluate.py --data data
"""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch

from ocr import load, read_word
from ocr.reader import correct
from ocr.alphabet import LETTERS, NAMES
from ocr.data import ahcd
from ocr.words import compose, word_list

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = [("baseline", "HOG + kNN, AHCD"), ("ahcd", "MobileNetV2, AHCD"), ("joint", "MobileNetV2, AHCD + Hijja")]


def distance(a, b):
    """Edit distance, for the character error rate."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def letters(d):
    print("| Model | AHCD test (3,360 letters) | Hijja test (9,145 letters) |\n|---|---|---|")
    for key, name in MODELS:
        print(f"| {name} | " + " | ".join(f"{(d[f'{key}_{s}'].argmax(1) == d[f'y_{s}']).mean():.1%}" for s in ("ahcd", "hijja")) + " |")
    for s in ("ahcd", "hijja"):
        y, p = d[f"y_{s}"], d[f"joint_{s}"].argmax(1)
        pairs = Counter((int(a), int(b)) for a, b in zip(y, p) if a != b)
        print(f"\nmost confused on {s}: " + ", ".join(f"{NAMES[a]} read as {NAMES[b]} ({n})" for (a, b), n in pairs.most_common(6)))


def recall_plot(d, out):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for k, (s, c, label) in enumerate((("ahcd", "#1f6fb4", "AHCD, adults"), ("hijja", "#e08a2e", "Hijja, children"))):
        y, p = d[f"y_{s}"], d[f"joint_{s}"].argmax(1)
        ax.bar(np.arange(28) + (k - 0.5) * 0.4, [(p[y == i] == i).mean() for i in range(28)], 0.4, color=c, label=label)
    ax.set_xticks(range(28), NAMES, rotation=60, ha="right", fontsize=8)
    ax.set(ylim=(0.6, 1), ylabel="Share read correctly")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def words(data, n, device):
    X, y, _ = ahcd(data, "Test")                    # writers the network never saw
    vocabulary = word_list("ocr/words_ar.txt")
    nets = {k: load(f"models/{k}.pt", device) for k in ("ahcd", "joint")}
    print(f"\n| Model | Word right, as read | With a {len(vocabulary)}-word list | With the word missing from the list | Character error rate |\n|---|---|---|---|---|")
    for key, net in nets.items():
        rng = np.random.default_rng(7)
        raw_ok = list_ok = miss_ok = count_ok = edits = total = 0
        for k in range(n):
            w = vocabulary[k % len(vocabulary)]
            raw, fixed, boxes, p = read_word(net, compose(w, X, y, rng), vocabulary, device)
            raw_ok, list_ok, count_ok = raw_ok + (raw == w), list_ok + (fixed == w), count_ok + (len(boxes) == len(w))
            miss_ok += len(boxes) > 0 and correct(p, [v for v in vocabulary if v != w]) == w
            edits, total = edits + distance(raw, w), total + len(w)
        print(f"| {dict(MODELS)[key]} | {raw_ok / n:.1%} | {list_ok / n:.1%} | {miss_ok / n:.1%} | {edits / total:.1%} |", flush=True)
    print(f"\nright number of letters after segmentation: {count_ok / n:.1%} of {n} words")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--words", type=int, default=2000)
    args = ap.parse_args()
    d = np.load(Path(args.data) / "predictions.npz")
    letters(d)
    Path("docs").mkdir(exist_ok=True)
    recall_plot(d, "docs/letters.png")
    words(args.data, args.words, "cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    main()
