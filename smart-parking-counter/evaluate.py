"""Accuracy on five cameras the model has never seen, built up method by method.

    python evaluate.py --data data
"""
import argparse

import numpy as np

from dataset import TEST_CAMERAS, TRAIN_CAMERAS, collect
from parking import FEATURES, BayClassifier, Smoother
from train import design

N = len(FEATURES)


def best_threshold(x, y):
    t = np.quantile(x, np.linspace(0.01, 0.99, 99))
    return t[np.argmax([((x > v) == y).mean() for v in t])]


def smooth(d, p):
    """Replay every bay in time order, restarting each morning."""
    out = np.zeros(len(p), bool)
    key = np.array([f"{c}_{w[:10]}" for c, w in zip(d["camera"], d["when"])])
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        for s in np.unique(d["slot"][idx]):
            i = idx[d["slot"][idx] == s]
            i = i[np.argsort(d["when"][i])]
            sm = Smoother()
            out[i] = [sm.update(p[j]) for j in i]
    return out


def count_error(d, pred):
    """Mean absolute error of the number of occupied bays per frame."""
    key = np.array([f"{c}_{w}" for c, w in zip(d["camera"], d["when"])])
    _, inv = np.unique(key, return_inverse=True)
    diff = np.bincount(inv, pred.astype(float)) - np.bincount(inv, d["y"].astype(float))
    return abs(diff).mean(), np.bincount(inv).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="models/bays.npz")
    args = ap.parse_args()
    tr, te = collect(args.data, TRAIN_CAMERAS), collect(args.data, TEST_CAMERAS)
    y, half = te["y"].astype(bool), slice(None, None, 2)
    runs = {"edge density, one threshold": te["X"][:, 0] > best_threshold(tr["X"][:, 0], tr["y"])}
    for name, cols in (("7 readable features", np.arange(N)), ("+ difference to the empty bay", np.arange(2 * N))):
        m = BayClassifier.fit(tr["X"][half][:, cols], tr["y"][half], C=1.0)
        runs[name] = m.proba(te["X"][:, cols]) > 0.5
    p = BayClassifier.load(args.model).proba(design(te))
    runs["+ HOG (final model)"] = p > 0.5
    runs["+ temporal hysteresis"] = smooth(te, p)
    print(f"{len(y)} bay readings, cameras {TEST_CAMERAS}, {y.mean():.0%} occupied\n")
    print("| Method | Accuracy | Empty bays correct | Occupied bays correct | Count error per frame |")
    print("|---|---|---|---|---|")
    for name, r in runs.items():
        e, n = count_error(te, r)
        print(f"| {name} | {(r == y).mean():.1%} | {(~r[~y]).mean():.1%} | {r[y].mean():.1%} | {e:.1f} of {n:.0f} bays |")
    final = runs["+ temporal hysteresis"]
    print("\n| Subset | Readings | Accuracy |\n|---|---|---|")
    for w in ("SUNNY", "OVERCAST", "RAINY"):
        s = te["weather"] == w
        print(f"| {w.lower()} | {s.sum()} | {(final[s] == y[s]).mean():.1%} |")
    for c in TEST_CAMERAS:
        s = te["camera"] == c
        print(f"| camera {c} | {s.sum()} | {(final[s] == y[s]).mean():.1%} |")


if __name__ == "__main__":
    main()
