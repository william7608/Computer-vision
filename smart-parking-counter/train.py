"""Fit the bay classifier on cameras 1, 3, 5 and 7.

    python train.py --data data
"""
import argparse

import numpy as np

from dataset import TRAIN_CAMERAS, collect
from parking import FEATURES, BayClassifier

N = len(FEATURES)
SCALE = np.r_[np.full(2 * N, 6.0), np.ones(1764)]      # readable columns : HOG bins


def design(d, rows=slice(None)):
    return np.c_[d["X"][rows], d["hog"][rows]].astype(np.float32)


def fit(d, rows):
    return BayClassifier.fit(design(d, rows), d["y"][rows], SCALE, C=1e-4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="models/bays.npz")
    args = ap.parse_args()
    d = collect(args.data, TRAIN_CAMERAS)
    scores = []
    for cam in TRAIN_CAMERAS:       # honest estimate: always test on a camera that was left out
        tr, te = np.flatnonzero(d["camera"] != cam)[::3], d["camera"] == cam
        scores.append(((fit(d, tr).proba(design(d, te)) > 0.5) == d["y"][te]).mean())
        print(f"leave out camera {cam}: accuracy {scores[-1]:.1%}")
    print(f"leave-one-camera-out mean: {np.mean(scores):.1%}")
    fit(d, np.arange(len(d["y"]))[::2]).save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
