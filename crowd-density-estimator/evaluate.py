"""Counting error on the ShanghaiTech test photos and on the Mall video.

    python evaluate.py --data data          (run train.py first, it also fits the baseline)
"""
import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from crowd import GrowthAlarm, density, load
from crowd.classical import block_features
from crowd.data import mall, shanghai
from crowd.draw import chart


def errors(true, pred):
    e = np.asarray(pred, float) - np.asarray(true, float)
    return np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.abs(e).sum() / np.sum(true)


def row(name, true, pred):
    mae, rmse, share = errors(true, pred)
    print(f"| {name} | {len(true)} | {np.mean(true):.0f} | {mae:.1f} | {rmse:.1f} | {share:.1%} |", flush=True)


def alarms(counts, every, window=200):
    """Growth alarm on a series of counts; time is measured in video frames."""
    a = GrowthAlarm(window=window, limit=0.25, minimum=5)
    return np.array([a.update(i * every, c)[1] for i, c in enumerate(counts)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load("models/density.pt", device)
    with open(Path(args.data) / "baseline.pkl", "rb") as f:
        base = pickle.load(f)
    classical = lambda img: base.predict(block_features(img)[0]).sum()

    print("| Test set and method | Images | People per image | MAE | RMSE | Error as share of people |\n|---|---|---|---|---|---|")
    for part in "AB":
        items = shanghai(args.data, part, "test")
        true = np.array([len(p) for _, _, p in items])
        cnn = np.array([density(net, img, device).sum() for _, img, _ in items])
        row(f"Part {part}, edges and texture", true, [classical(img) for _, img, _ in items])
        row(f"Part {part}, density network", true, cnn)
        if part == "A":
            for lo, hi in ((0, 250), (250, 600), (600, 9999)):
                s = (true >= lo) & (true < hi)
                row(f"Part A, {lo} to {hi} people, network", true[s], cnn[s])

    every, true, cnn, old = 4, [], [], []
    for i, img, p in mall(args.data):
        if i % every == 0:
            true.append(len(p))
            old.append(classical(img))
            cnn.append(density(net, img, device).sum())
    row("Mall video, edges and texture", true, old)
    row("Mall video, density network", true, cnn)
    print(f"\nMall: correlation with the real count {np.corrcoef(true, cnn)[0, 1]:.2f} (edges and texture {np.corrcoef(true, old)[0, 1]:.2f}), "
          f"mean offset {np.mean(cnn) - np.mean(true):+.1f} people")
    a, b = alarms(true, every), alarms(cnn, every)
    print(f"growth alarm on {a.mean():.1%} of the frames from the real count, {b.mean():.1%} from the estimate, same answer on {(a == b).mean():.1%}; "
          f"{(a & b).sum()} of {a.sum()} real alarm frames found, {(b & ~a).sum()} false")
    Path("docs").mkdir(exist_ok=True)
    t = np.arange(len(true)) * every
    top = max(max(true), max(cnn)) * 1.05
    cv2.imwrite("docs/mall.png", np.vstack([chart(t, c, x, (900, 220), t[-1], top, title) for c, x, title in
                                           ((true, a, "real count per video frame, red = growth alarm"), (cnn, b, "estimated count, red = growth alarm"))]))


if __name__ == "__main__":
    main()
