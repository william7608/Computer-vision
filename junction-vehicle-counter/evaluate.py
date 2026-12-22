"""Counting accuracy against UA-DETRAC ground truth.

    python evaluate.py --data data --split test

A counted vehicle is correct when a real vehicle crosses the same line within one
second. Both sides use the same crossing rule (centre of the box).
"""
import argparse
import json
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from dataset import annotations, frames, ignore_mask, true_crossings
from traffic import JunctionMonitor, VehicleClassifier, label

SPLITS = {"dev": ["MVI_40201", "MVI_40141", "MVI_40743", "MVI_40962"],
          "test": ["MVI_41073", "MVI_63544", "MVI_40712", "MVI_40854", "MVI_39771", "MVI_39851"]}
SCENES = {"MVI_40201": "road, day", "MVI_40141": "road, day, wet", "MVI_40743": "bus lanes, dusk", "MVI_41073": "fast road, day",
          "MVI_40962": "road, dusk, headlights", "MVI_63544": "road, rain, pole in view", "MVI_40712": "junction approach, day",
          "MVI_40854": "junction, day", "MVI_39771": "road, dusk, headlights", "MVI_39851": "road, night, headlights"}


def lines_of(seq):
    with open(f"configs/{seq}.json", encoding="utf-8") as f:
        return json.load(f)["lines"]


def process(root, seq, classifier=None):
    """Run the counter over a sequence. Returns (events, frames, seconds)."""
    _, ign = annotations(root, seq)
    monitor, n, spent = None, 0, 0.0
    for no, img in frames(root, seq):
        if monitor is None:
            monitor = JunctionMonitor(lines_of(seq), img.shape, ignore_mask(ign, img.shape), classifier=classifier)
        t = time.perf_counter()
        monitor.update(no, img)
        spent += time.perf_counter() - t
        n += 1
    return monitor.counter.events, n, spent


def match(pred, true, window=25):
    """Hungarian matching on time difference, per line -> [(pred index, true index)]."""
    if not pred or not true:
        return []
    C = np.array([[abs(p["frame"] - t["frame"]) if p["line"] == t["line"] else 1e6 for t in true] for p in pred], float)
    C[C > window] = 1e6
    return [(i, j) for i, j in zip(*linear_sum_assignment(C)) if C[i, j] <= window]


def truth(root, seq, last):
    ann, _ = annotations(root, seq)
    lines = lines_of(seq)
    return true_crossings(ann, lines, (540, 960), last)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", choices=SPLITS, default="test")
    ap.add_argument("--motion-only", action="store_true", help="without the CNN and the double-count check")
    args = ap.parse_args()
    print("| Camera | Scene | Line | Real | Counted | Correct | Missed | Extra |\n|---|---|---|---|---|---|---|---|")
    kinds = []
    classifier = None if args.motion_only else VehicleClassifier()
    T = P = M = 0
    abs_err = secs = nf = 0
    for seq in SPLITS[args.split]:
        events, n, spent = process(args.data, seq, classifier=classifier)
        true = truth(args.data, seq, n)
        m = match(events, true)
        kinds += [({"others": "truck"}.get(true[j]["class"], true[j]["class"]), label(events[i]["track"])) for i, j in m]
        secs, nf = secs + spent, nf + n
        for l in lines_of(seq):
            r = sum(t["line"] == l["name"] for t in true)
            c = sum(e["line"] == l["name"] for e in events)
            ok = sum(events[i]["line"] == l["name"] for i, _ in m)
            T, P, M, abs_err = T + r, P + c, M + ok, abs_err + abs(r - c)
            print(f"| {seq} | {SCENES[seq]} | {l['name']} | {r} | {c} | {ok} | {r - ok} | {c - ok} |", flush=True)
    print(f"\nreal {T}, counted {P}: precision {M / P:.1%}, recall {M / T:.1%}, F1 {2 * M / (P + T):.3f}, "
          f"count accuracy {1 - abs_err / T:.1%}, {nf / secs:.0f} frames/s")
    if not classifier:
        return
    names = ["car", "van", "bus", "truck"]
    print(f"\nVehicle type of the {len(kinds)} correct counts: {np.mean([a == b for a, b in kinds]):.1%} right "
          f"({np.mean([a == 'car' for a, _ in kinds]):.1%} of them are cars)")
    print("\n| Real \\ Predicted | " + " | ".join(names) + " | not classified |\n|" + "---|" * 6)
    for a in names:
        print(f"| {a} | " + " | ".join(str(sum(k == (a, b) for k in kinds)) for b in names + [None]) + " |")


if __name__ == "__main__":
    main()
