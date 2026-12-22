"""Score the detector on TuSimple clips.

For each clip the 20 frames are fed through the tracker and the last frame, the
only labelled one, is compared with the two ground-truth lines that bound the
ego lane.

    python evaluate.py --data data/tusimple --split test
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from lanes import LaneConfig, LaneDetector, LaneTracker

SPLITS = {"dev": ("0313-1", "0313-2"), "test": ("0530", "0531", "0601")}
TOL = 20            # px, the official TuSimple tolerance


def night(img, rng):
    """Crude night simulation: darken, headlight falloff, sensor noise."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    beam = np.exp(-(((xx - w / 2) / (0.38 * w)) ** 2 + ((yy - h) / (0.45 * h)) ** 2))
    lin = (img.astype(np.float32) / 255) ** 2.2 * (0.02 + 0.30 * beam[..., None])
    out = lin ** (1 / 2.2) * 255 + rng.normal(0, 6, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def ego_lines(label):
    """Ground-truth (left, right) as (ys, xs): nearest lines to the centre at the bottom."""
    ys = np.array(label["h_samples"], float)
    left = right = None
    best_l, best_r = -1e9, 1e9
    for lane in label["lanes"]:
        xs = np.array(lane, float)
        ok = xs >= 0
        if ok.sum() < 5:
            continue
        low = np.argsort(ys[ok])[-6:]
        a, b = np.polyfit(ys[ok][low], xs[ok][low], 1)
        xb = a * 710 + b
        if xb <= 640 and xb > best_l:
            best_l, left = xb, (ys[ok], xs[ok])
        elif xb > 640 and xb < best_r:
            best_r, right = xb, (ys[ok], xs[ok])
    return left, right


def load_labels(root):
    labels = {}
    for f in Path(root).glob("*label*.json"):
        for line in open(f, encoding="utf-8"):
            d = json.loads(line)
            if "lanes" in d:
                labels[str(Path(d["raw_file"]).parent.as_posix())] = d
    return labels


def run(root, split, cfg, condition="day", use_tracker=True):
    labels = load_labels(root)
    det = LaneDetector(cfg)
    rows = []
    for day in SPLITS[split]:
        for clip in sorted((Path(root) / "clips" / day).iterdir()):
            label = labels.get(f"clips/{day}/{clip.name}")
            if label is None:
                continue
            rng = np.random.default_rng(0)
            tracker = LaneTracker()
            for i in range(1 if use_tracker else 20, 21):
                img = cv2.imread(str(clip / f"{i}.jpg"))
                if condition == "night":
                    img = night(img, rng)
                fr = det.detect(img)
                lines = tracker.update(fr, img.shape, cfg) if use_tracker else (fr.left, fr.right)
            gt = ego_lines(label)
            y_min = cfg.roi_top * 720 + 10
            for side, line, g in zip(("left", "right"), lines, gt):
                if g is None:
                    continue
                keep = g[0] >= y_min
                if keep.sum() < 3:
                    continue
                acc = 0.0 if line is None else float((abs(line.x(g[0][keep]) - g[1][keep]) <= TOL).mean())
                err = None if line is None else float(abs(line.x(g[0][keep]) - g[1][keep]).mean())
                rows.append({"clip": f"{day}/{clip.name}", "side": side, "acc": acc, "err": err})
    return rows


def summary(rows):
    acc = np.array([r["acc"] for r in rows])
    err = np.array([r["err"] for r in rows if r["err"] is not None])
    return {"lines": len(rows), "reported": len(err) / len(rows), "point_acc": acc.mean(),
            "correct": (acc >= 0.85).mean(), "median_err": float(np.median(err)) if len(err) else float("nan")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/tusimple")
    ap.add_argument("--split", choices=SPLITS, default="test")
    ap.add_argument("--config", default="configs/tusimple.json")
    ap.add_argument("--worst", type=int, default=0, help="list the N worst lines")
    args = ap.parse_args()
    cfg = LaneConfig.load(args.config)
    print("| Condition | Smoothing | Lines | Reported | Points within 20 px | Correct lines (>=85% of points) | Median error |")
    print("|---|---|---|---|---|---|---|")
    for cond in ("day", "night"):
        for tr in (False, True):
            rows = run(args.data, args.split, cfg, cond, tr)
            s = summary(rows)
            print(f"| {cond} | {'on' if tr else 'off'} | {s['lines']} | {s['reported']:.1%} | {s['point_acc']:.1%} | "
                  f"{s['correct']:.1%} | {s['median_err']:.1f} px |")
            if args.worst and cond == "day" and tr:
                for r in sorted(rows, key=lambda r: r["acc"])[:args.worst]:
                    print("  ", r)


if __name__ == "__main__":
    main()
