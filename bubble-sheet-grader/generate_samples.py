"""Generate synthetic photographed answer sheets with ground truth.

Example:
    python generate_samples.py --n 60 --out data/synthetic
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from omr.analysis import load_key
from omr.synth import fill_sheet, photograph, simulate_class


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", default="keys/quiz1_key.json")
    ap.add_argument("--n", type=int, default=60, help="number of students / sheets")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--difficulty", default="mixed", choices=["easy", "medium", "hard", "mixed"])
    ap.add_argument("--miskeyed", type=int, default=17,
                    help="1-based question whose key is deliberately 'wrong' (0 = none), "
                         "to show item analysis catching it")
    ap.add_argument("--seed", type=int, default=381)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    key = load_key(args.key)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    intended = simulate_class(rng, key, args.n, miskeyed=args.miskeyed - 1 if args.miskeyed else None)
    levels = ["easy", "medium", "hard"]
    gt_all = {}
    for i, answers in enumerate(intended):
        diff = levels[i % 3] if args.difficulty == "mixed" else args.difficulty
        sid = f"{rng.integers(0, 10**6):06d}"
        page, gt = fill_sheet(rng, answers, sid)
        photo, markers = photograph(page, rng, diff)
        name = f"sheet_{i + 1:03d}_{diff}.jpg"
        cv2.imwrite(str(out / name), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        gt_all[name] = {"student_id": sid, "difficulty": diff,
                        "markers": markers.round(2).tolist(), "answers": gt}
        print(f"\r{i + 1}/{args.n}", end="", flush=True)
    with open(out / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt_all, f, indent=1)
    print(f"\nwrote {args.n} sheets + ground_truth.json to {out}")


if __name__ == "__main__":
    main()
