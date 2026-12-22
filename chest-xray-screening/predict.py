"""Score chest X-rays and show which regions drove the score.

    python predict.py samples/*.jpg --out results

Study project. Not a medical device and not for diagnosis.
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

from xray import load, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="models/densenet121.pt")
    ap.add_argument("--out", default="results", help="folder for X-ray + occlusion map")
    args = ap.parse_args()
    net, threshold = load(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = [f for pattern in args.images for f in (sorted(glob.glob(pattern)) or [pattern])]      # Windows does not expand *
    print(f"flagged from a score of {threshold:.2f}\n")
    for f in files:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{f}: cannot read")
            continue
        p, flagged, img, heat = report(net, threshold, gray)
        print(f"{Path(f).name:28s} score {p:.2f}  {'FLAG: send to a radiologist' if flagged else 'not flagged'}", flush=True)
        cv2.imwrite(str(out / f"{Path(f).stem}.png"), np.hstack([np.repeat(img[..., None], 3, 2), heat])[..., ::-1])
    print(f"\nX-ray and occlusion map side by side in {out}/")


if __name__ == "__main__":
    main()
