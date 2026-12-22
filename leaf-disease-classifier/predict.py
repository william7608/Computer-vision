"""Diagnose leaf photos from the command line.

    python predict.py samples/*.jpg --out results
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

from leaf import diagnose, load


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="models/field.pt")
    ap.add_argument("--out", help="folder for photo + heat map")
    args = ap.parse_args()
    net = load(args.model)
    files = [f for pattern in args.images for f in (sorted(glob.glob(pattern)) or [pattern])]      # Windows does not expand *
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"{f}: cannot read")
            continue
        _, rgb, heat, text = diagnose(net, img)
        print(f"{Path(f).name}: {text}")
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.out) / Path(f).name), np.hstack([rgb, heat])[..., ::-1])


if __name__ == "__main__":
    main()
