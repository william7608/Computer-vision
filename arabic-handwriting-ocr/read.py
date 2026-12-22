"""Read handwritten words whose letters are written apart.

    python read.py samples/*.png --out results
"""
import argparse
import glob
import sys
from pathlib import Path

import cv2

from ocr import load, read_word, word_list
from ocr.draw import annotate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--words", default="ocr/words_ar.txt", help="word list for the correction, one word per line; 'none' switches it off")
    ap.add_argument("--model", default="models/joint.pt")
    ap.add_argument("--out", help="folder for annotated images")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")            # Windows consoles default to a Latin code page
    net = load(args.model)
    words = None if args.words == "none" else word_list(args.words)
    files = [f for pattern in args.images for f in (sorted(glob.glob(pattern)) or [pattern])]      # Windows does not expand *
    for f in files:
        gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{f}: cannot read")
            continue
        raw, fixed, boxes, p = read_word(net, gray, words)
        print(f"{Path(f).name}: letters {' '.join(raw)}" + (f"  word {fixed}" if fixed else ""))
        if args.out and boxes:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.out) / Path(f).name), annotate(gray, boxes, raw, p, fixed))


if __name__ == "__main__":
    main()
