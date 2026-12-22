"""Compose samples/*.png from AHCD test letters (writers the network never saw).

    python make_samples.py --data data
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from ocr import compose
from ocr.data import ahcd

WORDS = {"school": "مدرسه", "book": "كتاب", "egypt": "مصر", "cairo": "قاهره", "sun": "شمس", "door": "باب", "friend": "صديق"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    X, y, _ = ahcd(ap.parse_args().data, "Test")
    rng = np.random.default_rng(3)
    Path("samples").mkdir(exist_ok=True)
    for name, w in WORDS.items():
        cv2.imwrite(f"samples/{name}.png", compose(w, X, y, rng))


if __name__ == "__main__":
    main()
