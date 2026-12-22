"""AHCD and Hijja as arrays of normalised 32 x 32 letters (ink = 255 on 0)."""
from pathlib import Path

import cv2
import numpy as np

from .alphabet import hijja_to_ahcd
from .segment import normalise


def ahcd(root, split):
    """Official split: 13,440 training and 3,360 test letters from 60 writers."""
    cache = Path(root) / f"ahcd_{split}.npz"
    if not cache.exists():
        n = {"Train": 13440, "Test": 3360}[split]
        find = lambda what: next(Path(root).rglob(f"csv{split}{what} {n}x*.csv"))
        X = np.loadtxt(find("Images"), delimiter=",", dtype=np.uint8).reshape(-1, 32, 32).transpose(0, 2, 1)
        y = np.loadtxt(find("Label"), dtype=int) - 1
        np.savez_compressed(cache, raw=X, X=np.stack([normalise(a) for a in X]), y=y)
    d = np.load(cache)
    return d["X"], d["y"], d["raw"]


def hijja(root, test_share=0.2, seed=0):
    """Children's letters in all their connected forms: (X_train, y_train, X_test, y_test)."""
    cache = Path(root) / "hijja.npz"
    if not cache.exists():
        import pyarrow.parquet as pq
        t = pq.read_table(Path(root) / "hijja.parquet").to_pylist()
        X, y = [], []
        for r in t:
            k = hijja_to_ahcd(r["label"])
            if k >= 0:
                paper = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                X.append(normalise(255 - paper))        # Hijja is black on white, AHCD white on black
                y.append(k)
        np.savez_compressed(cache, X=np.stack(X), y=np.array(y))
    d = np.load(cache)
    order = np.random.default_rng(seed).permutation(len(d["y"]))
    cut = int(test_share * len(order))
    return d["X"][order[cut:]], d["y"][order[cut:]], d["X"][order[:cut]], d["y"][order[:cut]]
