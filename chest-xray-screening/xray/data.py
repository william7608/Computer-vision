"""Chest X-ray Pneumonia (Kermany et al. 2018) read from parquet files, split by patient."""
import io
import random
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .model import prepare


def patient(name):
    """File names look like person1426_bacteria_3667.jpeg or IM-0115-0001.jpeg."""
    m = re.match(r"(person\d+)", name)
    return m[1] if m else re.sub(r"-\d+\.jpeg$", "", name)


def kind(name, label):
    return "normal" if label == 0 else ("bacterial" if "bacteria" in name else "viral")


def load_split(root, split):
    """Images (N x 224 x 224 uint8), labels, file names. The result is cached."""
    cache = Path(root) / f"{split}_224.npz"
    if not cache.exists():
        import pyarrow.parquet as pq
        X, y, names = [], [], []
        for f in sorted(Path(root).glob(f"{split}*.parquet")):
            for r in pq.read_table(f).to_pylist():
                img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                X.append(prepare(img))
                y.append(r["label"])
                names.append(r["image"]["path"])
        np.savez_compressed(cache, X=np.stack(X), y=np.array(y), names=np.array(names))
    d = np.load(cache)
    return d["X"], d["y"], d["names"]


def split_by_patient(y, names, share=0.15, seed=0):
    """Validation indices taken from whole patients. The official validation folder has
    only 16 images, too few to choose anything with."""
    groups = defaultdict(list)
    for i, n in enumerate(names):
        groups[int(y[i]), patient(n)].append(i)
    val = []
    for label in (0, 1):
        keys = sorted(k for k in groups if k[0] == label)
        random.Random(seed).shuffle(keys)
        want, got = share * (y == label).sum(), 0
        for k in keys:
            if got >= want:
                break
            val += groups[k]
            got += len(groups[k])
    val = np.array(sorted(val))
    return np.setdiff1d(np.arange(len(y)), val), val
