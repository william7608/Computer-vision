"""ShanghaiTech photos and head positions, and the Mall video."""
import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
from scipy.io import loadmat

MAX_SIDE = 1024


def heads(path):
    """Head positions (x, y) from a ShanghaiTech .mat file."""
    return loadmat(path)["image_info"][0, 0][0, 0][0].astype(np.float32).reshape(-1, 2)


def shrink(img, pts=None, max_side=MAX_SIDE):
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img if pts is None else (img, pts * s)


def shanghai(root, part, split):
    """[(name, BGR image, heads)] with the longer side at most 1024 px."""
    d = Path(root) / part / split
    files = sorted(d.glob("IMG_*.jpg"), key=lambda p: int(p.stem[4:]))
    return [(f"{part}/{f.stem}", *shrink(cv2.imread(str(f)), heads(d / f"GT_{f.stem}.mat"))) for f in files]


def mall(root):
    """Yields (frame number, BGR image, heads) of the Mall video, which is never used for training."""
    with zipfile.ZipFile(Path(root) / "mall_dataset.zip") as z:
        gt = loadmat(io.BytesIO(z.read("mall_dataset/mall_gt.mat")))["frame"][0]
        for i in range(2000):
            img = cv2.imdecode(np.frombuffer(z.read(f"mall_dataset/frames/seq_{i + 1:06d}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            yield i, img, gt[i][0, 0][0].astype(np.float32).reshape(-1, 2)
