"""What is measured in each bay: seven readable numbers, how far they are from the
same bay when empty, and a HOG shape descriptor.

An empty bay is a flat patch of asphalt. A parked car adds edges, glass and
paint contrast, a dark shadow underneath and often colour.
"""
import cv2
import numpy as np

FEATURES = ["edge_density", "gradient", "contrast", "dark_area", "colour", "edge_spread", "centre_edges"]
HOG_SIZE = 64
_hog = cv2.HOGDescriptor((HOG_SIZE, HOG_SIZE), (16, 16), (8, 8), (8, 8), 9)


def prepare(frame):
    """Per-frame maps shared by all bays (computing them once keeps this fast)."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    # CLAHE evens out sun and shade, so one Canny threshold works all day
    light = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    smooth = cv2.GaussianBlur(light, (3, 3), 0)
    gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    return {"raw": cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), "gray": light, "edges": cv2.Canny(smooth, 60, 150), "grad": cv2.magnitude(gx, gy),
            "ab": lab[..., 1:].astype(np.float32)}


def _cut(maps, box):
    H, W = maps["gray"].shape
    x, y, w, h = box
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    return np.s_[y0:y1, x0:x1] if x1 - x0 >= 8 and y1 - y0 >= 8 else None


def hog_features(maps, box):
    """Gradient-direction histograms. Each block is contrast-normalised, so a car
    behind a foggy lens looks the same as one in full sun."""
    cut = _cut(maps, box)
    if cut is None:
        return np.zeros(_hog.getDescriptorSize(), np.float32)
    return np.sqrt(_hog.compute(cv2.resize(maps["raw"][cut], (HOG_SIZE, HOG_SIZE))).ravel())


def bay_features(maps, box):
    """The seven readable numbers of one bay, box = (x, y, w, h) in frame pixels."""
    cut = _cut(maps, box)
    if cut is None:
        return np.zeros(len(FEATURES))
    gray, edges, grad = maps["gray"][cut], maps["edges"][cut] > 0, maps["grad"][cut]
    ab = maps["ab"][cut]
    # how evenly edges fill the bay: a painted line fills 1-2 cells, a car most of them
    cells = cv2.resize(edges.astype(np.float32), (6, 6), interpolation=cv2.INTER_AREA)
    ch, cw = gray.shape[0] // 4, gray.shape[1] // 4
    ground = np.percentile(gray, 60)
    return np.array([
        edges.mean(),
        np.log1p(grad.mean()),
        gray.std() / 64.0,
        (gray < 0.45 * ground).mean(),
        np.log1p(np.linalg.norm(ab - np.median(ab, axis=(0, 1)), axis=2).mean()),
        (cells > 0.05).mean(),
        edges[ch:gray.shape[0] - ch, cw:gray.shape[1] - cw].mean(),
    ])


class EmptyReference:
    """Background model in feature space.

    For every bay and feature it keeps the last `memory` values and returns the
    difference to their 15th percentile. Bays empty now and then, so that low
    percentile describes the empty bay, including its painted lines or a tree
    branch in front of it. No labels are needed and it only looks at the past.
    """

    def __init__(self, memory=80, percentile=15):
        self.memory, self.percentile, self.history = memory, percentile, {}

    def update(self, key, f):
        past = self.history.setdefault(key, [])
        past.append(f)
        if len(past) > self.memory + 1:
            past.pop(0)
        return f - np.percentile(past, self.percentile, axis=0)
