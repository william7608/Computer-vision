"""Classical baseline: colour and texture descriptors with k-nearest neighbours."""
import cv2
import numpy as np


def lbp_histogram(gray):
    """Uniform rotation-invariant local binary patterns (8 neighbours): 10 bins."""
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    ring = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    bits = np.stack([(r >= c) for r in ring]).astype(np.uint8)
    changes = (bits != np.roll(bits, 1, 0)).sum(0)
    code = np.where(changes <= 2, bits.sum(0), 9)
    return np.bincount(code.ravel(), minlength=10) / code.size


def describe(bgr):
    """Square-rooted HSV histogram (8x4x4) followed by LBP at three scales."""
    img = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel() / (224 * 224)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    tex = [lbp_histogram(cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)) for s in (1, 0.5, 0.25)]
    return np.sqrt(np.concatenate([hist] + [0.5 * t for t in tex])).astype(np.float32)
