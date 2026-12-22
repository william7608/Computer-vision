import cv2
import numpy as np


def detect(img, n_features=4000):
    """RootSIFT keypoints and descriptors of a BGR image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kp, desc = cv2.SIFT_create(n_features, contrastThreshold=0.02).detectAndCompute(gray, None)
    if desc is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-7))
    return np.float32([k.pt for k in kp]), desc.astype(np.float32)


def match(desc1, desc2, ratio=0.75):
    """Index pairs that pass Lowe's ratio test. ratio=1.0 keeps every nearest neighbour."""
    if len(desc1) < 2 or len(desc2) < 2:
        return np.empty((0, 2), int)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc1, desc2, k=2)
    good = [(m.queryIdx, m.trainIdx, m.distance) for m, n in pairs if m.distance <= ratio * n.distance]
    # several points may claim the same partner: keep the closest one
    best = {}
    for q, t, d in good:
        if t not in best or d < best[t][1]:
            best[t] = (q, d)
    return np.array([(q, t) for t, (q, _) in best.items()], int).reshape(-1, 2)
