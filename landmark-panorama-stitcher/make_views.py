"""Cut overlapping 'phone photos' with exact ground truth out of a wide panorama.

The panorama is treated as a cylinder around the camera. A virtual camera with a
known focal length turns between shots, so the true homography between two
photos is K R_i^T R_j K^-1. Each photo gets its own tilt, roll, exposure and noise.

    python make_views.py --source data/giza360.jpg --out samples/giza --n 5
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def rotation(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = [f(a) for a in (yaw, pitch, roll) for f in (np.cos, np.sin)]
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def make_views(scene, n=5, overlap=0.4, size=(800, 600), fov=50.0, seed=0, start=None, jitter=1.0, span=None):
    """Return (photos, rotations, K). `span` is the angle covered by the scene in radians."""
    rng = np.random.default_rng(seed)
    w, h = size
    H, W = scene.shape[:2]
    f = w / 2 / np.tan(np.radians(fov) / 2)
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    radius = W / span if span else 0.82 * H * f / h     # default: a photo sees ~80% of the scene height
    step = 2 * np.arctan(w / 2 / f) * (1 - overlap)
    half = np.arctan(w / 2 / f) + 0.06
    total = W / radius
    need = step * (n - 1) + 2 * half
    if need > total:
        raise ValueError("scene too narrow for this many photos")
    yaw0 = half + (rng.uniform(0, total - need) if start is None else start * (total - need))
    xx, yy = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
    rays = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(K).T
    photos, Rs = [], []
    for k in range(n):
        R = rotation(yaw0 + k * step + jitter * rng.normal(0, 0.01), jitter * rng.normal(0, 0.012),
                     jitter * rng.normal(0, 0.015))
        d = rays @ R.T
        theta = np.arctan2(d[..., 0], d[..., 2])
        v = d[..., 1] / np.hypot(d[..., 0], d[..., 2])
        theta = np.where(theta < -0.5, theta + 2 * np.pi, theta)
        im = cv2.remap(scene, (theta * radius).astype(np.float32), (v * radius + H / 2).astype(np.float32),
                       cv2.INTER_AREA if radius > 2 * f else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        im = im.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.normal(0, 2.5, im.shape)
        photos.append(np.clip(im, 0, 255).astype(np.uint8))
        Rs.append(R)
    return photos, Rs, K


def true_homography(Rs, K, i, j):
    """Maps pixels of photo j into photo i."""
    H = K @ Rs[i].T @ Rs[j] @ np.linalg.inv(K)
    return H / H[2, 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--overlap", type=float, default=0.4)
    ap.add_argument("--start", type=float, default=None, help="0..1, where in the scene to begin")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    scene = cv2.imread(args.source)
    photos, Rs, K = make_views(scene, args.n, args.overlap, seed=args.seed, start=args.start)
    order = np.random.default_rng(args.seed + 1).permutation(args.n)      # file names give nothing away
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, k in enumerate(order):
        cv2.imwrite(str(out / f"photo_{name + 1}.jpg"), photos[k], [cv2.IMWRITE_JPEG_QUALITY, 90])
    truth = {"K": K.tolist(), "photos": {f"photo_{a + 1}.jpg": {"position": int(k), "R": Rs[k].tolist()}
                                         for a, k in enumerate(order)}}
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    main()
