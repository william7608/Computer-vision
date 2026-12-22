"""Measure stitching accuracy against exact ground truth, plus ablations.

    python get_data.py && python evaluate.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from make_views import make_views, true_homography
from pano.features import detect, match
from pano.homography import dlt, project, ransac
from pano.stitcher import StitchError, estimate_pairs, stitch

SCENES = ["giza360", "alexandria", "sphinx", "pyramids"]


def corner_error(H, H_true, shape):
    """Mean distance between estimated and true positions on a grid over the photo."""
    h, w = shape[:2]
    g = np.stack(np.meshgrid(np.linspace(0, w, 5), np.linspace(0, h, 5)), -1).reshape(-1, 2)
    t = project(H_true, g)
    seen = (t[:, 0] > 0) & (t[:, 0] < w) & (t[:, 1] > 0) & (t[:, 1] < h)     # the part both photos see
    if not seen.any():
        return np.nan
    return float(np.linalg.norm(project(H, g) - t, axis=1)[seen].mean())


def build(scenes, overlap, trials):
    for name, scene in scenes.items():
        for s in range(trials):
            try:
                photos, Rs, K = make_views(scene, 4, overlap, seed=100 + s)
            except ValueError:
                continue
            perm = np.random.default_rng(s).permutation(len(photos))
            yield name, [photos[k] for k in perm], [Rs[k] for k in perm], K, perm


def full(scenes, trials):
    print("| Overlap | Sets | All photos placed | Order correct | Pair error (median) | Pair error (90th pct) |")
    print("|---|---|---|---|---|---|")
    for ov in (0.2, 0.3, 0.4, 0.5):
        n = placed = ordered = 0
        errs = []
        for _, photos, Rs, K, perm in build(scenes, ov, trials):
            n += 1
            for (i, j), p in estimate_pairs(photos).items():
                errs.append(corner_error(p.H, true_homography(Rs, K, i, j), photos[0].shape))
            try:
                r = stitch(photos, crop=False)
            except StitchError:
                continue
            if not r.dropped:
                placed += 1
                ordered += [int(perm[k]) for k in r.order] == sorted(perm)
        print(f"| {ov:.0%} | {n} | {placed / n:.0%} | {ordered / n:.0%} | {np.nanmedian(errs):.2f} px | "
              f"{np.nanpercentile(errs, 90):.2f} px |")


def ablation(scenes, trials):
    """Neighbouring photos at 40% overlap, with and without the two outlier filters."""
    print("\n| Ratio test | RANSAC | True matches in the input | Median error | Pairs under 3 px |")
    print("|---|---|---|---|---|")
    data = []
    for _, photos, Rs, K, perm in build(scenes, 0.4, trials):
        f = [detect(p) for p in photos]
        pos = {int(p): k for k, p in enumerate(perm)}
        data += [(f[pos[a]], f[pos[a + 1]], true_homography(Rs, K, pos[a], pos[a + 1]), photos[0].shape)
                 for a in range(len(photos) - 1)]
    for ratio in (1.0, 0.75):
        for robust in (False, True):
            errs, good = [], []
            for fi, fj, H_true, shape in data:
                m = match(fj[1], fi[1], ratio)
                if len(m) < 4:
                    errs.append(np.inf)
                    continue
                pj, pi = fj[0][m[:, 0]], fi[0][m[:, 1]]
                good.append((np.linalg.norm(project(H_true, pj) - pi, axis=1) < 3).mean())
                H = ransac(pj, pi)[0] if robust else dlt(pj.astype(float), pi.astype(float))
                e = np.inf if H is None else corner_error(H, H_true, shape)
                errs.append(np.inf if np.isnan(e) else e)
            errs = np.array(errs)
            print(f"| {'0.75' if ratio < 1 else 'off'} | {'on' if robust else 'off (least squares)'} | {np.mean(good):.0%} | "
                  f"{np.median(errs):.2f} px | {(errs < 3).mean():.0%} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--trials", type=int, default=5, help="random camera paths per scene")
    args = ap.parse_args()
    scenes = {}
    for n in SCENES:
        im = cv2.imread(str(Path(args.data) / f"{n}.jpg"))
        if im is None:
            raise SystemExit("run get_data.py first")
        s = 1100 / im.shape[0]
        scenes[n] = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    full(scenes, args.trials)
    ablation(scenes, args.trials)


if __name__ == "__main__":
    main()
