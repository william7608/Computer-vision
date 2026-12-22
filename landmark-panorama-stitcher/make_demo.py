"""Build docs/demo.gif, docs/matches.jpg and docs/result.jpg from the Giza sample set."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pano import stitch
from pano.blend import gains, multiband
from pano.features import detect, match
from pano.homography import ransac
from pano.stitcher import render, to_cylinder
from stitch import load

W, H, BAR = 960, 330, 40


def card(img, text):
    s = min(W / img.shape[1], (H - BAR) / img.shape[0])
    r = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    c = np.full((H, W, 3), 24, np.uint8)
    y, x = BAR + (H - BAR - r.shape[0]) // 2, (W - r.shape[1]) // 2
    c[y:y + r.shape[0], x:x + r.shape[1]] = r
    cv2.putText(c, text, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return c


def draw_matches(a, b, ratio=1.0, step=6):
    """Raw nearest neighbours: RANSAC inliers green, rejected matches red."""
    (pa, da), (pb, db) = detect(a), detect(b)
    m = match(da, db, ratio)
    H_, ok = ransac(pa[m[:, 0]], pb[m[:, 1]])
    view = np.hstack([a, b])
    for colour, sel in (((60, 60, 235), ~ok), ((90, 220, 70), ok)):
        for q, t in m[sel][::step]:
            p1, p2 = pa[q].astype(int), pb[t].astype(int) + [a.shape[1], 0]
            cv2.line(view, tuple(map(int, p1)), tuple(map(int, p2)), colour, 1, cv2.LINE_AA)
    return view, int(ok.sum()), len(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="samples/giza")
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    _, photos = load(args.input, 1200)
    r = stitch(photos)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "result.jpg"), cv2.resize(r.panorama, (1600, int(1600 * r.panorama.shape[0] / r.panorama.shape[1])),
                                                  interpolation=cv2.INTER_AREA))
    a, b = r.order[1], r.order[2]
    view, good, total = draw_matches(photos[a], photos[b])
    cv2.imwrite(str(out / "matches.jpg"), cv2.resize(view, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))

    warped = [to_cylinder(p, r.focal) if r.focal else (p, np.full(p.shape[:2], 255, np.uint8)) for p in photos]
    T = {k: r.transforms[k] for k in r.transforms}
    ims, mks, _ = render([w[0] for w in warped], [w[1] for w in warped], T)
    gap = np.full((photos[0].shape[0], 12, 3), 24, np.uint8)
    frames = [(card(np.hstack([x for p in photos for x in (p, gap)][:-1]), f"1  {len(photos)} photos in random order"), 2600),
              (card(view, f"2  SIFT matches: {good} of {total} survive RANSAC (green)"), 3000)]
    empty = np.zeros_like(ims[0])
    for n, k in enumerate(r.order, 1):
        empty = np.where(mks[k][..., None] > 0, ims[k], empty)
        frames.append((card(empty, f"3  inverse-warp photo {n} of {len(r.order)}: seams are visible"), 700))
    keys = r.order
    g = gains([ims[k] for k in keys], [mks[k] for k in keys])
    bal = [np.clip(ims[k] * np.float32(v), 0, 255).astype(np.uint8) for k, v in zip(keys, g)]
    frames.append((card(multiband(bal, [mks[k] for k in keys]), "4  gain compensation + multi-band blending"), 2600))
    frames.append((card(r.panorama, "5  cropped panorama"), 4200))
    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=200, dither=Image.Dither.NONE) for f, _ in frames]
    pil[0].save(out / "demo.gif", save_all=True, append_images=pil[1:], duration=[d for _, d in frames], loop=0)
    print(f"wrote {out / 'demo.gif'} ({(out / 'demo.gif').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
