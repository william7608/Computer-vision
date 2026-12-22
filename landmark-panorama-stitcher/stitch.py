"""Stitch a folder of overlapping photos, in any order, into one panorama.

    python stitch.py --input samples/giza --out results/giza.jpg
"""
import argparse
import time
from pathlib import Path

import cv2

from pano import stitch
from pano.stitcher import StitchError

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load(folder, width):
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXT)
    images = []
    for p in files:
        im = cv2.imread(str(p))
        if im is None:
            raise SystemExit(f"cannot read {p}")
        s = width / im.shape[1]
        images.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im)
    return files, images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder with 2 or more photos")
    ap.add_argument("--out", default="results/panorama.jpg")
    ap.add_argument("--width", type=int, default=1200, help="photos wider than this are downscaled first")
    ap.add_argument("--projection", choices=["auto", "flat", "cylindrical"], default="auto")
    ap.add_argument("--blend", choices=["multiband", "feather", "none"], default="multiband")
    ap.add_argument("--no-crop", action="store_true", help="keep the black corners")
    args = ap.parse_args()
    files, images = load(args.input, args.width)
    t = time.time()
    try:
        r = stitch(images, projection=args.projection, blend=args.blend, crop=not args.no_crop)
    except StitchError as e:
        raise SystemExit(f"could not stitch: {e}")
    for (i, j), p in sorted(r.pairs.items()):
        print(f"{files[i].name} - {files[j].name}: {p.inliers}/{p.matches} inliers "
              f"({p.inliers / p.matches:.0%}), RMS {p.rms:.2f} px")
    print("order, left to right:", " ".join(files[k].name for k in r.order))
    if r.dropped:
        print("not part of the scene:", " ".join(files[k].name for k in r.dropped))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), r.panorama, [cv2.IMWRITE_JPEG_QUALITY, 92])
    h, w = r.panorama.shape[:2]
    print(f"wrote {out}: {w}x{h} px in {time.time() - t:.1f} s" + (f", focal {r.focal:.0f} px" if r.focal else ""))


if __name__ == "__main__":
    main()
