"""Command line version: write every stage of one RAW file to a folder.

    python develop.py --input samples/iphonexs.json --out results
"""
import argparse
from pathlib import Path

import cv2

from isp import STAGES, Settings, load, run
from isp.demosaic import METHODS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help=".dng, bundled .json sample, or any photo (Bayer is simulated)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--demosaic", choices=METHODS, default="malvar")
    ap.add_argument("--wb", choices=["as shot", "gray world", "white patch", "shades of gray", "none"], default="as shot")
    ap.add_argument("--gamma", type=float, default=2.2)
    args = ap.parse_args()
    raw = load(args.input)
    images, info = run(raw, Settings(args.demosaic, args.wb, args.gamma))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, ((name, _), im) in enumerate(zip(STAGES, images)):
        f = out / f"{raw.name}_{i}_{name.lower().replace(' + ', '_').replace(' ', '_')}.jpg"
        cv2.imwrite(str(f), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(f"{i}. {name:18s} {f}")
    print(f"white-balance gains R {info['gains'][0]:.2f}  G 1.00  B {info['gains'][2]:.2f}, exposure x{info['exposure']:.2f}")


if __name__ == "__main__":
    main()
