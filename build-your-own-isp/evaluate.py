"""Measure each part of the pipeline.

    python get_data.py && python evaluate.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from isp import STAGES, Settings, load, run
from isp.color import angular_error, gains
from isp.demosaic import METHODS, bilinear
from isp.raw import mosaic


def psnr(a, b, border=8):
    d = (a.astype(np.float64) - b)[border:-border, border:-border]
    return 10 * np.log10(255 ** 2 / (d ** 2).mean())


def demosaicing(folder):
    """Kodak images: drop two of three colours per pixel, rebuild them, compare."""
    files = sorted(Path(folder).glob("*.png"))
    names = list(METHODS) + ["OpenCV bilinear", "OpenCV edge-aware"]
    score = {n: [] for n in names}
    for f in files:
        rgb = cv2.imread(str(f))[..., ::-1]
        m = mosaic(rgb, "RGGB")
        for n, fn in METHODS.items():
            score[n].append(psnr(np.clip(np.round(fn(m.astype(np.float32), "RGGB")), 0, 255), rgb))
        # OpenCV names the pattern after the second row and column: RGGB is its "BG"
        for n, code in (("OpenCV bilinear", cv2.COLOR_BayerBG2RGB), ("OpenCV edge-aware", cv2.COLOR_BayerBG2RGB_EA)):
            score[n].append(psnr(cv2.demosaicing(m, code), rgb))
    print(f"| Demosaicing ({len(files)} Kodak images) | Mean PSNR | Worst image |\n|---|---|---|")
    for n in names:
        print(f"| {n} | {np.mean(score[n]):.2f} dB | {min(score[n]):.2f} dB |")


def balance(files):
    """Angle between each automatic estimate and the gains the phone chose."""
    methods = ["none", "gray world", "white patch", "shades of gray"]
    print("\n| White balance, error vs the phone | " + " | ".join(f.stem for f in files) + " | Mean |")
    print("|---|" + "---|" * (len(files) + 1))
    table = {m: [] for m in methods}
    for f in files:
        raw = load(f)
        black = np.empty_like(raw.mosaic)
        for i in range(4):
            black[i // 2::2, i % 2::2] = raw.black[i]
        rgb = bilinear(np.clip((raw.mosaic - black) / (raw.white - black), 0, 1), raw.pattern)
        for m in methods:
            table[m].append(angular_error(gains(rgb, m), raw.as_shot))
    for m, v in table.items():
        print(f"| {m} | " + " | ".join(f"{x:.1f}°" for x in v) + f" | {np.mean(v):.1f}° |")


def against_phone(files):
    """Mean CIELAB difference (Delta E 1976) to the phone's own JPEG after every stage."""
    files = [f for f in files if load(f).phone_jpeg is not None]
    print("\n| Distance to the phone's JPEG | " + " | ".join(f.stem for f in files) + " |\n|---|" + "---|" * len(files))
    lab = lambda rgb: cv2.cvtColor(cv2.resize(rgb, (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32) / 255,
                                   cv2.COLOR_RGB2LAB)
    rows = []
    for f in files:
        raw = load(f)
        ref = lab(raw.phone_jpeg[..., ::-1])
        rows.append([float(np.linalg.norm(lab(im) - ref, axis=2).mean()) for im in run(raw, Settings())[0]])
    for k, (name, _) in enumerate(STAGES):
        print(f"| {k}. {name} | " + " | ".join(f"{r[k]:.1f}" for r in rows) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    demosaicing(Path(args.data) / "kodak")
    dng = sorted((Path(args.data) / "dng").glob("*.dng"))
    balance(dng)
    against_phone(dng)


if __name__ == "__main__":
    main()
