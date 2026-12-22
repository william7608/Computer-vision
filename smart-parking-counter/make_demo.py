"""Build docs/demo.gif (camera view above a growing occupancy chart) and docs/day.png."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from main import read
from parking import BayClassifier, Monitor, load_bays
from parking.draw import chart, overlay


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="samples/camera8_day")
    ap.add_argument("--bays", default="samples/camera8.csv")
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    bays = load_bays(args.bays)
    mon = Monitor(bays, BayClassifier.load("models/bays.npz"))
    hours, counts, views = [], [], []
    for label, hour, frame in read(args.input):
        state, _ = mon.update(frame)
        hours.append(hour)
        counts.append(int(state.sum()))
        views.append(overlay(frame, bays, state, label + ("  too dark, last state kept" if mon.too_dark else "")))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    cv2.imwrite(str(out / "day.png"), chart(hours, counts, len(bays)))
    frames = []
    for i, v in enumerate(views, 1):
        v = cv2.resize(v, (640, 480), interpolation=cv2.INTER_AREA)
        c = cv2.resize(chart(hours, counts, len(bays), upto=i), (640, 192), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(np.vstack([v, c]), cv2.COLOR_BGR2RGB))
    pil = [Image.fromarray(f).quantize(colors=128, dither=Image.Dither.NONE) for f in frames]
    pil[0].save(out / "demo.gif", save_all=True, append_images=pil[1:], duration=[800] * (len(pil) - 1) + [3000], loop=0)
    print(f"wrote {out / 'demo.gif'} ({(out / 'demo.gif').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
