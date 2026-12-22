"""Build docs/demo.gif from the sample clip."""
import argparse
from pathlib import Path

import cv2
from PIL import Image

from main import load_config
from traffic import JunctionMonitor
from traffic.draw import overlay


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="samples/junction.mp4")
    ap.add_argument("--config", default="samples/junction.json")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--every", type=int, default=6)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.input)
    monitor, n, last, frames = None, 0, {}, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if monitor is None:
            lines, ignore, detector = load_config(args.config, frame.shape)
            monitor = JunctionMonitor(lines, frame.shape, ignore, detector)
        for e in monitor.update(n, frame):
            last[e["line"]] = n
        if n % args.every == 0:
            img = overlay(frame, monitor, [k for k, v in last.items() if n - v < 8])
            img = cv2.resize(img, (576, 324), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(img[..., ::-1]).quantize(64, dither=Image.Dither.NONE))
        n += 1
    Path(args.out).parent.mkdir(exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=240, loop=0)
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
