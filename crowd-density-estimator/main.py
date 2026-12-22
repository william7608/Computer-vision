"""Estimate how many people are in a photo or video, where they are and how tightly they stand.

    python main.py --input samples/crowd_1.jpg --out results
    python main.py --input samples/crowd_1.jpg --people 120:180,420:640      adds people per m2
    python main.py --input camera.mp4 --every 1 --out results                count over time + growth alarm
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from crowd import LIMITS, Ground, GrowthAlarm, density, load, overall
from crowd.data import shrink
from crowd.draw import banner, chart, heat, levels


def parse_people(text):
    """'120:180,420:640' -> head and feet rows of two standing people, in pixels of the input."""
    return [tuple(float(v) for v in p.split(":")) for p in text.split(",")]


class Analyser:
    def __init__(self, net, shape, people=None, limits=LIMITS, device="cpu"):
        """shape: of the original image. people: see parse_people, or None."""
        self.net, self.limits, self.device = net, limits, device
        self.scale = min(1.0, 1024 / max(shape[:2]))
        self.ground = Ground([(a * self.scale, b * self.scale) for a, b in people], shape[1] * self.scale) if people else None

    def __call__(self, frame, top=None):
        """Returns count, level (or None), peak people per m2 (or None), picture."""
        img = shrink(frame)
        d = density(self.net, img, self.device)
        count = float(d.sum())
        if self.ground is None:
            return count, None, None, banner(heat(img, d, top), f"about {count:.0f} people")
        m = self.ground.per_square_metre(d)
        k = overall(m, d, self.limits)
        peak = float(np.percentile(m[d > 0.02], 95)) if (d > 0.02).any() else 0.0
        return count, k, peak, banner(levels(img, m, self.limits), f"about {count:.0f} people, up to {peak:.1f} per m2", k)


def video(cap, args, net, out):
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step, alarm = max(1, round(args.every * fps)), GrowthAlarm(args.window, args.growth)
    rows, analyse, writer, n = [], None, None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % step == 0:
            analyse = analyse or Analyser(net, frame.shape, args.people, args.limits)
            count, level, peak, img = analyse(frame)
            growth, on = alarm.update(n / fps, count)
            rows.append([n / fps, count, growth, on])
            if on:
                cv2.putText(img, f"FILLING FAST: +{growth:.0%}", (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 230), 2, cv2.LINE_AA)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "crowd.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, img.shape[1::-1])
            writer.write(img)
        n += 1
    if not rows:
        raise SystemExit("no frames read")
    writer.release()
    with open(out / "counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "people", f"growth_per_{args.window:g}s", "alarm"])
        w.writerows([f"{t:.1f}", f"{c:.1f}", f"{g:.3f}", int(a)] for t, c, g, a in rows)
    t, c, _, a = zip(*rows)
    cv2.imwrite(str(out / "counts.png"), chart(t, c, a, (900, 300), max(t), max(c) * 1.1))
    print(f"{len(rows)} frames, {min(c):.0f} to {max(c):.0f} people, growth alarm in {sum(a)} of them. Written to {out}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="photo or video")
    ap.add_argument("--out", default="results")
    ap.add_argument("--people", type=parse_people, help="head:feet rows of two standing people, one far and one near")
    ap.add_argument("--limits", type=lambda s: tuple(float(v) for v in s.split(",")), default=LIMITS, help="people per m2 for caution,overcrowded")
    ap.add_argument("--every", type=float, default=1, help="video: seconds between analysed frames")
    ap.add_argument("--window", type=float, default=60, help="video: length of the growth window in seconds")
    ap.add_argument("--growth", type=float, default=0.25, help="video: growth per window that raises the alarm")
    ap.add_argument("--model", default="models/density.pt")
    args = ap.parse_args()
    net, out = load(args.model), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(args.input)
    if img is None:
        return video(cv2.VideoCapture(args.input), args, net, out)
    count, level, peak, picture = Analyser(net, img.shape, args.people, args.limits)(img)
    path = out / f"{Path(args.input).stem}.jpg"
    cv2.imwrite(str(path), picture)
    extra = f", up to {peak:.1f} per m2: {('safe', 'caution', 'overcrowded')[level]}" if level is not None else ""
    print(f"about {count:.0f} people{extra}. Written to {path}")


if __name__ == "__main__":
    main()
