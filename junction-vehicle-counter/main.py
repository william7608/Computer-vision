"""Count and classify the vehicles in a video from a fixed camera.

    python main.py --input samples/junction.mp4 --config samples/junction.json --out results

Writes counted.mp4, vehicles.csv (one row per counted vehicle) and summary.csv.
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from traffic import CLASSES, DetectorConfig, JunctionMonitor, label
from traffic.draw import overlay


def load_config(path, shape):
    """Counting lines, ignored polygons and optional detector settings from a JSON file.
    All coordinates are fractions of the frame, so they survive a change of resolution."""
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for poly in cfg.get("ignore", []):
        cv2.fillPoly(mask, [np.int32(np.array(poly) * [w, h])], 255)
    return cfg["lines"], mask, DetectorConfig(**cfg.get("detector", {}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file")
    ap.add_argument("--config", required=True, help="JSON with the counting lines")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.input)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot read {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if max(frame.shape) > 960:          # settings are tuned for 960 px; larger only costs time
        scale = 960 / max(frame.shape)
    else:
        scale = 1
    fit = lambda f: cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else f
    frame = fit(frame)
    lines, ignore, detector = load_config(args.config, frame.shape)
    monitor = JunctionMonitor(lines, frame.shape, ignore, detector)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(out / "counted.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
    n, last = 0, {}
    while ok:
        for e in monitor.update(n, frame):
            last[e["line"]] = n
        video.write(overlay(frame, monitor, [k for k, v in last.items() if n - v < fps / 4]))
        ok, frame = cap.read()
        if ok:
            frame = fit(frame)
        n += 1
    video.release()

    with open(out / "vehicles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "line", "type"])
        for e in monitor.counter.events:
            w.writerow([f"{e['frame'] / fps:.1f}", e["line"], label(e["track"]) or "unknown"])
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["line", *CLASSES[:4], "unknown", "total"])
        for name, t in monitor.tally().items():
            row = [name, *(t[c] for c in CLASSES[:4]), t["unknown"], sum(t.values())]
            w.writerow(row)
            print(f"{name}: {row[-1]} vehicles  " + ", ".join(f"{t[c]} {c}" for c in CLASSES[:4] if t[c]))
    print(f"{n} frames ({n / fps:.0f} s). Written to {out}/")


if __name__ == "__main__":
    main()
