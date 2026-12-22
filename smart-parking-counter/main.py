"""Count free bays in a folder of frames (or a video) from one fixed camera.

    python main.py --input samples/camera8_day --bays samples/camera8.csv --out results
"""
import argparse
import csv
import re
from pathlib import Path

import cv2

from parking import BayClassifier, Monitor, load_bays
from parking.draw import chart, overlay

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read(path, every=1.0):
    """Yield (label, hour, frame). Files named ..._HHMM.jpg keep their clock time;
    videos are sampled every `every` seconds."""
    p = Path(path)
    if p.is_dir():
        for i, f in enumerate(sorted(q for q in p.iterdir() if q.suffix.lower() in EXT)):
            m = re.search(r"(\d\d)(\d\d)$", f.stem)
            hour = int(m[1]) + int(m[2]) / 60 if m else float(i)
            yield (f"{m[1]}:{m[2]}" if m else f.stem), hour, cv2.imread(str(f))
        return
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps, i = cap.get(cv2.CAP_PROP_FPS) or 25, 0
    step = max(1, round(fps * every))
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield f"{i / fps:.0f}s", i / fps / 3600, f
        i += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder of frames or a video file")
    ap.add_argument("--bays", required=True, help="bay file made with mark_bays.py")
    ap.add_argument("--model", default="models/bays.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--every", type=float, default=1.0, help="seconds between processed video frames")
    args = ap.parse_args()
    bays = load_bays(args.bays)
    mon = Monitor(bays, BayClassifier.load(args.model))
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    hours, counts = [], []
    with open(out / "occupancy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "occupied", "free", "total", "too_dark"] + [f"bay_{b.id}" for b in bays])
        for i, (label, hour, frame) in enumerate(read(args.input, args.every)):
            state, _ = mon.update(frame)
            n = int(state.sum())
            note = "  TOO DARK, last state kept" if mon.too_dark else ""
            hours.append(hour)
            counts.append(n)
            w.writerow([label, n, len(bays) - n, len(bays), int(mon.too_dark)] + state.astype(int).tolist())
            cv2.imwrite(str(out / "frames" / f"{i:04d}.jpg"), overlay(frame, bays, state, label + note))
            print(f"{label}  occupied {n:2d}  free {len(bays) - n:2d}{note}")
    if not counts:
        raise SystemExit("no frames found")
    cv2.imwrite(str(out / "occupancy.png"), chart(hours, counts, len(bays)))
    peak = max(range(len(counts)), key=counts.__getitem__)
    print(f"peak {counts[peak]}/{len(bays)} bays; wrote {out / 'occupancy.csv'}, {out / 'occupancy.png'} and {out / 'frames'}")


if __name__ == "__main__":
    main()
