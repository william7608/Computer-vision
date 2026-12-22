"""Run the lane detector on a video, a folder of frames or a single image.

    python main.py --input samples/highway.mp4 --config configs/udacity.json --out results/highway.mp4
"""
import argparse
import csv
import time
from pathlib import Path

import cv2

from lanes import DepartureWarning, LaneConfig, LaneDetector, LaneTracker
from lanes.draw import debug_view, overlay

IMG = {".jpg", ".jpeg", ".png", ".bmp"}


def frames(path):
    """Yield (frame, fps) from a video, an image or a folder sorted by number."""
    p = Path(path)
    if p.is_dir():
        files = [f for f in p.iterdir() if f.suffix.lower() in IMG]
        for f in sorted(files, key=lambda f: (len(f.stem), f.stem)):
            yield cv2.imread(str(f)), 20.0
    elif p.suffix.lower() in IMG:
        yield cv2.imread(str(p)), 1.0
    else:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield f, fps
        cap.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--config", default="configs/udacity.json")
    ap.add_argument("--out", default="results/lanes.mp4", help=".mp4 for video, .jpg/.png for one image")
    ap.add_argument("--debug", action="store_true", help="write the 2x2 stage view instead of the overlay")
    args = ap.parse_args()

    cfg = LaneConfig.load(args.config)
    det, tracker, warn = LaneDetector(cfg), LaneTracker(), DepartureWarning(cfg.lane_width_m)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer, n, both, warnings, spent = None, 0, 0, 0, 0.0
    log = open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8")
    table = csv.writer(log)
    table.writerow(["frame", "left_found", "right_found", "offset_m", "status"])
    for img, fps in frames(args.input):
        t = time.perf_counter()
        fr = det.detect(img)
        left, right = tracker.update(fr, img.shape, cfg)
        off = warn.update(left, right, img.shape, cfg.roi_bottom)
        spent += time.perf_counter() - t
        view = debug_view(img, fr) if args.debug else overlay(img, left, right, cfg, off)
        table.writerow([n, left is not None, right is not None, f"{off.metres:.3f}" if off else "",
                        off.status if off else ""])
        n += 1
        both += left is not None and right is not None
        warnings += off is not None and off.status != "OK"
        if out.suffix.lower() in IMG:
            cv2.imwrite(str(out), view)
        else:
            if writer is None:
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, view.shape[1::-1])
            writer.write(view)
    log.close()
    if writer is not None:
        writer.release()
    if not n:
        raise SystemExit("no frames read")
    print(f"{n} frames, both lines in {both / n:.1%}, departure warning in {warnings} frames, "
          f"{n / max(spent, 1e-9):.0f} frames/s")
    print(f"wrote {out} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
