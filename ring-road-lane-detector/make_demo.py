"""Build docs/demo.gif (stage view next to the final overlay) and docs/pipeline.png."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from lanes import DepartureWarning, LaneConfig, LaneDetector, LaneTracker
from lanes.draw import debug_view, overlay
from main import frames


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="samples/highway.mp4")
    ap.add_argument("--config", default="configs/udacity.json")
    ap.add_argument("--step", type=int, default=3, help="keep every Nth frame")
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    cfg = LaneConfig.load(args.config)
    det, tracker, warn = LaneDetector(cfg), LaneTracker(), DepartureWarning(cfg.lane_width_m)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    seq = []
    for i, (img, fps) in enumerate(frames(args.input)):
        fr = det.detect(img)
        left, right = tracker.update(fr, img.shape, cfg)
        off = warn.update(left, right, img.shape, cfg.roi_bottom)
        view, stages = overlay(img, left, right, cfg, off), debug_view(img, fr)
        if i == 60:
            h, w = img.shape[:2]
            tiles = [stages[:h, :w], stages[:h, w:], stages[h:, :w], stages[h:, w:], view]
            names = ["1 ROI", "2 stripe filter", "3 Canny", "4 Hough, left/right", "5 lane + offset"]
            for t, n in zip(tiles, names):
                cv2.rectangle(t, (0, h - 60), (w, h), (30, 30, 30), -1)
                cv2.putText(t, n, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            strip = np.hstack([cv2.resize(t, (400, 225), interpolation=cv2.INTER_AREA) for t in tiles])
            cv2.imwrite(str(out / "pipeline.png"), strip)
        if i % args.step == 0:
            big = cv2.resize(view, (640, 360), interpolation=cv2.INTER_AREA)
            small = cv2.resize(stages, (640, 360), interpolation=cv2.INTER_AREA)
            small = small[:, 320:]
            seq.append(cv2.cvtColor(np.hstack([big, small]), cv2.COLOR_BGR2RGB))
    pal = Image.fromarray(np.vstack(seq[::10])).quantize(colors=96)
    pil = [Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE) for f in seq]
    pil[0].save(out / "demo.gif", save_all=True, append_images=pil[1:], duration=int(1000 * args.step / fps), loop=0)
    print(f"wrote {out / 'demo.gif'} ({(out / 'demo.gif').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
