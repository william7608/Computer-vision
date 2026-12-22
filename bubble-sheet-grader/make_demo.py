"""Build docs/demo.gif and docs/pipeline.png from one sample photo."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from omr import grade_image
from omr.analysis import load_key
from omr.bubbles import detect_bubble_contours
from omr.viz import draw_markers

W, H = 520, 736          # frame size (A4-ish portrait)
BAR = 46


def fit(img, w=W, h=H - BAR):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ih, iw = img.shape[:2]
    f = min(w / iw, h / ih)
    r = cv2.resize(img, (int(iw * f), int(ih * f)), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 245, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    canvas[y:y + r.shape[0], x:x + r.shape[1]] = r
    return canvas


def caption(img, step, text):
    bar = np.full((BAR, W, 3), (40, 32, 28), np.uint8)
    cv2.putText(bar, f"{step}", (14, 31), cv2.FONT_HERSHEY_DUPLEX, 0.8, (80, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, text, (48, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", default="samples/sheet_003_hard.jpg")
    ap.add_argument("--key", default="keys/quiz1_key.json")
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()

    key = load_key(args.key)
    img = cv2.imread(args.image)
    res = grade_image(img, key)

    bubbles = cv2.cvtColor(res.read["binary"], cv2.COLOR_GRAY2BGR)
    for c in detect_bubble_contours(res.read["binary"]):
        cv2.circle(bubbles, (int(c[0]), int(c[1])), 17, (0, 200, 0), 2, cv2.LINE_AA)

    s = res.scored
    frames = [
        caption(fit(img), 1, "Phone photo: tilted, shadowed, noisy"),
        caption(fit(draw_markers(img, res.corners)), 2, "Find the 4 corner markers (contours)"),
        caption(fit(res.rectified), 3, "Homography -> flat, top-down sheet"),
        caption(fit(bubbles), 4, f"Adaptive threshold + bubble contours ({res.read['bubbles_matched']}/{res.read['bubbles_total']})"),
        caption(fit(res.annotated), 5, f"Graded {s['score']}/{s['total']}  (orange = sent to human review)"),
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # GIF: hold each stage ~3 s, short cross-fade between stages
    seq, dur = [], []
    for i, f in enumerate(frames):
        seq.append(f)
        dur.append(3000 if i < len(frames) - 1 else 4500)
        if i < len(frames) - 1:
            for a in (0.33, 0.66):
                seq.append(cv2.addWeighted(f, 1 - a, frames[i + 1], a, 0))
                dur.append(90)
    pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
           for f in seq]
    pil[0].save(out / "demo.gif", save_all=True, append_images=pil[1:], duration=dur, loop=0, optimize=True)

    strip = np.hstack([cv2.resize(f, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for f in frames])
    cv2.imwrite(str(out / "pipeline.png"), strip)
    print(f"wrote {out / 'demo.gif'} ({(out / 'demo.gif').stat().st_size / 1e6:.1f} MB) and {out / 'pipeline.png'}")


if __name__ == "__main__":
    main()
