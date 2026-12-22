"""Build docs/demo.gif: each sample X-ray, its occlusion map and the score on a scale."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from xray import load, report

FONT = cv2.FONT_HERSHEY_SIMPLEX
ORDER = ["normal_1", "bacterial_1", "viral_1", "normal_false_alarm", "bacterial_2", "bacterial_missed", "normal_2"]


def scale(p, threshold, grow, flagged, width):
    img = np.full((86, width, 3), 24, np.uint8)
    put = lambda s, x, y, c, f=0.5: cv2.putText(img, s, (x, y), FONT, f, c, 1, cv2.LINE_AA)
    x = lambda v: int(16 + v * (width - 32))
    cv2.rectangle(img, (x(0), 20), (x(1), 34), (70, 70, 70), -1)
    cv2.rectangle(img, (x(0), 20), (x(p * grow), 34), (240, 130, 60) if p * grow >= threshold else (90, 180, 120), -1)
    cv2.line(img, (x(threshold), 14), (x(threshold), 40), (255, 255, 255), 2)
    put("threshold", x(threshold) - 20, 11, (200, 200, 200), 0.36)
    if grow == 1:
        put(f"score {p:.2f}   " + ("flagged for a radiologist" if flagged else "not flagged"), 16, 64, (255, 255, 255))
    return img


def main():
    net, threshold = load("models/densenet121.pt")
    frames, times = [], []
    for name in ORDER:
        p, flagged, img, heat = report(net, threshold, cv2.imread(f"samples/{name}.jpg", cv2.IMREAD_GRAYSCALE))
        rgb = np.repeat(img[..., None], 3, 2)
        real = "normal" if name.startswith("normal") else name.split("_")[0] + " pneumonia"
        wrong = flagged == name.startswith("normal")
        for k in np.linspace(0, 1, 7):
            body = cv2.resize(np.hstack([rgb, np.uint8(rgb * (1 - k) + heat * k)]), None, fx=1.35, fy=1.35, interpolation=cv2.INTER_CUBIC)
            head = np.full((30, body.shape[1], 3), 24, np.uint8)
            cv2.putText(head, f"Real label: {real}" + ("   (the model is wrong here)" if wrong else ""), (16, 20), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(Image.fromarray(np.vstack([head, body, scale(p, threshold, k, flagged, body.shape[1])])).quantize(128, dither=Image.Dither.NONE))
            times.append(600 if k == 0 else (2000 if k == 1 else 80))
    frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:], duration=times, loop=0)
    print(f"wrote docs/demo.gif ({Path('docs/demo.gif').stat().st_size / 1e6:.1f} MB, {sum(times) / 1000:.0f} s)")


if __name__ == "__main__":
    main()
