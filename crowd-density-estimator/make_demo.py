"""Build docs/demo.gif: two test photos with heat map and levels, then the Mall clip with its growth alarm."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from crowd import GrowthAlarm, density, load
from crowd.draw import banner, chart, heat
from main import Analyser

W, H = 640, 500
PEOPLE = [(118, 265), (303, 572)]       # head and feet rows of two people in crowd_2.jpg


def fit(img):
    s = min(W / img.shape[1], H / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = np.full((H, W, 3), 35, np.uint8)
    y, x = (H - img.shape[0]) // 2, (W - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    return out


def main():
    net, frames, times = load("models/density.pt"), [], []

    def add(img, ms):
        frames.append(Image.fromarray(fit(img)[..., ::-1]).quantize(96, dither=Image.Dither.NONE))
        times.append(ms)
    for name, people in (("crowd_1", None), ("crowd_2", PEOPLE)):
        img = cv2.imread(f"samples/{name}.jpg")
        d = density(net, img)
        add(banner(img, "input photo"), 900)
        for k in (0.35, 0.7, 1.0):
            add(cv2.addWeighted(banner(img, ""), 1 - k, banner(heat(img, d), f"about {d.sum():.0f} people"), k, 0), 100 if k < 1 else 2000)
        if people:
            add(Analyser(net, img.shape, people)(img)[-1], 2600)

    cap, alarm, rows, pictures = cv2.VideoCapture("samples/mall.mp4"), GrowthAlarm(window=30), [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        count, _, _, img = Analyser(net, frame.shape)(frame, top=0.12)
        growth, on = alarm.update(len(rows), count)
        rows.append((len(rows), count, on))
        if on:
            cv2.rectangle(img, (0, 36), (img.shape[1] - 1, img.shape[0] - 1), (40, 40, 230), 8)
            cv2.putText(img, f"FILLING FAST  +{growth:.0%}", (24, 84), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 230), 3, cv2.LINE_AA)
        pictures.append(img)
    t, c, a = (list(v) for v in zip(*rows))
    for i in range(0, len(rows), 2):
        pic = cv2.resize(pictures[i], (560, round(pictures[i].shape[0] * 560 / pictures[i].shape[1])), interpolation=cv2.INTER_AREA)
        add(np.vstack([pic, chart(t[:i + 1], c[:i + 1], a[:i + 1], (560, 130), t[-1], max(c) * 1.1)]), 220)
    times[-1] = 1500
    frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:], duration=times, loop=0)
    print(f"wrote docs/demo.gif ({Path('docs/demo.gif').stat().st_size / 1e6:.1f} MB, {sum(times) / 1000:.0f} s)")


if __name__ == "__main__":
    main()
