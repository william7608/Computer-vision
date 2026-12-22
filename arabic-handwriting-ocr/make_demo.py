"""Build docs/demo.gif: photo, segmentation, letter by letter reading, corrected word."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ocr import load, read_word, word_list
from ocr.draw import annotate

ORDER = ["school", "egypt", "sun", "cairo", "friend"]
W, H = 560, 330


def canvas(img, caption):
    out = np.full((H, W, 3), 255, np.uint8)
    s = min(1.45, (W - 20) / img.shape[1], (H - 40) / img.shape[0])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    y, x = (H - 34 - img.shape[0]) // 2, (W - img.shape[1]) // 2
    out[max(y, 0):max(y, 0) + img.shape[0], x:x + img.shape[1]] = img
    cv2.rectangle(out, (0, H - 32), (W, H), (45, 45, 45), -1)
    cv2.putText(out, caption, (12, H - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    net, words = load("models/joint.pt"), word_list("ocr/words_ar.txt")
    frames, times = [], []

    def add(img, ms):
        frames.append(Image.fromarray(img[..., ::-1]).quantize(64, dither=Image.Dither.NONE))
        times.append(ms)
    for name in ORDER:
        gray = cv2.imread(f"samples/{name}.png", cv2.IMREAD_GRAYSCALE)
        raw, fixed, boxes, p = read_word(net, gray, words)
        add(canvas(annotate(gray, [], "", [], " "), "input"), 700)
        for k in range(1, len(boxes) + 1):
            add(canvas(annotate(gray, boxes[:k], raw[:k], p[:k], " "), "segmentation and letters, right to left"), 300)
        note = "word list corrected one letter" if fixed != raw else ("read correctly" if fixed in words else "not in the word list, letters kept")
        add(canvas(annotate(gray, boxes, raw, p, fixed), note), 1800)
    frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:], duration=times, loop=0)
    print(f"wrote docs/demo.gif ({Path('docs/demo.gif').stat().st_size / 1e6:.1f} MB, {sum(times) / 1000:.0f} s)")


if __name__ == "__main__":
    main()
