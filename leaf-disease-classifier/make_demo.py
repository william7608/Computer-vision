"""Build docs/demo.gif: each sample photo, the heat map and the four best classes."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from leaf import diagnose, load

FONT = cv2.FONT_HERSHEY_SIMPLEX


def panel(scores, grow):
    img = np.full((224, 300, 3), 250, np.uint8)
    for i, (name, p) in enumerate(list(scores.items())[:4]):
        y = 34 + 50 * i
        cv2.putText(img, name, (14, y), FONT, 0.48, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(img, f"{p * grow:.0%}", (250, y), FONT, 0.48, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.rectangle(img, (14, y + 8), (284, y + 18), (228, 228, 228), -1)
        cv2.rectangle(img, (14, y + 8), (14 + int(270 * p * grow), y + 18), (46, 139, 87) if i == 0 else (160, 190, 170), -1)
    return img


def main():
    net, frames, times = load("models/field.pt"), [], []
    for f in sorted(Path("samples").glob("*.jpg")):
        scores, rgb, heat, _ = diagnose(net, cv2.imread(str(f)))
        real = f.stem.replace("_hard", "").replace("_", " ")
        for k in np.linspace(0, 1, 7):
            img = np.hstack([rgb, np.uint8(rgb * (1 - k) + heat * k), panel(scores, k)])
            head = np.full((30, img.shape[1], 3), 40, np.uint8)
            cv2.putText(head, f"Real label: {real}", (10, 20), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(Image.fromarray(np.vstack([head, img])).quantize(128, dither=Image.Dither.NONE))
            times.append(700 if k == 0 else (1700 if k == 1 else 80))
    frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:], duration=times, loop=0)
    print(f"wrote docs/demo.gif ({Path('docs/demo.gif').stat().st_size / 1e6:.1f} MB, {sum(times) / 1000:.0f} s)")


if __name__ == "__main__":
    main()
