"""Arabic text on images. Pillow alone draws separate letters from left to right, so the
joined letter forms are picked here from the Unicode presentation blocks."""
import unicodedata
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).parent / "font" / "DejaVuSans.ttf"


@lru_cache
def forms():
    """{("initial", "ب"): "ﺑ", ...}"""
    out = {}
    for c in [*range(0xFB50, 0xFDFF), *range(0xFE70, 0xFEFD)]:
        d = unicodedata.decomposition(chr(c)).split()
        if d and d[0] in ("<isolated>", "<initial>", "<medial>", "<final>"):
            out.setdefault((d[0][1:-1], "".join(chr(int(x, 16)) for x in d[1:])), chr(c))
    return out


def shape(text):
    """Letters in their joined forms, in visual order (the last letter first)."""
    f, out, i, joined = forms(), [], 0, False
    while i < len(text):
        unit = text[i:i + 2] if text[i:i + 2] == "لا" else text[i]
        i += len(unit)
        more = i < len(text) and ("final", text[i]) in f and ("initial", unit) in f
        kind = ("medial" if more else "final") if joined else ("initial" if more else "isolated")
        out.append(f.get((kind, unit), unit))
        joined = more
    return "".join(reversed(out))


def put(img, text, xy, size, color, anchor="mm"):
    """Draw on a BGR array."""
    pil = Image.fromarray(img[..., ::-1])
    ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(str(FONT), size), fill=tuple(color[::-1]), anchor=anchor)
    return np.array(pil)[..., ::-1].copy()


def annotate(gray, boxes, raw, probabilities, word=None):
    """Boxes with the letter above each one; the corrected word underneath."""
    img = cv2.copyMakeBorder(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 44, 64, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for (x0, y0, x1, y1), c, p in zip(boxes, raw, probabilities):
        color = (60, 150, 40) if p.max() > 0.8 else (30, 110, 230)
        cv2.rectangle(img, (x0 + 8, y0 + 42), (x1 + 12, y1 + 46), color, 1, cv2.LINE_AA)
        img = put(img, shape(c), ((x0 + x1) // 2 + 10, 22), 24, color)
    return put(img, shape(word or raw), (img.shape[1] // 2, img.shape[0] - 32), 32, (40, 40, 40))
