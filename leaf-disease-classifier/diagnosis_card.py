"""
leaf/creative.py
----------------
Two cosmetic, farmer-facing post-processing steps built on top of app.py's
prediction output. No model logic here — just turning a prediction into
something a non-technical user (a farmer, an extension worker) can read or
share in seconds.

1. make_diagnosis_card(...)
   A single shareable card: the leaf photo, a bilingual (EN/AR) disease name,
   a traffic-light confidence bar, and a one-line note — reusing the app's
   own "below 70% -> not sure" rule for the colour.

2. make_field_report(...)
   A contact-sheet grid of several diagnosed leaves from one field walk,
   each with its label and confidence, so an extension worker scouting many
   plants gets one shareable summary image instead of ten separate ones.

Usage:
    python -m leaf.creative card --photo samples/leaf1.jpg \
        --disease "Early Blight" --disease-ar "لفحة مبكرة" \
        --confidence 0.93 --out docs/card.jpg

    python -m leaf.creative field-report --out docs/field_report.jpg \
        --entry samples/leaf1.jpg "Early Blight" 0.93 \
        --entry samples/leaf2.jpg "Healthy" 0.99
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ArrayOrPath = Union[str, Path, np.ndarray]

# Same threshold app.py uses to flag a low-confidence call.
CONFIDENCE_CUTOFF = 0.70


def _load(img: ArrayOrPath) -> Image.Image:
    if isinstance(img, np.ndarray):
        return Image.fromarray(img.astype(np.uint8))
    return Image.open(img).convert("RGB")


def _font(size: int, path: Optional[str] = None) -> ImageFont.ImageFont:
    if path:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _confidence_colour(conf: float) -> Tuple[int, int, int]:
    if conf < CONFIDENCE_CUTOFF:
        return (235, 150, 40)   # amber: "not sure"
    if conf < 0.90:
        return (235, 200, 40)   # yellow-green: confident
    return (90, 200, 110)       # green: very confident


def make_diagnosis_card(
    photo: ArrayOrPath,
    disease_en: str,
    confidence: float,
    disease_ar: Optional[str] = None,
    note: Optional[str] = None,
    out_path: Optional[ArrayOrPath] = None,
    size: int = 900,
    arabic_font_path: Optional[str] = None,
) -> Image.Image:
    """
    Build one shareable, bilingual diagnosis card.

    PIL's built-in default font has no Arabic glyphs, so `disease_ar` only
    renders correctly if `arabic_font_path` points at an Arabic-capable TTF
    (e.g. Noto Naskh Arabic). Without it, Arabic text is skipped.
    """
    leaf = ImageOps.fit(_load(photo), (size, int(size * 0.68)), method=Image.LANCZOS)
    colour = _confidence_colour(confidence)

    card = Image.new("RGB", (size, size), (20, 24, 20))
    card.paste(leaf, (0, 0))
    draw = ImageDraw.Draw(card)

    y0 = leaf.height
    draw.rectangle([0, y0, size, y0 + 6], fill=colour)

    pad = int(size * 0.05)
    y = y0 + int(size * 0.05)
    draw.text((pad, y), disease_en, font=_font(int(size * 0.06)), fill=(245, 245, 245))
    y += int(size * 0.075)
    if disease_ar and arabic_font_path:
        draw.text((pad, y), disease_ar, font=_font(int(size * 0.05), arabic_font_path), fill=(220, 220, 220))
        y += int(size * 0.07)

    label = "sure" if confidence >= CONFIDENCE_CUTOFF else "not sure"
    draw.text(
        (pad, y),
        f"Confidence: {confidence * 100:.0f}%  ({label})",
        font=_font(int(size * 0.035)),
        fill=colour,
    )
    y += int(size * 0.06)

    bar_w = size - 2 * pad
    draw.rectangle([pad, y, pad + bar_w, y + int(size * 0.02)], outline=(90, 90, 90))
    draw.rectangle([pad, y, pad + int(bar_w * confidence), y + int(size * 0.02)], fill=colour)
    y += int(size * 0.05)

    if note:
        draw.text((pad, y), note, font=_font(int(size * 0.028)), fill=(170, 170, 170))

    if out_path is not None:
        card.save(out_path)
    return card


def make_field_report(
    entries: List[Tuple[ArrayOrPath, str, float]],
    out_path: Optional[ArrayOrPath] = None,
    cols: int = 3,
    tile: int = 320,
) -> Image.Image:
    """
    Build a contact-sheet of (photo, disease, confidence) entries from one
    field walk, so a scouting pass produces a single shareable summary.
    """
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)

    for i, (photo, disease, conf) in enumerate(entries):
        r, c = divmod(i, cols)
        x0, y0 = c * tile, r * tile
        img_h = int(tile * 0.72)
        thumb = ImageOps.fit(_load(photo), (tile, img_h), method=Image.LANCZOS)
        sheet.paste(thumb, (x0, y0))
        colour = _confidence_colour(conf)
        draw.rectangle([x0, y0 + img_h, x0 + tile, y0 + img_h + 4], fill=colour)
        draw.text((x0 + 8, y0 + img_h + 8), disease, font=_font(16), fill=(240, 240, 240))
        draw.text(
            (x0 + 8, y0 + img_h + 28),
            f"{conf * 100:.0f}%",
            font=_font(14),
            fill=colour,
        )

    if out_path is not None:
        sheet.save(out_path)
    return sheet


def _main() -> None:
    p = argparse.ArgumentParser(description="Farmer-facing diagnosis outputs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("card")
    c.add_argument("--photo", required=True)
    c.add_argument("--disease", required=True)
    c.add_argument("--disease-ar", default=None)
    c.add_argument("--confidence", type=float, required=True)
    c.add_argument("--note", default=None)
    c.add_argument("--out", required=True)

    f = sub.add_parser("field-report")
    f.add_argument("--out", required=True)
    f.add_argument(
        "--entry", nargs=3, action="append", metavar=("PHOTO", "DISEASE", "CONFIDENCE"), required=True
    )

    args = p.parse_args()
    if args.cmd == "card":
        make_diagnosis_card(
            args.photo, args.disease, args.confidence,
            disease_ar=args.disease_ar, note=args.note, out_path=args.out,
        )
        print(f"Saved -> {args.out}")
    else:
        entries = [(photo, disease, float(conf)) for photo, disease, conf in args.entry]
        make_field_report(entries, out_path=args.out)
        print(f"Saved -> {args.out}")


if __name__ == "__main__":
    _main()
