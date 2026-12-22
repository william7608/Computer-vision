"""Write the printable answer sheet (PNG + PDF, A4 at 300 dpi)."""
import argparse
from pathlib import Path

import cv2
from PIL import Image

from omr.template import render_template


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="template", help="output folder")
    ap.add_argument("--title", default="CSE381 Computer Vision - Quiz Answer Sheet")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img = render_template(scale=2.48, title=args.title)          # 2480 x 3507 = A4 @ 300 dpi
    cv2.imwrite(str(out / "answer_sheet.png"), img)
    Image.fromarray(img).save(out / "answer_sheet.pdf", resolution=300.0)
    print(f"wrote {out / 'answer_sheet.png'} and {out / 'answer_sheet.pdf'} ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
