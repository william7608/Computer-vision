"""Build docs/demo.gif: the pipeline stage by stage next to the phone's JPEG."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from isp import STAGES, Settings, load, run

W, H, BAR = 460, 345, 44


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", default=["samples/iphonexs.json", "samples/pixel4a.json"])
    ap.add_argument("--out", default="docs")
    args = ap.parse_args()
    frames, times, strips = [], [], []
    for path in args.inputs:
        raw = load(path)
        images, _ = run(raw, Settings(brighten=True))
        fit = lambda im: cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        right = fit(raw.phone_jpeg[..., ::-1])
        strips.append(np.hstack([cv2.resize(i, (240, 180), interpolation=cv2.INTER_AREA) for i in images]
                                + [cv2.resize(raw.phone_jpeg[..., ::-1], (240, 180), interpolation=cv2.INTER_AREA)]))
        for k, im in enumerate(images):
            c = np.full((H + BAR, 2 * W + 8, 3), 28, np.uint8)
            c[BAR:, :W], c[BAR:, W + 8:] = fit(im), right
            for x, t in ((12, f"{k}  {STAGES[k][0]}"), (W + 20, "phone JPEG")):
                cv2.putText(c, t, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            frames.append(c)
            times.append(3000 if k == len(images) - 1 else 1300)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    pil = [Image.fromarray(f).quantize(colors=200, dither=Image.Dither.NONE) for f in frames]
    pil[0].save(out / "demo.gif", save_all=True, append_images=pil[1:], duration=times, loop=0)
    cv2.imwrite(str(out / "stages.jpg"), np.vstack(strips)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {out / 'demo.gif'} ({(out / 'demo.gif').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
