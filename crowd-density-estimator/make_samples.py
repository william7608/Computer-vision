"""Cut the 80-frame clip in samples/mall.mp4 from the Mall video (one frame in four).

    python make_samples.py --data data
"""
import argparse

import cv2

from crowd.data import mall


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    out = None
    for i, img, _ in mall(ap.parse_args().data):
        if 200 <= i < 520 and i % 4 == 0:
            out = out or cv2.VideoWriter("samples/mall.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 1, (640, 480))
            out.write(img)
        elif i >= 520:
            break
    out.release()


if __name__ == "__main__":
    main()
