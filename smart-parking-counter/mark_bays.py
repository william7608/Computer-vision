"""Mark the bays of a new camera once: drag a box on every bay, press ENTER after
each one and ESC when finished.

    python mark_bays.py --frame my_camera.jpg --out my_camera.csv
"""
import argparse

import cv2

from parking import Bay, save_bays
from parking.bays import REF_W


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    img = cv2.imread(args.frame)
    if img is None:
        raise SystemExit(f"cannot read {args.frame}")
    boxes = cv2.selectROIs("bays: ENTER = next, ESC = done", img, showCrosshair=False)
    cv2.destroyAllWindows()
    s = REF_W / img.shape[1]
    save_bays(args.out, [Bay(str(i + 1), *[int(round(v * s)) for v in b]) for i, b in enumerate(boxes)])
    print(f"wrote {len(boxes)} bays to {args.out}")


if __name__ == "__main__":
    main()
