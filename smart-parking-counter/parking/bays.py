"""Bay regions: marked once per camera, then reused for every frame."""
import csv
from dataclasses import dataclass

REF_W = 2592        # the CSV coordinates refer to a 2592x1944 frame


@dataclass
class Bay:
    id: str
    x: int
    y: int
    w: int
    h: int

    def scaled(self, frame_width):
        s = frame_width / REF_W
        return [int(round(v * s)) for v in (self.x, self.y, self.w, self.h)]


def load_bays(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [Bay(r["SlotId"].strip(), *[int(float(r[k])) for k in "XYWH"]) for r in csv.DictReader(f)]


def save_bays(path, bays):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["SlotId", "X", "Y", "W", "H"])
        w.writerows([b.id, b.x, b.y, b.w, b.h] for b in bays)
