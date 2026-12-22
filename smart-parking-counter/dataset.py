"""CNRPark-EXT access: frames, bay boxes and labels, with a feature cache."""
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from parking import EmptyReference, bay_features, hog_features, load_bays, prepare

# Cameras 1-9 look at the same car park from different places. Half are used for
# fitting; the others are never touched until the final evaluation.
TRAIN_CAMERAS = (1, 3, 5, 7)
TEST_CAMERAS = (2, 4, 6, 8, 9)
WEATHER = {"S": "SUNNY", "O": "OVERCAST", "R": "RAINY"}


def load_labels(root):
    """{(camera, 'YYYY-MM-DD_HHMM'): (weather, {slot: occupied})}"""
    out = defaultdict(lambda: [None, {}])
    with open(Path(root) / "CNRPark+EXT.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["camera"].isdigit():
                continue            # cameras A and B belong to the older, separate subset
            item = out[int(r["camera"]), stamp(r)]
            item[0] = WEATHER[r["weather"]]
            item[1][r["slot_id"]] = int(r["occupancy"])
    return out


def stamp(r):
    """Timestamp as used in the file names of the full frames."""
    d = r["datetime"]
    if "_" in d:
        day, t = d.split("_")
        day = day.replace("-", "")
        return f"{day[:4]}-{day[4:6]}-{day[6:8]}_{t.replace('.', '').replace(':', '')[:4]}"
    return d


def frame_path(root, weather, camera, when):
    return Path(root) / "FULL_IMAGE_1000x750" / weather / when[:10] / f"camera{camera}" / f"{when}.jpg"


def collect(root, cameras):
    """Features of every labelled bay: X (readable + relative), hog, y, camera, weather, when, slot.
    Cached in the data folder because reading 4,000 frames takes a few minutes."""
    name = Path(root) / f"features_{''.join(map(str, cameras))}"
    if name.with_suffix(".npz").exists():
        return {**np.load(name.with_suffix(".npz")), "hog": np.load(name.with_suffix(".npy"))}
    labels = load_labels(root)
    rows, hogs = defaultdict(list), []
    for cam in cameras:
        bays = {b.id: b for b in load_bays(Path(root) / f"camera{cam}.csv")}
        ref = EmptyReference()
        for (c, when), (weather, slots) in sorted(labels.items(), key=lambda kv: kv[0]):
            img = cv2.imread(str(frame_path(root, weather, cam, when))) if c == cam else None
            if img is None:
                continue
            maps = prepare(img)
            for slot, occ in slots.items():
                if slot not in bays:
                    continue
                box = bays[slot].scaled(img.shape[1])
                f = bay_features(maps, box)
                hogs.append(hog_features(maps, box).astype(np.float16))
                for k, v in (("X", np.r_[f, ref.update(slot, f)]), ("y", occ), ("camera", cam),
                             ("weather", weather), ("when", when), ("slot", slot)):
                    rows[k].append(v)
        print(f"camera {cam}: {len(rows['y'])} bays so far")
    data = {k: np.array(v) for k, v in rows.items()}
    np.savez_compressed(name.with_suffix(".npz"), **data)
    np.save(name.with_suffix(".npy"), np.array(hogs))
    return {**data, "hog": np.array(hogs)}
