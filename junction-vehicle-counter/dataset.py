"""UA-DETRAC access: frames, ground-truth boxes with ids and classes."""
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from traffic.counter import crosses


def frames(root, seq, limit=None):
    files = sorted((Path(root) / "images" / seq).glob("*.jpg"))[:limit]
    for f in files:
        yield int(f.stem[-5:]), cv2.imread(str(f))


def annotations(root, seq):
    """{frame: [(id, class, x0, y0, x1, y1)]}, ignored regions."""
    r = ET.parse(Path(root) / "xml" / f"{seq}.xml").getroot()
    box = lambda b: [float(b.get(k)) for k in ("left", "top", "width", "height")]
    ign = [box(b) for b in r.find("ignored_region").iter("box")] if r.find("ignored_region") is not None else []
    out = {}
    for f in r.findall("frame"):
        rows = []
        for t in f.iter("target"):
            x, y, w, h = box(t.find("box"))
            rows.append((int(t.get("id")), t.find("attribute").get("vehicle_type"), x, y, x + w, y + h))
        out[int(f.get("num"))] = rows
    return out, ign


def ignore_mask(ign, shape):
    m = np.zeros(shape[:2], np.uint8)
    for x, y, w, h in ign:
        m[int(y):int(y + h), int(x):int(x + w)] = 255
    return m


def true_crossings(ann, lines, shape, last):
    """Ground truth derived from the annotated tracks with the same crossing rule."""
    h, w = shape[:2]
    paths, kind = {}, {}
    for f in sorted(ann):
        if f > last:
            break
        for i, c, x0, y0, x1, y1 in ann[f]:
            paths.setdefault(i, []).append((f, np.array([(x0 + x1) / 2, (y0 + y1) / 2])))
            kind[i] = c
    out = []
    for i, p in paths.items():
        for l in lines:
            a, b = np.array(l["a"]) * [w, h], np.array(l["b"]) * [w, h]
            for (f0, p0), (f1, p1) in zip(p, p[1:]):
                if crosses(p0, p1, a, b):
                    out.append({"frame": f1, "track": i, "line": l["name"], "class": kind[i]})
                    break
    return out
