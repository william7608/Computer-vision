"""Counting lines: a vehicle is counted once, when the path of its centre crosses."""
from collections import Counter

import numpy as np


def side(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crosses(p, q, a, b):
    """Direction (+1 / -1) if the step p -> q crosses the segment a-b, else 0."""
    s1, s2 = side(p, a, b), side(q, a, b)
    if (s1 > 0) == (s2 > 0):
        return 0
    if (side(a, p, q) > 0) == (side(b, p, q) > 0):
        return 0
    return 1 if s2 > 0 else -1


def overlap(a, b):
    """Intersection divided by the smaller box: near 1 when one sits inside the other."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return max(w, 0) * max(h, 0) / (small + 1e-9)


class LineCounter:
    """lines: [{"name": ..., "a": [x, y], "b": [x, y]}] in fractions of the frame."""

    def __init__(self, lines, shape, accept=None):
        h, w = shape[:2]
        self.lines = [(l["name"], np.array(l["a"]) * [w, h], np.array(l["b"]) * [w, h]) for l in lines]
        self.accept = accept                # classifier.is_vehicle; None = count every moving blob
        self.total = Counter()
        self.events = []

    def update(self, frame_no, tracks):
        new = []
        for t in tracks:
            if not t.confirmed or len(t.path) < 2:
                continue
            for name, a, b in self.lines:
                # on confirmation, also check the steps made before it
                steps = range(1, len(t.path)) if t.hits == 4 else [len(t.path) - 1]
                for k in steps:
                    d = crosses(t.path[k - 1], t.path[k], a, b)
                    if d and name not in t.counted:
                        t.counted.add(name)
                        # a second blob on a vehicle that has just been counted is not a new one
                        twin = any(o is not t and name in o.real and overlap(o.box, t.box) > 0.5 for o in tracks)
                        if self.accept and (twin or not self.accept(t)):
                            continue
                        t.real.add(name)
                        self.total[name] += 1
                        new.append({"frame": frame_no, "track": t, "line": name, "direction": d})
        self.events += new
        return new
