import cv2
import numpy as np


def overlay(frame, bays, occupied, title=""):
    out, fill = frame.copy(), frame.copy()
    W = frame.shape[1]
    for b, o in zip(bays, occupied):
        x, y, w, h = b.scaled(W)
        colour = (60, 60, 230) if o else (80, 200, 60)
        cv2.rectangle(fill, (x, y), (x + w, y + h), colour, -1)
        cv2.rectangle(out, (x, y), (x + w, y + h), colour, 2)
    out = cv2.addWeighted(fill, 0.18, out, 0.82, 0)
    free = int(len(bays) - np.sum(occupied))
    cv2.rectangle(out, (0, 0), (W, 44), (30, 30, 30), -1)
    cv2.putText(out, f"{title}   free {free} / {len(bays)}", (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                (255, 255, 255), 2, cv2.LINE_AA)
    return out


def chart(times, counts, total, size=(1000, 300), upto=None):
    """Occupancy-rate line over the day, drawn with OpenCV. `times` are hours as floats."""
    w, h = size
    img = np.full((h, w, 3), 255, np.uint8)
    l, r, t, b = 64, w - 20, 40, h - 42
    ink, grid = (70, 70, 70), (228, 228, 228)
    t0, t1 = np.floor(min(times)), max(np.ceil(max(times)), np.floor(min(times)) + 1)
    px = lambda v: int(l + (v - t0) / (t1 - t0) * (r - l))
    py = lambda v: int(b - v * (b - t))
    for k in (0, 0.25, 0.5, 0.75, 1):
        cv2.line(img, (l, py(k)), (r, py(k)), grid, 1)
        cv2.putText(img, f"{k:.0%}", (14, py(k) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    for v in range(int(t0), int(t1) + 1):
        cv2.putText(img, f"{v}:00", (px(v) - 18, b + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1, cv2.LINE_AA)
    cv2.putText(img, "Occupancy rate over the day", (l, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1, cv2.LINE_AA)
    pts = np.array([[px(a), py(c / total)] for a, c in zip(times, counts)][:upto], np.int32)
    area = img.copy()
    cv2.fillPoly(area, [np.vstack([pts, [[pts[-1][0], b], [pts[0][0], b]]])], (235, 200, 160))
    img = cv2.addWeighted(area, 0.5, img, 0.5, 0)
    cv2.polylines(img, [pts], False, (190, 110, 30), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(map(int, p)), 4, (190, 110, 30), -1, cv2.LINE_AA)
    return img
