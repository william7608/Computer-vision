"""Single-frame lane detector. Every step is a plain image operation that can be
inspected with `main.py --debug`, there is no learned component.

grayscale + blur -> Canny -> trapezoid ROI -> HoughLinesP -> left/right grouping
"""
import json
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class LaneConfig:
    """Camera-dependent settings. Coordinates are fractions of width/height."""
    roi_top: float = 0.60            # y of the trapezoid's short side (just under the horizon)
    roi_bottom: float = 1.00         # y of the long side (stop above the car bonnet)
    roi_top_left: float = 0.43
    roi_top_right: float = 0.57
    roi_bottom_left: float = 0.02
    roi_bottom_right: float = 0.98
    blur: int = 5
    canny_low: int = 80
    canny_high: int = 200
    mark_width: float = 0.022        # painted-line width at roi_bottom, fraction of image width
    stretch_pct: float = 99.0        # percentile of the marking map that becomes white
    min_contrast: float = 12.0       # gray levels; below this there is no paint to find
    hough_threshold: int = 25
    hough_min_length: int = 25
    hough_max_gap: int = 60
    min_slope: float = 0.35          # |dy/dx| below this is a shadow, bumper or stop line
    max_slope: float = 4.0
    min_support: float = 40.0        # strength-weighted segment length (px at 720p) needed to accept a side
    vp_x: float = 0.50               # vanishing point of a straight road, set once per camera
    vp_y: float = 0.58
    vp_tol: float = 0.05             # how far (fraction of width) a line may miss it: bends, pitch, yaw
    lane_width: tuple = (0.55, 1.15) # plausible ego-lane width at roi_bottom, fraction of image width
    lane_width_m: float = 3.7        # used only to turn pixels into metres

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(**json.load(f))


@dataclass
class Line:
    """x = a*y + b. Written as x(y) because lane lines are closer to vertical."""
    a: float
    b: float
    support: float = 0.0

    def x(self, y):
        return self.a * np.asarray(y, dtype=float) + self.b


@dataclass
class Frame:
    left: Line | None
    right: Line | None
    stages: dict = field(default_factory=dict)


class LaneDetector:
    def __init__(self, cfg: LaneConfig | None = None):
        self.cfg = cfg or LaneConfig()

    # ---- individual stages -------------------------------------------------
    def roi_polygon(self, shape):
        h, w = shape[:2]
        c = self.cfg
        return np.array([
            [c.roi_bottom_left * w, c.roi_bottom * h], [c.roi_top_left * w, c.roi_top * h],
            [c.roi_top_right * w, c.roi_top * h], [c.roi_bottom_right * w, c.roi_bottom * h],
        ], np.int32)

    def marking_map(self, img):
        """Response of a dark-light-dark filter whose width follows perspective.

        Paint is brighter than the road on BOTH sides and its width in pixels grows
        linearly from the horizon to the bonnet. For each row the response is
        2*I(x) - I(x-d) - I(x+d) - |I(x-d) - I(x+d)|, which is zero on a plain
        edge (shadow, car, kerb) and large on a stripe of width <= d. The max over
        gray and a yellow channel (R+G-B) keeps both paint colours.
        """
        h, w = img.shape[:2]
        c = self.cfg
        b, g, r = [x.astype(np.float32) for x in cv2.split(img)]
        chans = [0.114 * b + 0.587 * g + 0.299 * r, np.clip((r + g) / 2 - b / 2, 0, 255)]
        y_h = c.vp_y * h
        out = np.zeros((h, w), np.float32)
        rows = np.arange(h, dtype=np.float32)
        d = np.clip((rows - y_h) / max(c.roi_bottom * h - y_h, 1) * c.mark_width * w, 2, None)
        xx = np.arange(w, dtype=np.float32)[None].repeat(h, 0)
        yy = rows[:, None].repeat(w, 1)
        for ch in chans:
            ch = cv2.GaussianBlur(ch, (c.blur, c.blur), 0)
            # smooth along the driving direction: dashes survive, asphalt grain does not
            ch = cv2.blur(ch, (1, max(3, int(h * 0.012)) | 1))
            lo = cv2.remap(ch, xx - d[:, None], yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            hi = cv2.remap(ch, xx + d[:, None], yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out = np.maximum(out, 2 * ch - lo - hi - np.abs(lo - hi))
        return out

    def edges(self, img, mask):
        """Marking map -> contrast stretch inside the ROI -> Canny."""
        c = self.cfg
        resp = self.marking_map(img)
        top = max(float(np.percentile(resp[mask > 0], c.stretch_pct)), c.min_contrast)
        hat = np.clip(resp * (255.0 / top), 0, 255).astype(np.uint8)
        e = cv2.Canny(hat, c.canny_low, c.canny_high)
        return hat, cv2.bitwise_and(e, mask)

    def segments(self, edges):
        c = self.cfg
        s = edges.shape[0] / 720.0
        segs = cv2.HoughLinesP(edges, 1, np.pi / 180, max(10, int(c.hough_threshold * s)),
                               minLineLength=c.hough_min_length * s, maxLineGap=c.hough_max_gap * s)
        return np.empty((0, 4)) if segs is None else segs.reshape(-1, 4).astype(float)

    def split_sides(self, segs, shape, strength=None):
        """Slope sign gives the side. A segment must also point at the vanishing
        point, which removes guard rails of other roads, cars and pavement texture."""
        h, w = shape[:2]
        c = self.cfg
        sides = {"left": [], "right": []}
        y_ref = c.roi_bottom * h
        for x1, y1, x2, y2 in segs:
            if abs(y2 - y1) < 1e-6:
                continue
            a = (x2 - x1) / (y2 - y1)
            slope = abs(1.0 / a) if abs(a) > 1e-6 else np.inf
            if not c.min_slope <= slope <= c.max_slope:
                continue
            if abs(x1 + a * (c.vp_y * h - y1) - c.vp_x * w) > c.vp_tol * w:
                continue
            xb = x1 + a * (y_ref - y1)
            weight = np.hypot(x2 - x1, y2 - y1)
            if strength is not None:      # bright paint counts more than a faint crack
                n = max(2, int(weight // 4))
                px = np.clip(np.linspace(x1, x2, n).round().astype(int), 0, w - 1)
                py = np.clip(np.linspace(y1, y2, n).round().astype(int), 0, h - 1)
                weight *= (strength[py, px].mean() / 80.0) ** 2
            sides["left" if a < 0 else "right"].append((x1, y1, x2, y2, a, xb, weight))
        return sides

    def group(self, cands, shape):
        """Merge segments that lie on the same painted line -> list of Line, strongest first."""
        if not cands:
            return []
        h, w = shape[:2]
        s = h / 720.0
        arr = np.array(cands)
        xb, weight = arr[:, 5], arr[:, 6]
        free = np.ones(len(arr), bool)
        lines = []
        while free.any():
            idx = np.flatnonzero(free)
            near = abs(xb[idx][:, None] - xb[idx][None]) < 0.035 * w
            seed = idx[np.argmax((near * weight[idx]).sum(1))]
            member = free & (abs(xb - xb[seed]) < 0.035 * w)
            free &= ~member
            total = weight[member].sum()
            # The vanishing point joins the fit with a small weight: it stabilises
            # the slope when only one short dash is visible.
            ys = np.concatenate([arr[member, 1], arr[member, 3], [self.cfg.vp_y * h]])
            xs = np.concatenate([arr[member, 0], arr[member, 2], [self.cfg.vp_x * w]])
            wt = np.concatenate([weight[member]] * 2 + [[0.15 * total]])
            a, b = np.polyfit(ys, xs, 1, w=np.sqrt(wt + 1e-6))
            if total >= self.cfg.min_support * s:
                lines.append(Line(float(a), float(b), float(total)))
        return sorted(lines, key=lambda l: -l.support)

    def choose_pair(self, lefts, rights, shape):
        """Ego lane = best-supported left/right pair of plausible width around the camera."""
        h, w = shape[:2]
        y, lo, hi = self.cfg.roi_bottom * h, *self.cfg.lane_width
        best, pair = 0.0, (None, None)
        for l in lefts:
            for r in rights:
                width = float(r.x(y) - l.x(y)) / w
                if lo <= width <= hi and l.x(y) < 0.5 * w < r.x(y):
                    off_centre = abs((l.x(y) + r.x(y)) / 2 - w / 2) / w
                    score = np.sqrt(l.support * r.support) * np.exp(-(off_centre / 0.25) ** 2)
                    if score > best:
                        best, pair = score, (l, r)
        if pair[0] is not None:
            return pair
        # Only one side visible: keep it if it can belong to the ego lane.
        singles = [l for l in lefts if -0.35 * w < l.x(y) < 0.45 * w] + \
                  [r for r in rights if 0.55 * w < r.x(y) < 1.35 * w]
        if not singles:
            return None, None
        top = max(singles, key=lambda l: l.support)
        return (top, None) if top.a < 0 else (None, top)

    # ---- full pipeline -----------------------------------------------------
    def detect(self, img) -> Frame:
        mask = np.zeros(img.shape[:2], np.uint8)
        poly = self.roi_polygon(img.shape)
        cv2.fillPoly(mask, [poly], 255)
        hat, edges = self.edges(img, mask)
        segs = self.segments(edges)
        sides = self.split_sides(segs, img.shape, hat)
        left, right = self.choose_pair(self.group(sides["left"], img.shape),
                                       self.group(sides["right"], img.shape), img.shape)
        return Frame(left, right, {"markings": hat, "edges": edges, "segments": segs, "sides": sides, "roi": poly})
