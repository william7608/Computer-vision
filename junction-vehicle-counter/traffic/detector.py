"""Moving-vehicle detector: MOG2 background subtraction plus morphology."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectorConfig:
    history: int = 300              # frames the background model remembers
    var_threshold: float = 28.0     # squared Mahalanobis distance that counts as foreground
    shadow_tau: float = 0.45        # a pixel this much darker than the road is shadow, not car
    open_size: int = 3              # removes specks
    close_size: int = 10            # joins windscreen, bonnet and roof into one blob (px at 960 wide)
    near_area: float = 1800.0       # smallest vehicle at the bottom of the image, px at 960x540
    far_area: float = 90.0          # smallest vehicle at y = horizon
    horizon: float = 0.1            # fraction of the height
    learning_rate: float = -1       # -1 = 1/history


class MotionDetector:
    def __init__(self, cfg=None, ignore=None):
        self.cfg = cfg or DetectorConfig()
        c = self.cfg
        self.bg = cv2.createBackgroundSubtractorMOG2(c.history, c.var_threshold, detectShadows=True)
        self.bg.setShadowThreshold(c.shadow_tau)
        self.ignore = ignore        # mask of areas without countable traffic, or None
        self.mask = None

    def min_area(self, y_bottom, h):
        """Vehicles shrink towards the horizon; the smallest accepted area follows."""
        c = self.cfg
        t = np.clip((y_bottom / h - c.horizon) / (1 - c.horizon), 0, 1)
        return c.far_area + (c.near_area - c.far_area) * t ** 2

    def __call__(self, frame):
        """Boxes (x0, y0, x1, y1) of moving blobs."""
        c = self.cfg
        h, w = frame.shape[:2]
        s = w / 960
        fg = self.bg.apply(cv2.GaussianBlur(frame, (5, 5), 0), learningRate=c.learning_rate)
        fg = np.where(fg == 255, 255, 0).astype(np.uint8)       # 127 marks shadow
        if self.ignore is not None:
            fg[self.ignore > 0] = 0
        ell = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(k * s)) | 1,) * 2)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, ell(c.open_size))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, ell(c.close_size))
        self.mask = fg
        boxes = []
        for cnt in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, bw, bh = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if area < self.min_area(y + bh, h) * s * s or area < 0.3 * bw * bh or max(bw, bh) > 6 * min(bw, bh):
                continue
            boxes.append((x, y, x + bw, y + bh))
        return boxes
