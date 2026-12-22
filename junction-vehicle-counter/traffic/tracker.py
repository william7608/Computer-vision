"""Constant-velocity Kalman tracks matched to detections with the Hungarian method."""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    id: int
    box: np.ndarray
    x: np.ndarray = None            # state: cx, cy, vx, vy
    P: np.ndarray = None
    hits: int = 1
    missed: int = 0
    path: list = field(default_factory=list)
    votes: list = field(default_factory=list)       # class probabilities collected on the way
    counted: set = field(default_factory=set)       # lines already crossed
    real: set = field(default_factory=set)          # lines where it was added to the total

    def __post_init__(self):
        self.x = np.r_[centre(self.box), 0, 0].astype(float)
        self.P = np.diag([20.0, 20.0, 200.0, 200.0])
        self.path.append(self.x[:2].copy())

    @property
    def confirmed(self):
        return self.hits >= 4


def centre(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], float)


F = np.eye(4) + np.diag([1, 1], 2)
H = np.eye(2, 4)
Q = np.diag([1.0, 1.0, 0.6, 0.6])
R = np.eye(2) * 12.0


def iou_matrix(A, B):
    A, B = np.asarray(A, float)[:, None], np.asarray(B, float)[None]
    wh = np.clip(np.minimum(A[..., 2:], B[..., 2:]) - np.maximum(A[..., :2], B[..., :2]), 0, None)
    inter = wh.prod(-1)
    area = lambda M: (M[..., 2:] - M[..., :2]).prod(-1)
    return inter / (area(A) + area(B) - inter + 1e-9)


class Tracker:
    def __init__(self, max_missed=12, max_cost=1.0):
        self.max_missed, self.max_cost = max_missed, max_cost
        self.tracks, self.next_id = [], 1

    def update(self, boxes):
        """Advance one frame; returns the live tracks."""
        for t in self.tracks:
            t.x = F @ t.x
            t.P = F @ t.P @ F.T + Q
            half = (t.box[2:] - t.box[:2]) / 2
            t.box = np.r_[t.x[:2] - half, t.x[:2] + half]
        used = set()
        if self.tracks and boxes:
            iou = iou_matrix([t.box for t in self.tracks], boxes)
            cost = np.zeros_like(iou)
            for i, t in enumerate(self.tracks):
                diag = np.linalg.norm(t.box[2:] - t.box[:2])
                for j, b in enumerate(boxes):
                    cost[i, j] = (1 - iou[i, j]) * 0.6 + 0.8 * np.linalg.norm(t.x[:2] - centre(b)) / (diag + 1e-9)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < self.max_cost:
                    self._correct(self.tracks[i], np.asarray(boxes[j], float))
                    used.add(j)
                    self.tracks[i].matched = True
        alive = []
        for t in self.tracks:
            if getattr(t, "matched", False):
                t.matched = False
            else:
                t.missed += 1
                t.path.append(t.x[:2].copy())
            if t.missed <= (self.max_missed if t.confirmed else 2):
                alive.append(t)
        self.tracks = alive
        for j, b in enumerate(boxes):
            if j not in used:
                self.tracks.append(Track(self.next_id, np.asarray(b, float)))
                self.next_id += 1
        return self.tracks

    @staticmethod
    def _correct(t, b):
        K = t.P @ H.T @ np.linalg.inv(H @ t.P @ H.T + R)
        t.x = t.x + K @ (centre(b) - H @ t.x)
        t.P = (np.eye(4) - K @ H) @ t.P
        size = 0.6 * (t.box[2:] - t.box[:2]) + 0.4 * (b[2:] - b[:2])
        t.box = np.r_[t.x[:2] - size / 2, t.x[:2] + size / 2]
        t.hits += 1
        t.missed = 0
        t.path.append(t.x[:2].copy())
