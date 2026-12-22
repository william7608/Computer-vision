"""Temporal smoothing: exponential moving average with a jump gate and a short memory."""
from .detector import Line


class LaneTracker:
    def __init__(self, alpha=0.35, max_jump=0.06, hold=12):
        self.alpha = alpha          # weight of the newest measurement
        self.max_jump = max_jump    # fraction of image width a line may move per frame
        self.hold = hold            # frames to keep a line alive without a measurement
        self.state = {"left": None, "right": None}
        self.missed = {"left": 0, "right": 0}
        self.rejected = {"left": 0, "right": 0}

    def _update(self, side, new, y0, y1, width):
        old = self.state[side]
        if new is not None and old is not None:
            jump = max(abs(new.x(y0) - old.x(y0)), abs(new.x(y1) - old.x(y1)))
            if jump > self.max_jump * width:
                # One odd frame is noise; a persistent change (lane change) is real.
                self.rejected[side] += 1
                if self.rejected[side] < 5:
                    new = None
                else:
                    old = None
            else:
                self.rejected[side] = 0
        if new is None:
            self.missed[side] += 1
            if self.missed[side] > self.hold:
                self.state[side] = None
            return
        self.missed[side] = 0
        if old is None:
            self.rejected[side] = 0
            self.state[side] = new
        else:
            a = self.alpha
            self.state[side] = Line(a * new.a + (1 - a) * old.a, a * new.b + (1 - a) * old.b, new.support)

    def update(self, frame, shape, cfg):
        h, w = shape[:2]
        y0, y1 = cfg.roi_top * h, cfg.roi_bottom * h
        self._update("left", frame.left, y0, y1, w)
        self._update("right", frame.right, y0, y1, w)
        return self.state["left"], self.state["right"]
