"""Lane-departure warning from the lateral offset between car and lane centre."""
from dataclasses import dataclass


@dataclass
class Offset:
    metres: float        # positive = car is right of the lane centre
    status: str          # "OK", "DRIFT LEFT" or "DRIFT RIGHT"


class DepartureWarning:
    def __init__(self, lane_width_m=3.7, warn_at=0.55, clear_at=0.45, camera_centre=0.5):
        # separate on/off thresholds stop the warning from flickering
        self.lane_width_m, self.warn_at, self.clear_at = lane_width_m, warn_at, clear_at
        self.camera_centre = camera_centre
        self.active = False

    def update(self, left, right, shape, y_frac=1.0):
        if left is None or right is None:
            self.active = False
            return None
        h, w = shape[:2]
        y = y_frac * h
        xl, xr = float(left.x(y)), float(right.x(y))
        if xr - xl < 0.1 * w:
            return None
        metres = (self.camera_centre * w - (xl + xr) / 2) * self.lane_width_m / (xr - xl)
        self.active = abs(metres) > (self.clear_at if self.active else self.warn_at)
        status = "OK" if not self.active else ("DRIFT RIGHT" if metres > 0 else "DRIFT LEFT")
        return Offset(metres, status)
