"""Safe / caution / overcrowded, and an alarm for a crowd that grows too fast."""
from collections import deque

import numpy as np

LEVELS = ["safe", "caution", "overcrowded"]
LIMITS = (2.0, 4.0)         # people per square metre


def level_map(per_m2, limits=LIMITS):
    """0, 1 or 2 for every cell."""
    return np.digitize(per_m2, limits)


def overall(per_m2, density, limits=LIMITS, share=0.1):
    """The worst level that at least `share` of the people stand in."""
    total = density.sum()
    if total < 1:
        return 0
    for k in (2, 1):
        if density[per_m2 >= limits[k - 1]].sum() >= share * total:
            return k
    return 0


class GrowthAlarm:
    """Watches the trend of the count. A crowd that fills quickly is a warning even while the
    density is still safe, and it leaves time to close a gate."""

    def __init__(self, window=60.0, limit=0.25, minimum=10):
        """window: seconds. limit: growth per window that raises the alarm (0.25 = 25%)."""
        self.window, self.limit, self.minimum = window, limit, minimum
        self.samples = deque()

    def update(self, t, count):
        """Returns (growth per window as a fraction, alarm)."""
        self.samples.append((t, count))
        while t - self.samples[0][0] > self.window:
            self.samples.popleft()
        if t - self.samples[0][0] < 0.6 * self.window or len(self.samples) < 5:
            return 0.0, False
        ts, c = np.array(self.samples).T
        slope, level = np.polyfit(ts - t, c, 1)         # level = fitted count now
        start = max(level - slope * self.window, 1.0)
        growth = slope * self.window / start
        return float(growth), bool(growth > self.limit and slope * self.window > self.minimum)
