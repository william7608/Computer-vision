"""Temporal smoothing with hysteresis."""
import numpy as np


class Smoother:
    """A confident frame switches a bay at once. An unsure one (probability near
    0.5) keeps the previous state, so a passing pedestrian or a headlight
    reflection does not toggle the counter."""

    def __init__(self, low=0.3, high=0.7):
        self.low, self.high = low, high
        self.state = None

    def update(self, p):
        p = np.asarray(p)
        if self.state is None:
            self.state = p > 0.5
        else:
            self.state = np.where(p > self.high, True, np.where(p < self.low, False, self.state))
        return self.state.copy()
