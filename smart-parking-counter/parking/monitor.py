"""Frame in, bay states out."""
import numpy as np

from .features import EmptyReference, bay_features, hog_features, prepare
from .smoothing import Smoother


MIN_BRIGHTNESS = 20      # mean gray level; below this the camera cannot see the bays


class Monitor:
    def __init__(self, bays, classifier, smooth=True):
        self.bays, self.classifier = bays, classifier
        self.reference = EmptyReference()
        self.smoother = Smoother() if smooth else None
        self.last, self.too_dark = None, False

    def update(self, frame):
        """Return (occupied flags, probabilities), one entry per bay.

        Frames that are too dark to read repeat the last known state and set
        `too_dark`, instead of reporting a number that looks real."""
        self.too_dark = bool(np.mean(frame) < MIN_BRIGHTNESS)
        if self.too_dark and self.last is not None:
            return self.last
        maps = prepare(frame)
        rows = []
        for b in self.bays:
            box = b.scaled(frame.shape[1])
            f = bay_features(maps, box)
            rows.append(np.concatenate([f, self.reference.update(b.id, f), hog_features(maps, box)]))
        p = self.classifier.proba(np.array(rows))
        self.last = (self.smoother.update(p) if self.smoother else p > 0.5), p
        return self.last
