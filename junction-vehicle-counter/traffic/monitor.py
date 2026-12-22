"""Everything together: frame in, counted vehicles out."""
from collections import Counter

from .classifier import CLASSES, VehicleClassifier, classify_tracks, is_vehicle, label
from .counter import LineCounter
from .detector import MotionDetector
from .tracker import Tracker


class JunctionMonitor:
    def __init__(self, lines, shape, ignore=None, config=None, classifier="models/vehicle_type.onnx"):
        """classifier: path, ready VehicleClassifier, or None to count every moving blob."""
        self.detector = MotionDetector(config, ignore)
        self.tracker = Tracker()
        self.classifier = VehicleClassifier(classifier) if isinstance(classifier, str) else classifier
        self.counter = LineCounter(lines, shape, is_vehicle if self.classifier else None)
        self.tracks = []

    def update(self, frame_no, frame):
        """Returns the vehicles counted in this frame."""
        self.tracks = self.tracker.update(self.detector(frame))
        if self.classifier:
            classify_tracks(self.tracks, frame, self.classifier)
        return self.counter.update(frame_no, self.tracks)

    def tally(self):
        """{line: Counter of types}. Types can still improve while a vehicle is in view."""
        out = {name: Counter() for name, _, _ in self.counter.lines}
        for e in self.counter.events:
            out[e["line"]][label(e["track"]) or "unknown"] += 1
        return out
