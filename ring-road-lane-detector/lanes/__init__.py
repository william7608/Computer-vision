"""Classical lane detection: Canny + ROI + Hough + temporal smoothing."""
from .detector import LaneConfig, LaneDetector, Line
from .tracker import LaneTracker
from .departure import DepartureWarning
