import cv2
import numpy as np

from lanes import DepartureWarning, LaneConfig, LaneDetector, LaneTracker, Line

CFG = LaneConfig.load("configs/udacity.json")


def road(shift=0):
    """Synthetic road: gray asphalt with two white lines through the vanishing point."""
    h, w = 540, 960
    img = np.full((h, w, 3), 90, np.uint8)
    vp = (CFG.vp_x * w, CFG.vp_y * h)
    for xb in (130 + shift, 850 + shift):
        pts = np.array([[vp[0], vp[1]], [xb - 10, h], [xb + 10, h]], np.int32)
        cv2.fillPoly(img, [pts], (235, 235, 235))
    return img


def test_finds_both_lines():
    img = road()
    f = LaneDetector(CFG).detect(img)
    assert abs(f.left.x(540) - 130) < 12 and abs(f.right.x(540) - 850) < 12


def test_empty_road_gives_no_lines():
    f = LaneDetector(CFG).detect(np.full((540, 960, 3), 90, np.uint8))
    assert f.left is None and f.right is None


def test_warning_direction():
    w = DepartureWarning()
    assert w.update(Line(0, 130), Line(0, 850), (540, 960)).status == "OK"
    # lane centre moves left in the image -> the car is to the right of it
    assert w.update(Line(0, -20), Line(0, 700), (540, 960)).status == "DRIFT RIGHT"
    assert w.update(Line(0, 290), Line(0, 1010), (540, 960)).status == "DRIFT LEFT"


def test_tracker_ignores_one_bad_frame():
    t, det = LaneTracker(), LaneDetector(CFG)
    good = det.detect(road())
    for _ in range(5):
        left, _ = t.update(good, (540, 960), CFG)
    before = left.x(540)
    bad = det.detect(road())
    bad.left = Line(0, 400, 100)
    left, _ = t.update(bad, (540, 960), CFG)
    assert left.x(540) == before
