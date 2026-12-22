import cv2
import numpy as np

from evaluate import match
from traffic import CLASSES, JunctionMonitor, Tracker, VehicleClassifier
from traffic.counter import crosses, overlap

LINE = [{"name": "road", "a": [0.5, 0.0], "b": [0.5, 1.0]}]


def drive(n=70, y=200, back=False, cars=1):
    """Bright rectangles crossing a noisy grey road from left to right."""
    rng = np.random.default_rng(0)
    for k in range(n + 30):
        img = np.full((360, 640, 3), 90, np.uint8)
        for c in range(cars):
            x = (k - 30) * 10 - 160 * c
            x = 580 - x if back else x
            if k >= 30:
                cv2.rectangle(img, (x, y), (x + 70, y + 45), (200, 210, 220), -1)
        yield k, np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def count(**kw):
    m = JunctionMonitor(LINE, (360, 640), classifier=None)
    for k, img in drive(**kw):
        m.update(k, img)
    return m


def test_each_vehicle_is_counted_once():
    assert count().counter.total["road"] == 1
    assert count(cars=2, n=90).counter.total["road"] == 2


def test_direction_is_opposite_on_the_way_back():
    a, b = count().counter.events[0], count(back=True).counter.events[0]
    assert a["direction"] == -b["direction"]


def test_empty_road_counts_nothing():
    assert not count(n=0).counter.events


def test_crossing_must_hit_the_segment():
    a, b = np.array([0, 0.0]), np.array([0, 10.0])
    assert crosses(np.array([-1, 5.0]), np.array([1, 5.0]), a, b)
    assert not crosses(np.array([-1, 20.0]), np.array([1, 20.0]), a, b)


def test_track_survives_a_short_gap():
    t = Tracker()
    for k in range(20):
        t.update([] if 8 <= k < 12 else [(10 * k, 50, 10 * k + 40, 80)])
    assert len([x for x in t.tracks if x.confirmed]) == 1 and t.next_id == 2


def test_overlap_is_one_for_a_nested_box():
    assert overlap((0, 0, 100, 100), (20, 20, 40, 40)) > 0.999
    assert overlap((0, 0, 10, 10), (20, 20, 30, 30)) == 0


def test_classifier_rejects_plain_road():
    p = VehicleClassifier()([np.full((96, 96, 3), 110, np.uint8)])[0]
    assert abs(p.sum() - 1) < 1e-4 and CLASSES[p.argmax()] == "road"


def test_match_needs_the_same_line_and_time():
    true = [{"line": "a", "frame": 100}]
    assert match([{"line": "a", "frame": 110}], true) == [(0, 0)]
    assert not match([{"line": "b", "frame": 100}], true)
    assert not match([{"line": "a", "frame": 200}], true)
