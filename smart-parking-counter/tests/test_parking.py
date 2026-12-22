import cv2
import numpy as np

from parking import Bay, BayClassifier, EmptyReference, Monitor, Smoother, load_bays, save_bays

MODEL = BayClassifier.load("models/bays.npz")
BAYS = load_bays("samples/camera8.csv")


def run(name):
    return Monitor(BAYS, MODEL).update(cv2.imread(f"samples/camera8_day/2015-11-20_{name}.jpg"))[0].sum()


def test_empty_and_full_car_park():
    assert run("0709") <= 6
    assert run("1214") >= 48


def test_bay_file_round_trip(tmp_path):
    save_bays(tmp_path / "b.csv", BAYS)
    assert load_bays(tmp_path / "b.csv") == BAYS


def test_bay_outside_the_frame_does_not_crash():
    m = Monitor([Bay("x", -500, -500, 50, 50)], MODEL)
    assert len(m.update(np.zeros((750, 1000, 3), np.uint8))[0]) == 1


def test_smoother_needs_confidence_to_switch():
    s = Smoother()
    assert s.update([0.9])[0]
    assert s.update([0.45])[0]          # unsure: keep
    assert not s.update([0.1])[0]


def test_empty_reference_learns_the_empty_bay():
    r = EmptyReference()
    for _ in range(5):
        r.update("a", np.array([1.0]))
    assert r.update("a", np.array([3.0]))[0] > 1.9


def test_dark_frame_keeps_state():
    m = Monitor(BAYS, MODEL)
    a = m.update(cv2.imread("samples/camera8_day/2015-11-20_1214.jpg"))[0]
    b = m.update(np.zeros((750, 1000, 3), np.uint8))[0]
    assert m.too_dark and (a == b).all()
