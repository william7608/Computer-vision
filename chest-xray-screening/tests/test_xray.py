import cv2
import numpy as np
import pytest

from evaluate import counts
from xray import load, predict, prepare, report
from xray.data import kind, patient, split_by_patient
from xray.model import SIZE

NET, THRESHOLD = load("models/densenet121.pt")


@pytest.mark.parametrize("name,flagged", [("normal_1", False), ("normal_2", False), ("bacterial_1", True), ("viral_1", True)])
def test_samples(name, flagged):
    x = prepare(cv2.imread(f"samples/{name}.jpg", cv2.IMREAD_GRAYSCALE))
    assert (predict(NET, x[None])[0] >= THRESHOLD) == flagged


def test_prepare_keeps_the_whole_image():
    g = np.full((200, 400), 100, np.uint8)
    g[:, :20], g[:, -20:] = 250, 250
    x = prepare(g)
    assert x.shape == (SIZE, SIZE) and x[SIZE // 2, 3] > 200 and x[SIZE // 2, -4] > 200


def test_report_shapes():
    p, flagged, img, heat = report(NET, THRESHOLD, np.full((300, 280), 90, np.uint8))
    assert 0 <= p <= 1 and img.shape == (SIZE, SIZE) and heat.shape == (SIZE, SIZE, 3)


def test_names():
    assert patient("person1426_bacteria_3667.jpeg") == "person1426"
    assert patient("IM-0115-0001.jpeg") == "IM-0115"
    assert kind("person3_virus_15.jpeg", 1) == "viral"


def test_no_patient_on_both_sides():
    names = [f"person{i // 3}_bacteria_{i}.jpeg" for i in range(300)] + [f"IM-{i // 2:04d}-{i % 2 + 1:04d}.jpeg" for i in range(200)]
    tr, va = split_by_patient(np.r_[np.ones(300, int), np.zeros(200, int)], names)
    assert len(tr) + len(va) == 500 and 60 < len(va) < 95
    assert not {patient(names[i]) for i in tr} & {patient(names[i]) for i in va}


def test_counts():
    y, p = np.array([1, 1, 0, 0]), np.array([True, False, True, False])
    assert counts(y, p) == (1, 1, 1, 1)
