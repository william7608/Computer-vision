import cv2
import numpy as np
import pytest

from pano import stitch
from pano.homography import project, ransac
from pano.stitcher import StitchError
from stitch import load

H_TRUE = np.array([[1.05, 0.04, 120], [-0.03, 0.98, 15], [1e-4, -2e-5, 1]])


def test_ransac_recovers_h_with_60_percent_outliers():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 800, (300, 2))
    dst = project(H_TRUE, src) + rng.normal(0, 0.3, (300, 2))
    dst[:180] = rng.uniform(0, 900, (180, 2))
    H, ok = ransac(src, dst)
    assert ok[180:].mean() > 0.97 and ok[:180].mean() < 0.05
    assert np.abs(project(H, src) - project(H_TRUE, src)).max() < 1


def test_giza_set_is_ordered_and_accurate():
    import json
    files, photos = load("samples/giza", 1200)
    truth = json.load(open("samples/giza/ground_truth.json"))
    info = [truth["photos"][f.name] for f in files]
    r = stitch(photos)
    assert [info[k]["position"] for k in r.order] == [0, 1, 2, 3, 4]
    K = np.array(truth["K"])
    assert abs(r.focal / K[0, 0] - 1) < 0.03


def test_unrelated_photo_is_dropped():
    _, photos = load("samples/giza", 1200)
    noise = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, photos[0].shape, np.uint8), (0, 0), 3)
    r = stitch(photos + [noise])
    assert r.dropped == [len(photos)]


def test_no_overlap_raises():
    a = np.full((300, 400, 3), 120, np.uint8)
    with pytest.raises(StitchError):
        stitch([a, a.copy()])
