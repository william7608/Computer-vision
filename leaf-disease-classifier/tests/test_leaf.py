import cv2
import numpy as np
import pytest

from leaf import CLASSES, TITLES, diagnose, grad_cam, load, predict, resize
from leaf.classical import describe, lbp_histogram
from leaf.data import PLANTDOC, leaf_id

NET = load("models/field.pt")


@pytest.mark.parametrize("name,title", [("bacterial_spot", "Bacterial spot"), ("late_blight", "Late blight"), ("healthy", "Healthy")])
def test_sample_photos(name, title):
    scores, _, _, text = diagnose(NET, cv2.imread(f"samples/{name}.jpg"))
    assert next(iter(scores)) == title and title in text
    assert abs(sum(scores.values()) - 1) < 1e-4


def test_grey_image_is_reported_as_unsure():
    _, _, _, text = diagnose(NET, np.full((300, 400, 3), 128, np.uint8))
    assert text.startswith("Not sure")


def test_resize_keeps_the_centre_square():
    img = np.zeros((100, 300, 3), np.uint8)
    img[:, 100:200] = 255
    assert resize(img).min() == 255


def test_heat_map_has_the_size_of_the_input():
    rgb = resize(cv2.imread("samples/healthy.jpg"))
    cam, k = grad_cam(NET, rgb)
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1.0001
    assert k == predict(NET, rgb).argmax()


def test_texture_descriptor_ignores_brightness():
    g = np.random.default_rng(0).integers(0, 200, (64, 64)).astype(np.uint8)
    assert np.allclose(lbp_histogram(g), lbp_histogram(g + 40))
    assert describe(np.dstack([g] * 3)).shape == (158,)


def test_photos_of_one_leaf_share_an_id(tmp_path):
    folder = tmp_path / CLASSES[0]
    m = {"gcrec_1": [f"{CLASSES[0]}:::7"], "gcrec_2": [f"{CLASSES[0]}:::7"]}
    assert leaf_id(folder / "aa___GCREC_1.JPG", m) == leaf_id(folder / "bb___GCREC_2.JPG", m)


def test_labels_are_complete():
    assert len(CLASSES) == len(TITLES) == 10 and TITLES[PLANTDOC["Tomato leaf"]] == "Healthy"
