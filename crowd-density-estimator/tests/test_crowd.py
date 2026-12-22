import cv2
import numpy as np
import pytest

from crowd import Ground, GrowthAlarm, density, level_map, load, overall
from crowd.classical import block_counts, block_features
from crowd.model import splat


def scene(camera=6.0, focal=800.0, horizon=50.0):
    """Exact projection of a person standing at depth z: (head row, feet row)."""
    return lambda z: (horizon + focal * (camera - 1.7) / z, horizon + focal * camera / z)


def test_two_people_give_horizon_and_camera_height():
    person = scene()
    g = Ground([person(40), person(12)], 800, focal=800)
    assert g.horizon == pytest.approx(50) and g.camera == pytest.approx(6)
    assert g.feet(person(25)[0]) == pytest.approx(person(25)[1])


def test_uniform_crowd_has_the_right_density():
    """3 people per square metre on the ground must come out as 3 everywhere."""
    rng, person = np.random.default_rng(0), scene()
    z, x = rng.uniform(8, 40, 3 * 32 * 60), rng.uniform(-30, 30, 3 * 32 * 60)
    y = person(z)[0]
    pts = np.c_[400 + 800 * x / z, y]
    pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < 800)]
    g = Ground([person(40), person(12)], 800, focal=800)
    m = g.per_square_metre(splat(pts.astype(np.float32), 75, 100))
    rows = [int(person(d)[0] // 8) for d in (12, 18, 25, 32)]
    assert np.allclose([m[r, 20:80].mean() for r in rows], 3, atol=0.45)


def test_wrong_calibration_is_refused():
    with pytest.raises(ValueError):
        Ground([(100, 150), (200, 220)], 800)           # the nearer person cannot be smaller


def test_splat_keeps_the_count():
    pts = np.random.default_rng(1).uniform(0, 400, (57, 2)).astype(np.float32)
    assert splat(pts, 50, 50).sum() == pytest.approx(57, rel=1e-3)
    assert splat(np.zeros((0, 2)), 5, 5).sum() == 0


def test_block_counts_cover_everyone():
    f, grid = block_features(np.zeros((300, 500, 3), np.uint8))
    assert f.shape == (grid[0] * grid[1], 9)
    assert block_counts(np.array([[499.0, 299.0], [0, 0]]), grid).sum() == 2


def test_levels():
    m, d = np.array([[0.5, 2.5, 5.0]]), np.array([[50.0, 30.0, 20.0]])
    assert level_map(m).tolist() == [[0, 1, 2]]
    assert overall(m, d) == 2 and overall(m, np.array([[95.0, 5.0, 0.0]])) == 0


def test_growth_alarm():
    steady, rising = GrowthAlarm(), GrowthAlarm()
    noise = np.random.default_rng(2).normal(0, 4, 120)
    assert not any(steady.update(t, 200 + n)[1] for t, n in enumerate(noise))
    assert any(rising.update(t, 200 + 2 * t + n)[1] for t, n in enumerate(noise))


def test_sample_photo_count():
    net = load("models/density.pt")
    empty = density(net, np.full((240, 320, 3), 150, np.uint8)).sum()
    full = density(net, cv2.imread("samples/crowd_1.jpg")).sum()
    assert empty < 10 and full > 100
