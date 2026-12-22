import cv2
import numpy as np
import pytest

from isp import STAGES, Settings, load, run, simulate_bayer
from isp.color import angular_error, gains
from isp.demosaic import METHODS
from isp.raw import bin_bayer, mosaic

PATTERNS = ["RGGB", "BGGR", "GRBG", "GBRG"]


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("method", METHODS)
def test_flat_colour_is_rebuilt_exactly(method, pattern):
    rgb = np.ones((16, 16, 3), np.float32) * np.float32([0.2, 0.5, 0.8])
    assert np.allclose(METHODS[method](mosaic(rgb, pattern), pattern), rgb, atol=1e-5)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_malvar_beats_bilinear_for_every_pattern(pattern):
    y, x = np.mgrid[0:64, 0:64] / 64
    base = 0.5 + 0.4 * np.sin(20 * x + 9 * y)
    rgb = np.float32(np.stack([base, base * 0.9, base * 0.8], -1))
    err = {k: np.abs(METHODS[k](mosaic(rgb, pattern), pattern) - rgb)[4:-4, 4:-4].mean() for k in METHODS}
    assert err["malvar"] < 0.6 * err["bilinear"] < err["nearest"]


def test_bilinear_matches_opencv():
    rng = np.random.default_rng(0)
    m = rng.integers(0, 255, (32, 32)).astype(np.uint8)
    ours = np.round(METHODS["bilinear"](m.astype(np.float32), "RGGB"))
    assert np.abs(ours - cv2.demosaicing(m, cv2.COLOR_BayerBG2RGB).astype(int))[2:-2, 2:-2].max() <= 1


def test_gray_world_finds_a_known_tint():
    rng = np.random.default_rng(0)
    g = rng.uniform(0.1, 0.8, (80, 80, 1))
    assert angular_error(gains(g * [0.5, 1, 0.7], "gray world"), [2, 1, 1 / 0.7]) < 0.1


def test_binning_keeps_the_pattern():
    raw = simulate_bayer(np.full((32, 32, 3), (200, 120, 40), np.uint8), noise=0)
    small = bin_bayer(raw, 2)
    assert small.shape == (16, 16) and np.allclose(small, raw.mosaic[:16, :16])


def test_every_sample_runs_through_all_stages():
    for name in ("iphonese", "iphonexs", "pixel4a"):
        images, _ = run(load(f"samples/{name}.json"), Settings())
        assert len(images) == len(STAGES) and 60 < images[-1].mean() < 190
