"""Unit tests for forensics.py, temporal.py and the feature sets in baseline.py.

Every test runs over several inputs (sizes, qualities, seeds, methods) rather
than a single hand-picked value.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepfake_detector.baseline import FEATURE_SETS, feature_vector, radial_spectrum  # noqa: E402
from deepfake_detector.forensics import blockiness, ela_stats, lbp_hist, noise_residual_stats  # noqa: E402
from deepfake_detector.temporal import (  # noqa: E402
    AGGREGATORS, aggregate_with, compare_aggregators, longest_run, moving_average, to_markdown, video_score)


def _noisy_face(size=96, seed=0, sigma=6.0):
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 255, (5, 5, 3), dtype=np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
    return np.clip(base + rng.normal(0, sigma, base.shape), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# forensic cues
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", [32, 64, 96, 224])
def test_feature_vectors_have_fixed_length_for_any_crop_size(size):
    img = _noisy_face(size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert noise_residual_stats(gray).shape == (5,)
    assert ela_stats(img).shape == (5,)
    assert blockiness(gray).shape == (2,)
    assert lbp_hist(gray).shape == (10,)
    assert radial_spectrum(gray).shape == (64,)


@pytest.mark.parametrize("size", [32, 64, 96, 224])
def test_lbp_histogram_is_a_distribution(size):
    h = lbp_hist(cv2.cvtColor(_noisy_face(size), cv2.COLOR_BGR2GRAY))
    assert h.min() >= 0 and h.sum() == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("seed", range(5))
def test_features_are_finite_and_deterministic(seed):
    img = _noisy_face(96, seed)
    for fs in FEATURE_SETS:
        a, b = feature_vector(img, fs), feature_vector(img.copy(), fs)
        assert np.isfinite(a).all(), fs
        assert np.array_equal(a, b), fs


def test_flat_image_does_not_produce_nan():
    flat = np.full((64, 64, 3), 128, np.uint8)
    for fs in FEATURE_SETS:
        assert np.isfinite(feature_vector(flat, fs)).all(), fs


@pytest.mark.parametrize("sigma", [1.0, 3.0, 6.0, 12.0])
def test_noise_residual_std_increases_with_noise(sigma):
    quiet = noise_residual_stats(cv2.cvtColor(_noisy_face(96, 1, sigma=sigma), cv2.COLOR_BGR2GRAY))
    loud = noise_residual_stats(cv2.cvtColor(_noisy_face(96, 1, sigma=sigma * 2), cv2.COLOR_BGR2GRAY))
    assert loud[0] > quiet[0]  # log std of the residual


def test_smoothing_makes_residual_correlated():
    """A blurred-then-noisy image has correlated residual; white noise does not."""
    rng = np.random.default_rng(0)
    white = rng.normal(128, 12, (96, 96)).clip(0, 255).astype(np.uint8)
    correlated = cv2.GaussianBlur(white, (0, 0), 1.5)
    ac_white = noise_residual_stats(white)[3]
    ac_corr = noise_residual_stats(correlated)[3]
    assert ac_corr > ac_white


@pytest.mark.parametrize("quality", [95, 75, 50, 25])
def test_ela_responds_to_compression_history(quality):
    """An image that was already saved at quality q changes less when re-saved at q."""
    raw = _noisy_face(96, 3)
    ok, enc = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, quality])
    pre = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    assert ela_stats(pre, quality)[0] < ela_stats(raw, quality)[0]


def test_ela_centre_vs_border_ratio_has_the_right_sign():
    """Noisy centre + flat border reacts more to re-compression in the centre (>0); the reverse is <0."""
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
    flat = np.full((96, 96, 3), 120, np.uint8)
    centre_busy, border_busy = flat.copy(), noise.copy()
    centre_busy[24:72, 24:72] = noise[24:72, 24:72]
    border_busy[24:72, 24:72] = flat[24:72, 24:72]
    assert ela_stats(centre_busy)[4] > 0.5
    assert ela_stats(border_busy)[4] < -0.5


def test_blockiness_detects_the_jpeg_grid_and_not_noise():
    rng = np.random.default_rng(0)
    grid = np.zeros((64, 64), np.float32)
    for y in range(0, 64, 8):
        for x in range(0, 64, 8):
            grid[y:y + 8, x:x + 8] = rng.uniform(40, 200)  # flat 8x8 blocks => jumps only on the grid
    smooth_noise = rng.normal(128, 10, (64, 64)).astype(np.float32)
    assert blockiness(grid.astype(np.uint8))[0] > 1.0
    assert abs(blockiness(smooth_noise.clip(0, 255).astype(np.uint8))[0]) < 0.3


def test_unknown_feature_set_is_rejected():
    with pytest.raises(ValueError):
        feature_vector(_noisy_face(), "does-not-exist")


# --------------------------------------------------------------------------- #
# temporal helpers
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seq,expected", [
    ([], 0), ([0], 0), ([1], 1), ([1, 1, 1], 3), ([1, 0, 1, 1, 0, 1, 1, 1], 3), ([0, 0, 0], 0),
])
def test_longest_run(seq, expected):
    assert longest_run(seq) == expected


@pytest.mark.parametrize("window", [1, 2, 3, 5])
def test_moving_average_keeps_length_and_range(window):
    x = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5])
    y = moving_average(x, window)
    assert len(y) == len(x) and y.min() >= 0 and y.max() <= 1


def test_moving_average_of_constant_is_constant():
    assert np.allclose(moving_average(np.full(9, 0.3), 3), 0.3)


# --------------------------------------------------------------------------- #
# aggregation rules
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", AGGREGATORS)
@pytest.mark.parametrize("n", [1, 2, 5, 16, 33])
def test_every_rule_stays_in_unit_interval(method, n):
    rng = np.random.default_rng(n)
    p = rng.uniform(0, 1, n)
    assert 0.0 <= video_score(p, method) <= 1.0


@pytest.mark.parametrize("method", AGGREGATORS)
def test_constant_probability_videos(method):
    assert video_score([1.0] * 8, method) > 0.9       # surely fake
    assert video_score([0.0] * 8, method) < 0.1       # surely real


@pytest.mark.parametrize("method", AGGREGATORS)
def test_rules_are_monotone_in_the_evidence(method):
    low = [0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.1]
    high = [min(1.0, v + 0.5) for v in low]
    assert video_score(high, method) >= video_score(low, method)


def test_known_values():
    p = [0.9, 0.2, 0.8, 0.8, 0.1, 0.7]
    assert video_score(p, "mean") == pytest.approx(0.5833, abs=1e-3)
    assert video_score(p, "median") == pytest.approx(0.75)
    assert video_score(p, "vote") == pytest.approx(4 / 6)
    assert video_score(p, "max") == pytest.approx(0.9)
    assert video_score(p, "topk", k=2) == pytest.approx(0.85)
    assert video_score(p, "streak") == pytest.approx(2 / 6)   # 0.8, 0.8 are the longest run
    # 3-frame averages: .55 .633 .6 .567 .533 .4  -> peak .633
    assert video_score(p, "window_peak") == pytest.approx(0.6333, abs=1e-3)


def test_streak_ignores_scattered_false_alarms_but_vote_does_not():
    scattered = [0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1]      # isolated blips
    persistent = [0.1, 0.1, 0.9, 0.9, 0.9, 0.9, 0.1, 0.1]     # one coherent stretch
    assert video_score(scattered, "vote") == video_score(persistent, "vote") == 0.5
    assert video_score(persistent, "streak") > video_score(scattered, "streak")


def test_max_catches_a_partial_fake_that_the_mean_dilutes():
    partial_fake = [0.05] * 14 + [0.95, 0.95]
    assert video_score(partial_fake, "mean") < 0.2           # diluted: 2 of 16 frames
    assert video_score(partial_fake, "max") > 0.9
    assert video_score(partial_fake, "window_peak") > 0.5    # still above the decision line


def test_empty_video_is_nan_and_bad_method_raises():
    assert np.isnan(video_score([], "mean"))
    with pytest.raises(ValueError):
        video_score([0.5], "nope")


def test_aggregate_with_uses_path_as_time_order():
    frames = pd.DataFrame({
        "video_id": ["a"] * 4, "label": [1] * 4,
        "path": ["a/00003.jpg", "a/00001.jpg", "a/00002.jpg", "a/00000.jpg"],  # shuffled rows
        "prob": [0.9, 0.9, 0.1, 0.1],   # sorted by path (time): 00000=.1, 00001=.9, 00002=.1, 00003=.9
    })
    # in time order the suspicious frames are never adjacent, so the longest run is 1 of 4
    assert aggregate_with(frames, "streak")["score"].iloc[0] == pytest.approx(1 / 4)


def test_compare_aggregators_table():
    rng = np.random.default_rng(0)
    rows = []
    for v in range(20):
        label = v % 2
        for t in range(8):
            rows.append({"video_id": f"v{v}", "label": label, "path": f"v{v}/{t:05d}.jpg",
                         "prob": float(np.clip(rng.normal(0.7 if label else 0.3, 0.15), 0, 1))})
    table = compare_aggregators(pd.DataFrame(rows))
    assert list(table.method) == list(AGGREGATORS)
    assert (table.video_auc > 0.9).all()
    md = to_markdown(table)
    assert md.count("\n") == len(AGGREGATORS) + 1 and md.startswith("| method")
