"""The Gradio demo: the UI builds, and ``analyse`` returns what the widgets expect.

The face detector is swapped for the 'center' backend so no model download is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

gr = pytest.importorskip("gradio")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app  # noqa: E402
from deepfake_detector.faces import FaceDetector  # noqa: E402
from deepfake_detector.model import build_model  # noqa: E402


@pytest.fixture()
def fake_load(monkeypatch):
    model = build_model("resnet18", pretrained=False).eval()
    monkeypatch.setattr(app, "_load", lambda: (model, 64, FaceDetector("center"), 0.5))


def test_ui_builds():
    assert isinstance(app.build_ui(), gr.Blocks)


def test_analyse_a_photo(fake_load):
    img = (np.random.default_rng(0).random((120, 120, 3)) * 255).astype(np.uint8)
    label, summary, panel, frames = app.analyse(None, img)
    assert set(label) == {"FAKE", "REAL"} and label["FAKE"] + label["REAL"] == pytest.approx(1.0)
    assert "Verdict" in summary and panel.ndim == 3 and panel.shape[0] == 64
    assert list(frames.columns) == ["frame", "fake_prob"] and len(frames) == 1


def test_analyse_a_video(fake_load, tmp_path):
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 96))
    rng = np.random.default_rng(1)
    for _ in range(10):
        w.write((rng.random((96, 96, 3)) * 255).astype(np.uint8))
    w.release()
    label, summary, panel, frames = app.analyse(str(path), None)
    assert len(frames) == 10 and "10 face frames" in summary


def test_analyse_without_input_raises_a_friendly_error(fake_load):
    with pytest.raises(gr.Error):
        app.analyse(None, None)


def test_missing_checkpoint_raises_a_friendly_error(monkeypatch):
    app._load.cache_clear()
    monkeypatch.setattr(app, "CHECKPOINT", "no/such/file.pt")
    with pytest.raises(gr.Error):
        app._load()
