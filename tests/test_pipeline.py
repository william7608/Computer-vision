"""End-to-end smoke tests on a synthetic dataset (CPU, ~1 minute).

    pytest -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import main  # noqa: E402
from deepfake_detector.data import list_dfdc, list_ffpp, split_by_group  # noqa: E402
from deepfake_detector.faces import Box, crop_face, sample_frame_indices  # noqa: E402
from deepfake_detector.metrics import aggregate_videos, binary_metrics  # noqa: E402
from synth import make_dataset  # noqa: E402


# --------------------------------------------------------------------------- #
# Unit tests
# --------------------------------------------------------------------------- #
def test_sample_frame_indices():
    assert sample_frame_indices(100, 5) == [0, 25, 50, 74, 99]
    assert sample_frame_indices(3, 10) == [0, 1, 2]
    assert sample_frame_indices(0, 4) == []


def test_crop_face_pads_at_border():
    img = np.full((100, 100, 3), 255, np.uint8)
    crop = crop_face(img, Box(-20, -20, 50, 50), size=64, margin=1.0)
    assert crop.shape == (64, 64, 3)
    assert crop[0, 0].sum() == 0          # padded corner is black
    assert crop[-1, -1].sum() == 255 * 3  # inside the image


def test_split_keeps_groups_together():
    rows = []
    for g in range(40):
        for v, label in ((f"{g}_orig", 0), (f"{g}_fakeA", 1), (f"{g}_fakeB", 1)):
            rows += [{"path": f"{v}/{i}.jpg", "label": label, "video_id": v, "group": f"g{g}"} for i in range(3)]
    df = split_by_group(pd.DataFrame(rows), 0.2, 0.2, seed=1)
    assert df.groupby("group")["split"].nunique().max() == 1
    assert set(df.split) == {"train", "val", "test"}


def test_video_aggregation_and_metrics():
    frames = pd.DataFrame({
        "video_id": ["a"] * 4 + ["b"] * 4,
        "label": [1] * 4 + [0] * 4,
        "prob": [0.9, 0.8, 0.4, 0.7, 0.1, 0.6, 0.2, 0.3],
    })
    v = aggregate_videos(frames).set_index("video_id")
    assert v.loc["a", "vote"] == 0.75 and v.loc["b", "vote"] == 0.25
    m = binary_metrics(v.label, v.vote)
    assert m["accuracy"] == 1.0 and m["confusion_matrix"] == [[1, 0], [0, 1]]


def test_dfdc_listing_groups_fakes_with_original(tmp_path):
    d = tmp_path / "train_sample_videos"
    d.mkdir()
    meta = {"orig.mp4": {"label": "REAL", "split": "train"},
            "fake1.mp4": {"label": "FAKE", "split": "train", "original": "orig.mp4"}}
    (d / "metadata.json").write_text(json.dumps(meta))
    for n in meta:
        (d / n).write_bytes(b"")
    items = {it.video_id: it for it in list_dfdc(tmp_path)}
    assert items["fake1"].label == "fake" and items["fake1"].group == "orig"
    assert items["orig"].group == "orig"


def test_ffpp_listing_pairs(tmp_path):
    for sub in ("original_sequences/youtube/c23/videos", "manipulated_sequences/Deepfakes/c23/videos"):
        (tmp_path / sub).mkdir(parents=True)
    for n in ("000", "003"):
        (tmp_path / "original_sequences/youtube/c23/videos" / f"{n}.mp4").write_bytes(b"")
    for n in ("000_003", "003_000"):
        (tmp_path / "manipulated_sequences/Deepfakes/c23/videos" / f"{n}.mp4").write_bytes(b"")
    items = list_ffpp(tmp_path, "c23", ["Deepfakes"])
    assert {it.group for it in items} == {"000_003"}
    assert sum(it.label == "real" for it in items) == 2


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("e2e")
    raw = make_dataset(tmp / "raw", n_videos=10, n_frames=6, n_images=4)
    data = tmp / "data"
    main.main(["-q", "prepare", "--dataset", "folder", "--root", str(raw), "--out", str(data),
               "--frames", "6", "--size", "64", "--detector", "center", "--workers", "1",
               "--val", "0.2", "--test", "0.25", "--margin", "1.0"])
    return tmp, data / "manifest.csv"


def test_prepare_writes_manifest(prepared):
    _, manifest = prepared
    df = pd.read_csv(manifest)
    assert len(df) == 2 * (10 * 6 + 4)
    assert set(df.split) == {"train", "val", "test"}
    assert df.groupby("video_id")["split"].nunique().max() == 1
    assert (manifest.parent / df.path.iloc[0]).exists()


def test_baseline_learns_upsampling_trace(prepared):
    tmp, manifest = prepared
    out = tmp / "baseline"
    main.main(["-q", "baseline", "--manifest", str(manifest), "--out", str(out)])
    rep = json.loads((out / "metrics.json").read_text())
    assert rep["frame"]["roc_auc"] > 0.9


def test_train_evaluate_explain_predict(prepared):
    tmp, manifest = prepared
    run = tmp / "cnn"
    main.main(["-q", "train", "--manifest", str(manifest), "--out", str(run), "--arch", "resnet18",
               "--no-pretrained", "--size", "64", "--batch-size", "16", "--epochs-head", "1",
               "--epochs-finetune", "2", "--unfreeze-last", "5", "--workers", "0"])
    ckpt = run / "best.pt"
    assert ckpt.exists() and (run / "history.csv").exists()

    ev = run / "eval"
    main.main(["-q", "evaluate", "--manifest", str(manifest), "--checkpoint", str(ckpt), "--out", str(ev),
               "--baseline-preds", str(tmp / "baseline" / "test_predictions.csv"), "--workers", "0"])
    for f in ("metrics.json", "roc.png", "confusion_video.png", "results.md", "test_predictions.csv"):
        assert (ev / f).exists(), f
    assert "Baseline" in (ev / "results.md").read_text()

    ex = run / "explain"
    main.main(["-q", "explain", "--manifest", str(manifest), "--checkpoint", str(ckpt),
               "--preds", str(ev / "test_predictions.csv"), "--out", str(ex), "--n", "1"])
    assert (ex / "explain_grid.png").exists()

    video = next((tmp / "raw" / "fake").glob("*.avi"))
    main.main(["-q", "predict", str(video), "--checkpoint", str(ckpt), "--detector", "center", "--frames", "4"])


def test_cnn_learns_an_obvious_cue(tmp_path):
    """Guards the training loop itself (sampler, freezing, BN, checkpoint
    selection): from random init it must separate an obvious visual cue."""
    raw = make_dataset(tmp_path / "raw", n_videos=30, n_frames=6, n_images=0, seed=5, cue="square")
    data, run = tmp_path / "data", tmp_path / "run"
    main.main(["-q", "prepare", "--dataset", "folder", "--root", str(raw), "--out", str(data), "--frames", "6",
               "--size", "96", "--detector", "center", "--workers", "1", "--margin", "1.0"])
    main.main(["-q", "train", "--manifest", str(data / "manifest.csv"), "--out", str(run), "--arch", "resnet18",
               "--no-pretrained", "--size", "96", "--batch-size", "32", "--epochs-head", "1",
               "--epochs-finetune", "6", "--unfreeze-last", "5", "--lr-finetune", "1e-3", "--workers", "0"])
    main.main(["-q", "evaluate", "--manifest", str(data / "manifest.csv"), "--checkpoint", str(run / "best.pt"),
               "--out", str(run / "eval"), "--workers", "0"])
    rep = json.loads((run / "eval" / "metrics.json").read_text())["CNN (resnet18)"]
    assert rep["frame"]["roc_auc"] > 0.95
    assert rep["video_majority_vote"]["balanced_accuracy"] > 0.8
