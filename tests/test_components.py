"""Component tests that sweep several values per behaviour.

The end-to-end tests in ``test_pipeline.py`` prove the pieces fit together; these
check each piece on its own over architectures, seeds, sizes and edge cases.

    pytest -q tests/test_components.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import main  # noqa: E402
from deepfake_detector import baseline as B  # noqa: E402
from deepfake_detector.data import list_dfdc, list_folder, split_by_group, subsample_balanced, Item  # noqa: E402
from deepfake_detector.dataset import balanced_sampler, build_transforms  # noqa: E402
from deepfake_detector.explain import grad_cam, occlusion_map, overlay  # noqa: E402
from deepfake_detector.faces import Box, FaceDetector, crop_face, read_frames, sample_frame_indices  # noqa: E402
from deepfake_detector.inference import verdict_from_faces  # noqa: E402
from deepfake_detector.metrics import best_threshold, binary_metrics  # noqa: E402
from deepfake_detector.model import (  # noqa: E402
    ARCHS, build_model, count_params, freeze_bn_eval, head, load_checkpoint, save_checkpoint, set_trainable)
from synth import _frame  # noqa: E402

ALL_ARCHS = list(ARCHS)
FAST_ARCHS = ["resnet18", "mobilenet_v2", "efficientnet_b0"]


# --------------------------------------------------------------------------- #
# model.py - every architecture, several freezing depths
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_model_outputs_one_logit_per_image(arch):
    m = build_model(arch, pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 64, 64)).shape == (2, 1)


@pytest.mark.parametrize("arch", FAST_ARCHS)
def test_unfreezing_more_blocks_trains_more_parameters(arch):
    m = build_model(arch, pretrained=False)
    counts = []
    for n in (0, 1, 3, 5):
        set_trainable(m, n)
        counts.append(count_params(m)[0])
    assert counts == sorted(counts) and len(set(counts)) == len(counts)
    set_trainable(m, 0)  # head only: exactly the head's parameters
    assert count_params(m)[0] == sum(p.numel() for p in head(m).parameters())


@pytest.mark.parametrize("arch", FAST_ARCHS)
def test_frozen_batchnorm_stays_in_eval_mode(arch):
    m = build_model(arch, pretrained=False)
    set_trainable(m, 0)
    m.train()
    freeze_bn_eval(m)
    bns = [x for x in m.modules() if isinstance(x, torch.nn.modules.batchnorm._BatchNorm)]
    backbone_bns = [b for b in bns if not any(p.requires_grad for p in b.parameters())]
    assert backbone_bns and all(not b.training for b in backbone_bns)


@pytest.mark.parametrize("arch", FAST_ARCHS)
def test_checkpoint_roundtrip_reproduces_outputs(arch, tmp_path):
    torch.manual_seed(0)
    m = build_model(arch, pretrained=False).eval()
    x = torch.randn(2, 3, 64, 64)
    save_checkpoint(m, tmp_path / "c.pt", config={"size": 64})
    m2, meta = load_checkpoint(tmp_path / "c.pt")
    assert meta["arch"] == arch and meta["config"]["size"] == 64
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        build_model("vgg999", pretrained=False)


# --------------------------------------------------------------------------- #
# explain.py - Grad-CAM / occlusion must work for every backbone's last stage
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("arch", FAST_ARCHS)
@pytest.mark.parametrize("size", [64, 96])
def test_gradcam_and_occlusion_shapes_and_ranges(arch, size):
    m = build_model(arch, pretrained=False).eval()
    crop = (np.random.default_rng(0).random((size, size, 3)) * 255).astype(np.uint8)
    cam, p = grad_cam(m, crop, size)
    assert cam.shape == (size, size) and 0.0 <= cam.min() and cam.max() <= 1.0 + 1e-6 and 0 <= p <= 1
    occ, p2 = occlusion_map(m, crop, size, patch=size // 2, stride=size // 4)
    assert occ.shape == (size, size) and occ.min() >= 0 and occ.max() <= 1.0 + 1e-6
    assert p2 == pytest.approx(p, abs=1e-5)             # same base probability by both methods
    assert overlay(crop, cam).shape == crop.shape


# --------------------------------------------------------------------------- #
# faces.py
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_total,n_samples", [(1, 1), (5, 1), (5, 5), (5, 9), (100, 2), (100, 7), (1000, 32)])
def test_sample_indices_are_sorted_unique_and_in_range(n_total, n_samples):
    idx = sample_frame_indices(n_total, n_samples)
    assert len(idx) == min(n_total, n_samples)
    assert idx == sorted(set(idx)) and all(0 <= i < n_total for i in idx)
    if n_samples >= 2 and n_total >= 2:
        assert idx[0] == 0 and idx[-1] == n_total - 1


@pytest.mark.parametrize("margin", [1.0, 1.3, 1.6, 2.0])
@pytest.mark.parametrize("size", [32, 64, 224])
@pytest.mark.parametrize("box", [
    Box(40, 40, 30, 30),        # inside
    Box(-10, -10, 40, 40),      # hangs off the top-left corner
    Box(80, 80, 50, 50),        # hangs off the bottom-right corner
    Box(0, 0, 200, 200),        # bigger than the image
])
def test_crop_face_always_returns_a_square_of_the_requested_size(margin, size, box):
    img = np.full((100, 100, 3), 200, np.uint8)
    crop = crop_face(img, box, size=size, margin=margin)
    assert crop.shape == (size, size, 3)


@pytest.mark.parametrize("margin", [1.0, 1.3, 1.6, 2.0])
def test_crop_margin_controls_how_much_context_is_kept(margin):
    """A white 40x40 'face' on black: it should fill ~1/margin^2 of the crop."""
    img = np.zeros((200, 200, 3), np.uint8)
    img[80:120, 80:120] = 255
    crop = crop_face(img, Box(80, 80, 40, 40), size=100, margin=margin)
    white_share = (crop[..., 0] > 127).mean()
    assert white_share == pytest.approx(1 / margin ** 2, abs=0.04)


@pytest.mark.parametrize("shape", [(120, 120), (90, 160), (200, 80)])
def test_center_backend_gives_a_centred_square(shape):
    h, w = shape
    b = FaceDetector("center").detect(np.zeros((h, w, 3), np.uint8))
    assert b.w == b.h == min(h, w)
    assert (b.x + b.w / 2, b.y + b.h / 2) == (w / 2, h / 2)


def test_unknown_detector_backend_raises():
    with pytest.raises(RuntimeError):
        FaceDetector("nonsense")


@pytest.mark.parametrize("scale", [1.0, 0.75, 0.5])
def test_haar_finds_a_real_face_at_several_scales(scale):
    skimage_data = pytest.importorskip("skimage.data")
    img = cv2.cvtColor(skimage_data.astronaut(), cv2.COLOR_RGB2BGR)
    ref = FaceDetector("haar").detect(img)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b = FaceDetector("haar").detect(small)
    assert b is not None
    b = b.scaled(1 / scale)
    centre_gap = np.hypot((b.x + b.w / 2) - (ref.x + ref.w / 2), (b.y + b.h / 2) - (ref.y + ref.h / 2))
    assert centre_gap < 0.5 * ref.w


@pytest.mark.parametrize("n_frames", [1, 3, 6, 20])
def test_read_frames_returns_sorted_distinct_frames(n_frames, tmp_path):
    path = tmp_path / "clip.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for i in range(12):
        w.write(np.full((64, 64, 3), i * 20, np.uint8))
    w.release()
    got = read_frames(path, n_frames)
    idx = [i for i, _ in got]
    assert len(got) == min(n_frames, 12)
    assert idx == sorted(set(idx))
    assert all(f.shape == (64, 64, 3) for _, f in got)


def test_read_frames_on_a_missing_file_raises(tmp_path):
    with pytest.raises(IOError):
        read_frames(tmp_path / "nope.mp4")


# --------------------------------------------------------------------------- #
# data.py
# --------------------------------------------------------------------------- #
def _grouped_frame(n_groups=40, per_group=3, frames=3):
    rows = []
    for g in range(n_groups):
        for k in range(per_group):
            label = 0 if k == 0 else 1
            rows += [{"path": f"g{g}v{k}/{i}.jpg", "label": label, "video_id": f"g{g}v{k}", "group": f"g{g}"}
                     for i in range(frames)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 123])
@pytest.mark.parametrize("val,test", [(0.1, 0.1), (0.15, 0.15), (0.2, 0.3)])
def test_group_split_never_leaks_and_keeps_proportions(seed, val, test):
    df = split_by_group(_grouped_frame(), val, test, seed)
    assert df.groupby("group")["split"].nunique().max() == 1
    frac = df.drop_duplicates("group")["split"].value_counts(normalize=True)
    assert frac["test"] == pytest.approx(test, abs=0.08)
    assert frac["val"] == pytest.approx(val, abs=0.08)
    assert df.groupby("split")["label"].mean().between(0.5, 0.8).all()  # class mix kept in every split


def test_group_split_is_deterministic_per_seed():
    a = split_by_group(_grouped_frame(), seed=3)["split"].tolist()
    assert a == split_by_group(_grouped_frame(), seed=3)["split"].tolist()
    assert a != split_by_group(_grouped_frame(), seed=4)["split"].tolist()


@pytest.mark.parametrize("cap", [1, 3, 10])
def test_subsample_balanced_respects_the_cap(cap):
    items = [Item(Path(f"{g}_{k}.mp4"), "real" if k == 0 else "fake", f"{g}_{k}", f"g{g}")
             for g in range(30) for k in range(3)]
    kept = subsample_balanced(items, cap, seed=1)
    assert sum(i.label == "real" for i in kept) <= cap and sum(i.label == "fake" for i in kept) <= cap
    assert subsample_balanced(items, None) is items


def test_folder_lister_treats_a_subfolder_of_images_as_one_video(tmp_path):
    for label in ("real", "fake"):
        (tmp_path / label / "clipA").mkdir(parents=True)
        for i in range(3):
            cv2.imwrite(str(tmp_path / label / "clipA" / f"{i}.png"), np.zeros((8, 8, 3), np.uint8))
        cv2.imwrite(str(tmp_path / label / "loose.png"), np.zeros((8, 8, 3), np.uint8))
    items = list_folder(tmp_path)
    assert len(items) == 4 and {i.label for i in items} == {"real", "fake"}


def test_missing_dataset_folders_fail_loudly(tmp_path):
    with pytest.raises(FileNotFoundError):
        list_dfdc(tmp_path)
    with pytest.raises(FileNotFoundError):
        list_folder(tmp_path)


# --------------------------------------------------------------------------- #
# dataset.py
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", [32, 96, 224])
@pytest.mark.parametrize("train", [False, True])
def test_transforms_output_normalised_tensors(size, train):
    from PIL import Image
    x = build_transforms(size, train=train)(Image.fromarray(np.full((50, 70, 3), 128, np.uint8)))
    assert x.shape == (3, size, size) and torch.isfinite(x).all()


@pytest.mark.parametrize("fake_share", [0.5, 0.8, 0.95])
def test_sampler_balances_classes_whatever_the_imbalance(fake_share):
    n_vid = 100
    rows = []
    for v in range(n_vid):
        label = int(v < n_vid * fake_share)
        rows += [{"path": f"{v}/{i}.jpg", "label": label, "video_id": f"v{v}"} for i in range(4)]
    df = pd.DataFrame(rows)
    idx = list(balanced_sampler(df))
    assert df.label.to_numpy()[idx].mean() == pytest.approx(0.5, abs=0.04)


# --------------------------------------------------------------------------- #
# metrics.py
# --------------------------------------------------------------------------- #
def test_metrics_perfect_and_inverted_scores():
    y = [0, 0, 0, 1, 1, 1]
    assert binary_metrics(y, [.1, .2, .3, .7, .8, .9])["balanced_accuracy"] == 1.0
    worst = binary_metrics(y, [.9, .8, .7, .3, .2, .1])
    assert worst["balanced_accuracy"] == 0.0 and worst["roc_auc"] == 0.0


def test_metrics_single_class_gives_nan_auc_not_a_crash():
    m = binary_metrics([1, 1, 1], [.2, .6, .9])
    assert np.isnan(m["roc_auc"]) and np.isnan(m["recall_real"])


@pytest.mark.parametrize("always", [0.0, 1.0])
def test_constant_predictor_is_exposed_by_balanced_accuracy(always):
    """The README's 'always say fake gets ~83 %' point, checked numerically."""
    y = [1] * 5 + [0]  # ~83 % fakes
    m = binary_metrics(y, [always] * 6)
    assert m["balanced_accuracy"] == 0.5
    assert m["accuracy"] == pytest.approx(5 / 6 if always == 1.0 else 1 / 6, abs=1e-3)


def test_raising_the_threshold_never_raises_fake_recall():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = np.clip(rng.normal(0.35 + 0.3 * y, 0.2), 0, 1)
    recalls = [binary_metrics(y, p, t)["recall_fake"] for t in (0.1, 0.3, 0.5, 0.7, 0.9)]
    assert recalls == sorted(recalls, reverse=True)


# --------------------------------------------------------------------------- #
# inference.py verdict
# --------------------------------------------------------------------------- #
def test_verdict_has_temporal_fields_and_handles_no_face():
    m = build_model("resnet18", pretrained=False).eval()
    assert verdict_from_faces(m, [])["verdict"] == "no face found"
    rng = np.random.default_rng(0)
    faces = [(i * 5, (rng.random((64, 64, 3)) * 255).astype(np.uint8)) for i in range(6)]
    res = verdict_from_faces(m, faces, size=64)
    assert res["verdict"] in ("REAL", "FAKE") and res["n_frames"] == 6
    assert 0 <= res["longest_suspicious_run"] <= 6 and 0 <= res["peak_window_prob"] <= 1
    assert [f["frame"] for f in res["frames"]] == [0, 5, 10, 15, 20, 25]


# --------------------------------------------------------------------------- #
# baseline.py - every feature set survives a train / save / load / predict cycle
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def tiny_manifest(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    rows = []
    for g in range(16):
        for label in (0, 1):
            for t in range(4):
                rel = f"faces/{'fake' if label else 'real'}/g{g}/{t}.jpg"
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(g * 100 + t)      # real & fake of a group share content
                cv2.imwrite(str(root / rel), cv2.resize(_frame(rng, bool(label)), (64, 64)), [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows.append({"path": rel, "label": label, "video_id": f"g{g}_{label}", "group": f"g{g}"})
    return root, split_by_group(pd.DataFrame(rows), 0.2, 0.25, seed=0)


@pytest.mark.parametrize("feature_set", list(B.FEATURE_SETS))
def test_every_feature_set_round_trips_through_joblib(feature_set, tiny_manifest, tmp_path):
    root, df = tiny_manifest
    model = B.train_baseline(df, root, "logreg", feature_set=feature_set)
    B.save(model, tmp_path / "m.joblib")
    loaded = B.load(tmp_path / "m.joblib")
    assert loaded.feature_set == feature_set
    test = df[df.split == "test"]
    p = B.predict_baseline(loaded, test, root)
    assert p.shape == (len(test),) and ((p >= 0) & (p <= 1)).all()
    assert np.allclose(p, B.predict_baseline(model, test, root))


@pytest.mark.parametrize("kind", ["logreg", "svm", "knn"])
def test_every_classifier_kind_trains(kind, tiny_manifest):
    root, df = tiny_manifest
    p = B.predict_baseline(B.train_baseline(df, root, kind), df[df.split == "test"], root)
    assert np.isfinite(p).all()


def test_unknown_classifier_kind_raises():
    with pytest.raises(ValueError):
        B.make_classifier("forest")


# --------------------------------------------------------------------------- #
# main.py - every sub-command parses and exposes its handler
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("argv,handler", [
    (["prepare", "--dataset", "folder", "--root", "r", "--out", "o"], "cmd_prepare"),
    (["split", "--manifest", "m.csv"], "cmd_split"),
    (["baseline", "--manifest", "m.csv", "--features", "all", "--clf", "svm"], "cmd_baseline"),
    (["train", "--manifest", "m.csv", "--arch", "mobilenet_v2"], "cmd_train"),
    (["evaluate", "--manifest", "m.csv", "--checkpoint", "c.pt"], "cmd_evaluate"),
    (["explain", "--manifest", "m.csv", "--checkpoint", "c.pt", "--preds", "p.csv"], "cmd_explain"),
    (["predict", "a.mp4", "b.mp4", "--checkpoint", "c.pt", "--panel"], "cmd_predict"),
])
def test_cli_subcommands_parse(argv, handler):
    args = main.build_parser().parse_args(argv)
    assert args.fn is getattr(main, handler)


@pytest.mark.parametrize("bad", [["train"], ["prepare", "--dataset", "imagenet", "--root", "r", "--out", "o"],
                                 ["baseline", "--manifest", "m", "--features", "magic"]])
def test_cli_rejects_bad_arguments(bad):
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(bad)


# --------------------------------------------------------------------------- #
# validation-tuned threshold
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("shift", [-0.3, -0.1, 0.0, 0.1, 0.3])
def test_best_threshold_follows_a_shifted_score_distribution(shift):
    """A model that ranks perfectly but whose scores are shifted needs a shifted cut."""
    rng = np.random.default_rng(0)
    y = np.array([0] * 100 + [1] * 100)
    p = np.clip(np.where(y == 1, rng.uniform(0.55, 0.75, 200), rng.uniform(0.25, 0.45, 200)) + shift, 0, 1)
    t = best_threshold(y, p)
    assert binary_metrics(y, p, t)["balanced_accuracy"] == 1.0
    assert binary_metrics(y, p, t)["balanced_accuracy"] >= binary_metrics(y, p, 0.5)["balanced_accuracy"]
    if abs(shift) >= 0.2:  # far enough that the default cut is clearly wrong
        assert binary_metrics(y, p, 0.5)["balanced_accuracy"] < 1.0


def test_best_threshold_single_class_falls_back_to_half():
    assert best_threshold([1, 1, 1], [0.2, 0.6, 0.9]) == 0.5


def test_tuned_threshold_beats_default_on_a_shifted_model():
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.full(50, 0.70), np.full(50, 0.90)])   # perfect ranking, all above 0.5
    assert binary_metrics(y, p, 0.5)["balanced_accuracy"] == 0.5
    assert binary_metrics(y, p, best_threshold(y, p))["balanced_accuracy"] == 1.0
