"""Command-line entry point.

    python main.py prepare   --dataset dfdc --root /path/to/dfdc --out data/dfdc
    python main.py baseline  --manifest data/dfdc/manifest.csv --out runs/baseline
    python main.py train     --manifest data/dfdc/manifest.csv --out runs/effnet
    python main.py evaluate  --manifest data/dfdc/manifest.csv --checkpoint runs/effnet/best.pt \
                             --baseline-preds runs/baseline/test_predictions.csv --out runs/effnet/eval
    python main.py explain   --manifest data/dfdc/manifest.csv --checkpoint runs/effnet/best.pt \
                             --preds runs/effnet/eval/test_predictions.csv --out runs/effnet/explain
    python main.py predict   some_video.mp4 --checkpoint runs/effnet/best.pt

Run ``python main.py <command> -h`` for every option.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def cmd_prepare(a):
    from deepfake_detector.data import extract_faces, list_items, split_by_group, subsample_balanced, summarize

    items = list_items(a.dataset, a.root, compression=a.compression, methods=a.methods)
    items = subsample_balanced(items, a.max_per_class, a.seed)
    logging.info("%d videos/items to process", len(items))
    df = extract_faces(items, a.out, n_frames=a.frames, size=a.size, margin=a.margin,
                       backend=a.detector, workers=a.workers)
    df = split_by_group(df, a.val, a.test, a.seed)
    out = Path(a.out) / "manifest.csv"
    df.to_csv(out, index=False)
    print(summarize(df))
    print(f"manifest -> {out}")


def cmd_split(a):
    import pandas as pd

    from deepfake_detector.data import split_by_group, summarize

    df = split_by_group(pd.read_csv(a.manifest), a.val, a.test, a.seed)
    df.to_csv(a.manifest, index=False)
    print(summarize(df))


def cmd_baseline(a):
    import pandas as pd

    from deepfake_detector import baseline as B
    from deepfake_detector.metrics import full_report, plot_confusion
    from deepfake_detector.utils import save_json

    manifest = Path(a.manifest)
    df = pd.read_csv(manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = B.train_baseline(df, manifest.parent, a.clf, a.max_train, a.seed, a.features)
    B.save(model, out / "baseline.joblib")
    test = df[df.split == "test"].copy()
    test["prob"] = B.predict_baseline(model, test, manifest.parent)
    test.to_csv(out / "test_predictions.csv", index=False)
    rep = full_report(test)
    save_json(rep, out / "metrics.json")
    plot_confusion(rep["video_majority_vote"]["confusion_matrix"], out / "confusion_video.png",
                   f"Baseline ({a.clf}, {a.features}) - video level")
    print(json.dumps({k: {m: v for m, v in r.items() if m != "confusion_matrix"} for k, r in rep.items()}, indent=2))


def cmd_train(a):
    from deepfake_detector.train import TrainConfig, train

    cfg = TrainConfig(arch=a.arch, pretrained=not a.no_pretrained, size=a.size, batch_size=a.batch_size,
                      epochs_head=a.epochs_head, epochs_finetune=a.epochs_finetune,
                      unfreeze_last=a.unfreeze_last, lr_head=a.lr_head, lr_finetune=a.lr_finetune,
                      samples_per_epoch=a.samples_per_epoch, patience=a.patience, workers=a.workers,
                      amp=not a.no_amp, seed=a.seed)
    best = train(a.manifest, a.out, cfg)
    print(f"best checkpoint -> {best}")


def cmd_evaluate(a):
    import pandas as pd

    from deepfake_detector.inference import predict_manifest
    from deepfake_detector.metrics import aggregate_videos, full_report, plot_confusion, plot_roc, results_table
    from deepfake_detector.model import load_checkpoint
    from deepfake_detector.temporal import compare_aggregators, to_markdown
    from deepfake_detector.utils import get_device, save_json

    manifest = Path(a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = load_checkpoint(a.checkpoint, get_device())
    size = meta.get("config", {}).get("size", 224)
    test = pd.read_csv(manifest).query("split == @a.split").copy()
    test["prob"] = predict_manifest(model, test, manifest.parent, size, a.batch_size, a.workers)
    test.to_csv(out / f"{a.split}_predictions.csv", index=False)

    name = f"CNN ({meta['arch']})"
    reports = {name: full_report(test)}
    thr = meta.get("threshold")  # chosen on the validation split during training (absent in old checkpoints)
    if thr is not None and abs(thr - 0.5) > 1e-3:
        reports[f"{name}, val-tuned thr={thr:.2f}"] = full_report(test, thr)
    curves = {f"{name} frame": (test.label, test.prob)}
    v = aggregate_videos(test)
    curves[f"{name} video"] = (v.label, v.mean_prob)
    if a.baseline_preds:
        bl = pd.read_csv(a.baseline_preds)
        reports["Baseline (FFT spectrum)"] = full_report(bl)
        bv = aggregate_videos(bl)
        curves["Baseline video"] = (bv.label, bv.mean_prob)

    save_json(reports, out / "metrics.json")
    r = reports[name]
    plot_confusion(r["frame"]["confusion_matrix"], out / "confusion_frame.png", f"{name} - frame level")
    plot_confusion(r["video_majority_vote"]["confusion_matrix"], out / "confusion_video.png",
                   f"{name} - video level (majority vote)")
    plot_roc(curves, out / "roc.png")
    table = results_table(reports)
    (out / "results.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    # How should frame scores become a video verdict? Compare nine rules side by side.
    agg_table = to_markdown(compare_aggregators(test))
    (out / "aggregators.md").write_text(agg_table + "\n", encoding="utf-8")
    print("\nVideo-level aggregation rules (CNN):\n" + agg_table)


def cmd_explain(a):
    import cv2
    import numpy as np
    import pandas as pd

    from deepfake_detector.explain import explanation_panel
    from deepfake_detector.model import load_checkpoint
    from deepfake_detector.utils import get_device

    manifest = Path(a.manifest)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = load_checkpoint(a.checkpoint, get_device())
    size = meta.get("config", {}).get("size", 224)
    preds = pd.read_csv(a.preds)
    # Most confident correct fakes and reals - the clearest examples to show.
    fakes = preds[preds.label == 1].sort_values("prob", ascending=False).drop_duplicates("video_id").head(a.n)
    reals = preds[preds.label == 0].sort_values("prob").drop_duplicates("video_id").head(a.n)
    rows = []
    for tag, part in (("fake", fakes), ("real", reals)):
        for i, r in enumerate(part.itertuples()):
            crop = cv2.imread(str(manifest.parent / r.path))
            panel = explanation_panel(model, crop, size, occlusion=not a.no_occlusion)
            cv2.imwrite(str(out / f"{tag}_{i}.png"), panel)
            rows.append(panel)
    if rows:
        cv2.imwrite(str(out / "explain_grid.png"), np.concatenate(rows, axis=0))
    print(f"{len(rows)} panels -> {out}  (columns: face | Grad-CAM | occlusion)")


def cmd_predict(a):
    import cv2

    from deepfake_detector.explain import explanation_panel
    from deepfake_detector.faces import FaceDetector
    from deepfake_detector.inference import predict_file
    from deepfake_detector.model import load_checkpoint
    from deepfake_detector.utils import get_device

    model, meta = load_checkpoint(a.checkpoint, get_device())
    size = meta.get("config", {}).get("size", 224)
    det = FaceDetector(a.detector)
    thr = a.threshold if a.threshold is not None else meta.get("threshold", 0.5)
    for p in a.inputs:
        res = predict_file(model, p, det, n_frames=a.frames, size=size, threshold=thr)
        res["threshold_used"] = round(float(thr), 4)
        crops = res.pop("_crops", [])
        if a.panel and crops:
            worst = max(range(len(crops)), key=lambda i: res["frames"][i]["fake_prob"])
            out = Path(p).with_suffix(".explain.png")
            cv2.imwrite(str(out), explanation_panel(model, crops[worst], size))
            res["panel"] = str(out)
        if not a.verbose:
            res.pop("frames", None)
        print(json.dumps({"input": str(p), **res}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Deepfake / face-swap frame detector")
    ap.add_argument("-q", "--quiet", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="extract face crops + write a split manifest")
    p.add_argument("--dataset", choices=["dfdc", "ffpp", "folder"], required=True)
    p.add_argument("--root", required=True, help="dataset root folder")
    p.add_argument("--out", required=True, help="output folder for faces/ and manifest.csv")
    p.add_argument("--frames", type=int, default=16, help="frames sampled per video")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--margin", type=float, default=1.3, help="face box enlargement")
    p.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar", "center"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--max-per-class", type=int, default=None, help="cap videos per class (quick subsets)")
    p.add_argument("--compression", default="c23", help="FF++ only: raw | c23 | c40")
    p.add_argument("--methods", nargs="*", default=None, help="FF++ only: manipulation methods")
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("split", help="re-split an existing manifest by group")
    p.add_argument("--manifest", required=True)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_split)

    p = sub.add_parser("baseline", help="classical FFT-spectrum baseline")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", default="runs/baseline")
    p.add_argument("--clf", default="logreg", choices=["logreg", "svm", "knn"])
    p.add_argument("--features", default="fft_color",
                   choices=["fft", "fft_color", "noise", "ela", "blocks", "lbp", "forensic", "all"],
                   help="which classical cues to use (see deepfake_detector/forensics.py)")
    p.add_argument("--max-train", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_baseline)

    p = sub.add_parser("train", help="transfer-learned CNN")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", default="runs/cnn")
    p.add_argument("--arch", default="efficientnet_b0",
                   choices=["efficientnet_b0", "mobilenet_v2", "resnet18", "resnet50"])
    p.add_argument("--no-pretrained", action="store_true", help="random init (tests only)")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--epochs-head", type=int, default=3)
    p.add_argument("--epochs-finetune", type=int, default=5)
    p.add_argument("--unfreeze-last", type=int, default=3)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-4)
    p.add_argument("--samples-per-epoch", type=int, default=None)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("evaluate", help="test-set metrics, plots, results table")
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="runs/cnn/eval")
    p.add_argument("--split", default="test")
    p.add_argument("--baseline-preds", default=None, help="baseline test_predictions.csv to compare")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("explain", help="Grad-CAM + occlusion panels for test faces")
    p.add_argument("--manifest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--preds", required=True, help="predictions CSV from `evaluate`")
    p.add_argument("--out", default="runs/cnn/explain")
    p.add_argument("--n", type=int, default=3, help="examples per class")
    p.add_argument("--no-occlusion", action="store_true")
    p.set_defaults(fn=cmd_explain)

    p = sub.add_parser("predict", help="verdict for videos or images")
    p.add_argument("inputs", nargs="+")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--threshold", type=float, default=None,
                   help="frame decision threshold (default: the value tuned on the validation split, else 0.5)")
    p.add_argument("--detector", default="auto", choices=["auto", "yunet", "haar", "center"])
    p.add_argument("--panel", action="store_true", help="save a Grad-CAM panel of the most suspicious frame")
    p.add_argument("-v", "--verbose", action="store_true", help="print per-frame probabilities")
    p.set_defaults(fn=cmd_predict)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
