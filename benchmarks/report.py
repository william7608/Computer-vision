"""Turn benchmarks/results/*.csv into figures (assets/bench_*.png) and REPORT.md."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deepfake_detector.temporal import AGGREGATORS  # noqa: E402

RES, ASSETS = ROOT / "benchmarks" / "results", ROOT / "assets"
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})


def _pm(g: pd.Series) -> str:
    return f"{g.mean():.3f}" if len(g) < 2 or g.std() < 5e-4 else f"{g.mean():.3f} ± {g.std():.3f}"


def _md(df: pd.DataFrame, index=True) -> str:
    df = df.reset_index() if index else df
    cols = [str(c) for c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def _pivot_pm(d, index, columns, value, order=None):
    t = d.groupby([index, columns])[value].apply(_pm).unstack(columns)
    return t.loc[order] if order is not None else t


# --------------------------------------------------------------------------- #
def fig_baselines(d):
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    lr = d[d.clf == "logreg"]
    for i, metric in enumerate(("frame_auc", "video_auc")):
        for fs, g in lr.groupby("features"):
            m = g.groupby("strength")[metric].agg(["mean", "std"])
            ax[i].errorbar(m.index, m["mean"], m["std"], marker="o", ms=3, lw=1.2, capsize=2, label=fs)
        ax[i].set_xscale("log")
        ax[i].set_xticks(sorted(lr.strength.unique()), [str(s) for s in sorted(lr.strength.unique())])
        ax[i].set_xlabel("cue strength (smaller = harder)")
        ax[i].set_title(metric.replace("_", " ").replace("auc", "AUC"))
    ax[0].set_ylabel("test ROC-AUC (logistic regression)")
    ax[1].legend(fontsize=6.5, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "bench_baselines.png", dpi=150)
    plt.close(fig)


def fig_robustness(d):
    d = d[d.train_strength == 1.0]
    fam = [("jpeg", "JPEG quality"), ("blur", "Gaussian blur σ"), ("rescale", "down-up scale factor"),
           ("noise", "added noise σ")]
    fig, ax = plt.subplots(1, 4, figsize=(10.5, 2.9), sharey=True)
    clean = d[d.degradation == "clean"].groupby("model").frame_auc.mean()
    for a, (kind, label) in zip(ax, fam):
        for model, g in d.groupby("model"):
            sub = g[g.degradation == kind].groupby("level").frame_auc.mean().sort_index()
            a.plot(list(sub.index), list(sub.values), marker="o", ms=3, lw=1.8 if model.startswith("CNN") else 1.0,
                   color="k" if model.startswith("CNN") else None, label=model)
        a.axhline(0.5, color="grey", ls="--", lw=0.8)
        a.set_xlabel(label)
        if kind == "jpeg":
            a.invert_xaxis()
    ax[0].set_ylabel("test frame AUC (trained on clean)")
    ax[0].set_ylim(0, 1.05)
    ax[-1].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(ASSETS / "bench_robustness.png", dpi=150)
    plt.close(fig)


def fig_aggregation(d):
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
    a = d[d.n_frames == 16].groupby(["method", "frac"]).video_auc.mean().unstack("frac")
    for m in AGGREGATORS:
        ax[0].plot(a.columns, a.loc[m], marker="o", ms=3, lw=2 if m == "window_peak" else 1,
                   label=m)
    ax[0].set_xlabel("share of the fake video's frames that are manipulated")
    ax[0].set_ylabel("video ROC-AUC (16 frames)")
    ax[0].set_xscale("log")
    ax[0].set_xticks([0.1, 0.25, 0.5, 1.0], ["0.1", "0.25", "0.5", "1.0"])
    b = d[d.frac == 0.25].groupby(["method", "n_frames"]).video_auc.mean().unstack("n_frames")
    for m in AGGREGATORS:
        ax[1].plot(b.columns, b.loc[m], marker="o", ms=3, lw=2 if m == "window_peak" else 1, label=m)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(list(b.columns), [str(c) for c in b.columns])
    ax[1].set_xlabel("frames sampled per video (25 % of them manipulated)")
    ax[1].legend(fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(ASSETS / "bench_aggregation.png", dpi=150)
    plt.close(fig)


def fig_cnn(d):
    d = d[d.strength == 1.0].set_index("model")
    order = [m for m in ("baseline:fft_color", "CNN:resnet18", "CNN:mobilenet_v2", "CNN:efficientnet_b0") if m in d.index]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    w = 0.2
    for i, (col, lab) in enumerate((("frame_auc", "frame AUC"), ("video_auc", "video AUC"),
                                    ("video_bal_acc", "video bal. acc @ 0.5"),
                                    ("video_bal_acc_tuned", "video bal. acc @ val-tuned cut"))):
        ax.bar(x + (i - 1.5) * w, d.loc[order, col], w, label=lab)
    ax.set_xticks(x, [o.replace("baseline:", "baseline\n").replace("CNN:", "CNN\n") for o in order])
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=6, ncol=2, loc="lower left")
    ax.set_title("random-init CNNs vs FFT baseline (cue strength 1.0)")
    fig.tight_layout()
    fig.savefig(ASSETS / "bench_cnn.png", dpi=150)
    plt.close(fig)


def fig_explain(d):
    g = d.groupby("method").agg(energy=("energy_in_patch", "mean"), area=("area_share", "mean"),
                                hit=("pointing_hit", "mean"))
    g["lift"] = g.energy / g.area
    order = ["random", "centre_prior", "grad_cam", "occlusion"]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    ax.bar(order, g.loc[order, "lift"], color=["#999", "#bbb", "#4c78a8", "#f58518"])
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_ylabel("heat-map energy inside patch\n÷ chance (log)")
    for i, m in enumerate(order):
        ax.text(i, g.loc[m, "lift"] * 1.1, f"{g.loc[m, 'lift']:.1f}×", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(ASSETS / "bench_explain.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def build_report() -> None:
    base = pd.read_csv(RES / "baselines.csv")
    rob = pd.read_csv(RES / "robustness.csv")
    agg = pd.read_csv(RES / "aggregation.csv")
    aggf = pd.read_csv(RES / "aggregation_frame_auc.csv")
    cnn = pd.read_csv(RES / "cnn_archs.csv")
    det = pd.read_csv(RES / "detectors.csv")
    exp = pd.read_csv(RES / "explain.csv")
    for f, d in ((fig_baselines, base), (fig_robustness, rob), (fig_aggregation, agg), (fig_cnn, cnn), (fig_explain, exp)):
        f(d)

    out = ["# Benchmark report", "",
           "Generated by `python benchmarks/run_benchmarks.py report` from `benchmarks/results/*.csv`.",
           "All data are **synthetic** (a controllable up-sampling cue, see `benchmarks/synthetic.py`), CNNs start from "
           "**random weights**, and everything ran on one CPU core. These experiments compare *components and design "
           "choices*; they are **not** deepfake-detection accuracy on real data. Numbers are mean ± std over seeds "
           "(std omitted when < 0.0005).", ""]

    out += ["## 1. Classical baseline: which cues, which classifier, how subtle a cue?",
            "Test **frame** ROC-AUC, logistic regression, 3 seeds. Smaller strength = fainter manipulation.", "",
            _md(_pivot_pm(base[base.clf == "logreg"], "features", "strength", "frame_auc",
                          ["fft", "fft_color", "noise", "lbp", "ela", "blocks", "forensic", "all"])), "",
            "Same, **video** ROC-AUC (mean of the 8 frame probabilities per video):", "",
            _md(_pivot_pm(base[base.clf == "logreg"], "features", "strength", "video_auc",
                          ["fft", "fft_color", "noise", "lbp", "ela", "blocks", "forensic", "all"])), "",
            "Classifier choice (frame AUC, 3 seeds):", "",
            _md(base[base.features.isin(["fft_color", "all"])].groupby(["features", "clf", "strength"]).frame_auc
                .apply(_pm).unstack("strength")), "",
            "![baselines](../assets/bench_baselines.png)", ""]

    out += ["## 2. Robustness: train on clean crops, test on degraded ones",
            "Frame ROC-AUC, trained at cue strength 1.0 (so the CNN can learn it). Baselines: mean of 3 seeds; "
            "CNN: seed 0 only. **0.5 = chance; below 0.5 = the detector inverts** (calls fakes real).", ""]
    r = rob[rob.train_strength == 1.0].copy()
    r["condition"] = r.degradation + " " + r.level.astype(str)
    order = r.drop_duplicates("condition").condition.tolist()
    t = r.pivot_table(index="condition", columns="model", values="frame_auc").loc[order].round(3)
    out += [_md(t), "", "![robustness](../assets/bench_robustness.png)", ""]

    out += ["## 3. From frame scores to a video verdict",
            f"Per-frame model: noise-residual features, weak by design (frame AUC on manipulated vs real frames: "
            f"{aggf.frame_auc_on_manipulated.mean():.2f}). 30 real + 30 fake test videos per cell, 5 seeds. A *partial* "
            "fake has one contiguous manipulated stretch. Video ROC-AUC, 16 frames per video:", ""]
    a16 = agg[agg.n_frames == 16].groupby(["method", "frac"]).video_auc.mean().unstack("frac").loc[list(AGGREGATORS)].round(3)
    out += [_md(a16), "", "25 % of frames manipulated, by number of frames sampled:", ""]
    a25 = agg[agg.frac == 0.25].groupby(["method", "n_frames"]).video_auc.mean().unstack("n_frames").loc[list(AGGREGATORS)].round(3)
    out += [_md(a25), "",
            "Balanced accuracy at a fixed 0.5 cut (16 frames) - peak-style rules (`max`, `topk`, `window_peak`) "
            "need their own threshold, so AUC is the fair comparison:", "",
            _md(agg[agg.n_frames == 16].groupby(["method", "frac"]).video_bal_acc.mean().unstack("frac")
                .loc[list(AGGREGATORS)].round(3)), "",
            "![aggregation](../assets/bench_aggregation.png)", ""]

    out += ["## 4. CNN architectures (random init) vs the FFT baseline",
            "One seed, ResNet-18 / MobileNetV2 / EfficientNet-B0, 6 epochs, 96 px, ~350 training crops. "
            "'tuned' = threshold chosen on the validation split.", "",
            _md(cnn.sort_values(["strength", "model"], ascending=[False, True]).round(3), index=False), "",
            "![cnn](../assets/bench_cnn.png)", ""]

    out += ["## 5. Face detector (Haar cascade) on one real photograph",
            "`correct` = box overlaps the true face with IoU >= 0.5; `FP` = a box was returned but on the wrong "
            "place. One photo (scikit-image's astronaut), so this is illustrative. YuNet could not be tested in the "
            "sandbox (its model host was unreachable).", ""]
    det = det.assign(result=np.where(det.correct, "OK", np.where(det.detected, "FP", "miss")))
    for tname, g in det.groupby("transform", sort=False):
        out.append(f"* **{tname}**: " + ", ".join(f"{r.level:g} → {r.result} ({r.ms:.0f} ms)" for r in g.itertuples()))
    out.append("")

    e = exp.groupby("method").agg(n=("pointing_hit", "size"), pointing_hit_rate=("pointing_hit", "mean"),
                                  heat_inside_patch=("energy_in_patch", "mean"), patch_area_share=("area_share", "mean"))
    e["lift_over_chance"] = e.heat_inside_patch / e.patch_area_share
    out += ["## 6. Does the explanation point at the manipulation?",
            "A ResNet-18 learns a red square at a known random place; for each correctly flagged test fake the "
            "heat-map is scored. *Pointing hit*: peak within 8 px of the patch (lenient - a centre prior also hits, "
            "because patches lie near the middle). *Lift*: share of heat inside the patch divided by the patch's "
            "area share (1.0 = no better than chance).", "",
            _md(e.loc[["random", "centre_prior", "grad_cam", "occlusion"]].round(3)), "",
            "![explain](../assets/bench_explain.png)", "",
            "![examples](../assets/explain_grid_synthetic.png)", ""]
    (RES / "REPORT.md").write_text("\n".join(out), encoding="utf-8")
    print(f"-> {RES / 'REPORT.md'} and 5 figures in {ASSETS}")


if __name__ == "__main__":
    build_report()
