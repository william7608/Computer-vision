"""Measure grader accuracy against synthetic ground truth.

Example:
    python generate_samples.py --n 90 --out data/synthetic
    python evaluate.py --data data/synthetic
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from omr import grade_image
from omr.analysis import load_key
from omr.rectify import MarkerNotFound

FLAG = {"MULTI", "REVIEW"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--key", default="keys/quiz1_key.json")
    ap.add_argument("--report", default="results/evaluation.md")
    args = ap.parse_args()

    key = load_key(args.key)
    data = Path(args.data)
    gt_all = json.loads((data / "ground_truth.json").read_text(encoding="utf-8"))

    per_diff = defaultdict(lambda: defaultdict(list))
    per_type = defaultdict(list)
    confusion = defaultdict(int)
    tp = fp = fn = 0
    silent = 0
    for i, (name, gt) in enumerate(gt_all.items()):
        img = cv2.imread(str(data / name))
        D = per_diff[gt["difficulty"]]
        try:
            res = grade_image(img, key)
        except MarkerNotFound:
            D["located"].append(0)
            continue
        D["located"].append(1)
        D["corner_err"].append(float(np.linalg.norm(res.corners - np.array(gt["markers"]), axis=1).max()))
        D["id_ok"].append(res.read["student_id"] == gt["student_id"])

        true_score = 0
        for q, (g, p) in enumerate(zip(gt["answers"], res.read["answers"])):
            ok = g["status"] == p.status and g["choice"] == p.choice
            D["q_ok"].append(ok)
            per_type[g["type"]].append(ok)
            confusion[(g["status"], p.status)] += 1
            gflag, pflag = g["status"] in FLAG, p.status in FLAG
            tp += gflag and pflag
            fp += pflag and not gflag
            fn += gflag and not pflag
            # silent error: the grader is confident (OK) but wrong
            if p.status == "OK" and not (g["status"] == "OK" and g["choice"] == p.choice):
                silent += 1
            true_score += g["status"] == "OK" and g["choice"] == key[q]
        D["score_err"].append(abs(res.scored["score"] - true_score))
        print(f"\r{i + 1}/{len(gt_all)}", end="", flush=True)
    print()

    def pct(x):
        return f"{100 * np.mean(x):.1f}%" if len(x) else "-"

    lines = ["# Evaluation on synthetic photographed sheets", "",
             f"Sheets: {len(gt_all)} · questions per sheet: {len(key)} · data: `{data}`", "",
             "| Difficulty | Sheets | Sheet found | Max corner error (px) | Question accuracy | Student ID exact | Sheets with exact score |",
             "|---|---|---|---|---|---|---|"]
    allq, allid, allexact, alloc = [], [], [], []
    for diff in ["easy", "medium", "hard"]:
        D = per_diff.get(diff)
        if not D:
            continue
        exact = [e == 0 for e in D["score_err"]]
        lines.append(f"| {diff} | {len(D['located'])} | {pct(D['located'])} | "
                     f"{np.mean(D['corner_err']):.1f} (worst {np.max(D['corner_err']):.1f}) | "
                     f"{pct(D['q_ok'])} | {pct(D['id_ok'])} | {pct(exact)} |")
        allq += D["q_ok"]; allid += D["id_ok"]; allexact += exact; alloc += D["located"]
    lines.append(f"| **all** | {len(alloc)} | {pct(alloc)} | | **{pct(allq)}** | {pct(allid)} | {pct(allexact)} |")

    lines += ["", "## Accuracy by mark type", "", "| Mark type | Expected result | Count | Correct |", "|---|---|---|---|"]
    expect = {"single": "letter", "erased": "new letter", "blank": "BLANK", "multi": "MULTI",
              "faint": "REVIEW", "partial": "REVIEW"}
    for t in ["single", "erased", "blank", "multi", "faint", "partial"]:
        if per_type[t]:
            lines.append(f"| {t} | {expect[t]} | {len(per_type[t])} | {pct(per_type[t])} |")

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    lines += ["", "## Review flags (stretch goal)", "",
              f"- Flag precision: {100 * prec:.1f}%  ·  flag recall: {100 * rec:.1f}%",
              f"- Silent mis-grades (graded confidently but wrong): **{silent}** of {len(allq)} questions", "",
              "## Status confusion (rows = truth, cols = predicted)", "",
              "| truth \\ pred | OK | BLANK | MULTI | REVIEW |", "|---|---|---|---|---|"]
    for gs in ["OK", "BLANK", "MULTI", "REVIEW"]:
        lines.append(f"| {gs} | " + " | ".join(str(confusion[(gs, ps)]) for ps in ["OK", "BLANK", "MULTI", "REVIEW"]) + " |")

    report = "\n".join(lines) + "\n"
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(report, encoding="utf-8")
    print(report)
    print(f"report written to {args.report}")


if __name__ == "__main__":
    main()
