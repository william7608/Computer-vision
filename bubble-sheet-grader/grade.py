"""Grade a folder (or a single photo) of bubble sheets against an answer key.

Example:
    python grade.py --key keys/quiz1_key.json --input samples --out results

Outputs in --out:
    scores.csv          one row per sheet: id, score, review flags
    responses.csv       every question's read status per sheet
    item_analysis.csv   facility, discrimination and distractor counts
    annotated/          colour-coded rectified sheets
"""
import argparse
import csv
from pathlib import Path

import cv2

from omr import grade_image
from omr.analysis import item_analysis, load_key
from omr.rectify import MarkerNotFound
from omr.viz import draw_markers

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect(path: Path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", required=True, help="answer key JSON")
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", default="results")
    ap.add_argument("--debug", action="store_true", help="also save marker detection and threshold images")
    args = ap.parse_args()

    key = load_key(args.key)
    out = Path(args.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    if args.debug:
        (out / "debug").mkdir(exist_ok=True)

    files = collect(Path(args.input))
    if not files:
        raise SystemExit(f"no images found in {args.input}")

    graded, failed = [], []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            failed.append((p.name, "unreadable image"))
            continue
        try:
            res = grade_image(img, key)
        except MarkerNotFound as e:
            failed.append((p.name, str(e)))
            continue
        cv2.imwrite(str(out / "annotated" / p.name), res.annotated)
        if args.debug:
            cv2.imwrite(str(out / "debug" / f"{p.stem}_markers.jpg"), draw_markers(img, res.corners))
            cv2.imwrite(str(out / "debug" / f"{p.stem}_binary.png"), res.read["binary"])
        graded.append({"file": p.name, "answers": res.read["answers"], "id": res.read["student_id"],
                       "score": res.scored["score"], "scored": res.scored})
        s = res.scored
        flag = f"  REVIEW Q{s['review_questions']}" if s["needs_review"] else ""
        multi = f"  MULTI Q{s['multi_questions']}" if s["multi_questions"] else ""
        print(f"{p.name:32s} ID {res.read['student_id']}  {s['score']:2d}/{s['total']}{flag}{multi}")

    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "student_id", "score", "total", "percent", "needs_review",
                    "review_questions", "multi_questions"])
        for g in graded:
            s = g["scored"]
            w.writerow([g["file"], g["id"], s["score"], s["total"], s["percent"], s["needs_review"],
                        " ".join(map(str, s["review_questions"])), " ".join(map(str, s["multi_questions"]))])
        for name, why in failed:
            w.writerow([name, "", "", "", "", "FAILED: " + why, "", ""])

    with open(out / "responses.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "student_id"] + [f"Q{i + 1}" for i in range(len(key))])
        w.writerow(["KEY", ""] + key)
        for g in graded:
            w.writerow([g["file"], g["id"]] +
                       [d.choice if d.status == "OK" else d.status for d in g["answers"][:len(key)]])

    rows = item_analysis(graded, key)
    if rows:
        with open(out / "item_analysis.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    n_rev = sum(g["scored"]["needs_review"] for g in graded)
    print(f"\ngraded {len(graded)}/{len(files)} sheets, {n_rev} flagged for manual review, {len(failed)} failed")
    for name, why in failed:
        print(f"  FAILED {name}: {why}")
    flagged = [r for r in rows if r["flags"]]
    if flagged:
        if len(graded) < 20:
            print(f"note: item analysis on {len(graded)} sheets is noisy; trust it from ~30 sheets up")
        print("item analysis flags:")
        for r in flagged:
            print(f"  Q{r['question']:<3d} p={r['facility']:.2f}  D={r['discrimination']:+.2f}  {r['flags']}")
    print(f"results written to {out}/")


if __name__ == "__main__":
    main()
