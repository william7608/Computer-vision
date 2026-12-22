"""
omr/review_packet.py

The grader's whole design point is "never silently mis-grade — flag it for a
human instead" (MULTI and REVIEW statuses). But flagging an item only helps if
someone can actually look at the flagged items quickly. Right now a human
would have to open each annotated sheet image one by one and hunt for the
coloured boxes. This script instead walks every graded sheet, pulls out just
the MULTI/REVIEW questions, crops a small image of each flagged bubble row,
and assembles all of them into one scrollable HTML page: student ID, question
number, status, measured ink ratios, and the crop, side by side. A human can
work through the whole exam's flagged items in one sitting instead of
re-opening dozens of full sheet images.

ASSUMED INTEGRATION POINTS (adjust to your real function names/signatures —
inferred from README.md's pipeline description, not read from your actual
source):
  - omr.pipeline.grade_sheet(image_path, key_path) -> an object or dict with
        .rectified        the flat 1000x1414 rectified image (numpy array)
        .questions        list of per-question records, each with:
                               number        int, 1-based question number
                               status        "OK" | "MULTI" | "REVIEW" | "BLANK"
                               selected      list of marked option letters
                               ink_ratios    dict: option letter -> ink ratio float
        .student_id       decoded student ID string
  - omr.layout.question_row_bbox(question_number) -> (x0, y0, x1, y1) pixel box
        in the rectified image's coordinate space, covering that question's
        full row of bubbles (with a little margin). This is the one function
        most likely to need a real replacement, since the README says
        layout.py is "the single source of truth for every module" — if it
        already exposes bubble centres per question, this is a small wrapper
        around that (centre +/- a fixed margin, clipped to image bounds).

If your actual grade_sheet() result shape differs, only build_entries() below
needs to change — the HTML assembly does not depend on it.

Usage:
    python -m omr.review_packet --key keys/quiz1_key.json --input samples --out results/review

Outputs:
    <out>/packet.html         one page, every flagged question, with crops
    <out>/crops/*.png         the individual row crops the page embeds
"""
import argparse
import glob
import html
import os

from PIL import Image


FLAGGED_STATUSES = {"MULTI", "REVIEW"}


def build_entries(image_paths, key_path):
    """Grades every sheet and returns a flat list of dicts, one per flagged
    question, each with a saved crop path and the metadata to display."""
    # ADAPT: swap for your real module path if different
    from omr.pipeline import grade_sheet
    from omr.layout import question_row_bbox

    entries = []
    for sheet_path in image_paths:
        result = grade_sheet(sheet_path, key_path)
        rectified = Image.fromarray(result.rectified)

        for q in result.questions:
            if q.status not in FLAGGED_STATUSES:
                continue
            x0, y0, x1, y1 = question_row_bbox(q.number)
            crop = rectified.crop((x0, y0, x1, y1))
            entries.append(
                {
                    "sheet": os.path.basename(sheet_path),
                    "student_id": result.student_id,
                    "question": q.number,
                    "status": q.status,
                    "selected": ", ".join(q.selected) if q.selected else "(none)",
                    "ink_ratios": q.ink_ratios,
                    "crop_image": crop,
                }
            )
    return entries


def write_packet(entries, out_dir):
    crops_dir = os.path.join(out_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)

    rows_html = []
    for i, entry in enumerate(entries):
        crop_name = f"{i:04d}_{entry['student_id']}_q{entry['question']}.png"
        entry["crop_image"].save(os.path.join(crops_dir, crop_name))

        ratios_str = ", ".join(
            f"{opt}: {ratio:.2f}" for opt, ratio in sorted(entry["ink_ratios"].items())
        )
        status_class = "status-multi" if entry["status"] == "MULTI" else "status-review"

        rows_html.append(
            f"""
            <tr>
              <td>{html.escape(entry['sheet'])}</td>
              <td>{html.escape(entry['student_id'])}</td>
              <td>{entry['question']}</td>
              <td class="{status_class}">{entry['status']}</td>
              <td>{html.escape(entry['selected'])}</td>
              <td class="ratios">{html.escape(ratios_str)}</td>
              <td><img src="crops/{crop_name}" alt="Q{entry['question']} crop"></td>
              <td><label><input type="checkbox"> resolved</label></td>
            </tr>"""
        )

    page = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Review packet — {len(entries)} flagged question(s)</title>
<style>
  body {{ font-family: -apple-system, sans-serif; margin: 2rem; color: #1a1a1a; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: middle; }}
  th {{ background: #f4f4f4; position: sticky; top: 0; }}
  img {{ max-height: 70px; display: block; }}
  .status-multi {{ color: #b3261e; font-weight: 600; }}
  .status-review {{ color: #a05a00; font-weight: 600; }}
  .ratios {{ font-family: monospace; font-size: 0.85em; }}
  caption {{ caption-side: top; text-align: left; font-size: 1.3em; margin-bottom: 1rem; }}
</style>
</head>
<body>
<table>
  <caption>Review packet — {len(entries)} flagged question(s) across all graded sheets</caption>
  <thead>
    <tr>
      <th>Sheet</th><th>Student ID</th><th>Q#</th><th>Status</th>
      <th>Marked</th><th>Ink ratios</th><th>Crop</th><th>Reviewed?</th>
    </tr>
  </thead>
  <tbody>
    {"".join(rows_html)}
  </tbody>
</table>
</body>
</html>"""

    out_path = os.path.join(out_dir, "packet.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True, help="path to the answer key JSON")
    parser.add_argument("--input", required=True, help="folder of sheet photos to grade")
    parser.add_argument("--out", required=True, help="output directory for the packet")
    args = parser.parse_args()

    image_paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png") for p in glob.glob(os.path.join(args.input, ext))
    )
    if not image_paths:
        raise SystemExit(f"no images found in: {args.input}")

    entries = build_entries(image_paths, args.key)
    if not entries:
        print("No MULTI or REVIEW questions found — nothing to put in a review packet.")
        return

    out_path = write_packet(entries, args.out)
    print(f"{len(entries)} flagged question(s) from {len(image_paths)} sheet(s) written to {out_path}")


if __name__ == "__main__":
    main()
