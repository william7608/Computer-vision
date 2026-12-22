# Bubble-Sheet Exam Grader

Grades multiple-choice bubble sheets from an ordinary **phone photo**: it finds
the four corner markers, flattens the sheet with a homography, reads every
bubble, decodes the student ID, scores it against an answer key and produces
an item analysis of the whole exam. Marking quizzes by hand is slow and
error-prone, and a grader that quietly gets answers wrong is worse than none.
So this one **flags double marks, faint pencil and half-filled bubbles for a
human to check** and never guesses on them.

![demo](docs/demo.gif)

## Result

**99.8% question-level accuracy and 0 silent mis-grades** on 4,440 held-out
questions (150 synthetic phone photos, easy → hard). Sheet found in 98.7% of photos; review-flag
precision/recall 97.4% / 100%.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python grade.py --key keys/quiz1_key.json --input samples --out results
```

Look at `results/annotated/` (colour-coded sheets), `results/scores.csv`
and `results/item_analysis.csv`.

Other entry points:

| Command | What it does |
|---|---|
| `python make_template.py` | Writes the printable sheet to `template/answer_sheet.pdf` (A4, 300 dpi) |
| `python generate_samples.py --n 150 --out data/synthetic` | Makes synthetic phone photos of filled sheets, with ground truth |
| `python evaluate.py --data data/synthetic` | Measures accuracy against that ground truth → `results/evaluation.md` |
| `python make_demo.py` | Rebuilds `docs/demo.gif` and `docs/pipeline.png` |
| `python grade.py ... --debug` | Also saves marker-detection and threshold images |

To grade real sheets: print `template/answer_sheet.pdf`, photograph each
filled sheet from above (all four black squares visible), put the photos in a
folder and point `--input` at it. Write your key as JSON like
`keys/quiz1_key.json`.

## Diagnostics

Two extra tools, for speed and for the human side of "flag instead of
silently mis-grade":

```bash
# Per-stage latency (marker-find, rectify, bubble-read, end-to-end) and throughput
python -m omr.benchmark --key keys/quiz1_key.json --images samples/*.jpg --runs 20

# One page with every MULTI/REVIEW question across all sheets, cropped and
# laid out for a human to work through in one sitting instead of re-opening
# each annotated sheet image
python -m omr.review_packet --key keys/quiz1_key.json --input samples --out results/review
```

`benchmark.py` is the number to check before deciding whether this can run
live during an exam session or needs to be a batch job. `review_packet.py`
turns the review-flag design goal into an actual workflow: it pulls every
flagged question out of every graded sheet and puts them side by side in
`results/review/packet.html`, crop and ink ratios included, so a human
reviewer isn't hunting through dozens of full sheet images for the coloured
boxes.

## Pipeline

![pipeline](docs/pipeline.png)

1. **Find the corner markers:** grayscale → blur → divide by a morphological
   background estimate, so shadows and lighting gradients cancel → threshold →
   contours. A marker must be a solid convex 4-gon (`approxPolyDP`), which
   rules out filled bubbles. I then keep only groups of four whose quad aspect
   ratio and marker size match the template.
2. **Rectify:** `getPerspectiveTransform` maps the four marker centres onto
   their template positions, and `warpPerspective` turns the sheet into a
   flat 1000×1414 image.
3. **Check the warp:** adaptive threshold → circular contours of bubble size.
   Each expected bubble position snaps to the nearest detected contour. If
   fewer than 60% line up, the marker choice was wrong, so the next-best
   candidate is tried. This rejects a background blob that looks like a marker.
4. **Read each bubble:** inside 72% of the radius (so the printed ring is
   ignored) I measure the *ink ratio* (pixels darker than 50% of the local
   paper) and the *mean darkness*.
5. **Decide each question**, with the stretch goal of never silently
   mis-grading:

   | Bubbles in the row | Result |
   |---|---|
   | exactly one filled, nothing faint | answer read (`OK`) |
   | two or more filled | `MULTI`, scores 0 and is listed |
   | any faint or partly filled mark | `REVIEW`, sent to a human |
   | nothing | `BLANK` |

   A cleanly erased answer is too light to count, so "erase and change" works.
6. **Score and item analysis:** score per student, plus per-question
   *facility* (share of students correct), *upper-lower discrimination*
   (top 27% minus bottom 27%) and distractor counts. It flags items that are
   too hard, too easy, poorly discriminating, or where a wrong option beats the
   key. That last case usually means **the key itself is wrong**. The synthetic
   class has a deliberately miskeyed Q17, and the analysis catches it.

## Evaluation

I have no class of filled sheets yet, so `omr/synth.py` makes realistic ones.
It renders the real template, fills it like a simulated class (an
item-response model with student ability and question difficulty) and plants
every hard case on purpose: blanks, double marks, faint pencil, half-filled
bubbles and erased-then-changed answers. It then "photographs" the page with
random perspective, rotation up to 18°, uneven light, soft shadows, blur,
sensor noise, JPEG compression and textured table backgrounds. Every pixel's
ground truth is known, so the numbers below are exact.

I tuned on a separate development set (seed 7) and measured once on a held-out
set (seed 381):

| Difficulty | Sheets | Sheet found | Question accuracy | Student ID exact | Sheets with exact score |
|---|---|---|---|---|---|
| easy | 50 | 100% | 100.0% | 100% | 100% |
| medium | 50 | 100% | 100.0% | 100% | 100% |
| hard | 50 | 96% | 99.4% | 100% | 91.7% |
| **all** | **150** | **98.7%** | **99.8%** | **100%** | **97.3%** |

| Mark type | Expected result | Count | Correct |
|---|---|---|---|
| normal single mark | letter | 3739 | 100.0% |
| erased, then changed | new letter | 193 | 95.3% |
| blank | BLANK | 173 | 100.0% |
| double mark | MULTI | 124 | 100.0% |
| faint pencil | REVIEW | 132 | 100.0% |
| half-filled | REVIEW | 79 | 100.0% |

Marker-centre localisation error: mean 0.2–0.4 px, worst 0.9 px.

**Every miss is a safe miss.** The 9 wrong questions were erased answers whose
leftover smudge was dark enough to send the question to `REVIEW`, so a human
checks them and no wrong grade is recorded. The 2 sheets that were not found
are reported as `FAILED` (re-take the photo) and are not graded at random.

Full report, with the status confusion matrix: run `evaluate.py`; it writes `results/evaluation.md`.

**Limits:** synthetic photos are cleaner than the worst real ones (no folded
corners, motion blur or pens bleeding through), so the next step is a set of
10–20 real sheets filled by volunteers. The sheet must be roughly upright
(within ±45°), and all four markers must be visible.

## Project structure

```
omr/
  layout.py      sheet geometry: the single source of truth for every module
  template.py    renders the printable sheet
  rectify.py     marker detection + homography
  bubbles.py     bubble contours, fill measurement, OK/BLANK/MULTI/REVIEW decision
  analysis.py    scoring + item analysis
  pipeline.py    photo -> result, with the warp-verification fallback
  synth.py       synthetic phone-photo generator with ground truth
  viz.py         annotated output
  benchmark.py   per-stage latency and throughput
  review_packet.py  compiles flagged questions into one human-review page
grade.py  evaluate.py  generate_samples.py  make_template.py  make_demo.py
keys/      answer keys (JSON)
samples/   8 synthetic test photos (+ ground truth)
template/  printable answer sheet
```

## What I learned

The marker detector looked perfect until my first evaluation run: of twelve
sheets, two were not found and one was graded as nonsense. A textured background blob had out-competed a real
marker. Adding a geometric check plus "does the warped grid line up with the
printed bubbles?" fixed it, and it taught me to verify a homography instead of
trusting it. Writing the generator first also paid off: every bug I fixed
(centred text touching a marker, noise breaking bubble rings, `RETR_EXTERNAL`
hiding the ID bubbles inside their frame) showed up as a number in the
evaluation, not as an anecdote.

## Built with

Python · OpenCV · NumPy · Pillow — CSE381 Computer Vision, MSA University
(Capstone catalog project #5: Automated Bubble-Sheet Exam Grader)
