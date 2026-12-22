# Junction Vehicle Counter

**GitHub:** [@william7608](https://github.com/william7608)  
**Repository:** [william7608/Computer-vision](https://github.com/william7608/Computer-vision)

![Python](https://img.shields.io/badge/python-3.10-blue)
![OpenCV](https://img.shields.io/badge/opencv-MOG2%20%2B%20Kalman-5C3EE8)
![Accuracy](https://img.shields.io/badge/count%20accuracy-87.6%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Status](https://img.shields.io/badge/status-student%20project-yellow)

**Replacing a clipboard, not a traffic engineer.** Somewhere there's still a person standing
at a junction with a tally counter, doing this by hand for an hour so a city can decide
whether a signal needs retiming. That's the job this takes over — and it runs on a laptop
CPU at 64 fps, so it's cheap enough to actually leave running on a junction for a week
instead of an hour. Background subtraction finds *that* something moved; a small CNN
decides *what* moved, which turns out to matter a lot at dusk, when a car's headlights
move more pixels than the car itself does.

![demo](docs/demo.gif)

## Result

**Count accuracy of 87.6% on six cameras that were not used for tuning or training**
(90.2% of the counts match a real vehicle, 83.1% of real vehicles are counted, 266 vehicles
in day, rain and night video), against 68.0% for background subtraction alone.
64 frames per second on a laptop CPU.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python main.py --input samples/junction.mp4 --config samples/junction.json --out results
```

It writes `results/counted.mp4` (the annotated video), `vehicles.csv` (time, line and type
of every counted vehicle) and `summary.csv`.

For your own camera, copy `samples/junction.json` and set the counting lines. Coordinates
are fractions of the frame: `[0.5, 0.5]` is the centre. `ignore` lists polygons to leave
out, such as a pavement or a distant queue.

| Command | What it does |
|---|---|
| `python get_data.py` | Download the needed parts of UA-DETRAC (about 2 GB) |
| `python evaluate.py` | Reproduce the tables below (`--motion-only` for the baseline) |
| `python train_classifier.py` | Retrain the CNN (`pip install -r requirements-train.txt`) |
| `python make_demo.py` | Rebuild the GIF |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

## Pipeline

```mermaid
flowchart LR
    A[Frame] --> B[MOG2 background<br/>subtraction, shadows dropped]
    B --> C[Morphology<br/>open + close]
    C --> D[Perspective-aware<br/>size filter]
    D --> E[Kalman tracker<br/>+ Hungarian matching]
    E --> F[MobileNetV3 crop<br/>classifier, every 3rd frame]
    F --> G{Label is 'road'?}
    G -- yes --> H[Drop track<br/>glare / shadow]
    G -- no --> I[Vote over<br/>last 8 frames]
    I --> J{Centroid path<br/>crosses line?}
    J -- yes --> K[✅ Count once<br/>by vehicle type]
```

1. **MOG2 background subtraction** marks the moving pixels. Its shadow label is dropped,
   so a car and its shadow do not become one wide vehicle.
2. **Morphology:** opening removes specks, closing joins windscreen, bonnet and roof.
3. **Size filter with perspective:** the smallest accepted blob shrinks towards the horizon.
4. **Tracking:** a constant-velocity Kalman filter per vehicle, matched to the new blobs
   with the Hungarian method. A track survives 12 frames without a blob.
5. **Classification:** every third frame the crop of each track goes through a MobileNetV3
   pretrained on ImageNet and fine-tuned on 30,000 crops, 9,400 of them plain road. The last eight votes are
   averaged. A fifth class, *road*, catches headlight glare and shadows, and tracks
   with that label are not counted. The network runs in OpenCV, so PyTorch is only
   needed for training.
6. **Line crossing:** a vehicle counts once when the path of its centre crosses the line.
   A second blob on a vehicle that was just counted is skipped.

## Evaluation

Data: UA-DETRAC, video of roads and junctions filmed from bridges, with every vehicle
annotated. The annotated boxes go through the same line-crossing rule, and a count is
correct when a real vehicle crosses that line within one second.

| Camera | Scene | Line | Real | Counted | Correct | Missed | Extra |
|---|---|---|---|---|---|---|---|
| 41073 | fast road, day | far | 65 | 49 | 49 | 16 | 0 |
| 41073 | fast road, day | near | 38 | 34 | 33 | 5 | 1 |
| 63544 | road, rain, pole in view | all lanes | 14 | 13 | 13 | 1 | 0 |
| 40712 | junction approach, day | main road | 22 | 23 | 20 | 2 | 3 |
| 40712 | junction approach, day | side road | 7 | 8 | 7 | 0 | 1 |
| 40854 | junction, day | left | 34 | 36 | 31 | 3 | 5 |
| 40854 | junction, day | right | 40 | 40 | 36 | 4 | 4 |
| 39771 | road, dusk, headlights | towards | 17 | 14 | 13 | 4 | 1 |
| 39771 | road, dusk, headlights | away | 1 | 2 | 1 | 0 | 1 |
| 39851 | road, night, headlights | towards | 24 | 21 | 15 | 9 | 6 |
| 39851 | road, night, headlights | away | 4 | 5 | 3 | 1 | 2 |

| Version | Precision | Recall | Count accuracy |
|---|---|---|---|
| MOG2 + tracking, every blob counts | 75.2% | 90.2% | 68.0% |
| + CNN and double-count check | **90.2%** | 83.1% | **87.6%** |

Count accuracy is one minus the sum of the per-line count errors divided by the real count.

**Vehicle type** was right for 92.3% of the 221 correct counts. Read that next to the fact
that 88.7% of them are cars:

| Real \ Predicted | car | van | bus | truck |
|---|---|---|---|---|
| car | 188 | 5 | 1 | 2 |
| van | 6 | 12 | 0 | 0 |
| bus | 2 | 0 | 4 | 0 |
| truck | 0 | 0 | 1 | 0 |

**How the test set came about.** The first test run counted 106 vehicles instead of 54
on a dusk camera (40962): every pair of headlights threw a moving patch of light on the
road. I moved that camera to the development set, added the *road* class and brought in
two new headlight cameras (39771, 39851) for the test. The four daytime test cameras were
also part of that first run, but no setting was chosen on them. Other sequences from the
test cameras were left out of the CNN training.

**Limits**

- Vehicles side by side or bumper to bumper merge into one blob. That is most of the
  missed vehicles on the far lanes of camera 41073.
- Night is still the weakest case: 9 of 24 approaching vehicles were missed on camera 39851.
- A vehicle that stops for a long time fades into the background model.
- Motorcycles are not a class, because UA-DETRAC does not annotate them. At a busy junction
  a cyclist is sometimes counted as a car. In the 20 s sample clip the program counts 48
  vehicles, the annotation has 40, and 39 of those match.
- The footage is from Beijing and Tianjin. It has not been tested on a Cairo junction, where
  microbuses, tuk-tuks and weaker lane discipline would need new crops.

## Project structure

```
traffic/
  detector.py    MOG2, morphology, size filter
  tracker.py     Kalman filter + Hungarian matching
  classifier.py  ONNX network, votes per track
  counter.py     line crossing
  monitor.py     frame in, counted vehicles out
  draw.py        overlay and table
  speed.py       sketch only, not wired in — see "Where this could go next"
main.py  evaluate.py  dataset.py  get_data.py  train_classifier.py  make_demo.py
configs/               counting lines of the evaluated cameras
models/vehicle_type.onnx   3.7 MB
samples/               20 s of a test camera with its configuration
```

## What I learned

Background subtraction detects change, not vehicles, and at dusk a beam of light on the
road changes more pixels than a dark car does. Giving the classifier a "this is just road"
answer fixed more than any threshold I tried in the detector. The bigger lesson was in how
the test set itself was built: the first run's 106-vs-54 failure on a dusk camera wasn't a
bug to patch quietly, it was a sign the dataset didn't yet represent the hard case — so the
fix was adding a camera and a class, not tuning a threshold until that one video behaved.

## Where this could go next

These are explicitly *not done* — honest next steps, not finished features:

- **Vehicle speed, not just counts.** The catalog brief for this project flags it directly:
  frame-to-frame displacement, converted through the same perspective geometry the counter
  already partly implies (vehicle size shrinks toward the horizon), gives a rough speed per
  vehicle almost for free. A sketch of what that module would look like is below as
  `traffic/speed.py` — it reuses the track history `tracker.py` already keeps, so it would
  slot in without touching the detector or classifier at all.
- **A motorcycle class.** UA-DETRAC doesn't annotate motorcycles, which is exactly the gap
  that would matter most on a real Cairo junction. Collecting a few hundred local crops
  (the same way the *road* class was added after the dusk failure) is a more realistic fix
  than hoping the existing four classes generalize.
- **Side-by-side / bumper-to-bumper splitting.** The biggest named failure mode (camera
  41073's far lane) is a blob-merging problem, not a classification one — worth trying
  a lightweight instance-split step (e.g. watershed on the blob, seeded by expected vehicle
  width at that row) before the size filter, rather than pushing more data at the CNN.
- **A Cairo pilot with ground truth.** Every number above is Beijing/Tianjin. Even one
  afternoon of hand-counted footage from a local junction would show whether the accuracy
  holds up against microbuses, tuk-tuks and the weaker lane discipline the limits section
  already flags as untested.

```python
# traffic/speed.py — sketch for the vehicle-speed stretch goal.
# Reuses the centroid history tracker.py already keeps per track; converts
# pixel displacement to real distance with the same perspective scale
# ground.py (crowd-density sibling project) uses to turn pixels into metres.

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class TrackPoint:
    frame_index: int
    centroid_px: tuple[float, float]


def _pixel_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def speed_kmh(
    history: list[TrackPoint],
    px_per_metre_at_row: Callable[[float], float],
    fps: float,
) -> Optional[float]:
    """Average speed over a track's recent history, in km/h.

    history: the track's centroid positions, oldest first (as kept by
        tracker.py while a vehicle is followed between frames).
    px_per_metre_at_row: maps a pixel row (y) to the local pixels-per-metre
        scale at that row, since perspective makes the scale vary with
        distance from the camera — calibrated the same way as the far/near
        reference points in a ground-plane setup.
    fps: the source video's frame rate.

    Returns None if the track is too short to estimate anything.
    """
    if len(history) < 2:
        return None

    total_metres = 0.0
    total_frames = 0
    for prev, curr in zip(history, history[1:]):
        dist_px = _pixel_distance(prev.centroid_px, curr.centroid_px)
        mid_row = (prev.centroid_px[1] + curr.centroid_px[1]) / 2
        scale = px_per_metre_at_row(mid_row)
        if scale <= 0:
            continue
        total_metres += dist_px / scale
        total_frames += curr.frame_index - prev.frame_index

    if total_frames == 0:
        return None

    metres_per_frame = total_metres / total_frames
    return metres_per_frame * fps * 3.6  # m/s -> km/h
```

## Data credits

UA-DETRAC: L. Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object
Detection and Tracking*, Computer Vision and Image Understanding, 2020. Licensed under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). The clip in `samples/`
(sequence MVI_40854, re-encoded) and `docs/demo.gif` (annotated) are derived from it, stay
under that licence and are not covered by the MIT licence.

## Repository

Maintained in [william7608/Computer-vision](https://github.com/william7608/Computer-vision).

## Built with

Python · OpenCV · NumPy · SciPy · PyTorch (training) — CSE381 Computer Vision, MSA University
(Capstone catalog project #16: Cairo Junction Vehicle Counter & Classifier)
