# Smart Parking Counter

**GitHub:** [william7608](https://github.com/william7608)  
**Repository:** [Computer-vision](https://github.com/william7608/Computer-vision)

Watches a car park through one fixed camera and reports which bays are free, how
many are left and how the occupancy changes over the day. A single cheap camera
replaces a sensor in every bay. It runs on a CPU with classical features and a
linear model of 1,778 weights, with no deep network.

![demo](docs/demo.gif)

## Result

**95.3% of bay readings correct on five cameras the model never saw**
(77,827 readings, sun, clouds and rain), against 82.1% for the usual
edge-density threshold. The free-bay count is off by 1.3 of 34 bays on average.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python main.py --input samples/camera8_day --bays samples/camera8.csv --out results
```

It writes `results/occupancy.csv` (one row per frame, one column per bay), the
chart `results/occupancy.png` and the annotated frames.

| Command | What it does |
|---|---|
| `python mark_bays.py --frame cam.jpg --out cam.csv` | Mark the bays of your own camera once, with the mouse |
| `python main.py --input video.mp4 --bays cam.csv --every 5` | Process a video, one frame every 5 s |
| `python get_data.py` | Download CNRPark-EXT (1.1 GB) |
| `python train.py` | Refit the model |
| `python evaluate.py` | Reproduce the tables below |
| `python make_demo.py` | Rebuild the GIF and chart |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

## Pipeline

1. **Bay regions** are drawn once per camera and saved to a CSV.
2. **Light normalisation:** CLAHE on the L channel, so sun and shade share one
   Canny threshold.
3. **Seven readable features per bay:** edge density, gradient strength, contrast,
   dark area (shadow under the car), colour, how many cells of the bay contain
   edges, and edges in the centre.
4. **Background model in feature space:** every bay remembers its last 80
   readings, and its 15th percentile is "what this bay looks like empty". The
   classifier also sees the difference to it, so a branch or a painted line that
   is always there stops counting as a car. It needs no labels and only looks
   at the past.
5. **HOG descriptor**, contrast-normalised, to recognise car shapes behind fog or
   rain on the lens.
6. **Logistic regression** gives the probability that the bay is occupied.
7. **Temporal hysteresis:** above 0.7 the bay becomes occupied, below 0.3 free, and
   anything between keeps the previous state.
8. **Too-dark check:** when the frame is nearly black the last state is kept and
   marked `too_dark` in the CSV, because a number would be a guess.
9. **Dwell-time & overstay tracker:** each bay keeps a running count of how long
   it has stayed continuously occupied. Past a configurable limit (default 4 h)
   it is flagged `overstay` in the CSV and outlined in red on the annotated
   frames — turning a bay-state reading into something a parking manager can
   act on. See `parking/dwell.py`.

![occupancy](docs/day.png)

*Occupancy of one camera on 20 November 2015, as measured by the program.*

## Evaluation

Data: CNRPark-EXT, nine cameras watching the same car park from different
places from November 2015 to February 2016, about every 30 minutes. I fitted on
cameras 1, 3, 5, 7, chose settings by leaving one of those out at a time
(92.3% average), and scored once on cameras 2, 4, 6, 8, 9.

| Method | Accuracy | Empty bays correct | Occupied bays correct | Count error per frame |
|---|---|---|---|---|
| edge density, one threshold | 82.1% | 71.0% | 91.1% | 5.7 of 34 bays |
| 7 readable features | 91.4% | 87.6% | 94.6% | 2.7 of 34 bays |
| + difference to the empty bay | 92.2% | 88.9% | 94.9% | 2.4 of 34 bays |
| + HOG (final model) | 95.1% | 93.9% | 96.0% | 1.4 of 34 bays |
| + temporal hysteresis | **95.3%** | 94.6% | 95.9% | 1.3 of 34 bays |

| Weather | Readings | Accuracy | | Camera | Accuracy |
|---|---|---|---|---|---|
| sunny | 33,736 | 94.2% | | 2 | 94.3% |
| overcast | 23,874 | 96.8% | | 4 | 94.8% |
| rainy | 20,217 | 95.3% | | 6 | 95.8% |
| | | | | 8 | 95.7% |
| | | | | 9 | 94.8% |

**Limits**

- All nine cameras look at the same car park on the same days, so this shows
  that the model transfers to a new viewpoint, not to a new car park.
- Sunny days are the hardest. Tree shadows on empty asphalt look like texture.
- Frames are 30 minutes apart, which is why smoothing adds little here. On live
  video it can average over seconds.
- Published CNNs do better on this dataset. I kept a linear model because it is
  small, fast and can be inspected.

## Project structure

```
parking/
  bays.py        bay file
  features.py    readable features, empty-bay reference, HOG
  classifier.py  logistic regression
  smoothing.py   hysteresis
  dwell.py       per-bay dwell time + overstay flag
  monitor.py     frame in, bay states out
  draw.py        overlay and occupancy chart
main.py  mark_bays.py  get_data.py  dataset.py  train.py  evaluate.py  make_demo.py
models/bays.npz   the trained weights
samples/          one day from camera 8 (a test camera)
```

## What I learned

Looking at the misclassified bays taught me more than tuning did. The errors
were tree branches, hard shadows and cars behind a foggy lens, so I added a
per-bay memory of "empty" and a contrast-normalised descriptor, and each one
raised the accuracy on cameras that were left out.

## Data credits

CNRPark-EXT, G. Amato et al., *Deep learning for decentralized parking lot
occupancy detection*, Expert Systems with Applications, 2017. Released under the
[Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
`samples/` contains 21 of its frames and is not covered by the MIT licence.

## Built with

Python · OpenCV · NumPy · scikit-learn (training) — CSE381 Computer Vision, MSA University

## Repository

This project is included in [william7608/Computer-vision](https://github.com/william7608/Computer-vision).
(Capstone catalog project #7: Smart Parking Occupancy Counter)
