# Ring-Road Lane Detector

**GitHub:** [william7608](https://github.com/william7608)  
**Repository:** [Computer-vision](https://github.com/william7608/Computer-vision)

Finds the two lines of the car's own lane in dashcam video, shades the lane and
warns when the car drifts out of it. It uses **no neural network**: every
decision is a threshold, a line fit or a geometric rule that can be read and
checked, which matters for a safety system that has to explain itself.

![demo](docs/demo.gif)

## Result

**87.6% of lane points within 20 px and 82.6% of lines fully correct** on 72
held-out TuSimple highway clips (median error 6.6 px at 1280×720).
Runs at about 37 frames/s at 960×540 on a laptop CPU.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python main.py --input samples/highway.mp4 --out results/highway.mp4
```

This writes the annotated video and a CSV with the lateral offset of every frame.

| Command | What it does |
|---|---|
| `python main.py --input <video, folder or image> --config configs/udacity.json` | Detect lanes in your own footage |
| `python main.py ... --debug` | Write the 2×2 view of the internal stages instead |
| `python get_data.py` | Download the evaluation clips (about 400 MB) |
| `python evaluate.py --split test` | Reproduce the table below |
| `python make_demo.py` | Rebuild the GIF and the pipeline figure |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

For a new camera, copy a file in `configs/` and set the vanishing point
(`vp_x`, `vp_y`) and the ROI. They are fractions of the frame and are set once.

## Pipeline

![pipeline](docs/pipeline.png)

1. **Trapezoid ROI:** keep the road in front of the car.
2. **Stripe filter:** for each row compute `2·I(x) − I(x−d) − I(x+d) − |I(x−d) − I(x+d)|`,
   where `d` grows linearly from the horizon to the bonnet, as paint does in
   perspective. It is zero on a one-sided edge (shadow, car, kerb) and large on
   a thin bright stripe. It runs on gray and on a yellow channel.
3. **Canny, then `HoughLinesP`.**
4. **Left/right separation** by slope sign. A segment must also point at the
   vanishing point. Segments are merged by where they cross the bottom of the
   image, and the ego lane is the best-supported left/right pair with a
   plausible lane width.
5. **Temporal smoothing:** exponential moving average with a jump gate. One odd
   frame is ignored, five in a row are accepted as a real lane change, and a
   line survives 12 frames without paint.
6. **Departure warning:** offset between the image centre and the lane centre,
   in metres assuming a 3.7 m lane. It turns on at 0.55 m and off at 0.45 m, so
   it does not flicker.
7. **Confidence overlay:** a 0–100 trust score per frame, combining stripe-filter
   response strength with how many frames a line has survived without fresh
   paint. Drawn as a colour bar (green/amber/red) next to the lane shading, so
   the system visibly flags low confidence instead of silently guessing —
   useful on worn paint or the night-simulated clips. See `lanes/trust.py`.

## Evaluation

TuSimple gives 20-frame highway clips with the last frame labelled. Parameters
were tuned on 48 clips from one recording day (0313), whose labels also gave the vanishing point and lane
width, and then frozen before being scored once on
72 clips from three other days (0530, 0531, 0601). Only the two lines bounding
the ego lane count.

| Condition | Smoothing | Lines reported | Points within 20 px | Correct lines (≥85% of points) | Median error |
|---|---|---|---|---|---|
| day | off | 95.8% | 84.6% | 78.5% | 6.7 px |
| day | on | 99.3% | **87.6%** | **82.6%** | 6.6 px |
| simulated night | off | 96.5% | 83.6% | 76.4% | 6.8 px |
| simulated night | on | 100.0% | 86.0% | 81.2% | 6.7 px |

**Limits**

- The night rows are the same clips darkened with a headlight falloff and
  sensor noise. They test low light, not glare or wet roads, and I have no real
  night footage scored yet.
- The clips are American highways. Ring Road footage with worn or missing paint
  would be harder, and it needs its own config.
- Lines are straight, so on tight bends the far end drifts off the paint.
- The failures I looked at came from cracked concrete (a crack passes for a
  line), a dark car covering the paint, and a car in the middle of a lane
  change, where one line is almost vertical and breaks the left/right rule.
- The offset assumes the camera is mounted in the middle of the car.

## Project structure

```
lanes/
  detector.py    stripe filter, Canny, Hough, grouping, ego-lane choice
  tracker.py     temporal smoothing
  departure.py   offset in metres + warning
  trust.py       per-frame confidence score + overlay bar
  draw.py        overlay and stage view
main.py  evaluate.py  get_data.py  make_demo.py
configs/   one JSON per camera
samples/   one short highway clip
tests/
```

## What I learned

The textbook version (Canny straight on the gray image) got only about 4 in 10
points right on real highway frames, because concrete texture and tyre marks
make more edges than worn paint does. Putting geometry into the detector, with
a stripe filter that follows perspective and a vanishing-point check, more than
doubled that, far more than tuning Canny and Hough thresholds ever did.

## Data credits

- `samples/highway.mp4`: Udacity CarND-LaneLines-P1, MIT License.
- Evaluation clips: TuSimple lane detection benchmark (downloaded, not included here).

## Built with

Python · OpenCV · NumPy · Pillow — CSE381 Computer Vision, MSA University

## Repository

This project is included in [william7608/Computer-vision](https://github.com/william7608/Computer-vision).
(Capstone catalog project #2: Ring-Road Lane & Vehicle-Edge Detector)
