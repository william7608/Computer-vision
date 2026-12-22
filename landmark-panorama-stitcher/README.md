# Landmark Panorama Stitcher

**GitHub:** [@william7608](https://github.com/william7608)  
**Repository:** [william7608/Computer-vision](https://github.com/william7608/Computer-vision)

Turns a handful of overlapping photos of a landmark into one wide image. You
can hand it the photos **in any order**: it works out which ones overlap, sorts
them, drops photos that do not belong, and blends the seams away. The homography
estimation (DLT, RANSAC, refinement) and the blending are written from scratch
in NumPy, so nothing important hides inside `cv2.Stitcher`.

![demo](docs/demo.gif)

## Result

**Median alignment error 0.07 px at 40% overlap, with every photo placed and
ordered correctly in 60 of 60 test sets** (20–50% overlap, 4 Egyptian scenes,
exact ground truth).

![result](docs/result.jpg)

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python stitch.py --input samples/giza --out results/giza.jpg
```

Put your own photos (about 40% overlap, turning on the spot) in a folder and
point `--input` at it.

| Command | What it does |
|---|---|
| `python stitch.py ... --projection flat` or `cylindrical` | Force a projection (default: automatic) |
| `python stitch.py ... --blend feather` or `none` | Compare blending methods |
| `python get_data.py` | Download the evaluation scenes and five real photo sets |
| `python evaluate.py` | Reproduce the tables below (about 4 minutes) |
| `python make_views.py --source data/alexandria.jpg --out samples/alex` | Cut a new test set with ground truth |
| `python make_demo.py` | Rebuild the images in `docs/` |
| `python -m pano.creative tiny-planet --input results/giza.jpg --out docs/giza_planet.jpg` | Render a "little planet" version of the result |
| `python -m pano.creative share-card --input results/giza.jpg --out docs/share_card.jpg --title "Giza Pyramid Panorama" --stat "Median alignment error 0.07 px at 40% overlap"` | Auto-build a square social share card |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

## Pipeline

1. **SIFT** keypoints with RootSIFT descriptors, matched between every pair of photos.
2. **Ratio test** (0.75), then one match per target point.
3. **RANSAC homography:** 4-point samples, normalised DLT, adaptive number of
   iterations, then Gauss-Newton on the reprojection error of all inliers.
4. **Automatic order:** verified pairs form a graph weighted by inlier count. Its
   maximum spanning tree says which neighbour to trust, the tree's centre becomes
   the reference photo, and photos outside the main component are dropped.
5. **Projection:** flat when it fits. If the sides would stretch more than 3× the
   focal length is recovered from the homographies and the photos are first
   wrapped on a cylinder.
6. **Inverse warping** onto one canvas, so there are no holes.
7. **Gain compensation** evens out exposure, then **multi-band blending** mixes
   low frequencies widely and details narrowly.

![matches](docs/matches.jpg)

*Nearest-neighbour matches before the ratio test: green agrees with the RANSAC
homography, red is rejected.*

## Creative extras

Two small, purely cosmetic post-processing steps live in `pano/creative.py`.
They never touch the geometry above — they just make a finished panorama more
fun to look at and easier to share, which is also what turns a milestone repo
into the kind of 20-second demo GIF / LinkedIn post the course's portfolio
guide recommends.

- **Tiny planet.** A from-scratch stereographic (polar) remap that curls the
  wide panorama into a circle, as if the horizon were wrapped around a small
  world (`--invert` gives the "tunnel" variant instead). Bilinear sampling is
  hand-written in NumPy, the same way the rest of the pipeline avoids hiding
  logic inside a library call.

  ```bash
  python -m pano.creative tiny-planet --input results/giza.jpg --out docs/giza_planet.jpg --size 900
  ```

  | Giza panorama | Little planet |
  |---|---|
  | ![result](docs/result.jpg) | ![planet](docs/giza_planet.jpg) |

- **Share card.** Composes a square, Instagram/LinkedIn-ready card straight
  from the panorama: a cropped thumbnail, the project title, the one-line
  headline metric, and a hashtag footer — so the "post this milestone"
  step is one command instead of manual cropping in an image editor.

  ```bash
  python -m pano.creative share-card \
    --input results/giza.jpg --out docs/share_card.jpg \
    --title "Giza Pyramid Panorama" \
    --stat "Median alignment error 0.07 px at 40% overlap"
  ```

Both functions can also be imported and called directly on the in-memory
panorama array right after blending, with no extra file round-trip:

```python
from pano.creative import tiny_planet, make_share_card
planet = tiny_planet(panorama_array)
```

## Evaluation

I needed exact ground truth, so `make_views.py` takes a published panorama,
treats it as a cylinder around the camera and renders "phone photos" from a
virtual camera that turns, tilts and rolls. Each photo gets its own exposure
(±15%) and noise, and the file order is shuffled. The true homography is then
known. Error is the mean distance between estimated and true positions over the
area both photos see.

| Overlap | Sets | All photos placed | Order correct | Pair error (median) | Pair error (90th pct) |
|---|---|---|---|---|---|
| 20% | 10 | 100% | 100% | 0.10 px | 1.40 px |
| 30% | 15 | 100% | 100% | 0.08 px | 1.25 px |
| 40% | 15 | 100% | 100% | 0.07 px | 1.20 px |
| 50% | 20 | 100% | 100% | 0.13 px | 0.67 px |

**Why both outlier filters are there** (neighbouring photos, 40% overlap):

| Ratio test | RANSAC | True matches in the input | Median error | Pairs under 3 px |
|---|---|---|---|---|
| off | off (least squares) | 38% | 1035 px | 0% |
| off | on | 38% | 0.09 px | 93% |
| 0.75 | off (least squares) | 99% | 41 px | 2% |
| 0.75 | on | 99% | 0.09 px | **96%** |

**Real photos** (OpenCV's stitching test sets, no ground truth, so this is the
inlier reprojection RMS):

| Set | Photos | Result | RMS per pair |
|---|---|---|---|
| boat (wide river view) | 6 | 6 placed, cylindrical | 0.48–1.48 px |
| budapest (folded map, two rows) | 6 | 6 placed, flat | 0.65–1.69 px |
| newspaper | 4 | 4 placed, flat | 0.22–0.36 px |
| prague (map) | 2 | 2 placed, flat | 0.26 px |
| aqueduct | 2 | 2 placed, flat | 0.26 px |

**Limits**

- The ground-truth photos have no parallax, moving people or lens distortion, so
  real photos give errors closer to the second table.
- Homographies are chained along the tree without bundle adjustment. Drift is
  invisible with 4–6 photos but would show in a full 360° loop, which is not
  closed.
- Moving objects in an overlap can be cut by the seam.
- The tiny-planet / share-card extras are artistic framing, not metrically
  correct projections — they assume the panorama's width spans a full
  360° for the wrap-around to look seamless, so a narrow (e.g. 2-photo)
  panorama will show a visible seam in the planet render.

## Project structure

```
pano/
  features.py     SIFT + ratio test
  homography.py   DLT, RANSAC, Gauss-Newton (NumPy only)
  blend.py        gain compensation, feather and multi-band blending
  stitcher.py     ordering, projection choice, warping, cropping
  creative.py     tiny-planet render + auto social share-card generator
stitch.py  evaluate.py  make_views.py  get_data.py  make_demo.py
samples/giza/     5 shuffled photos of Khafre's pyramid + ground truth
tests/
```

## What I learned

Seeing the ablation table made RANSAC click for me: with 99% correct matches,
plain least squares was still 41 px off, because a few wrong matches pull the
whole fit towards them. The other surprise was that the order of the photos falls
out for free once every pair has an inlier count. Adding `creative.py` afterwards
was a reminder that the stitched panorama is just another array once it is
built — remapping it into a little planet is the same bilinear-sampling idea
as the inverse warp in `stitcher.py`, just with polar coordinates instead of a
homography.

## Data credits

Scenes from Wikimedia Commons: *Giza pyramid complex - 360*, *Sphinx and the Great
Pyramid of Giza panorama* and *All pyramids of Giza panorama 2* by kallerna, and
*Alexandria panorama* by Wing (all CC BY-SA 3.0). Images in `samples/` and `docs/`
are derived from the first one and stay under CC BY-SA 3.0. Real photo sets:
OpenCV `opencv_extra`.

## Repository

Maintained in [william7608/Computer-vision](https://github.com/william7608/Computer-vision).

## Built with

Python · OpenCV · NumPy · Pillow — CSE381 Computer Vision, MSA University
(Capstone catalog project #3: Landmark & Campus Panorama Stitcher)
