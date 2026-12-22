# Crowd Density Estimator

**GitHub:** [@william7608](https://github.com/william7608)  
**Repository:** [william7608/Computer-vision](https://github.com/william7608/Computer-vision)

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/pytorch-VGG--16%20%2B%20CSRNet--style-ee4c2c)
![MAE](https://img.shields.io/badge/street%20MAE-9.5%20people-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Status](https://img.shields.io/badge/status-student%20project-yellow)

**The total can lie to you; the map can't.** A site-wide average of "2 people per square metre"
sounds fine right up until one corridor is packed at 6 while the plaza next to it sits empty —
the total hides exactly the thing that matters. That's the premise here: at a gathering like
Hajj, danger is local and it builds fast, so the tool doesn't just count heads, it says *where*
they're too tight and *how quickly* that's changing, zone by zone, frame by frame.

![demo](docs/demo.gif)

## Result

**Average error of 9.5 people on street photos (124 people per photo) and 60.3 on dense crowds
(433 per photo)**, on 498 test photos of ShanghaiTech. Counting from edges and texture alone
is off by 57.1 and 207.8.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision
pip install -r requirements.txt
python main.py --input samples/crowd_2.jpg --people 118:265,303:572 --out results
```

It prints the count, the highest density and the level, and saves the coloured picture.

`--people` gives the scale of the ground: the head and feet rows, in pixels, of two standing
people, one far and one near. Without it you still get the count and the heat map, but no
people per square metre.

| Command | What it does |
|---|---|
| `python main.py --input samples/mall.mp4 --window 30` | Video: count over time, chart and growth alarm |
| `python get_data.py` | Download ShanghaiTech and the Mall video (0.5 GB) |
| `pip install -r requirements-train.txt` | scikit-learn, for the next two commands |
| `python train.py` | Train (about 40 minutes on an RTX 4070 laptop GPU) |
| `python evaluate.py` | Reproduce the tables below |
| `python make_demo.py` | Rebuild the GIF |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

## Pipeline

```mermaid
flowchart LR
    A[Photo / video frame] --> B[Density network<br/>VGG-16 + dilated convs]
    B --> C[People per<br/>8x8 px cell]
    C --> D[Sum → total count]
    C --> E[Ground-plane calibration<br/>2 reference people]
    E --> F[People / m² per zone]
    F --> G{Zone level}
    G -- "< 2/m²" --> H[🟢 Safe]
    G -- "2-4/m²" --> I[🟡 Caution]
    G -- "> 4/m²" --> J[🔴 Overcrowded]
    D --> K[Growth alarm<br/>trend over last window]
    K -- ">25% rise" --> L[🚨 Alarm<br/>even if still 'safe']
```

1. **Baseline:** edge density, gradients and texture in 64 x 64 blocks, with a boosted-tree
   regression to people per block.
2. **Density network:** the first ten convolutions of VGG-16, pretrained on ImageNet, then five
   dilated convolutions. The output is people per 8 x 8 pixel cell, and its sum is the count.
   This is the idea of CSRNet with a narrower second half (9 million weights).
3. **Training target:** every marked head becomes a small blob of mass one. The loss compares
   cells and also the counts in larger blocks, so a head that is a few pixels off costs
   little and a missing head costs a lot.
4. **People per square metre:** on flat ground, body height in pixels grows linearly below the
   horizon. Two people are enough to solve for the horizon and the camera height, and from
   those comes the ground area behind each cell.
5. **Levels:** caution from 2 people per square metre and overcrowded from 4. Change them with
   `--limits`. The photo gets the worst level that at least 10% of the people stand in.
6. **Growth alarm:** a line is fitted to the counts of the last window. More than 25% growth
   raises the alarm, also when the density is still safe.

## Evaluation

MAE is the average error in people, RMSE weights large errors more.

| Test set | Photos | People per photo | Method | MAE | RMSE | Error as share of people |
|---|---|---|---|---|---|---|
| Part A, dense crowds | 182 | 433 | edges and texture | 207.8 | 305.3 | 48.0% |
| Part A, dense crowds | 182 | 433 | **network** | **60.3** | 95.0 | 13.9% |
| Part B, streets | 316 | 124 | edges and texture | 57.1 | 73.7 | 46.1% |
| Part B, streets | 316 | 124 | **network** | **9.5** | 15.2 | 7.7% |

The relative error in part A hardly depends on the size of the crowd: 14.0% below 250 people,
14.4% up to 600 and 13.5% above. Ten percent of the training photos were held back to
choose the best training step, and the test photos were scored once.

**A camera it was not trained for.** The Mall video shows a shopping centre, 500 frames, 31
people on average:

| Method | MAE | Correlation with the real count |
|---|---|---|
| edges and texture | 5.4 | 0.59 |
| network | 8.2 | 0.86 |

The network misses about eight people per frame almost all the time, so its total is worse
than the baseline's here, but it follows the ups and downs much better. That is what the growth
alarm needs: run on the estimated counts it finds 94 of the 102 alarm frames that the real
counts give, with 14 false ones.
The baseline finds 13. Its answers all lie between 23 and 35, close to the average.

![mall](docs/mall.png)

**Limits**

- The count on a new camera can be off by a constant share. Compare a few frames with a manual
  count before trusting the total.
- People per square metre is not validated, because no public photo comes with a measured ground
  area. The geometry is tested on a synthetic crowd with a known density. It assumes flat ground,
  a body height of 1.7 m and a lens of about 53 degrees.
- In `crowd_2.jpg` the network finds 389 of 470 people. Most of the missing ones are in the far
  rows, where heads overlap.
- Mannequins in a shop window are counted as people.
- The limits of 2 and 4 people per square metre are common rules of thumb. A safety plan for a
  real event needs a specialist, and this is a student project.
- No photo of the Hajj was used for training or testing.

## Project structure

```
crowd/
  model.py      density network
  classical.py  edge and texture baseline
  ground.py     people per square metre from two reference people
  levels.py     safety levels and growth alarm
  data.py       ShanghaiTech and Mall loaders
  draw.py       heat map, levels, chart
main.py  get_data.py  train.py  evaluate.py  make_samples.py  make_demo.py
models/density.pt   19 MB, half precision
samples/            three test photos and 80 frames of the Mall video
```

## What I learned

A model can be worse at the total and still more useful. On the unseen mall camera the simple
baseline had the smaller error, only because it always answered something near the average, and
it missed most of the moments when the place filled up. That's the trap of chasing MAE as the
only number: a model that never says anything surprising can look accurate on paper while being
useless for the one job that matters here — catching the moment things start going wrong. The
growth alarm's hit rate (94 of 102) mattered more to me than the headline MAE once I saw that.

## Where this could go next

These are explicitly *not done* — they're the honest next steps if I kept working on this:

- **Validate the ground-plane geometry against a real measured crowd**, not just a synthetic
  one. The people-per-square-metre numbers are the whole point of the safety levels, and right
  now they rest on an assumption (flat ground, 1.7 m height, a ~53° lens) that's never been
  checked against ground truth.
- **Per-zone alarms, not just per-frame.** The growth alarm currently looks at the whole frame's
  count; splitting the frame into corridors/zones and running the same trend-detection per zone
  would catch exactly the "one packed corridor, calm plaza" scenario the project opens with.
- **A second camera angle.** The Mall-video result shows the network's *total* count degrades on
  an unseen camera even though its *trend* stays reliable — worth testing whether a quick
  per-camera recalibration (a handful of manually-counted frames) closes that gap, since that's
  exactly what the README already recommends doing by hand.
- **Get this in front of someone who actually runs crowd safety.** The 2/4 people-per-m² limits
  are textbook defaults; a real deployment needs a specialist to sanity-check them against this
  specific pipeline's error profile, not just adopt them as-is.

## Data credits

- ShanghaiTech: Y. Zhang et al., *Single-Image Crowd Counting via Multi-Column Convolutional Neural
  Network*, CVPR 2016. `samples/crowd_*.jpg` are three of its test photos.
- Mall: K. Chen et al., *Feature Mining for Localised Crowd Counting*, BMVC 2012.
  `samples/mall.mp4` contains 80 of its frames.
- CSRNet, the model this one follows: Y. Li et al., CVPR 2018.
- Both datasets were published for research. The samples and the GIF are not covered by the MIT
  licence.

## Repository

Maintained in [william7608/Computer-vision](https://github.com/william7608/Computer-vision).

## Built with

Python · PyTorch · OpenCV · SciPy · scikit-learn — CSE381 Computer Vision, MSA University
(Capstone catalog project #17: Hajj/Umrah Crowd Density Estimator)
