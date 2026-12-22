# Build Your Own ISP

A small web app that shows what happens inside a phone camera between the
sensor and the photo. Load a RAW file, move a slider through seven stages
(black level, demosaicing, white balance, colour matrix, gamma, ...) and compare
the result with the JPEG the phone made from the same shot. Every stage is
written from scratch in NumPy and OpenCV filters.

![demo](docs/demo.gif)

## Result

**My Malvar demosaicing reaches 35.8 dB PSNR on the 24 Kodak images, 5.5 dB better
than bilinear interpolation**, and the finished image is 9.0–20.8 ΔE from the
phone's own JPEG on five real RAW files.

## How to run

```bash
git clone https://github.com/william7608/Computer-vision.git
cd Computer-vision/build-your-own-isp
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860. Three phone RAW samples are included. You can also
upload a `.dng` from your phone, or any photo, whose Bayer mosaic is then simulated.

| Command | What it does |
|---|---|
| `python develop.py --input samples/pixel4a.json --out results` | Write every stage to files, no browser |
| `python get_data.py` | Download the Kodak images and 7 phone RAW files (about 120 MB) |
| `python evaluate.py` | Reproduce the tables below |
| `python make_demo.py` | Rebuild the images in `docs/` |
| `python -m pytest tests` | Unit tests (needs `pip install pytest`) |

## Pipeline

![stages](docs/stages.jpg)

*Left to right: stages 0 to 6, then the phone's JPEG. Stages 0–4 are brightened for
viewing, because linear sensor data looks almost black on a screen.*

| Stage | What it does |
|---|---|
| 0. Sensor mosaic | One value per pixel behind a red, green or blue filter |
| 1. Black level | Subtract the sensor's offset per Bayer position, scale to 0–1 |
| 2. Demosaic | Rebuild the missing colours: nearest, bilinear or Malvar-He-Cutler |
| 3. White balance | As shot, gray world, white patch or shades of gray. Saturated pixels stay white |
| 4. Colour matrix | Camera RGB → sRGB with the 3×3 matrix stored in the DNG |
| 5. Exposure + gamma | Auto-exposure to middle gray, smooth highlight roll-off, sRGB curve |
| 6. Denoise + sharpen | Bilateral filter, stronger on colour than on brightness, then unsharp mask |
| 7. Lens-shading correction (optional) | Radial polynomial gain map fit from a flat-field shot (or a smooth default) brightens the corners back up, closing one of the gaps to the phone's JPEG noted below |

## Evaluation

**Demosaicing.** Two of three colours are removed from each pixel of the 24 Kodak
images, rebuilt, and compared with the original. My bilinear version gives the same
score as OpenCV's, which is a good check that the code is right.

| Method | Mean PSNR | Worst image |
|---|---|---|
| nearest | 25.74 dB | 19.41 dB |
| bilinear | 30.26 dB | 23.65 dB |
| **Malvar** | **35.80 dB** | **29.23 dB** |
| OpenCV bilinear | 30.26 dB | 23.65 dB |
| OpenCV edge-aware | 30.28 dB | 23.79 dB |

**White balance.** Angle between each automatic estimate and the gains chosen by the
phone, over 7 RAW files.

| Method | Galaxy S10 | iPhone SE | iPhone XS | P30 Pro | Pixel 3a | Pixel 4a | Pixel 6 Pro | Mean |
|---|---|---|---|---|---|---|---|---|
| none | 18.2° | 20.9° | 21.0° | 17.3° | 18.0° | 18.7° | 17.6° | 18.8° |
| gray world | 7.6° | 3.4° | 1.3° | 5.9° | 0.8° | 3.9° | 9.3° | **4.6°** |
| white patch | 2.7° | 2.9° | 5.3° | 3.6° | 8.8° | 11.0° | 3.9° | 5.5° |
| shades of gray | 3.9° | 21.8° | 6.7° | 3.0° | 6.3° | 10.4° | 2.4° | 7.8° |

**Distance to the phone's JPEG** (mean CIELAB ΔE on 160×120 thumbnails, lower is
closer), for the five files that contain a preview.

| After stage | iPhone SE | iPhone XS | Pixel 3a | Pixel 4a | Pixel 6 Pro |
|---|---|---|---|---|---|
| 2. Demosaic | 34.7 | 47.6 | 39.5 | 36.4 | 48.0 |
| 3. White balance | 33.4 | 46.1 | 38.3 | 34.7 | 44.9 |
| 4. Colour matrix | 32.9 | 45.9 | 38.3 | 34.8 | 44.9 |
| 5. Exposure + gamma | 16.7 | 9.0 | 13.6 | 13.5 | 20.8 |
| 6. Denoise + sharpen | 16.6 | 9.0 | 13.6 | 13.5 | 20.8 |

**What the phone does that this does not**

- **Local tone mapping.** The Pixels brighten shadows and hold the sky at the same
  time. One global curve cannot, which is why they are further away.
- **Lens shading correction.** Corners stay darker here than in the phone's JPEG
  with stage 7 off; with it on (see `isp/shading.py`), a radial gain map closes
  most, not all, of the gap — real lenses also vignette asymmetrically.
- **Highlight recovery** and multi-frame noise reduction.
- The Pixel 3a and 6 Pro files do not expose a colour matrix to `rawpy`, so stage 4
  does nothing for them.
- The phone is a reference for taste, not the truth. A low ΔE means "looks like the
  phone", not "correct".

## Project structure

```
isp/
  raw.py        DNG and sample loading, Bayer simulation, pattern-safe binning
  demosaic.py   nearest, bilinear, Malvar
  color.py      white balance, colour matrix, exposure, tone curve
  shading.py    lens-shading (vignetting) correction
  pipeline.py   the stages in order
app.py          Gradio interface
develop.py  evaluate.py  get_data.py  make_samples.py  make_demo.py
samples/        three phone RAW samples
tests/          every demosaicer on all four Bayer patterns
```

## What I learned

I expected colour to be the big step, but most of the distance to a finished photo is
exposure and gamma: linear sensor data is simply very dark. Comparing with the phone's
JPEG also showed me how much modern phones rely on local tone mapping, because
my global curve matched the iPhone well and the Pixel 6 Pro poorly.

## Data credits

RAW files: raw.pixls.us, CC0 1.0. Kodak Lossless True Color Image Suite.
Demosaicing method: H. Malvar, L. He, R. Cutler, *High-quality linear interpolation for
demosaicing of Bayer-patterned color images*, ICASSP 2004.

## Built with

Python · NumPy · OpenCV · Gradio · rawpy — CSE381 Computer Vision, MSA University
(Capstone catalog project #11: Build-Your-Own-ISP Demo)
