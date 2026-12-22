"""Deepfake / face-swap frame detector (CSE381 Computer Vision capstone).

Pipeline: video -> sampled frames -> face crops -> classifier -> frame-level
probability -> video-level verdict (majority vote / mean probability).
"""

__version__ = "0.1.0"

LABELS = {"real": 0, "fake": 1}
LABEL_NAMES = {v: k for k, v in LABELS.items()}
