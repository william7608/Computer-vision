"""
Per-frame confidence score + colour-bar overlay.

Score (0-100) blends two signals the rest of the pipeline already produces:
  - stripe_strength: mean stripe-filter response under each fitted line
                      (how paint-like the pixels actually look)
  - age: frames since each line was last re-detected from paint
         (tracker.py already tracks this via its 12-frame survival rule)

Low stripe_strength or high age -> low confidence -> amber/red bar.
This makes the system's uncertainty visible instead of silently coasting
on stale or weak detections.
"""

import cv2
import numpy as np

MAX_AGE = 12          # matches tracker.py's survival limit
STRIPE_NORM = 255.0    # expected max stripe-filter response


def confidence_score(left_strength, right_strength, left_age, right_age):
    """Combine both lines' signal strength and age into one 0-100 score."""
    strength = (left_strength + right_strength) / 2.0
    strength_term = np.clip(strength / STRIPE_NORM, 0, 1)

    age = max(left_age, right_age)
    age_term = np.clip(1 - age / MAX_AGE, 0, 1)

    score = 100 * (0.6 * strength_term + 0.4 * age_term)
    return int(round(score))


def _color_for(score):
    if score >= 70:
        return (0, 200, 0)      # green, BGR
    if score >= 40:
        return (0, 170, 255)    # amber
    return (0, 0, 255)          # red


def draw_overlay(frame, score, x=20, y=20, w=200, h=18):
    """Draw a filled confidence bar with its numeric score in the corner."""
    cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), 1)
    fill_w = int(w * score / 100)
    cv2.rectangle(frame, (x, y), (x + fill_w, y + h), _color_for(score), -1)
    cv2.putText(frame, f"confidence {score}", (x, y + h + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
