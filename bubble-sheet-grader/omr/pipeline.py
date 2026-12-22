"""End-to-end: photo -> markers -> rectified sheet -> decisions -> score."""
from dataclasses import dataclass

import numpy as np

from .analysis import score_sheet
from .bubbles import read_sheet
from .rectify import MarkerNotFound, find_markers, rectify
from .viz import annotate

# On a correctly rectified sheet nearly every printed bubble lines up with a
# detected circular contour; a wrong marker choice drops this to ~0-10%.
MIN_BUBBLE_MATCH = 0.6


@dataclass
class GradeResult:
    corners: np.ndarray
    rectified: np.ndarray
    read: dict
    scored: dict
    annotated: np.ndarray
    marker_debug: dict


def grade_image(img_bgr: np.ndarray, key: list[str]) -> GradeResult:
    """Grade one photo. Raises rectify.MarkerNotFound if the sheet is not found."""
    best, dbg = find_markers(img_bgr)
    best_match = 0
    for corners in [best] + dbg["alternatives"]:
        rect = rectify(img_bgr, corners)
        read = read_sheet(rect)
        best_match = max(best_match, read["bubbles_matched"])
        if read["bubbles_matched"] >= MIN_BUBBLE_MATCH * read["bubbles_total"]:
            scored = score_sheet(read["answers"], key)
            ann = annotate(rect, read, key, scored)
            return GradeResult(corners, rect, read, scored, ann, dbg)
    raise MarkerNotFound(f"rectification check failed: best candidate aligned only "
                         f"{best_match}/{read['bubbles_total']} bubbles")
