"""traffic/speed.py — vehicle speed estimation (stretch goal).

Not yet wired into monitor.py. This is a drop-in sketch for the catalog's
stretch goal: "estimate rough vehicle speed using frame-to-frame
displacement and the calibrated camera geometry from Week 9."

It reuses the centroid history tracker.py already keeps per track, and
converts pixel displacement into real distance with a perspective scale
function (pixels-per-metre at a given frame row) — the same kind of
calibration used for ground-plane area estimates in the crowd-density
sibling project, just applied along the direction of travel instead of
across a whole frame.

To wire it in:
    1. Have tracker.py append each frame's centroid to a per-track history
       (a small deque is enough; this module only needs the last ~10-20 points).
    2. Build a `px_per_metre_at_row` function once per camera, the same way
       a counting-line config already encodes two reference points for that
       camera — e.g. two known real-world distances at two rows in the frame,
       linearly (or log-linearly) interpolated between them.
    3. Call speed_kmh(track.history, px_per_metre_at_row, fps) when a
       vehicle is counted, and add the result as a column in vehicles.csv.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class TrackPoint:
    """One frame's centroid for a tracked vehicle."""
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

    Args:
        history: the track's centroid positions, oldest first.
        px_per_metre_at_row: maps a pixel row (y) to the local
            pixels-per-metre scale at that row. Perspective means this
            scale varies with distance from the camera, so it should be
            calibrated per camera (e.g. from two reference points, the
            same way a counting line's geometry is set up).
        fps: the source video's frame rate.

    Returns:
        Estimated speed in km/h, or None if the track is too short
        (fewer than two points) or the scale is invalid everywhere sampled.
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
    metres_per_second = metres_per_frame * fps
    return metres_per_second * 3.6  # m/s -> km/h


def linear_px_per_metre(
    near_row: float, near_scale: float, far_row: float, far_scale: float
) -> Callable[[float], float]:
    """Build a px-per-metre lookup from two calibrated rows.

    near_row/far_row: pixel rows of a near and a far reference point.
    near_scale/far_scale: the pixels-per-metre scale measured at each
        (e.g. from a known lane width or a reference object's real size
        at that row).

    Returns a function interpolating (and extrapolating) linearly between
    them. Good enough for a rough stretch-goal estimate; a more careful
    version would use the same horizon/camera-height solve as a full
    ground-plane calibration.
    """
    if near_row == far_row:
        raise ValueError("near_row and far_row must differ")

    slope = (far_scale - near_scale) / (far_row - near_row)

    def scale_at(row: float) -> float:
        return near_scale + slope * (row - near_row)

    return scale_at
