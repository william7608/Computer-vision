"""
Per-bay dwell time + overstay flag.

Built on top of smoothing.py's hysteresis states: every bay already reports
"occupied" / "free" / "too_dark" per frame. This module just accumulates how
long a bay has stayed continuously occupied and flags it once that passes a
configurable limit, turning a raw state into an actionable alert.
"""

OVERSTAY_SECONDS = 4 * 60 * 60  # 4 hours, override via set_limit()


def set_limit(seconds):
    global OVERSTAY_SECONDS
    OVERSTAY_SECONDS = seconds


class DwellTracker:
    """Call update() once per processed frame, per bay."""

    def __init__(self, bay_ids):
        self._dwell = {b: 0.0 for b in bay_ids}  # seconds continuously occupied

    def update(self, bay_states, seconds_since_last_frame):
        """
        bay_states: {bay_id: "occupied" | "free" | "too_dark"}
        Returns {bay_id: (dwell_seconds, overstay: bool)}.
        too_dark bays keep their running dwell time unchanged, matching the
        "keep last state" rule the rest of the pipeline already uses.
        """
        out = {}
        for bay_id, state in bay_states.items():
            if state == "occupied":
                self._dwell[bay_id] += seconds_since_last_frame
            elif state == "free":
                self._dwell[bay_id] = 0.0
            # "too_dark": leave dwell time as-is

            dwell = self._dwell[bay_id]
            out[bay_id] = (dwell, dwell >= OVERSTAY_SECONDS)
        return out


def draw_overstay(frame, bay_box, overstay):
    """Outline a bay's box in red when it has overstayed, green otherwise."""
    import cv2
    color = (0, 0, 255) if overstay else (0, 160, 0)
    x, y, w, h = bay_box
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    return frame
