"""Drawing helpers for annotated outputs."""
import cv2
import numpy as np

from . import layout as L
from .bubbles import STATUS_OK, STATUS_MULTI, STATUS_REVIEW, STATUS_BLANK

GREEN, RED, BLUE, ORANGE, GRAY = (40, 170, 40), (40, 40, 220), (220, 120, 30), (0, 150, 255), (140, 140, 140)


def _p(c):
    return int(round(c[0])), int(round(c[1]))


def draw_markers(img, corners):
    out = img.copy()
    t = max(2, int(max(img.shape[:2]) / 400))
    cv2.polylines(out, [corners.astype(np.int32).reshape(-1, 1, 2)], True, (0, 220, 255), t, cv2.LINE_AA)
    for i, c in enumerate(corners):
        cv2.circle(out, _p(c), 6 * t, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(out, "TL TR BR BL".split()[i], (int(c[0]) + 8 * t, int(c[1]) + 4 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * t, (0, 0, 255), t, cv2.LINE_AA)
    return out


def annotate(rect_bgr, read, key, scored):
    """Colour-code every question on the rectified sheet.

    green ring  = marked and correct
    red ring    = marked and wrong (blue ring shows the right answer)
    orange box  = MULTI / REVIEW (needs a human)
    gray ring   = blank (blue ring shows the right answer)
    """
    out = rect_bgr.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    R = L.BUBBLE_R + 4
    qc = read["q_centers"]
    for q, (dec, k) in enumerate(zip(read["answers"], key)):
        ki = L.OPTIONS.index(k)
        if dec.status == STATUS_OK:
            ci = L.OPTIONS.index(dec.choice)
            if dec.choice == k:
                cv2.circle(out, _p(qc[q, ci]), R, GREEN, 3, cv2.LINE_AA)
            else:
                cv2.circle(out, _p(qc[q, ci]), R, RED, 3, cv2.LINE_AA)
                cv2.circle(out, _p(qc[q, ki]), R, BLUE, 2, cv2.LINE_AA)
        else:
            cv2.circle(out, _p(qc[q, ki]), R, BLUE if dec.status == STATUS_BLANK else GRAY, 2, cv2.LINE_AA)
            if dec.status in (STATUS_MULTI, STATUS_REVIEW):
                x0, y0 = qc[q, 0] - (R + 6, R + 4)
                x1, y1 = qc[q, -1] + (R + 6, R + 4)
                cv2.rectangle(out, _p((x0, y0)), _p((x1, y1)), ORANGE, 2)
                cv2.putText(out, dec.status, _p((x1 + 4, qc[q, 0, 1] + 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, ORANGE, 1, cv2.LINE_AA)

    # ID digits
    for d, dec in enumerate(read["id_decisions"]):
        if dec.status == STATUS_OK:
            cv2.circle(out, _p(read["id_centers"][d, int(dec.choice)]), R, GREEN, 2, cv2.LINE_AA)

    banner = f"ID {read['student_id']}   Score {scored['score']}/{scored['total']} ({scored['percent']}%)"
    if scored["needs_review"]:
        banner += "   REVIEW: Q" + ",".join(map(str, scored["review_questions"]))
    cv2.rectangle(out, (0, 0), (L.SHEET_W, 30), (30, 30, 30), -1)
    cv2.putText(out, banner, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out
