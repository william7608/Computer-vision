"""Render the printable answer-sheet template."""
import cv2
import numpy as np

from . import layout as L

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX


def _text(img, s, xy, size, scale, color=0, thick=1, font=FONT, center=False):
    fs = size * scale
    th = max(1, int(round(thick * scale)))
    if center:
        (tw, tht), _ = cv2.getTextSize(s, font, fs, th)
        xy = (xy[0] - tw / (2 * scale), xy[1] + tht / (2 * scale))   # getTextSize is in output pixels
    p = (int(round(xy[0] * scale)), int(round(xy[1] * scale)))
    cv2.putText(img, s, p, font, fs, color, th, cv2.LINE_AA)


def _bubble(img, c, label, scale, ring=60, label_color=175):
    p = (int(round(c[0] * scale)), int(round(c[1] * scale)))
    cv2.circle(img, p, int(round(L.BUBBLE_R * scale)), ring,
               max(1, int(round(2 * scale))), cv2.LINE_AA)
    _text(img, label, c, 0.42, scale, label_color, 1, center=True)


def render_template(scale: float = 1.0, title: str = "CSE381 Computer Vision - Quiz Answer Sheet") -> np.ndarray:
    """Return a grayscale uint8 template at `scale` x sheet units.

    scale=2.48 gives an A4 page at 300 dpi.
    """
    W, H = int(round(L.SHEET_W * scale)), int(round(L.SHEET_H * scale))
    img = np.full((H, W), 255, np.uint8)
    s = scale

    # Fiducial markers
    half = L.MARKER_SIZE / 2
    for cx, cy in L.MARKER_CENTERS:
        p1 = (int(round((cx - half) * s)), int(round((cy - half) * s)))
        p2 = (int(round((cx + half) * s)), int(round((cy + half) * s)))
        cv2.rectangle(img, p1, p2, 0, -1)

    # Header
    _text(img, title, (L.SHEET_W / 2, 75), 0.75, s, 0, 2, FONT_B, center=True)
    _text(img, "MSA University - Faculty of Engineering", (L.SHEET_W / 2, 115), 0.55, s, 70, 1, center=True)
    cv2.line(img, (int(130 * s), int(140 * s)), (int(870 * s), int(140 * s)), 0, max(1, int(2 * s)))

    # Student info (left side)
    for i, lab in enumerate(["Name:", "Section:", "Date:"]):
        y = 200 + i * 60
        _text(img, lab, (100, y), 0.6, s, 0, 1)
        cv2.line(img, (int(200 * s), int((y + 5) * s)), (int(560 * s), int((y + 5) * s)), 120, max(1, int(s)))

    _text(img, "INSTRUCTIONS", (100, 410), 0.55, s, 0, 2)
    for i, line in enumerate([
        "- Use a dark pen or a soft pencil.",
        "- Fill the bubble completely.",
        "- Mark exactly ONE answer per question.",
        "- Erase cleanly to change an answer.",
        "- Do not write near the black squares.",
    ]):
        _text(img, line, (100, 445 + i * 30), 0.5, s, 40, 1)

    # Example of a correctly filled bubble
    _text(img, "Correct:", (100, 615), 0.5, s, 40, 1)
    ex = (215, 610)
    cv2.circle(img, (int(ex[0] * s), int(ex[1] * s)), int(L.BUBBLE_R * s), 20, -1, cv2.LINE_AA)

    # Student ID block
    idc = L.id_bubble_centers()
    x0 = idc[0, 0, 0] - 30
    x1 = idc[-1, 0, 0] + 25
    _text(img, "STUDENT ID", ((x0 + x1) / 2, 185), 0.6, s, 0, 2, center=True)
    box_h = 30
    for d in range(L.ID_DIGITS):
        cx = idc[d, 0, 0]
        p1 = (int((cx - 18) * s), int(205 * s))
        p2 = (int((cx + 18) * s), int((205 + box_h) * s))
        cv2.rectangle(img, p1, p2, 90, max(1, int(s)))
        for v in range(10):
            _bubble(img, idc[d, v], str(v), s)
    cv2.rectangle(img, (int(x0 * s), int(165 * s)),
                  (int(x1 * s), int((idc[0, -1, 1] + 25) * s)), 0, max(1, int(2 * s)))

    # Answer block
    qc = L.question_bubble_centers()
    _text(img, "ANSWERS", (L.SHEET_W / 2, 655), 0.6, s, 0, 2, center=True)
    for col in range(2):
        for o, letter in enumerate(L.OPTIONS):
            x = L.Q_COL_X[col] + o * L.Q_STEP_X
            _text(img, letter, (x, L.Q_Y0 - 32), 0.5, s, 0, 1, FONT_B, center=True)
    for q in range(L.NUM_QUESTIONS):
        y = qc[q, 0, 1]
        _text(img, f"{q + 1:2d}.", (qc[q, 0, 0] - 70, y + 6), 0.55, s, 0, 1, FONT_B)
        for o, letter in enumerate(L.OPTIONS):
            _bubble(img, qc[q, o], letter, s)

    _text(img, "Sheet v1 - do not photocopy at reduced size", (L.SHEET_W / 2, 1335), 0.42, s, 120, 1, center=True)
    return img
