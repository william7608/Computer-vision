import cv2
import numpy as np


def overlay(img, left, right, cfg, offset=None):
    out = img.copy()
    h, w = img.shape[:2]
    y0, y1 = int((cfg.roi_top + 0.03) * h), int(cfg.roi_bottom * h)
    t = max(2, h // 120)
    warn = offset is not None and offset.status != "OK"
    if left is not None and right is not None:
        ys = np.array([y1, y0])
        pts = np.array([[left.x(y1), y1], [left.x(y0), y0], [right.x(y0), y0], [right.x(y1), y1]], np.int32)
        fill = out.copy()
        cv2.fillPoly(fill, [pts], (60, 60, 230) if warn else (90, 200, 60))
        out = cv2.addWeighted(fill, 0.35, out, 0.65, 0)
    for line, colour in ((left, (255, 160, 0)), (right, (0, 200, 255))):
        if line is not None:
            cv2.line(out, (int(line.x(y1)), y1), (int(line.x(y0)), y0), colour, t * 2, cv2.LINE_AA)
    s = h / 720
    if offset is not None:
        text = f"offset {offset.metres:+.2f} m   {offset.status}"
    else:
        text = "lane not fully visible"
    cv2.rectangle(out, (0, 0), (int(520 * s), int(52 * s)), (30, 30, 30), -1)
    cv2.putText(out, text, (int(14 * s), int(36 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.95 * s,
                (90, 90, 255) if warn else (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
    return out


def debug_view(img, frame):
    """2x2 grid: ROI, marking map, edges, left/right segments."""
    a = img.copy()
    cv2.polylines(a, [frame.stages["roi"]], True, (0, 255, 255), 3)
    b = cv2.cvtColor(frame.stages["markings"], cv2.COLOR_GRAY2BGR)
    c = cv2.cvtColor(frame.stages["edges"], cv2.COLOR_GRAY2BGR)
    d = (img * 0.5).astype(np.uint8)
    for side, col in (("left", (255, 160, 0)), ("right", (0, 200, 255))):
        for x1, y1, x2, y2, *_ in frame.stages["sides"][side]:
            cv2.line(d, (int(x1), int(y1)), (int(x2), int(y2)), col, 3, cv2.LINE_AA)
    return np.vstack([np.hstack([a, b]), np.hstack([c, d])])
