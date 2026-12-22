"""Sheet geometry: the single source of truth shared by the template
renderer, the synthetic generator and the grader.

All coordinates are in "sheet units": the rectified sheet is SHEET_W x SHEET_H
pixels (A4 aspect ratio). The template is printed at any scale of this grid.
"""
import numpy as np

SHEET_W, SHEET_H = 1000, 1414          # A4 aspect ratio (1 : 1.414)

# Four solid black fiducial squares, one per corner.
MARKER_SIZE = 56
MARKER_MARGIN = 34                     # page edge -> marker outer edge
_mc = MARKER_MARGIN + MARKER_SIZE / 2
# Order everywhere in the project: TL, TR, BR, BL
MARKER_CENTERS = np.array([
    [_mc, _mc],
    [SHEET_W - _mc, _mc],
    [SHEET_W - _mc, SHEET_H - _mc],
    [_mc, SHEET_H - _mc],
], dtype=np.float32)

BUBBLE_R = 13
OPTIONS = "ABCDE"

# Answer block: 30 questions in two columns of 15.
NUM_QUESTIONS = 30
ROWS_PER_COL = 15
Q_COL_X = (170, 610)                   # x of the "A" bubble in each column
Q_STEP_X = 52
Q_Y0 = 700
Q_STEP_Y = 42

# Student-ID block: 6 digit columns x 10 rows (0-9).
ID_DIGITS = 6
ID_X0 = 640
ID_STEP_X = 48
ID_Y0 = 270
ID_STEP_Y = 34


def question_bubble_centers() -> np.ndarray:
    """Return array (NUM_QUESTIONS, len(OPTIONS), 2) of bubble centers."""
    c = np.zeros((NUM_QUESTIONS, len(OPTIONS), 2), np.float32)
    for q in range(NUM_QUESTIONS):
        col, row = divmod(q, ROWS_PER_COL)
        for o in range(len(OPTIONS)):
            c[q, o] = (Q_COL_X[col] + o * Q_STEP_X, Q_Y0 + row * Q_STEP_Y)
    return c


def id_bubble_centers() -> np.ndarray:
    """Return array (ID_DIGITS, 10, 2): [digit position, digit value]."""
    c = np.zeros((ID_DIGITS, 10, 2), np.float32)
    for d in range(ID_DIGITS):
        for v in range(10):
            c[d, v] = (ID_X0 + d * ID_STEP_X, ID_Y0 + v * ID_STEP_Y)
    return c
