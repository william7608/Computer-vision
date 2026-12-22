"""Demosaicing from scratch. Every function maps an H x W mosaic to H x W x 3 RGB."""
import cv2
import numpy as np


def masks(shape, pattern):
    m = np.zeros((*shape, 3), np.float32)
    for i, c in enumerate(pattern):
        m[i // 2::2, i % 2::2, "RGB".index(c)] = 1
    return m


def nearest(raw, pattern):
    """Copy the closest sample of each colour inside the 2x2 block: fast, blocky."""
    h, w = raw.shape
    out = np.empty((h, w, 3), np.float32)
    for k, c in enumerate("RGB"):
        i = pattern.index(c)
        plane = raw[i // 2::2, i % 2::2]
        out[..., k] = np.repeat(np.repeat(plane, 2, 0), 2, 1)[:h, :w]
    return out


def bilinear(raw, pattern):
    """Average the 2 or 4 nearest samples of the missing colour."""
    m = masks(raw.shape, pattern)
    rb = np.float32([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
    g = np.float32([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
    out = np.empty((*raw.shape, 3), np.float32)
    for k, kernel in enumerate((rb, g, rb)):
        out[..., k] = cv2.filter2D(raw * m[..., k], -1, kernel, borderType=cv2.BORDER_REFLECT_101)
    return out


def malvar(raw, pattern):
    """Malvar-He-Cutler 2004: bilinear plus a correction from the colour that WAS
    measured at the pixel. Edges appear in all three channels at once, so the
    known channel says where the missing ones should bend."""
    m = masks(raw.shape, pattern)
    R, G, B = m[..., 0], m[..., 1], m[..., 2]
    f = lambda k: cv2.filter2D(raw, -1, np.float32(k) / 8, borderType=cv2.BORDER_REFLECT_101)
    g_at_rb = f([[0, 0, -1, 0, 0], [0, 0, 2, 0, 0], [-1, 2, 4, 2, -1], [0, 0, 2, 0, 0], [0, 0, -1, 0, 0]])
    same_row = f([[0, 0, .5, 0, 0], [0, -1, 0, -1, 0], [-1, 4, 5, 4, -1], [0, -1, 0, -1, 0], [0, 0, .5, 0, 0]])
    same_col = f([[0, 0, -1, 0, 0], [0, -1, 4, -1, 0], [.5, 0, 5, 0, .5], [0, -1, 4, -1, 0], [0, 0, -1, 0, 0]])
    opposite = f([[0, 0, -1.5, 0, 0], [0, 2, 0, 2, 0], [-1.5, 0, 6, 0, -1.5], [0, 2, 0, 2, 0], [0, 0, -1.5, 0, 0]])
    red_row = np.zeros_like(raw)
    red_row[pattern.index("R") // 2::2] = 1             # rows that contain red samples
    blue_row = 1 - red_row
    out = np.empty((*raw.shape, 3), np.float32)
    out[..., 1] = raw * G + g_at_rb * (R + B)
    out[..., 0] = raw * R + G * (same_row * red_row + same_col * blue_row) + opposite * B
    out[..., 2] = raw * B + G * (same_row * blue_row + same_col * red_row) + opposite * R
    return out


METHODS = {"nearest": nearest, "bilinear": bilinear, "malvar": malvar}
