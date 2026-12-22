"""Image of a word -> text, optionally corrected with a word list."""
import numpy as np

from .alphabet import LETTERS
from .model import predict
from .segment import binarize, normalise, segment


def read_word(net, gray, words=None, device="cpu"):
    """Returns (letters as read, corrected word or None, boxes, probabilities)."""
    ink = binarize(gray)
    boxes = segment(ink)
    if not boxes:
        return "", None, [], np.zeros((0, len(LETTERS)))
    P = predict(net, np.stack([normalise(ink, b) for b in boxes]), device)
    raw = "".join(LETTERS[k] for k in P.argmax(1))
    return raw, (correct(P, words) if words else None), boxes, P


def correct(P, words, gap=-7.0, limit=6.0):
    """Word with the best alignment score. Substitutions cost the log-probability the
    network gave that letter, so a near miss (beh/teh) is cheap and an absurd one is not.
    Missing or extra segments cost a fixed `gap`. If even the best word is more than `limit`
    below the letters as read, the word is probably not in the list, and the letters stay."""
    L = np.log(np.maximum(P, 1e-6))
    best, score = None, -np.inf
    for w in words:
        if abs(len(w) - len(L)) > 2:
            continue
        idx = [LETTERS.index(c) for c in w]
        row = np.arange(len(idx) + 1) * gap
        for i in range(len(L)):
            new = np.empty_like(row)
            new[0] = row[0] + gap
            for j, k in enumerate(idx, 1):
                new[j] = max(row[j - 1] + L[i, k], row[j] + gap, new[j - 1] + gap)
            row = new
        if row[-1] > score:
            best, score = w, row[-1]
    if best is None or L.max(1).sum() - score > limit:
        return "".join(LETTERS[k] for k in P.argmax(1))
    return best
