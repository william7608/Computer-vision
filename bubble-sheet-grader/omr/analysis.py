"""Scoring against an answer key and classical item analysis."""
import json

import numpy as np

from . import layout as L
from .bubbles import STATUS_OK, STATUS_MULTI, STATUS_REVIEW


def load_key(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    key = [a.strip().upper() for a in data["answers"]]
    if len(key) > L.NUM_QUESTIONS:
        raise ValueError(f"key has {len(key)} answers, sheet supports {L.NUM_QUESTIONS}")
    bad = [a for a in key if a not in L.OPTIONS]
    if bad:
        raise ValueError(f"invalid options in key: {bad}")
    return key


def score_sheet(answers, key):
    """Return dict with score, per-question correctness and review flags."""
    correct = []
    for dec, k in zip(answers, key):
        correct.append(dec.status == STATUS_OK and dec.choice == k)
    review = [i + 1 for i, d in enumerate(answers[:len(key)]) if d.status == STATUS_REVIEW]
    multi = [i + 1 for i, d in enumerate(answers[:len(key)]) if d.status == STATUS_MULTI]
    return {
        "score": int(sum(correct)),
        "total": len(key),
        "percent": round(100.0 * sum(correct) / len(key), 1),
        "correct": correct,
        "review_questions": review,
        "multi_questions": multi,
        "needs_review": bool(review),
    }


def item_analysis(sheet_results, key, group_frac: float = 0.27):
    """Facility (difficulty) index, upper-lower discrimination index and
    distractor counts for each question.

    sheet_results: list of dicts with "answers" (list[Decision]) and "score".
    """
    n = len(sheet_results)
    if n == 0:
        return []
    corr = np.array([[d.status == STATUS_OK and d.choice == k
                      for d, k in zip(r["answers"], key)] for r in sheet_results], float)
    totals = np.array([r["score"] for r in sheet_results], float)
    order = np.argsort(-totals, kind="stable")
    g = max(1, int(round(group_frac * n)))
    upper, lower = order[:g], order[-g:]

    rows = []
    for q, k in enumerate(key):
        p = corr[:, q].mean()
        disc = corr[upper, q].mean() - corr[lower, q].mean()
        counts = {o: 0 for o in L.OPTIONS}
        counts.update(BLANK=0, MULTI=0, REVIEW=0)
        for r in sheet_results:
            d = r["answers"][q]
            counts[d.choice if d.status == STATUS_OK else d.status] += 1
        flags = []
        if p < 0.30:
            flags.append("too hard")
        if p > 0.90:
            flags.append("too easy")
        if disc < 0.20:
            flags.append("low discrimination")
        if any(counts[o] > counts[k] for o in L.OPTIONS if o != k):
            flags.append("distractor beats key - check key")
        rows.append({
            "question": q + 1,
            "key": k,
            "facility": round(float(p), 3),
            "discrimination": round(float(disc), 3),
            **{f"n_{o}": counts[o] for o in L.OPTIONS},
            "n_blank": counts["BLANK"],
            "n_multi": counts["MULTI"],
            "n_review": counts["REVIEW"],
            "flags": "; ".join(flags),
        })
    return rows
