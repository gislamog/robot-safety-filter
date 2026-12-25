"""Scores for a risk estimate, written out so their definitions are visible."""

from __future__ import annotations

import numpy as np


def average_precision(risk: np.ndarray, crashed: np.ndarray) -> float:
    """Area under the precision-recall curve. Tied scores are counted as one threshold."""
    order = np.argsort(-risk, kind="stable")
    risk, crashed = risk[order], crashed[order]
    last_of_tie = np.append(np.diff(risk) != 0, True)
    hits = np.cumsum(crashed)[last_of_tie]
    flagged = np.arange(1, len(risk) + 1)[last_of_tie]
    recall = hits / max(hits[-1], 1)
    return float(np.sum(np.diff(recall, prepend=0.0) * hits / flagged))


def recall_and_false_alarms(flagged: np.ndarray, crashed: np.ndarray) -> tuple[float, float]:
    """Share of crashes that were flagged, and share of safe commands wrongly flagged."""
    return float(flagged[crashed].mean()), float(flagged[~crashed].mean())


def calibration_error(risk: np.ndarray, crashed: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: how far stated risk is from the observed crash rate."""
    which = np.minimum((risk * bins).astype(int), bins - 1)
    error = 0.0
    for b in range(bins):
        inside = which == b
        if inside.any():
            error += inside.mean() * abs(risk[inside].mean() - crashed[inside].mean())
    return float(error)


def threshold_for_recall(risk: np.ndarray, crashed: np.ndarray, target: float) -> float:
    """The highest threshold that still flags at least `target` of the crashes."""
    crash_risk = np.sort(risk[crashed])
    allowed_misses = int(np.floor((1.0 - target) * len(crash_risk) + 1e-9))
    return float(crash_risk[allowed_misses])


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a rate. Unlike the usual formula it behaves near 0% and 100%."""
    p = successes / trials
    scale = 1.0 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / scale
    spread = z * np.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2)) / scale
    return max(0.0, float(center - spread)), min(1.0, float(center + spread))
