import numpy as np
import pytest

from safety_filter.metrics import (
    average_precision,
    calibration_error,
    recall_and_false_alarms,
    threshold_for_recall,
    wilson_interval,
)


def test_average_precision():
    crashed = np.array([True, False, True, False])
    assert average_precision(np.array([0.9, 0.1, 0.8, 0.2]), crashed) == pytest.approx(1.0)
    # Hits at ranks 1 and 3: (1/1 + 2/3) / 2.
    assert average_precision(np.array([0.9, 0.8, 0.7, 0.1]), crashed) == pytest.approx(5 / 6)
    # Identical scores say nothing, so the result is the base rate whatever the order.
    assert average_precision(np.ones(4), crashed) == pytest.approx(0.5)


def test_threshold_reaches_its_recall_target():
    rng = np.random.default_rng(0)
    risk, crashed = rng.random(5000), rng.random(5000) < 0.3
    threshold = threshold_for_recall(risk, crashed, 0.98)
    assert recall_and_false_alarms(risk >= threshold, crashed)[0] >= 0.98
    assert recall_and_false_alarms(risk >= threshold + 0.01, crashed)[0] < 0.98


def test_calibration_error():
    rng = np.random.default_rng(0)
    risk = rng.random(200_000)
    honest = rng.random(200_000) < risk
    assert calibration_error(risk, honest) < 0.01
    assert calibration_error(np.full(1000, 0.9), np.zeros(1000, dtype=bool)) == pytest.approx(0.9)


def test_wilson_interval_is_sensible_at_zero():
    low, high = wilson_interval(0, 100)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert 0.03 < high < 0.04
