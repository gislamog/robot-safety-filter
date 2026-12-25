import numpy as np
import pytest

from safety_filter.dataset import build_split, will_crash
from safety_filter.robot import RobotSpec, rollout, scan, step
from safety_filter.world import World

SPEC = RobotSpec()
EMPTY = World(10.0, np.empty((0, 3)), np.empty((0, 5)))


def test_acceleration_limit_holds():
    _, velocity = step(np.zeros(3), np.zeros(2), np.array([1.2, 1.8]), SPEC)
    assert velocity == pytest.approx([SPEC.max_accel * SPEC.dt, SPEC.max_turn_accel * SPEC.dt])


def test_constant_turn_traces_a_circle():
    motion = np.array([1.0, 1.0])  # radius 1 m, centred on (0, 1)
    path = rollout(np.zeros(3), motion, motion, 120, SPEC)
    assert np.hypot(path[:, 0], path[:, 1] - 1.0) == pytest.approx(1.0, abs=1e-3)


def test_braking_too_late_still_crashes():
    """The reason the filter needs the current speed, and not just the command."""
    pose = np.array([10.0 - SPEC.radius - 0.2, 5.0, 0.0])  # 20 cm from the wall, facing it
    stop = np.zeros(2)
    assert will_crash(EMPTY, pose, np.array([1.2, 0.0]), stop, SPEC)
    assert not will_crash(EMPTY, pose, np.array([0.3, 0.0]), stop, SPEC)


def test_scan_is_noisy_but_in_range():
    pose = np.tile([5.0, 5.0, 0.0], (500, 1))
    ranges = scan(EMPTY, pose, SPEC, np.random.default_rng(0))
    assert ranges.shape == (500, SPEC.beams)
    assert ranges.min() >= 0 and ranges.max() <= SPEC.max_range
    assert 0 < ranges[:, SPEC.beams // 2].std()


def test_splits_repeat_with_a_seed_and_differ_across_seeds():
    a, b, c = (build_split(3, 50, SPEC, seed) for seed in (1, 1, 2))
    assert np.array_equal(a.ranges, b.ranges) and np.array_equal(a.crashed, b.crashed)
    assert not np.array_equal(a.ranges, c.ranges)
    assert 0 < a.crashed.mean() < 1
