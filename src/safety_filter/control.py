"""Driving: a goal seeker that proposes commands, and the filter that vetoes risky ones.

Every policy shares the same goal seeker and the same candidate commands. They differ only in
where the risk estimate comes from, so differences in the results can be put down to that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .dataset import HORIZON_STEPS, will_crash
from .model import RiskNet, features
from .robot import RobotSpec, rollout
from .world import World


@dataclass(frozen=True)
class State:
    world: World  # the true map, which only the oracle may look at
    pose: np.ndarray  # (3,)
    velocity: np.ndarray  # (2,)
    ranges: np.ndarray  # (beams,)


class RiskSource(Protocol):
    threshold: float

    def __call__(self, state: State, commands: np.ndarray) -> np.ndarray: ...


class NoFilter:
    """Never objects. Shows what the goal seeker does on its own."""

    threshold = 0.5

    def __call__(self, state: State, commands: np.ndarray) -> np.ndarray:
        return np.zeros(len(commands))


class ScanGeometry:
    """The classical answer: drive each command through the points the LiDAR just saw.

    It has no training data and no blind faith in a network, so it is the baseline to beat.
    """

    threshold = 0.5

    def __init__(self, spec: RobotSpec, margin: float = 0.05):
        self.spec, self.margin = spec, margin

    def __call__(self, state: State, commands: np.ndarray) -> np.ndarray:
        n = len(commands)
        ranges = np.broadcast_to(state.ranges, (n, self.spec.beams))
        velocity = np.broadcast_to(state.velocity, (n, 2))
        return self.batch(ranges, velocity, commands)

    def batch(self, ranges: np.ndarray, velocity: np.ndarray, commands: np.ndarray) -> np.ndarray:
        path = rollout(np.zeros((len(commands), 3)), velocity, commands, HORIZON_STEPS, self.spec)
        angles = self.spec.beam_angles
        x, y = ranges * np.cos(angles), ranges * np.sin(angles)
        gap = np.hypot(path[:, :, None, 0] - x[:, None], path[:, :, None, 1] - y[:, None])
        returned = ranges < self.spec.max_range - 3 * self.spec.range_noise
        gap = np.where(returned[:, None], gap, np.inf)
        return (gap.min(axis=(1, 2)) < self.spec.radius + self.margin).astype(float)


class Learned:
    def __init__(self, model: RiskNet, spec: RobotSpec):
        self.model, self.spec = model, spec
        self.threshold = float(model.threshold)

    def __call__(self, state: State, commands: np.ndarray) -> np.ndarray:
        n = len(commands)
        ranges = np.broadcast_to(state.ranges, (n, self.spec.beams))
        velocity = np.broadcast_to(state.velocity, (n, 2))
        return self.model.risk(features(ranges, velocity, commands, self.spec))


class Either:
    """Vetoes a command if the network or the geometry objects."""

    threshold = 1.0

    def __init__(self, learned: Learned, geometry: ScanGeometry):
        self.learned, self.geometry = learned, geometry

    def __call__(self, state: State, commands: np.ndarray) -> np.ndarray:
        # Dividing by its threshold puts the network's estimate on the same scale: 1 is a veto.
        learned = self.learned(state, commands) / self.learned.threshold
        return np.maximum(learned, self.geometry(state, commands))


class Oracle:
    """Simulates every command on the true map: the best any filter over this horizon can do."""

    threshold = 0.5

    def __init__(self, spec: RobotSpec):
        self.spec = spec

    def __call__(self, state: State, commands: np.ndarray) -> np.ndarray:
        pose = np.broadcast_to(state.pose, (len(commands), 3))
        velocity = np.broadcast_to(state.velocity, (len(commands), 2))
        return will_crash(state.world, pose, velocity, commands, self.spec).astype(float)


def candidate_commands(spec: RobotSpec, speeds: int = 5, turns: int = 11) -> np.ndarray:
    v = np.linspace(0.0, spec.max_speed, speeds)
    w = np.linspace(-spec.max_turn, spec.max_turn, turns)
    return np.stack(np.meshgrid(v, w, indexing="ij"), axis=-1).reshape(-1, 2)


def goal_cost(
    pose: np.ndarray, velocity: np.ndarray, goal: np.ndarray, commands: np.ndarray, spec: RobotSpec
) -> np.ndarray:
    """How poorly each command serves the goal. Knows nothing about obstacles."""
    n = len(commands)
    end = rollout(
        np.broadcast_to(pose, (n, 3)),
        np.broadcast_to(velocity, (n, 2)),
        commands,
        HORIZON_STEPS // 2,
        spec,
    )[:, -1]
    to_goal = goal - end[:, :2]
    bearing = np.arctan2(to_goal[:, 1], to_goal[:, 0]) - end[:, 2]
    off_course = np.abs((bearing + np.pi) % (2 * np.pi) - np.pi)
    return np.hypot(to_goal[:, 0], to_goal[:, 1]) + 0.3 * off_course


def choose(cost: np.ndarray, risk: np.ndarray, threshold: float) -> int:
    """The cheapest command judged safe, or the least risky one if none is."""
    safe = risk < threshold
    if not safe.any():
        return int(np.argmin(risk))
    return int(np.argmin(np.where(safe, cost, np.inf)))
