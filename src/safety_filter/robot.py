"""The robot: how it moves, and what its LiDAR sees."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .world import World


@dataclass(frozen=True)
class RobotSpec:
    radius: float = 0.22  # m
    max_speed: float = 1.2  # m/s, forward only
    max_turn: float = 1.8  # rad/s
    max_accel: float = 1.5  # m/s^2
    max_turn_accel: float = 5.0  # rad/s^2
    dt: float = 0.05  # s, physics step

    beams: int = 36
    field_of_view: float = np.deg2rad(270)
    max_range: float = 5.0  # m
    range_noise: float = 0.02  # m, standard deviation
    dropout: float = 0.01  # chance that a beam returns nothing

    @property
    def beam_angles(self) -> np.ndarray:
        return np.linspace(-self.field_of_view / 2, self.field_of_view / 2, self.beams)


def step(
    pose: np.ndarray, velocity: np.ndarray, command: np.ndarray, spec: RobotSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Advance one physics step.

    `pose` is (..., 3) as x, y, heading. `velocity` and `command` are (..., 2) as forward speed
    and turn rate. The motors move velocity toward the command no faster than the acceleration
    limits allow, which is why a fast robot can be doomed whatever it is told to do next.
    """
    limit = np.array([spec.max_accel, spec.max_turn_accel]) * spec.dt
    velocity = velocity + np.clip(command - velocity, -limit, limit)
    middle = pose[..., 2] + 0.5 * velocity[..., 1] * spec.dt
    distance = velocity[..., 0] * spec.dt
    pose = np.stack(
        [
            pose[..., 0] + distance * np.cos(middle),
            pose[..., 1] + distance * np.sin(middle),
            pose[..., 2] + velocity[..., 1] * spec.dt,
        ],
        axis=-1,
    )
    return pose, velocity


def rollout(
    pose: np.ndarray, velocity: np.ndarray, command: np.ndarray, steps: int, spec: RobotSpec
) -> np.ndarray:
    """Poses visited while holding `command` for `steps` steps, shaped (..., steps, 3)."""
    path = []
    for _ in range(steps):
        pose, velocity = step(pose, velocity, command, spec)
        path.append(pose)
    return np.stack(path, axis=-2)


def scan(world: World, pose: np.ndarray, spec: RobotSpec, rng: np.random.Generator) -> np.ndarray:
    """Noisy LiDAR ranges for each pose: (N, 3) in, (N, beams) out."""
    ranges = world.raycast(pose[:, :2], pose[:, 2:3] + spec.beam_angles, spec.max_range)
    ranges = ranges + rng.normal(0.0, spec.range_noise, ranges.shape)
    ranges[rng.random(ranges.shape) < spec.dropout] = spec.max_range
    return np.clip(ranges, 0.0, spec.max_range)
