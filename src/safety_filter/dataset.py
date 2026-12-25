"""Labelled examples: a sensor reading, a command, and whether holding that command crashes.

Examples are grouped by map, and maps are never shared between splits. Two states from one map
can look nearly identical, so splitting by example would let the test set leak into training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import RobotSpec, rollout, scan
from .world import World, random_world

HORIZON_STEPS = 30  # 1.5 s at the default physics step


@dataclass(frozen=True)
class Examples:
    ranges: np.ndarray  # (N, beams), metres
    velocity: np.ndarray  # (N, 2), current speed and turn rate
    command: np.ndarray  # (N, 2), commanded speed and turn rate
    crashed: np.ndarray  # (N,), bool

    def __len__(self) -> int:
        return len(self.crashed)


def will_crash(
    world: World,
    pose: np.ndarray,
    velocity: np.ndarray,
    command: np.ndarray,
    spec: RobotSpec,
    steps: int = HORIZON_STEPS,
) -> np.ndarray:
    """Ground truth: does holding `command` touch anything within the horizon?"""
    path = rollout(pose, velocity, command, steps, spec)
    return (world.clearance(path[..., :2]) < spec.radius).any(axis=-1)


def random_commands(rng: np.random.Generator, count: int, spec: RobotSpec) -> np.ndarray:
    return np.column_stack(
        [
            rng.uniform(0.0, spec.max_speed, count),
            rng.uniform(-spec.max_turn, spec.max_turn, count),
        ]
    )


def sample_examples(
    world: World, count: int, spec: RobotSpec, rng: np.random.Generator
) -> Examples:
    position = world.sample_free(rng, count, margin=spec.radius)
    pose = np.column_stack([position, rng.uniform(-np.pi, np.pi, count)])
    velocity = random_commands(rng, count, spec)
    command = random_commands(rng, count, spec)
    # Stopping is what the filter falls back on, so it must be well represented.
    command[rng.random(count) < 0.1, 0] = 0.0
    return Examples(
        ranges=scan(world, pose, spec, rng),
        velocity=velocity,
        command=command,
        crashed=will_crash(world, pose, velocity, command, spec),
    )


def build_split(maps: int, per_map: int, spec: RobotSpec, seed: int) -> Examples:
    """Examples from `maps` fresh maps. A different seed gives entirely different maps."""
    parts = []
    for child in np.random.SeedSequence(seed).spawn(maps):
        rng = np.random.default_rng(child)
        parts.append(sample_examples(random_world(rng), per_map, spec, rng))
    return join(parts)


def join(parts: list[Examples]) -> Examples:
    fields = ("ranges", "velocity", "command", "crashed")
    return Examples(**{f: np.concatenate([getattr(p, f) for p in parts]) for f in fields})
