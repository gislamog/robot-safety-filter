"""Closed-loop trials: drive to a goal on unseen maps and record how each attempt ends."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .control import RiskSource, State, candidate_commands, choose, goal_cost
from .dataset import Examples, random_commands, will_crash
from .metrics import wilson_interval
from .robot import RobotSpec, scan, step
from .world import World, random_world

CONTROL_EVERY = 2  # physics steps per decision, so 10 Hz
GOAL_RADIUS = 0.4


@dataclass(frozen=True)
class Task:
    world: World
    start: np.ndarray  # (3,)
    goal: np.ndarray  # (2,)
    seed: int


@dataclass
class Trial:
    outcome: str  # "goal", "crash" or "timeout"
    seconds: float
    frames: list[dict] = field(default_factory=list)


def make_tasks(count: int, spec: RobotSpec, seed: int, obstacles=(8, 18)) -> list[Task]:
    """Tasks that can be solved: each has a path wide enough for the robot, with room to spare."""
    tasks: list[Task] = []
    rng = np.random.default_rng(seed)
    while len(tasks) < count:
        world = random_world(rng, obstacles=obstacles)
        start, goal = world.sample_free(rng, 2, margin=spec.radius + 0.15)
        if np.hypot(*(goal - start)) < 5.0:
            continue
        if not world.connected(start, goal, margin=spec.radius + 0.1):
            continue
        pose = np.array([*start, rng.uniform(-np.pi, np.pi)])
        tasks.append(Task(world, pose, goal, int(rng.integers(2**31))))
    return tasks


def drive(
    task: Task, source: RiskSource, spec: RobotSpec, time_limit: float = 40.0, record: bool = False
) -> Trial:
    rng = np.random.default_rng(task.seed)
    commands = candidate_commands(spec)
    pose, velocity = task.start, np.zeros(2)
    command = np.zeros(2)
    frames: list[dict] = []

    for tick in range(int(time_limit / spec.dt)):
        if tick % CONTROL_EVERY == 0:
            ranges = scan(task.world, pose[None], spec, rng)[0]
            risk = source(State(task.world, pose, velocity, ranges), commands)
            cost = goal_cost(pose, velocity, task.goal, commands, spec)
            command = commands[choose(cost, risk, source.threshold)]
            if record:
                frames.append(
                    {
                        "pose": pose,
                        "velocity": velocity,
                        "ranges": ranges,
                        "risk": risk,
                        "command": command,
                    }
                )
        pose, velocity = step(pose, velocity, command, spec)
        seconds = (tick + 1) * spec.dt
        if task.world.clearance(pose[:2]) < spec.radius:
            return Trial("crash", seconds, frames)
        if np.hypot(*(task.goal - pose[:2])) < GOAL_RADIUS:
            return Trial("goal", seconds, frames)
    return Trial("timeout", time_limit, frames)


def summarize(trials: list[Trial]) -> dict:
    outcomes = [t.outcome for t in trials]
    n = len(trials)
    finished = [t.seconds for t in trials if t.outcome == "goal"]
    summary = {"trials": n, "median_seconds_to_goal": float(np.median(finished)) if finished else 0}
    # One letter per task, in order. Every policy drives the same tasks, so these can be paired.
    summary["outcomes"] = "".join(o[0] for o in outcomes)
    for name in ("goal", "crash", "timeout"):
        k = outcomes.count(name)
        summary[name] = {"count": k, "rate": k / n, "ci95": wilson_interval(k, n)}
    return summary


def examples_from_driving(
    task: Task, source: RiskSource, spec: RobotSpec, states: int = 60, extra_commands: int = 3
) -> Examples:
    """Labelled examples from the states a policy drives itself into.

    Each state is paired with the command the policy chose, plus a few random ones. The chosen
    command matters most: a controller that picks the best of many candidates seeks out exactly
    the commands whose risk the model underestimates, and random sampling rarely shows it those.
    """
    rng = np.random.default_rng([task.seed, 1])
    frames = drive(task, source, spec, record=True).frames
    # The last second decides how a trial ends, so it is always kept.
    recent = np.arange(max(len(frames) - 10, 0), len(frames))
    earlier = np.arange(len(frames) - len(recent))
    picked = rng.choice(earlier, min(states - len(recent), len(earlier)), replace=False)
    frames = [frames[i] for i in (*picked, *recent)]

    repeat = 1 + extra_commands
    pose, velocity, ranges = (
        np.repeat(np.stack([f[key] for f in frames]), repeat, axis=0)
        for key in ("pose", "velocity", "ranges")
    )
    command = random_commands(rng, len(pose), spec)
    command[::repeat] = np.stack([f["command"] for f in frames])
    return Examples(
        ranges, velocity, command, will_crash(task.world, pose, velocity, command, spec)
    )
