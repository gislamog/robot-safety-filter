"""The README's figures, drawn from saved results and a saved model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Affine2D

from .control import Either, Learned, NoFilter, RiskSource, ScanGeometry, candidate_commands
from .dataset import HORIZON_STEPS
from .evaluate import GOAL_RADIUS, Task, Trial, drive, make_tasks
from .model import RiskNet
from .robot import RobotSpec, rollout

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, OBSTACLE = "#257de0", "#f47230", "#b9bdc4"

NAMES = {
    "none": "No filter",
    "learned_random_states": "Network, random states only",
    "learned": "Network, plus its own driving",
    "scan_geometry": "LiDAR geometry (no learning)",
    "either": "Geometry and network together",
    "oracle": "Perfect knowledge of the map",
}


def draw_all(model_path: Path, results: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "font.size": 10})
    report = json.loads((results / "evaluation.json").read_text(encoding="utf-8"))
    draw_crash_rates(report["driving"], out / "crash-rates.png")
    spec = RobotSpec()
    geometry = ScanGeometry(spec, report["scan_geometry_margin_m"])
    source = Either(Learned(RiskNet.load(model_path), spec), geometry)
    draw_drive(source, spec, out / "drive.gif")


def draw_crash_rates(driving: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True, facecolor=SURFACE)
    titles = {
        "familiar": "Maps like the training maps",
        "crowded": "More crowded than any training map",
    }
    y = np.arange(len(NAMES))[::-1]
    for ax, (key, title) in zip(axes, titles.items(), strict=True):
        crash = [driving[key][policy]["crash"] for policy in NAMES]
        rate = 100 * np.array([c["rate"] for c in crash])
        low, high = 100 * np.array([c["ci95"] for c in crash]).T
        ax.barh(y, rate, height=0.5, color=BLUE)
        errors = np.maximum([rate - low, high - rate], 0)
        ax.errorbar(rate, y, xerr=errors, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
        for yi, r, h in zip(y, rate, high, strict=True):
            ax.text(h + 1.5, yi, f"{r:.1f}%", va="center", color=INK)
        ax.set_title(title, loc="left", fontsize=10, color=MUTED)
        ax.set_xlim(0, 105)
        ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.set_yticks(y, NAMES.values())
        ax.tick_params(length=0, colors=MUTED)
        ax.tick_params(axis="y", labelcolor=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    trials = driving["familiar"]["none"]["trials"]
    figure.suptitle(
        f"Drives that ended in a crash ({trials} per bar, with 95% intervals)",
        x=0.01, ha="left", fontsize=12, fontweight="bold",
    )  # fmt: skip
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def draw_drive(source: RiskSource, spec: RobotSpec, path: Path) -> None:
    """The same task twice: alone, the goal seeker crashes; with the filter, it arrives."""
    task, before, after = _telling_example(source, spec)
    commands = candidate_commands(spec)
    figure, axes = plt.subplots(1, 2, figsize=(9, 5.1), facecolor=SURFACE)
    panels = [
        _Panel(axes[0], "No filter", task, before, spec),
        _Panel(axes[1], "With the combined filter", task, after, spec, commands, source),
    ]
    axes[1].legend(
        handles=[
            Line2D([], [], color=BLUE, label="command judged safe"),
            Line2D([], [], color=ORANGE, label="command vetoed"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, -0.01), ncols=2, frameon=False,
    )  # fmt: skip
    figure.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.08, wspace=0.03)

    longest = max(len(before.frames), len(after.frames))
    animation = FuncAnimation(
        figure, lambda i: [p.show(i) for p in panels], frames=range(0, longest + 12, 1)
    )
    animation.save(path, writer=PillowWriter(fps=12), dpi=80)
    for panel in panels:
        panel.show(len(after.frames) // 2)
    figure.savefig(path.with_suffix(".png"), dpi=130)
    plt.close(figure)


def _telling_example(source: RiskSource, spec: RobotSpec) -> tuple[Task, Trial, Trial]:
    """A drive that shows the filter working. Chosen for clarity, so it is not evidence of how
    often that happens; the crash rates are."""
    for task in make_tasks(200, spec, seed=42):
        before = drive(task, NoFilter(), spec, record=True)
        if before.outcome != "crash" or before.seconds < 2:
            continue
        after = drive(task, source, spec, record=True)
        if after.outcome == "goal" and 7 < after.seconds < 11:
            return task, before, after
    raise RuntimeError("no suitable example found")


class _Panel:
    def __init__(self, ax, title, task, trial, spec, commands=None, source=None):
        self.trial, self.spec, self.commands, self.source = trial, spec, commands, source
        size = task.world.size
        ax.set(xlim=(0, size), ylim=(0, size), aspect="equal", xticks=[], yticks=[])
        ax.spines[:].set_color(OBSTACLE)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        for x, y, r in task.world.circles:
            ax.add_patch(Circle((x, y), r, color=OBSTACLE, linewidth=0))
        for x, y, half_w, half_h, theta in task.world.boxes:
            box = Rectangle((-half_w, -half_h), 2 * half_w, 2 * half_h, color=OBSTACLE, linewidth=0)
            box.set_transform(Affine2D().rotate(theta).translate(x, y) + ax.transData)
            ax.add_patch(box)
        ax.add_patch(Circle(task.goal, GOAL_RADIUS, fill=False, color=INK, linestyle="--"))
        ax.annotate("goal", task.goal, ha="center", va="center", fontsize=8)
        self.arcs = ax.add_collection(LineCollection([], linewidths=1.4, alpha=0.75))
        (self.hits,) = ax.plot([], [], ".", color=MUTED, markersize=4)
        (self.trail,) = ax.plot([], [], color=INK, linewidth=1.5)
        self.body = ax.add_patch(Circle((0, 0), spec.radius, color=INK, zorder=5))
        self.status = ax.text(
            0.98, 1.02, "", transform=ax.transAxes, ha="right", fontsize=11, fontweight="bold"
        )

    def show(self, index: int) -> None:
        frames = self.trial.frames
        done = index >= len(frames)
        index = min(index, len(frames) - 1)
        frame = frames[index]
        x, y, heading = frame["pose"]
        self.body.center = (x, y)
        self.trail.set_data(*np.array([f["pose"][:2] for f in frames[: index + 1]]).T)
        seen = frame["ranges"] < self.spec.max_range - 0.1
        angle = heading + self.spec.beam_angles[seen]
        ranges = frame["ranges"][seen]
        self.hits.set_data(x + ranges * np.cos(angle), y + ranges * np.sin(angle))
        if done:
            self.status.set_text({"crash": "Crashed", "goal": "Arrived"}[self.trial.outcome])
        else:
            self.status.set_text("")
        if self.source is not None:
            n = len(self.commands)
            paths = rollout(
                np.broadcast_to(frame["pose"], (n, 3)),
                np.broadcast_to(frame["velocity"], (n, 2)),
                self.commands, HORIZON_STEPS, self.spec,
            )  # fmt: skip
            self.arcs.set_segments(list(paths[:, :, :2]))
            vetoed = frame["risk"] >= self.source.threshold
            self.arcs.set_color(np.where(vetoed, ORANGE, BLUE))
