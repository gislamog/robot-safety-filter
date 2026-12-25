"""The network that estimates crash risk from a LiDAR scan, the current motion and a command."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import Examples
from .robot import RobotSpec


class RiskNet(nn.Module):
    """A small MLP that outputs a logit; `risk` turns it into a calibrated probability.

    Inputs are scaled by the robot's known limits, not by statistics of the training data,
    so there is no separate scaler to save and nothing to go out of step at inference.
    """

    def __init__(self, beams: int, hidden: int = 256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(beams + 4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        # Fitted on validation data after training. It softens or sharpens every estimate
        # without changing their order.
        self.register_buffer("temperature", torch.ones(()))
        self.register_buffer("threshold", torch.tensor(0.5))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features).squeeze(-1)

    @torch.no_grad()
    def risk(self, features: np.ndarray) -> np.ndarray:
        logits = self(torch.from_numpy(features)) / self.temperature
        return torch.sigmoid(logits).numpy()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: Path) -> RiskNet:
        state = torch.load(path, weights_only=True)
        hidden, inputs = state["layers.0.weight"].shape
        model = cls(beams=inputs - 4, hidden=hidden)
        model.load_state_dict(state)
        return model.eval()


def features(
    ranges: np.ndarray, velocity: np.ndarray, command: np.ndarray, spec: RobotSpec
) -> np.ndarray:
    limits = np.array([spec.max_speed, spec.max_turn])
    # Nearness, so that a surface about to be hit gives a large input and open space gives zero.
    nearness = 1.0 - np.sqrt(ranges / spec.max_range)
    return np.concatenate([nearness, velocity / limits, command / limits], axis=1).astype(
        np.float32
    )


def example_features(examples: Examples, spec: RobotSpec) -> np.ndarray:
    return features(examples.ranges, examples.velocity, examples.command, spec)
