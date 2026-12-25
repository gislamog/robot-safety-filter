"""Training, then the two steps that make the output usable: calibration and a threshold."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .dataset import Examples
from .metrics import average_precision, threshold_for_recall
from .model import RiskNet, example_features
from .robot import RobotSpec


def train(
    training: Examples,
    validation: Examples,
    spec: RobotSpec,
    epochs: int = 40,
    batch_size: int = 1024,
    learning_rate: float = 2e-3,
    target_recall: float = 0.98,
    seed: int = 0,
    log=print,
) -> tuple[RiskNet, list[dict]]:
    torch.manual_seed(seed)
    x, y = _tensors(training, spec)
    x_val, y_val = _tensors(validation, spec)

    model = RiskNet(spec.beams)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    batches = int(np.ceil(len(x) / batch_size))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * batches)
    # Crashes are the minority, but the loss is left unweighted: reweighting would inflate every
    # estimate, and the cost of a missed crash is handled by the threshold instead.
    loss_function = nn.BCEWithLogitsLoss()

    best_loss, best_state, history = float("inf"), None, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(x)).split(batch_size):
            loss = loss_function(model(x[index]), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)

        model.eval()
        with torch.no_grad():
            logits = model(x_val)
            val_loss = loss_function(logits, y_val).item()
        ap = average_precision(logits.numpy(), validation.crashed)
        history.append(
            {"epoch": epoch, "train_loss": total / len(x), "val_loss": val_loss, "val_ap": ap}
        )
        log(f"epoch {epoch:3d}  train {total / len(x):.4f}  val {val_loss:.4f}  AP {ap:.4f}")
        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    fit_temperature(model, x_val, y_val)
    risk = model.risk(x_val.numpy())
    model.threshold.fill_(threshold_for_recall(risk, validation.crashed, target_recall))
    log(f"temperature {model.temperature:.3f}, threshold {model.threshold:.3f}")
    return model, history


def fit_temperature(model: RiskNet, x: torch.Tensor, y: torch.Tensor) -> None:
    """Pick the single divisor for the logits that makes validation probabilities most honest."""
    with torch.no_grad():
        logits = model(x)
    log_t = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], max_iter=50)

    def closure():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(logits / log_t.exp(), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    model.temperature.copy_(log_t.detach().exp())


def _tensors(examples: Examples, spec: RobotSpec) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(example_features(examples, spec)),
        torch.from_numpy(examples.crashed.astype(np.float32)),
    )
