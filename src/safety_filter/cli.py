"""Command line: `safety-filter train | evaluate | plot`."""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .control import Either, Learned, NoFilter, Oracle, ScanGeometry
from .dataset import Examples, build_split, join
from .evaluate import drive, examples_from_driving, make_tasks, summarize
from .metrics import average_precision, calibration_error, recall_and_false_alarms
from .model import RiskNet, example_features
from .robot import RobotSpec
from .train import train

# Separate seeds give separate maps, so no split or trial shares a map with another.
SEEDS = {
    "train": 1,
    "validation": 2,
    "test": 3,
    # 4 and 5 were the trial maps used while the policies were being designed. The reported
    # numbers come from maps drawn afterwards.
    "trials": 7,
    "crowded_trials": 8,
    "driving_validation": 6,
    "driving_train": 100,  # plus the round number
}
TARGET_RECALL = 0.98
POLICIES = ("none", "scan_geometry", "learned_random_states", "learned", "either", "oracle")
CROWDED = (22, 30)  # training maps have 8 to 18 obstacles

MODEL = Path("models/risknet.pt")
FIRST_MODEL = Path("models/risknet_random_states.pt")  # before it saw its own driving
RESULTS = Path("results")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="safety-filter", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train", help="generate data and train the network")
    p.add_argument("--maps", type=int, default=1000)
    p.add_argument("--per-map", type=int, default=500)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--rounds", type=int, default=3, help="rounds of learning from own driving")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=run_train)

    p = commands.add_parser("evaluate", help="score on unseen maps, then drive")
    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=run_evaluate)

    p = commands.add_parser("plot", help="redraw the figures and the animation")
    p.set_defaults(run=run_plot)

    args = parser.parse_args(argv)
    args.run(args)


def run_train(args: argparse.Namespace) -> None:
    spec = RobotSpec()
    print(f"generating {args.maps * args.per_map:,} training examples from {args.maps} maps")
    training = build_split(args.maps, args.per_map, spec, SEEDS["train"])
    validation = build_split(max(args.maps // 10, 1), args.per_map, spec, SEEDS["validation"])
    print(f"{training.crashed.mean():.1%} of them end in a crash")

    def fit(epochs: int):
        return train(training, validation, spec, epochs=epochs, target_recall=TARGET_RECALL)

    model, history = fit(args.epochs)
    model.save(FIRST_MODEL)
    model.save(MODEL)

    for number in range(1, args.rounds + 1):
        print(f"round {number}: driving {args.maps} training maps with the current model")
        tasks = make_tasks(args.maps, spec, SEEDS["driving_train"] + number)
        training = join([training, *_in_parallel(_learn_one, tasks, "learned", args.workers)])
        if number == 1:
            tasks = make_tasks(max(args.maps // 5, 1), spec, SEEDS["driving_validation"])
            driven = _in_parallel(_learn_one, tasks, "learned", args.workers)
            validation = join([validation, *driven])
        last = number == args.rounds
        model, history = fit(args.epochs if last else max(args.epochs // 3, 1))
        model.save(MODEL)
    _write(RESULTS / "training.json", history)


def run_evaluate(args: argparse.Namespace) -> None:
    spec = RobotSpec()
    model = RiskNet.load(MODEL)
    first_model = RiskNet.load(FIRST_MODEL)
    margin = tune_margin(build_split(100, 500, spec, SEEDS["validation"]), spec)
    report = {
        "scan_geometry_margin_m": margin,
        "prediction": score_predictions(
            {"learned": model, "learned_random_states": first_model}, margin, spec
        ),
        "driving": {},
    }

    for name, seed, obstacles in (
        ("familiar", SEEDS["trials"], (8, 18)),
        ("crowded", SEEDS["crowded_trials"], CROWDED),
    ):
        tasks = make_tasks(args.trials, spec, seed, obstacles)
        report["driving"][name] = {}
        for policy in POLICIES:
            trials = _in_parallel(_drive_one, tasks, policy, args.workers, margin)
            summary = summarize(trials)
            report["driving"][name][policy] = summary
            rates = "  ".join(
                f"{k} {summary[k]['rate']:6.1%}" for k in ("goal", "crash", "timeout")
            )
            print(f"{name:9s} {policy:22s} {rates}")
    _write(RESULTS / "evaluation.json", report)


def run_plot(args: argparse.Namespace) -> None:
    from . import plots  # needs the optional plotting dependencies

    plots.draw_all(MODEL, RESULTS, Path("docs"))


def tune_margin(validation: Examples, spec: RobotSpec) -> float:
    """Give the baseline the same treatment as the network: the least cautious setting that
    reaches the target recall on the validation maps."""
    for margin in np.arange(0.0, 0.31, 0.01):
        flagged = geometry_flags(validation, float(margin), spec)
        if recall_and_false_alarms(flagged, validation.crashed)[0] >= TARGET_RECALL:
            return round(float(margin), 2)
    raise RuntimeError("no margin reaches the target recall")


def geometry_flags(examples: Examples, margin: float, spec: RobotSpec) -> np.ndarray:
    geometry = ScanGeometry(spec, margin)
    chunks = np.array_split(np.arange(len(examples)), max(len(examples) // 2000, 1))
    return np.concatenate(
        [
            geometry.batch(examples.ranges[i], examples.velocity[i], examples.command[i]) > 0.5
            for i in chunks
        ]
    )


def score_predictions(models: dict[str, RiskNet], margin: float, spec: RobotSpec) -> dict:
    test = build_split(200, 500, spec, SEEDS["test"])
    recall, false_alarms = recall_and_false_alarms(geometry_flags(test, margin, spec), test.crashed)
    scores = {
        "examples": len(test),
        "crash_rate": float(test.crashed.mean()),
        "scan_geometry": {"recall": recall, "false_alarm_rate": false_alarms},
    }
    for name, model in models.items():
        risk = model.risk(example_features(test, spec))
        threshold = float(model.threshold)
        recall, false_alarms = recall_and_false_alarms(risk >= threshold, test.crashed)
        scores[name] = {
            "average_precision": average_precision(risk, test.crashed),
            "calibration_error": calibration_error(risk, test.crashed),
            "threshold": threshold,
            "recall": recall,
            "false_alarm_rate": false_alarms,
        }
    print(json.dumps(scores, indent=2))
    return scores


_worker: dict = {}


def _start_worker(policy: str, margin: float) -> None:
    torch.set_num_threads(1)
    spec = RobotSpec()
    _worker["spec"] = spec
    _worker["source"] = {
        "none": NoFilter,
        "scan_geometry": lambda: ScanGeometry(spec, margin),
        "learned": lambda: Learned(RiskNet.load(MODEL), spec),
        "learned_random_states": lambda: Learned(RiskNet.load(FIRST_MODEL), spec),
        "either": lambda: Either(Learned(RiskNet.load(MODEL), spec), ScanGeometry(spec, margin)),
        "oracle": lambda: Oracle(spec),
    }[policy]()


def _in_parallel(work, tasks: list, policy: str, workers: int, margin: float = 0.0) -> list:
    with Pool(workers, _start_worker, (policy, margin)) as pool:
        return pool.map(work, tasks, chunksize=8)


def _drive_one(task):
    return drive(task, _worker["source"], _worker["spec"])


def _learn_one(task):
    return examples_from_driving(task, _worker["source"], _worker["spec"])


def _write(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
