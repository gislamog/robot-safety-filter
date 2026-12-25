# Robot safety filter

[![CI](https://github.com/gislamog/robot-safety-filter/actions/workflows/ci.yml/badge.svg)](https://github.com/gislamog/robot-safety-filter/actions/workflows/ci.yml)

A simulated robot drives toward a goal using a planner that knows nothing about obstacles. Ten
times a second, a safety filter checks 55 possible commands and vetoes the ones likely to cause a
crash in the next 1.5 seconds. This project compares two ways of making that call, a neural
network and plain geometry, and finds that using both works far better than either.

![The same drive twice: without a filter the robot hits an obstacle, with the filter it steers around it and arrives](docs/drive.gif)

## Results

Each policy drove the same 1,000 tasks on maps that were not used for training or design.

![Crash rates for six policies on two kinds of map](docs/crash-rates.png)

| | Familiar maps: crashed | reached goal | Crowded maps: crashed | reached goal |
|---|---:|---:|---:|---:|
| No filter | 69.8% | 30.2% | 91.6% | 8.4% |
| Network, random states only | 12.0% | 56.0% | 18.8% | 30.2% |
| Network, plus its own driving | 8.0% | 57.0% | 16.6% | 32.8% |
| LiDAR geometry, no learning | 7.2% | 59.8% | 9.4% | 34.0% |
| **Geometry and network together** | **0.6%** | **64.8%** | **1.2%** | **39.0%** |
| Perfect knowledge of the map | 0.0% | 69.4% | 0.0% | 45.6% |

The remaining drives ran out of time. That is the planner's limit, not the filter's: it only looks
1.5 seconds ahead, so it can get stuck behind a wide obstacle even with perfect knowledge.

**The two filters fail in different places.** Geometry only knows about the points its beams hit,
so it can miss an obstacle's edge between two beams. Of its 36 crashes on familiar maps, 14 could
be traced to a command it wrongly allowed in the final 1.5 seconds. A dense, noise-free scan would
have vetoed all 14, and the network, seeing the same sparse scan, would have vetoed 12. The network
has misses of its own, and geometry catches most of those.

**A good test score did not mean good driving.** Trained on random states, the network scored
about the same as geometry on held-out examples (97.9% of crashes caught against 98.5%, both with
about 3% false alarms), then crashed almost twice as often behind the wheel (154 drives against
83). The planner takes its
favorite of 55 commands every time, so it seeks out exactly the ones the network wrongly calls
safe. Training on states from the network's own driving helped, but did not close the gap on
crowded maps.

## How it works

1. **Simulate.** Random rooms with circles and rotated boxes, a robot with limited acceleration,
   and a 36-beam LiDAR with noise and dropped beams. It is written in NumPy and works on batches.
2. **Label.** For a random state and command, simulate holding that command for 1.5 seconds on the
   true map and record whether the robot touches anything.
3. **Train.** A small PyTorch network takes the scan, the current velocity and a command, and
   estimates the probability of a crash.
4. **Learn from driving.** Let the network drive, label the states it gets itself into, add them to
   the training set and train again, for three rounds (the DAgger approach).
5. **Calibrate.** Scale the outputs on validation maps so that a stated 20% risk means about 20%,
   then set the veto threshold to catch 98% of crashes. The geometry's safety margin is tuned to
   the same target, so neither side gets an advantage.
6. **Drive.** Pick the command that best serves the goal among those not vetoed. If all are
   vetoed, pick the least risky.

Training, validation and test data come from different maps. Neighboring states on one map are
nearly identical, so splitting by example would let the test set leak into training.

## Run it

Python 3.10 or newer. A trained model is included, so `evaluate` works right away.

```bash
pip install -e ".[plots,dev]"
pytest

safety-filter evaluate --trials 100   # score the models, then drive
safety-filter plot                    # redraw the figures
safety-filter train                   # start over from new data
```

Everything runs on a CPU. `evaluate` rewrites `results/evaluation.json`, which also records how
every single drive ended, so any two policies can be compared task by task.

| Module | What is in it |
|---|---|
| `world.py` | Maps, distance to the nearest surface, ray casting |
| `robot.py` | Motion and LiDAR |
| `dataset.py` | Labelled examples and map-level splits |
| `model.py`, `train.py` | The network, training, calibration, threshold |
| `control.py` | The planner and every filter |
| `evaluate.py`, `metrics.py` | Closed-loop trials and scores |

## Limits

- It is a 2D simulation with obstacles that do not move, and it has not been run on a real robot.
- The filter lowers the crash rate. It does not guarantee safety.
- Trials start from rest, and only tasks with a wide enough path to the goal are used.

## Background

I first met collision prediction in a graduate AI course. This is a separate project with its own
simulator, data, model and experiments, and it contains no course materials.
