# Robot Safety Filter

[![CI](https://github.com/gislamog/robot-safety-filter/actions/workflows/ci.yml/badge.svg)](https://github.com/gislamog/robot-safety-filter/actions/workflows/ci.yml)

This project is a simulated robot that tries to reach a goal without crashing into anything. The part that steers toward the goal doesn't know about obstacles at all, so a separate safety filter checks each possible driving command and blocks the ones that would probably cause a crash within the next 1.5 seconds.

There are two versions of the filter: a neural network trained in PyTorch, and a geometry check that uses the LiDAR readings directly. They crashed about as often as each other on maps similar to the training data, but using them together brought crashes down from 7.2% to 0.6%.

![Side by side: the robot crashes into an obstacle without the filter, and drives around it with the filter](docs/drive.gif)

## Background

I first worked on collision prediction in a graduate AI course. This is a separate project on the same topic, with its own simulator, data, and model. It doesn't include any course materials.

## Results

Every version was tested on the same 1,000 drives. Half were on maps similar to the training maps, and half were on maps with more obstacles than the model was trained on. None of these maps were used for training.

![Chart of crash rates for each version on both types of maps](docs/crash-rates.png)

| | Crashed (similar maps) | Reached goal (similar maps) | Crashed (crowded maps) | Reached goal (crowded maps) |
|---|---:|---:|---:|---:|
| No filter | 69.8% | 30.2% | 91.6% | 8.4% |
| Neural network, first version | 12.0% | 56.0% | 18.8% | 30.2% |
| Neural network, final version | 8.0% | 57.0% | 16.6% | 32.8% |
| LiDAR geometry | 7.2% | 59.8% | 9.4% | 34.0% |
| Neural network + LiDAR geometry | 0.6% | 64.8% | 1.2% | 39.0% |
| Perfect knowledge of the map | 0.0% | 69.4% | 0.0% | 45.6% |

The last row isn't a real filter. It checks commands against the actual map, which shows the best result possible with this setup.

The drives that didn't crash or reach the goal ran out of time. The robot only plans about a second and a half ahead, so it can get stuck behind a large obstacle even when it knows exactly where everything is.

### Why the first version of the network crashed more

When tested on saved examples, the first version of the network caught 97.9% of crashes and the geometry check caught 98.5%, both with about 3% false alarms. Once they were actually driving, the network crashed in 154 of the 1,000 drives and the geometry check in 83.

This is because the robot looks at 55 commands at a time and picks its favorite out of the ones marked safe. If the network is wrong about even one of them, there's a good chance the robot will pick it. The training data was also made of random positions, which didn't include many of the tight spots the robot gets into when it's driving.

To fix this, the final version was also trained on positions from the network's own drives (this method is called DAgger). That lowered it to 123 crashes, but most of the improvement was on the maps similar to the training data.

### Why using both works better

The geometry check only knows about the exact points the LiDAR beams hit, so it can miss the edge of an obstacle that falls between two beams. It crashed 36 times on the similar maps, and 14 of those could be traced back to a command it should have blocked right before the crash. The network would have blocked 12 of those 14 using the same LiDAR reading. The network makes mistakes too, but the geometry check catches most of them.

## How it works

The simulator creates random rooms with round and rectangular obstacles. The robot can't speed up or stop instantly, and its LiDAR has 36 beams with some noise and missing readings to make it more realistic.

To create the training data, the robot is placed in a random position with a random speed and command. The simulator then holds that command for 1.5 seconds and records whether the robot crashed. The network takes in the LiDAR reading, the current speed, and the command, and predicts the probability of a crash.

After training, the predictions are adjusted using separate validation maps so that the probabilities are accurate (a predicted 20% should crash about 20% of the time). The cutoff for blocking a command is then set to catch 98% of crashes. The geometry check is tuned to the same 98% to keep the comparison fair.

The training, validation, and test data all come from different maps. Two positions on the same map can look almost identical, so splitting them randomly would let the model see nearly the same examples in training and testing.

## Running it

Requires Python 3.10 or newer. It runs on a CPU, and the trained model is included, so you don't need to train it first.

```bash
pip install -e ".[plots,dev]"
pytest

safety-filter evaluate --trials 100   # test each version
safety-filter plot                    # recreate the chart and animation
safety-filter train                   # train a new model from scratch
```

`evaluate` saves over `results/evaluation.json`, which has the full results, including how each drive ended.

The code is in `src/safety_filter`:

- `world.py`: the maps, distance checks, and ray casting
- `robot.py`: how the robot moves and what its LiDAR sees
- `dataset.py`: creates the training, validation, and test data
- `model.py` and `train.py`: the neural network and its training
- `control.py`: steering toward the goal, and each version of the filter
- `evaluate.py` and `metrics.py`: runs the drives and calculates the results

## Limitations

This is only a 2D simulation, and it hasn't been tested on a real robot. The obstacles don't move, and the robot always starts from a stop. The filter makes crashes much less likely, but it can't guarantee that the robot won't crash.
