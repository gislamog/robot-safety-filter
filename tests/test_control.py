import numpy as np

from safety_filter.control import Either, Learned, NoFilter, Oracle, ScanGeometry, State, choose
from safety_filter.dataset import build_split
from safety_filter.evaluate import Task, drive, examples_from_driving, make_tasks
from safety_filter.metrics import average_precision
from safety_filter.model import RiskNet, example_features
from safety_filter.robot import RobotSpec, scan
from safety_filter.train import train
from safety_filter.world import World

SPEC = RobotSpec()
PILLAR = World(10.0, np.array([[5.0, 5.0, 0.8]]), np.empty((0, 5)))


def test_choose_prefers_cheap_then_falls_back_to_least_risky():
    cost = np.array([1.0, 2.0, 3.0])
    assert choose(cost, np.array([0.9, 0.1, 0.1]), threshold=0.5) == 1
    assert choose(cost, np.array([0.9, 0.8, 0.7]), threshold=0.5) == 2


def test_geometry_flags_a_wall_ahead_but_not_a_stop():
    pose = np.array([9.0, 5.0, 0.0])
    ranges = scan(PILLAR, pose[None], SPEC, np.random.default_rng(0))[0]
    state = State(PILLAR, pose, np.zeros(2), ranges)
    commands = np.array([[1.2, 0.0], [0.0, 0.0]])
    assert ScanGeometry(SPEC)(state, commands).tolist() == [1.0, 0.0]
    assert Oracle(SPEC)(state, commands).tolist() == [1.0, 0.0]


def test_either_vetoes_when_one_source_does():
    class Fixed:
        def __init__(self, risk, threshold):
            self.risk, self.threshold = np.array(risk), threshold

        def __call__(self, state, commands):
            return self.risk

    source = Either(Fixed([0.1, 0.3, 0.1], 0.2), Fixed([0.0, 0.0, 1.0], 0.5))
    assert (source(None, None) >= source.threshold).tolist() == [False, True, True]


def test_filter_turns_a_crash_into_an_arrival():
    # A little off centre, so that one way round is clearly shorter.
    task = Task(PILLAR, np.array([2.0, 5.3, 0.0]), np.array([8.0, 5.3]), seed=0)
    assert drive(task, NoFilter(), SPEC).outcome == "crash"
    assert drive(task, Oracle(SPEC), SPEC).outcome == "goal"


def test_driving_examples_include_the_command_that_caused_the_crash():
    task = Task(PILLAR, np.array([2.0, 5.3, 0.0]), np.array([8.0, 5.3]), seed=0)
    examples = examples_from_driving(task, NoFilter(), SPEC)
    chosen = examples.crashed[::4]  # one chosen command, then three random ones
    assert chosen[-10:].all()  # the final second before impact
    assert not chosen.all()


def test_oracle_never_crashes():
    trials = [drive(t, Oracle(SPEC), SPEC, time_limit=15) for t in make_tasks(8, SPEC, seed=0)]
    assert all(t.outcome != "crash" for t in trials)


def test_training_learns_and_survives_a_save(tmp_path):
    training, validation = build_split(40, 200, SPEC, 1), build_split(10, 200, SPEC, 2)
    model, history = train(training, validation, SPEC, epochs=8, batch_size=256, log=lambda _: None)
    x = example_features(validation, SPEC)
    assert average_precision(model.risk(x), validation.crashed) > 2 * validation.crashed.mean()
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    model.save(tmp_path / "model.pt")
    loaded = RiskNet.load(tmp_path / "model.pt")
    assert np.allclose(loaded.risk(x), model.risk(x))
    assert Learned(loaded, SPEC).threshold == float(model.threshold)
