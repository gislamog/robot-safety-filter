import numpy as np
import pytest

from safety_filter.world import World, random_world

NO_CIRCLES, NO_BOXES = np.empty((0, 3)), np.empty((0, 5))


def test_clearance_of_circle_box_and_walls():
    world = World(10.0, np.array([[5.0, 5.0, 1.0]]), np.array([[8.0, 5.0, 0.5, 0.5, 0.0]]))
    points = np.array([[5.0, 7.0], [5.0, 5.0], [0.3, 9.0], [8.0, 5.0], [8.0, 6.0]])
    assert world.clearance(points) == pytest.approx([1.0, -1.0, 0.3, -0.5, 0.5])


def test_box_rotation_changes_what_it_covers():
    long_box = [5.0, 5.0, 2.0, 0.1]
    point = np.array([5.0, 6.5])
    assert World(10.0, NO_CIRCLES, np.array([[*long_box, 0.0]])).clearance(point) > 1.0
    assert World(10.0, NO_CIRCLES, np.array([[*long_box, np.pi / 2]])).clearance(point) < 0


def test_raycast_hits_the_nearest_surface():
    world = World(10.0, np.array([[7.0, 5.0, 1.0]]), np.array([[5.0, 8.0, 1.0, 0.5, 0.0]]))
    origin = np.array([[5.0, 5.0]])
    angles = np.array([[0.0, np.pi / 2, np.pi, -np.pi / 2]])
    assert world.raycast(origin, angles, 20.0)[0] == pytest.approx([1.0, 2.5, 5.0, 5.0])
    assert world.raycast(origin, angles, 2.0)[0] == pytest.approx([1.0, 2.0, 2.0, 2.0])


def test_raycast_agrees_with_clearance_on_random_maps():
    """The two queries are written independently, so each checks the other."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        world = random_world(rng)
        origin = world.sample_free(rng, 20, margin=0.1)
        angles = rng.uniform(-np.pi, np.pi, (20, 16))
        length = world.raycast(origin, angles, 50.0)
        direction = np.stack([np.cos(angles), np.sin(angles)], axis=-1)

        end = origin[:, None] + length[..., None] * direction
        assert np.abs(world.clearance(end)).max() < 1e-6

        for fraction in (0.25, 0.5, 0.75, 0.99):
            on_the_way = origin[:, None] + (fraction * length)[..., None] * direction
            assert world.clearance(on_the_way).min() > 0


def test_connected_sees_a_wall_and_a_gap_too_narrow_for_the_robot():
    a, b = np.array([2.0, 5.0]), np.array([8.0, 5.0])
    wall = np.array([[5.0, 5.0, 0.2, 5.0, 0.0]])
    assert not World(10.0, NO_CIRCLES, wall).connected(a, b, margin=0.2)
    gap = np.array([[5.0, 2.0, 0.2, 2.5, 0.0], [5.0, 8.0, 0.2, 2.5, 0.0]])  # 1 m wide
    assert World(10.0, NO_CIRCLES, gap).connected(a, b, margin=0.2)
    assert not World(10.0, NO_CIRCLES, gap).connected(a, b, margin=0.6)
