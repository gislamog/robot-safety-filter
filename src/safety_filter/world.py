"""Random 2D maps, with the two geometric queries everything else needs.

A map is a square room holding circular and rotated-box obstacles. `clearance` answers "how far
is this point from the nearest surface?" and `raycast` answers "how far does this ray travel?".
Both work on whole batches of points, because building the dataset asks millions of them.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class World:
    size: float
    circles: np.ndarray  # (C, 3): x, y, radius
    boxes: np.ndarray  # (B, 5): x, y, half width, half height, rotation

    def clearance(self, points: np.ndarray) -> np.ndarray:
        """Distance from each point to the nearest surface; negative inside an obstacle.

        `points` has shape (..., 2) and the result has shape (...).
        """
        x, y = points[..., 0], points[..., 1]
        nearest = np.minimum.reduce([x, y, self.size - x, self.size - y])

        if len(self.circles):
            offset = points[..., None, :] - self.circles[:, :2]
            gap = np.hypot(offset[..., 0], offset[..., 1]) - self.circles[:, 2]
            nearest = np.minimum(nearest, gap.min(axis=-1))

        if len(self.boxes):
            local = _to_box_frame(points[..., None, :] - self.boxes[:, :2], self.boxes[:, 4])
            excess = np.abs(local) - self.boxes[:, 2:4]
            outside = np.hypot(*np.moveaxis(np.maximum(excess, 0.0), -1, 0))
            inside = np.minimum(excess.max(axis=-1), 0.0)
            nearest = np.minimum(nearest, (outside + inside).min(axis=-1))

        return nearest

    def raycast(self, origins: np.ndarray, angles: np.ndarray, max_range: float) -> np.ndarray:
        """Length of each ray before it hits something, capped at `max_range`.

        `origins` is (N, 2) and `angles` is (N, K) in world coordinates; the result is (N, K).
        """
        direction = np.stack([np.cos(angles), np.sin(angles)], axis=-1)  # (N, K, 2)
        origin = origins[:, None, :]  # (N, 1, 2)

        with np.errstate(divide="ignore", invalid="ignore"):
            # The room is a box seen from the inside, so the ray ends where it leaves.
            to_low, to_high = -origin / direction, (self.size - origin) / direction
            distance = np.nanmin(np.maximum(to_low, to_high), axis=-1)

        if len(self.circles):
            to_center = self.circles[:, :2] - origin  # (N, C, 2)
            along = np.einsum("nkd,ncd->nkc", direction, to_center)
            center_sq = (to_center**2).sum(axis=-1)[:, None, :]
            half_chord_sq = self.circles[:, 2] ** 2 - (center_sq - along**2)
            entry = along - np.sqrt(np.maximum(half_chord_sq, 0.0))
            hit = (half_chord_sq >= 0.0) & (entry >= 0.0)
            distance = np.minimum(distance, np.where(hit, entry, np.inf).min(axis=-1))

        if len(self.boxes):
            theta, half = self.boxes[:, 4], self.boxes[:, 2:4]
            start = _to_box_frame(origin - self.boxes[:, :2], theta)[:, None]  # (N, 1, B, 2)
            heading = _to_box_frame(direction[:, :, None, :], theta)  # (N, K, B, 2)
            # A ray parallel to a face would divide by zero; nudging it changes nothing visible.
            heading = np.where(np.abs(heading) < 1e-12, 1e-12, heading)
            t1, t2 = (-half - start) / heading, (half - start) / heading
            entry = np.minimum(t1, t2).max(axis=-1)
            leave = np.maximum(t1, t2).min(axis=-1)
            hit = (entry <= leave) & (entry >= 0.0)
            distance = np.minimum(distance, np.where(hit, entry, np.inf).min(axis=-1))

        return np.minimum(distance, max_range)

    def sample_free(self, rng: np.random.Generator, count: int, margin: float) -> np.ndarray:
        """`count` random points at least `margin` from every surface."""
        found: list[np.ndarray] = []
        total = 0
        for _ in range(1000):
            points = rng.uniform(margin, self.size - margin, size=(max(4 * count, 64), 2))
            points = points[self.clearance(points) >= margin]
            found.append(points)
            total += len(points)
            if total >= count:
                return np.concatenate(found)[:count]
        raise RuntimeError("map has too little free space to sample from")

    def connected(self, a: np.ndarray, b: np.ndarray, margin: float, cell: float = 0.1) -> bool:
        """Whether a path from `a` to `b` exists that keeps `margin` from every surface."""
        count = int(round(self.size / cell))
        centers = (np.arange(count) + 0.5) * cell
        grid = np.stack(np.meshgrid(centers, centers, indexing="ij"), axis=-1)
        free = self.clearance(grid) >= margin
        start, goal = (
            tuple(np.clip((p / cell).astype(int), 0, count - 1).tolist()) for p in (a, b)
        )
        if not (free[start] and free[goal]):
            return False
        free[start] = False  # doubles as the visited set
        queue = deque([start])
        while queue:
            i, j = queue.popleft()
            if (i, j) == goal:
                return True
            for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= ni < count and 0 <= nj < count and free[ni, nj]:
                    free[ni, nj] = False
                    queue.append((ni, nj))
        return False


def random_world(
    rng: np.random.Generator, size: float = 10.0, obstacles: tuple[int, int] = (8, 18)
) -> World:
    """A room with a random number of obstacles, about half of them circles."""
    count = int(rng.integers(obstacles[0], obstacles[1] + 1))
    circle_count = int(rng.binomial(count, 0.5))
    box_count = count - circle_count
    circles = np.column_stack(
        [rng.uniform(0, size, (circle_count, 2)), rng.uniform(0.15, 0.7, circle_count)]
    )
    boxes = np.column_stack(
        [
            rng.uniform(0, size, (box_count, 2)),
            rng.uniform(0.1, 1.0, (box_count, 2)),
            rng.uniform(0, np.pi, box_count),
        ]
    )
    return World(size, circles, boxes)


def _to_box_frame(vectors: np.ndarray, theta: np.ndarray) -> np.ndarray:
    cos, sin = np.cos(theta), np.sin(theta)
    x, y = vectors[..., 0], vectors[..., 1]
    return np.stack([cos * x + sin * y, -sin * x + cos * y], axis=-1)
