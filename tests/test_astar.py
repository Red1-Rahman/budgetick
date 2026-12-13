"""tests for the serial octile a star kernel."""

from __future__ import annotations

import heapq
import math
from pathlib import Path

import numpy as np
import pytest

from budgetick._types import BoolArray
from budgetick.astar import shortest_path_length, shortest_path_lengths
from budgetick.data import load_map, load_scenarios

_DATA = Path(__file__).resolve().parent.parent / "data"
_NEEDS_DATA = pytest.mark.skipif(
    not (_DATA / "manifest.csv").is_file(), reason="downloaded data files are missing"
)
_SQRT2 = math.sqrt(2.0)
_SEED = 1234
_MOVES = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def _grid(rows: list[str]) -> BoolArray:
    return np.array([[char == "." for char in row] for row in rows], dtype=np.bool_)


def _reference_length(grid: BoolArray, start: tuple[int, int], goal: tuple[int, int]) -> float:
    """Plain Dijkstra with the same moves and corner rule, for comparison only."""
    height, width = grid.shape
    best = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        dist, (x, y) = heapq.heappop(queue)
        if (x, y) == goal:
            return dist
        if dist > best.get((x, y), math.inf):
            continue
        for dx, dy in _MOVES:
            nx = x + dx
            ny = y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if not grid[ny, nx] or (dx and dy and not (grid[y, nx] and grid[ny, x])):
                continue
            new_dist = dist + (_SQRT2 if dx and dy else 1.0)
            if new_dist < best.get((nx, ny), math.inf):
                best[(nx, ny)] = new_dist
                heapq.heappush(queue, (new_dist, (nx, ny)))
    return math.inf


def test_straight_line():
    passable = _grid(["....."])

    assert shortest_path_length(passable, (0, 0), (4, 0)) == pytest.approx(4.0)


def test_diagonal_uses_sqrt_two():
    passable = _grid(["..", ".."])

    assert shortest_path_length(passable, (0, 0), (1, 1)) == pytest.approx(_SQRT2)


def test_goes_around_wall():
    passable = _grid(["...", ".#.", "..."])

    assert shortest_path_length(passable, (0, 1), (2, 1)) == pytest.approx(4.0)


def test_does_not_cut_blocked_corners():
    passable = _grid([".#", "#."])

    assert math.isinf(shortest_path_length(passable, (0, 0), (1, 1)))


def test_does_not_cut_one_sided_corner():
    passable = _grid([".#", ".."])

    assert shortest_path_length(passable, (0, 0), (1, 1)) == pytest.approx(2.0)


def test_start_equals_goal_is_zero():
    passable = _grid(["."])

    assert shortest_path_length(passable, (0, 0), (0, 0)) == 0.0


def test_unreachable_goal_returns_infinity():
    passable = _grid(["...", "###", "..."])

    assert math.isinf(shortest_path_length(passable, (0, 0), (0, 2)))


def test_rejects_blocked_start():
    passable = _grid(["#.", ".."])

    with pytest.raises(ValueError, match="start"):
        shortest_path_length(passable, (0, 0), (1, 1))


def test_rejects_out_of_bounds_goal():
    passable = _grid(["..", ".."])

    with pytest.raises(ValueError, match="goal"):
        shortest_path_length(passable, (0, 0), (2, 1))


def test_rejects_blocked_goal():
    passable = _grid([".#"])

    with pytest.raises(ValueError, match="goal"):
        shortest_path_length(passable, (0, 0), (1, 0))


def test_rejects_negative_start():
    passable = _grid(["..", ".."])

    with pytest.raises(ValueError, match="start"):
        shortest_path_length(passable, (-1, 0), (1, 1))


def test_rejects_1d_input():
    passable = np.array([True, True], dtype=np.bool_)

    with pytest.raises(ValueError, match="2D"):
        shortest_path_length(passable, (0, 0), (1, 0))


def test_rejects_empty_grid():
    passable = np.zeros((0, 0), dtype=np.bool_)

    with pytest.raises(ValueError, match="empty"):
        shortest_path_length(passable, (0, 0), (0, 0))


def test_does_not_modify_passable_grid():
    passable = _grid(["...", ".#.", "..."])
    before = passable.copy()

    shortest_path_length(passable, (0, 0), (2, 2))

    assert np.array_equal(passable, before)


def test_matches_reference_on_random_grids():
    rng = np.random.default_rng(_SEED)
    for _ in range(100):
        size = int(rng.integers(4, 9))
        blocked_fraction = float(rng.uniform(0.0, 0.5))
        grid = rng.random((size, size)) > blocked_fraction
        cells = np.argwhere(grid)
        if len(cells) == 0:
            continue
        first = int(rng.integers(0, len(cells)))
        second = int(rng.integers(0, len(cells)))
        start = (int(cells[first][1]), int(cells[first][0]))
        goal = (int(cells[second][1]), int(cells[second][0]))

        length = shortest_path_length(grid, start, goal)
        expected = _reference_length(grid, start, goal)

        if math.isinf(expected):
            assert math.isinf(length)
        else:
            assert length == pytest.approx(expected, abs=1e-9)


def test_batch_matches_single_pairs():
    passable = _grid([".....", ".#.#.", "....."])
    starts = np.array([[0, 0], [0, 2], [4, 0], [4, 2]], dtype=np.int64)
    goals = np.array([[4, 2], [4, 0], [0, 0], [0, 2]], dtype=np.int64)

    lengths = shortest_path_lengths(passable, starts, goals)

    for index in range(starts.shape[0]):
        expected = shortest_path_length(
            passable,
            (int(starts[index, 0]), int(starts[index, 1])),
            (int(goals[index, 0]), int(goals[index, 1])),
        )
        assert lengths[index] == pytest.approx(expected, abs=1e-9)


def test_batch_handles_zero_and_infinite_lengths():
    passable = _grid(["...", "###", "..."])
    starts = np.array([[0, 0], [0, 0]], dtype=np.int64)
    goals = np.array([[0, 0], [0, 2]], dtype=np.int64)

    lengths = shortest_path_lengths(passable, starts, goals)

    assert lengths[0] == 0.0
    assert math.isinf(lengths[1])


def test_batch_matches_reference_on_random_grids():
    rng = np.random.default_rng(_SEED)
    checked = 0
    for _ in range(50):
        size = int(rng.integers(4, 9))
        blocked_fraction = float(rng.uniform(0.0, 0.5))
        grid = rng.random((size, size)) > blocked_fraction
        cells = np.argwhere(grid)
        if len(cells) < 2:
            continue
        picks = rng.integers(0, len(cells), size=(3, 2))
        starts = cells[picks[:, 0]][:, ::-1]
        goals = cells[picks[:, 1]][:, ::-1]

        lengths = shortest_path_lengths(grid, starts, goals)

        for index in range(starts.shape[0]):
            start = (int(starts[index, 0]), int(starts[index, 1]))
            goal = (int(goals[index, 0]), int(goals[index, 1]))
            expected = _reference_length(grid, start, goal)
            if math.isinf(expected):
                assert math.isinf(lengths[index])
            else:
                assert lengths[index] == pytest.approx(expected, abs=1e-9)
        checked += 1
    assert checked > 0


def test_batch_rejects_bad_shapes():
    passable = _grid(["..", ".."])

    with pytest.raises(ValueError, match="shape"):
        shortest_path_lengths(
            passable, np.zeros((1, 3), dtype=np.int64), np.zeros((1, 2), dtype=np.int64)
        )
    with pytest.raises(ValueError, match="shape"):
        shortest_path_lengths(
            passable, np.array([0, 0], dtype=np.int64), np.array([1, 1], dtype=np.int64)
        )
    with pytest.raises(ValueError, match="same shape"):
        shortest_path_lengths(
            passable, np.zeros((2, 2), dtype=np.int64), np.zeros((1, 2), dtype=np.int64)
        )


def test_batch_rejects_empty_and_non_integer_points():
    passable = _grid([".."])

    with pytest.raises(ValueError, match="empty"):
        shortest_path_lengths(
            passable, np.zeros((0, 2), dtype=np.int64), np.zeros((0, 2), dtype=np.int64)
        )
    with pytest.raises(ValueError, match="integers"):
        shortest_path_lengths(passable, np.zeros((1, 2)), np.zeros((1, 2)))


def test_batch_rejects_out_of_bounds_and_blocked_points():
    passable = _grid([".#", ".."])
    goal = np.array([[1, 1]], dtype=np.int64)

    with pytest.raises(ValueError, match="outside"):
        shortest_path_lengths(passable, np.array([[-1, 0]], dtype=np.int64), goal)
    with pytest.raises(ValueError, match="outside"):
        shortest_path_lengths(passable, np.array([[2, 0]], dtype=np.int64), goal)
    with pytest.raises(ValueError, match="blocked"):
        shortest_path_lengths(passable, np.array([[1, 0]], dtype=np.int64), goal)
    with pytest.raises(ValueError, match="blocked"):
        shortest_path_lengths(
            passable, np.array([[0, 0]], dtype=np.int64), np.array([[1, 0]], dtype=np.int64)
        )


def test_batch_rejects_bad_grid():
    starts = np.zeros((1, 2), dtype=np.int64)

    with pytest.raises(ValueError, match="2D"):
        shortest_path_lengths(np.array([True, True], dtype=np.bool_), starts, starts)
    with pytest.raises(ValueError, match="empty"):
        shortest_path_lengths(np.zeros((0, 0), dtype=np.bool_), starts, starts)


def test_batch_does_not_modify_inputs():
    passable = _grid(["...", ".#.", "..."])
    starts = np.array([[0, 0], [2, 2]], dtype=np.int64)
    goals = np.array([[2, 2], [0, 0]], dtype=np.int64)
    grid_before = passable.copy()
    starts_before = starts.copy()
    goals_before = goals.copy()

    shortest_path_lengths(passable, starts, goals)

    assert np.array_equal(passable, grid_before)
    assert np.array_equal(starts, starts_before)
    assert np.array_equal(goals, goals_before)


@pytest.mark.data
@_NEEDS_DATA
@pytest.mark.parametrize(
    ("family", "name", "count"),
    [("dao", "arena", None), ("dao", "arena2", 20), ("sc1", "acrossthecape", 5)],
)
def test_matches_scenario_optimal_lengths(family, name, count):
    grid = load_map(_DATA / "maps" / family / f"{name}.map")
    problems = load_scenarios(_DATA / "scenarios" / family / f"{name}.map.scen")
    selected = problems if count is None else problems[:count]

    for problem in selected:
        length = shortest_path_length(grid.passable, problem.start, problem.goal)
        # scenario lengths are rounded and use a rounded sqrt(2); 1e-4 absorbs that,
        # while a wrong path differs by much more.
        assert length == pytest.approx(problem.optimal_length, abs=1e-4), problem
