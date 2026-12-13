# src/budgetick/astar.py
"""Serial octile a star on a passable grid."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from budgetick._types import BoolArray, FloatArray, IntArray

__all__ = ["shortest_path_length", "shortest_path_lengths"]

_SQRT2 = math.sqrt(2.0)
# eight moves: north west, north, north east, west, east, south west, south, south east
_DX: IntArray = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int64)
_DY: IntArray = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int64)
_STEP_COST: FloatArray = np.array(
    [_SQRT2, 1.0, _SQRT2, 1.0, 1.0, _SQRT2, 1.0, _SQRT2], dtype=np.float64
)


# cache=False is written on every kernel because bare @njit is typed as _JITWrapper
# by the installed numba stubs and fails mypy strict. It also keeps JIT cold start
# measurable, because numba recompiles on every run (experiment E7).
@njit(cache=False)
def _octile(x: int, y: int, goal_x: int, goal_y: int) -> float:
    dx = abs(x - goal_x)
    dy = abs(y - goal_y)
    return max(dx, dy) + (_SQRT2 - 1.0) * min(dx, dy)


@njit(cache=False)
def _can_step(passable: BoolArray, x: int, y: int, nx: int, ny: int) -> bool:
    if nx < 0 or nx >= passable.shape[1] or ny < 0 or ny >= passable.shape[0]:
        return False
    if not passable[ny, nx]:
        return False
    # a diagonal step may not pass a blocked side cell (no corner cutting)
    if nx != x and ny != y:
        return bool(passable[y, nx]) and bool(passable[ny, x])
    return True


@njit(cache=False)
def _sift_up(nodes: IntArray, f_score: FloatArray, pos: IntArray, index: int) -> None:
    while index > 0:
        parent = (index - 1) // 2
        if f_score[nodes[parent]] <= f_score[nodes[index]]:
            break
        node = nodes[parent]
        nodes[parent] = nodes[index]
        nodes[index] = node
        pos[nodes[parent]] = parent
        pos[nodes[index]] = index
        index = parent


@njit(cache=False)
def _sift_down(nodes: IntArray, f_score: FloatArray, pos: IntArray, size: int, index: int) -> None:
    while True:
        left = 2 * index + 1
        if left >= size:
            break
        right = left + 1
        smallest = left
        if right < size and f_score[nodes[right]] < f_score[nodes[left]]:
            smallest = right
        if f_score[nodes[index]] <= f_score[nodes[smallest]]:
            break
        node = nodes[index]
        nodes[index] = nodes[smallest]
        nodes[smallest] = node
        pos[nodes[index]] = index
        pos[nodes[smallest]] = smallest
        index = smallest


@njit(cache=False)
def _heap_push(nodes: IntArray, f_score: FloatArray, pos: IntArray, size: int, node: int) -> int:
    if size >= nodes.shape[0]:
        raise RuntimeError("astar open list overflow")
    nodes[size] = node
    pos[node] = size
    _sift_up(nodes, f_score, pos, size)
    return size + 1


@njit(cache=False)
def _heap_pop(nodes: IntArray, f_score: FloatArray, pos: IntArray, size: int) -> tuple[int, int]:
    node = nodes[0]
    pos[node] = -1
    size -= 1
    if size > 0:
        nodes[0] = nodes[size]
        pos[nodes[0]] = 0
        _sift_down(nodes, f_score, pos, size, 0)
    return node, size


@njit(cache=False)
def _heap_decrease(
    nodes: IntArray, f_score: FloatArray, pos: IntArray, node: int, cost: float
) -> None:
    f_score[node] = cost
    _sift_up(nodes, f_score, pos, pos[node])


@njit(cache=False)
def _astar(passable: BoolArray, start_x: int, start_y: int, goal_x: int, goal_y: int) -> float:
    height, width = passable.shape
    cell_count = height * width
    g_score = np.full(cell_count, np.inf, dtype=np.float64)
    f_score = np.zeros(cell_count, dtype=np.float64)
    closed = np.zeros(cell_count, dtype=np.bool_)
    heap_nodes = np.zeros(cell_count, dtype=np.int64)
    heap_pos = np.full(cell_count, -1, dtype=np.int64)
    start = start_y * width + start_x
    goal = goal_y * width + goal_x
    g_score[start] = 0.0
    f_score[start] = _octile(start_x, start_y, goal_x, goal_y)
    size = _heap_push(heap_nodes, f_score, heap_pos, 0, start)
    while size > 0:
        node, size = _heap_pop(heap_nodes, f_score, heap_pos, size)
        if closed[node]:
            continue
        closed[node] = True
        if node == goal:
            return float(g_score[node])
        x = node % width
        y = node // width
        for move in range(8):
            nx = x + _DX[move]
            ny = y + _DY[move]
            if not _can_step(passable, x, y, nx, ny):
                continue
            neighbor = ny * width + nx
            tentative = g_score[node] + _STEP_COST[move]
            if tentative >= g_score[neighbor]:
                continue
            g_score[neighbor] = tentative
            cost = tentative + _octile(nx, ny, goal_x, goal_y)
            if heap_pos[neighbor] >= 0:
                _heap_decrease(heap_nodes, f_score, heap_pos, neighbor, cost)
            else:
                f_score[neighbor] = cost
                size = _heap_push(heap_nodes, f_score, heap_pos, size, neighbor)
    return np.inf


@njit(cache=False)
def _batch_lengths(passable: BoolArray, starts: IntArray, goals: IntArray) -> FloatArray:
    """Run one a star per row. Requires validated (n, 2) int64 point arrays."""
    count = starts.shape[0]
    lengths = np.empty(count, dtype=np.float64)
    for index in range(count):
        lengths[index] = _astar(
            passable, starts[index, 0], starts[index, 1], goals[index, 0], goals[index, 1]
        )
    return lengths


def _point_array(points: IntArray, name: str) -> IntArray:
    """Return validated (n, 2) int64 points for one side of the batch."""
    raw = np.asarray(points)
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must contain integers, got dtype {raw.dtype}")
    values = np.ascontiguousarray(raw, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2), got {values.shape}")
    if values.shape[0] == 0:
        raise ValueError(f"{name} must not be empty")
    return values


def _inside(points: IntArray, width: int, height: int) -> bool:
    """Return True when every (x, y) row lies inside the width by height map."""
    xs = points[:, 0]
    ys = points[:, 1]
    return bool(((xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)).all())


def _validated_grid(passable: BoolArray) -> BoolArray:
    """Convert and check the grid. Raises ValueError on bad input."""
    grid = np.ascontiguousarray(passable, dtype=np.bool_)
    if grid.ndim != 2:
        raise ValueError("passable must be a 2D array")
    if grid.shape[0] == 0 or grid.shape[1] == 0:
        raise ValueError("passable must not be empty")
    return grid


def _validated_points(
    grid: BoolArray, starts: IntArray, goals: IntArray
) -> tuple[IntArray, IntArray]:
    """Check both point arrays against the grid. Raises ValueError on bad input."""
    height, width = grid.shape
    source = _point_array(starts, "starts")
    target = _point_array(goals, "goals")
    if source.shape != target.shape:
        raise ValueError(f"starts {source.shape} and goals {target.shape} must have the same shape")
    for name, points in (("starts", source), ("goals", target)):
        if not _inside(points, width, height):
            raise ValueError(f"{name} has a point outside the {width}x{height} map")
        if not grid[points[:, 1], points[:, 0]].all():
            raise ValueError(f"{name} has a blocked point")
    return source, target


def shortest_path_length(
    passable: BoolArray, start: tuple[int, int], goal: tuple[int, int]
) -> float:
    """Return the octile shortest path length, or infinity when the goal is unreachable.

    ``start`` and ``goal`` are ``(x, y)`` pairs: x is the column and y is the row,
    while ``passable`` is indexed ``[y, x]``. Moves are the 8 neighbours, with cost
    1 for a straight step and sqrt(2) for a diagonal. A diagonal step may not pass
    a blocked side cell (no corner cutting). If start equals goal, the length is 0.0.
    Raises ``ValueError`` when the grid is not 2D or is empty, or when start or goal
    is outside the map or blocked.
    """
    grid = _validated_grid(passable)
    height, width = grid.shape
    start_x, start_y = start
    goal_x, goal_y = goal
    for name, x, y in (("start", start_x, start_y), ("goal", goal_x, goal_y)):
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(f"{name} ({x}, {y}) is outside the {width}x{height} map")
        if not grid[y, x]:
            raise ValueError(f"{name} ({x}, {y}) is blocked")
    if start == goal:
        return 0.0
    return float(_astar(grid, start_x, start_y, goal_x, goal_y))


def shortest_path_lengths(passable: BoolArray, starts: IntArray, goals: IntArray) -> FloatArray:
    """Return the octile shortest path length for every (start, goal) pair.

    ``starts`` and ``goals`` are integer arrays of shape ``(n, 2)`` whose rows
    are ``(x, y)`` pairs, the same convention as ``shortest_path_length``.
    Unreachable goals give infinity. Raises ``ValueError`` for a bad grid, a
    bad shape, non-integer or empty points, points outside the map, or points
    on blocked cells.
    """
    grid = _validated_grid(passable)
    source, target = _validated_points(grid, starts, goals)
    return _batch_lengths(grid, source, target)
