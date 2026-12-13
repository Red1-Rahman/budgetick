# src/budgetick/influence_map.py
"""Serial five-point diffusion stencil for influence maps."""

from __future__ import annotations

import numpy as np
from numba import njit

from budgetick._types import BoolArray, FloatArray

__all__ = ["diffuse_influence"]

_NUM_SIDES = 4
_MAX_SIDE_WEIGHT = 1.0 / _NUM_SIDES

# cache=False keeps JIT cold start measurable. With the installed numba stubs,
# bare @njit is typed as _JITWrapper; passing cache=False makes mypy see the
# Dispatcher with the real signature, so it checks the calls.


@njit(cache=False)
def _neighbour_sum(values: FloatArray, y: int, x: int) -> float:
    """Sum the four side neighbours inside the grid. Requires (y, x) inside the grid."""
    height, width = values.shape
    total = 0.0
    if y > 0:
        total += values[y - 1, x]
    if y + 1 < height:
        total += values[y + 1, x]
    if x > 0:
        total += values[y, x - 1]
    if x + 1 < width:
        total += values[y, x + 1]
    return total


@njit(cache=False)
def _step(
    passable: BoolArray, current: FloatArray, following: FloatArray, side_weight: float
) -> None:
    """Write one diffusion step from current into following. All arrays share one 2D shape."""
    height, width = passable.shape
    center_weight = 1.0 - _NUM_SIDES * side_weight
    for y in range(height):
        for x in range(width):
            if passable[y, x]:
                neighbours = _neighbour_sum(current, y, x)
                following[y, x] = center_weight * current[y, x] + side_weight * neighbours
            else:
                following[y, x] = 0.0


@njit(cache=False)
def _diffuse(
    passable: BoolArray, initial: FloatArray, steps: int, side_weight: float
) -> FloatArray:
    """Run steps diffusion steps. Needs same-shape 2D inputs and zero in blocked cells."""
    current = initial.copy()
    following = np.zeros(passable.shape, dtype=np.float64)
    for _ in range(steps):
        _step(passable, current, following, side_weight)
        current, following = following, current
    return current


def _validated_inputs(
    passable: BoolArray, initial: FloatArray, steps: int, side_weight: float
) -> tuple[BoolArray, FloatArray]:
    """Convert and check diffusion inputs, zeroing blocked cells. Raises on bad input."""
    grid = np.ascontiguousarray(passable, dtype=np.bool_)
    values = np.ascontiguousarray(initial, dtype=np.float64)
    if grid.ndim != 2:
        raise ValueError("passable must be a 2D array")
    if values.ndim != 2:
        raise ValueError("initial must be a 2D array")
    if grid.shape != values.shape:
        raise ValueError(
            f"passable {grid.shape} and initial {values.shape} must have the same shape"
        )
    if grid.size == 0:
        raise ValueError("grids must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("initial must contain only finite numbers")
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps}")
    if not 0.0 <= side_weight <= _MAX_SIDE_WEIGHT:
        raise ValueError(f"side_weight must be in [0, {_MAX_SIDE_WEIGHT}], got {side_weight}")
    return grid, np.where(grid, values, 0.0)


def diffuse_influence(
    passable: BoolArray,
    initial: FloatArray,
    steps: int,
    side_weight: float,
) -> FloatArray:
    """Return the influence grid after ``steps`` five-point diffusion steps.

    Each passable cell gets ``side_weight`` from each of its four side neighbours
    and ``1 - 4 * side_weight`` from itself. Blocked cells always hold zero, so
    finite starting values on them are ignored. Cells outside the grid contribute
    zero, so influence leaks at the edges and at walls.
    """
    grid, values = _validated_inputs(passable, initial, steps, side_weight)
    return _diffuse(grid, values, steps, float(side_weight))
