# src/budgetick/backends.py
"""Execute the kernels with numba threads (prange), one parallel region per kernel.

The serial baseline is the kernel itself, so both paths share validation and
produce bit-identical results. cache=False keeps JIT cold start measurable
(experiment E7) and lets mypy see each compiled signature.
"""

from __future__ import annotations

from typing import Literal, TypeAlias

import numba
import numpy as np
from numba import njit, prange

from budgetick._types import BoolArray, FloatArray, IntArray
from budgetick.astar import _astar, _validated_grid, _validated_points
from budgetick.influence_map import _NUM_SIDES, _neighbour_sum
from budgetick.influence_map import _validated_inputs as _validate_diffusion
from budgetick.utility_ai import UtilityResult, _action_score
from budgetick.utility_ai import _validated_inputs as _validate_scores

__all__ = ["Schedule", "astar_threads", "influence_threads", "utility_threads"]

# fixed choices for how agents are split across workers (experiment E6)
Schedule: TypeAlias = Literal["static", "chunked"]


@njit(cache=False, parallel=True)
def _step_parallel(
    passable: BoolArray, current: FloatArray, following: FloatArray, side_weight: float
) -> None:
    """Write one diffusion step over rows. Each row writes only its own line."""
    height, width = passable.shape
    center_weight = 1.0 - _NUM_SIDES * side_weight
    for y in prange(height):
        for x in range(width):
            if passable[y, x]:
                neighbours = _neighbour_sum(current, y, x)
                following[y, x] = center_weight * current[y, x] + side_weight * neighbours
            else:
                following[y, x] = 0.0


@njit(cache=False)
def _diffuse_parallel(
    passable: BoolArray, initial: FloatArray, steps: int, side_weight: float
) -> FloatArray:
    """Run steps diffusion steps, one parallel row sweep each. Needs validated inputs."""
    current = initial.copy()
    following = np.zeros(passable.shape, dtype=np.float64)
    for _ in range(steps):
        _step_parallel(passable, current, following, side_weight)
        current, following = following, current
    return current


@njit(cache=False, parallel=True)
def _score_actions_parallel(
    considerations: FloatArray, weights: FloatArray
) -> tuple[IntArray, FloatArray]:
    """Score every action, one prange iteration per agent writing only its own slot."""
    agent_count, action_count, _ = considerations.shape
    best_action = np.zeros(agent_count, dtype=np.int64)
    best_score = np.full(agent_count, -np.inf, dtype=np.float64)
    for agent in prange(agent_count):
        for action in range(action_count):
            score = _action_score(considerations, weights, agent, action)
            if score > best_score[agent]:
                best_score[agent] = score
                best_action[agent] = action
    return best_action, best_score


@njit(cache=False, parallel=True)
def _batch_lengths_chunked(passable: BoolArray, starts: IntArray, goals: IntArray) -> FloatArray:
    """One prange iteration per agent, so many small chunks balance the work."""
    count = starts.shape[0]
    lengths = np.empty(count, dtype=np.float64)
    for index in prange(count):
        lengths[index] = _astar(
            passable, starts[index, 0], starts[index, 1], goals[index, 0], goals[index, 1]
        )
    return lengths


@njit(cache=False, parallel=True)
def _batch_lengths_static(
    passable: BoolArray, starts: IntArray, goals: IntArray, workers: int
) -> FloatArray:
    """One contiguous agent block per worker. Needs workers >= 1 and a non-empty batch."""
    count = starts.shape[0]
    lengths = np.empty(count, dtype=np.float64)
    for block in prange(workers):
        begin = block * count // workers
        end = (block + 1) * count // workers
        for index in range(begin, end):
            lengths[index] = _astar(
                passable, starts[index, 0], starts[index, 1], goals[index, 0], goals[index, 1]
            )
    return lengths


def _set_workers(workers: int) -> None:
    """Pick the numba thread count for one run, or explain the limit."""
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    limit = int(getattr(numba.config, "NUMBA_NUM_THREADS", 1))
    if workers > limit:
        raise ValueError(
            f"workers must be at most numba's thread limit {limit}, got {workers}; "
            "start python with NUMBA_NUM_THREADS set higher to oversubscribe"
        )
    numba.set_num_threads(workers)


def influence_threads(
    passable: BoolArray, initial: FloatArray, steps: int, side_weight: float, workers: int
) -> FloatArray:
    """Diffuse with numba threads; same inputs, validation and result as serial."""
    grid, values = _validate_diffusion(passable, initial, steps, side_weight)
    _set_workers(workers)
    return _diffuse_parallel(grid, values, steps, float(side_weight))


def utility_threads(considerations: FloatArray, weights: FloatArray, workers: int) -> UtilityResult:
    """Score actions with numba threads; same validation and result as serial."""
    values, coefficients = _validate_scores(considerations, weights)
    _set_workers(workers)
    best_action, best_score = _score_actions_parallel(values, coefficients)
    return UtilityResult(best_action=best_action, best_score=best_score)


def astar_threads(
    passable: BoolArray,
    starts: IntArray,
    goals: IntArray,
    workers: int,
    schedule: Schedule,
) -> FloatArray:
    """Batch a star with numba threads, one static or chunked agent schedule."""
    if schedule not in ("static", "chunked"):
        raise ValueError(f"schedule must be 'static' or 'chunked', got {schedule!r}")
    grid = _validated_grid(passable)
    source, target = _validated_points(grid, starts, goals)
    _set_workers(workers)
    if schedule == "static":
        return _batch_lengths_static(grid, source, target, workers)
    return _batch_lengths_chunked(grid, source, target)
