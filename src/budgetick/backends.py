# src/budgetick/backends.py
"""Execute the kernels with numba threads (prange) and with worker processes.

The serial baseline is the kernel itself, so every path shares validation and
produces bit-identical results. cache=False keeps JIT cold start measurable
(experiment E7) and lets mypy see each compiled signature.
"""

from __future__ import annotations

import contextlib
import multiprocessing
from multiprocessing.pool import Pool
from multiprocessing.shared_memory import SharedMemory
from typing import Literal, NamedTuple, TypeAlias

import numba
import numpy as np
from numba import njit, prange

from budgetick._types import BoolArray, FloatArray, IntArray
from budgetick.astar import _astar, _validated_grid, _validated_points
from budgetick.influence_map import _NUM_SIDES, _neighbour_sum
from budgetick.influence_map import _validated_inputs as _validate_diffusion
from budgetick.utility_ai import UtilityResult, _action_score, _score_actions
from budgetick.utility_ai import _validated_inputs as _validate_scores

__all__ = [
    "Schedule",
    "UtilityProcessRun",
    "astar_threads",
    "influence_threads",
    "utility_processes_compute",
    "utility_processes_setup",
    "utility_processes_teardown",
    "utility_threads",
]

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


class UtilityProcessRun(NamedTuple):
    """Shared blocks and worker pool that one timed processes run lives in."""

    considerations: SharedMemory
    weights: SharedMemory
    actions: SharedMemory
    scores: SharedMemory
    pool: Pool
    shape: tuple[int, int, int]
    workers: int


def _release_blocks(blocks: tuple[SharedMemory, ...]) -> None:
    """Close and unlink shared blocks, ignoring ones already released."""
    for block in blocks:
        # a view still holding the mapping would raise; dropping it frees the block
        with contextlib.suppress(BufferError):
            block.close()
        with contextlib.suppress(OSError):
            block.unlink()


def _copy_block(array: FloatArray) -> SharedMemory:
    """Create one shared block holding a copy of a validated float array."""
    block = SharedMemory(create=True, size=max(int(array.nbytes), 1))
    view = np.ndarray(array.shape, dtype=array.dtype, buffer=block.buf)
    view[...] = array
    return block


def _output_block(item_count: int) -> SharedMemory:
    """Create one empty shared block large enough for item_count float64 values."""
    return SharedMemory(create=True, size=max(item_count * 8, 1))


def _warm_worker() -> None:
    """Compile the scoring kernel inside a worker before it sees any real task."""
    _score_actions(np.zeros((1, 1, 1), dtype=np.float64), np.zeros(1, dtype=np.float64))


def _score_into_shared(
    blocks: tuple[SharedMemory, ...], shape: tuple[int, int, int], begin: int, end: int
) -> None:
    """Attach views to the shared blocks and score the agents in [begin, end)."""
    agent_count, action_count, consideration_count = shape
    values = np.ndarray(shape, dtype=np.float64, buffer=blocks[0].buf)
    coefficients = np.ndarray((consideration_count,), dtype=np.float64, buffer=blocks[1].buf)
    out_actions = np.ndarray((agent_count,), dtype=np.int64, buffer=blocks[2].buf)
    out_scores = np.ndarray((agent_count,), dtype=np.float64, buffer=blocks[3].buf)
    best_action, best_score = _score_actions(values[begin:end], coefficients)
    out_actions[begin:end] = best_action
    out_scores[begin:end] = best_score


def _score_worker(
    names: tuple[str, str, str, str], shape: tuple[int, int, int], begin: int, end: int
) -> None:
    """Score one agent slice inside a spawned worker, then release its views."""
    blocks = tuple(SharedMemory(name) for name in names)
    try:
        # views die when this helper returns, so the blocks can be closed after it
        _score_into_shared(blocks, shape, begin, end)
    finally:
        for block in blocks:
            block.close()


def utility_processes_setup(
    considerations: FloatArray, weights: FloatArray, workers: int
) -> UtilityProcessRun:
    """Copy inputs into shared memory and start a warm spawn pool for one run."""
    values, coefficients = _validate_scores(considerations, weights)
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    agent_count = int(values.shape[0])
    made: list[SharedMemory] = []
    pool: Pool | None = None
    try:
        # append right after creating each block so a later failure frees them all
        made.append(_copy_block(values))
        made.append(_copy_block(coefficients))
        made.append(_output_block(agent_count))  # int64 best action per agent
        made.append(_output_block(agent_count))  # float64 best score per agent
        pool = multiprocessing.get_context("spawn").Pool(workers, initializer=_warm_worker)
    except BaseException:
        _release_blocks(tuple(made))
        raise
    return UtilityProcessRun(
        considerations=made[0],
        weights=made[1],
        actions=made[2],
        scores=made[3],
        pool=pool,
        shape=(agent_count, int(values.shape[1]), int(values.shape[2])),
        workers=workers,
    )


def utility_processes_compute(run: UtilityProcessRun) -> UtilityResult:
    """Score every agent in the worker processes and wait for all slices."""
    names = (run.considerations.name, run.weights.name, run.actions.name, run.scores.name)
    agent_count = run.shape[0]
    slices = [
        (
            worker * agent_count // run.workers,
            (worker + 1) * agent_count // run.workers,
        )
        for worker in range(run.workers)
    ]
    run.pool.starmap(_score_worker, [(names, run.shape, begin, end) for begin, end in slices])
    actions = np.ndarray((agent_count,), dtype=np.int64, buffer=run.actions.buf)
    scores = np.ndarray((agent_count,), dtype=np.float64, buffer=run.scores.buf)
    # copy out of shared memory: the blocks are freed by teardown
    return UtilityResult(best_action=actions.copy(), best_score=scores.copy())


def utility_processes_teardown(run: UtilityProcessRun) -> None:
    """Stop the workers and free every shared block of one run."""
    run.pool.close()
    run.pool.join()
    _release_blocks((run.considerations, run.weights, run.actions, run.scores))
