"""tests for the threads backend against the serial kernels."""

from __future__ import annotations

from multiprocessing.shared_memory import SharedMemory

import numba
import numpy as np
import pytest

from budgetick._types import BoolArray, FloatArray, IntArray
from budgetick.astar import shortest_path_lengths
from budgetick.backends import (
    astar_threads,
    influence_threads,
    utility_processes_compute,
    utility_processes_setup,
    utility_processes_teardown,
    utility_threads,
)
from budgetick.influence_map import diffuse_influence
from budgetick.utility_ai import UtilityResult, score_actions

# thread counts every machine supports, plus this machine's numba thread limit
_LIMIT = int(numba.config.NUMBA_NUM_THREADS)
_WORKERS = sorted({1, min(2, _LIMIT), _LIMIT})


def _influence_inputs() -> tuple[BoolArray, FloatArray]:
    passable = np.array(
        [[True, True, True], [True, False, True], [True, True, True]], dtype=np.bool_
    )
    initial = np.arange(9, dtype=np.float64).reshape(3, 3)
    return passable, initial


def _utility_inputs() -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(42)
    considerations = rng.random((64, 5, 4))
    weights = rng.random(4)
    return considerations, weights


def _astar_inputs() -> tuple[BoolArray, IntArray, IntArray]:
    rng = np.random.default_rng(7)
    passable = rng.random((24, 24)) > 0.25
    passable[0, 0] = True
    passable[23, 23] = True
    cells = np.argwhere(passable)
    picks = rng.integers(0, len(cells), size=(40, 2))
    starts = cells[picks[:, 0]][:, ::-1].astype(np.int64)
    goals = cells[picks[:, 1]][:, ::-1].astype(np.int64)
    return passable, starts, goals


@pytest.mark.parametrize("workers", _WORKERS)
def test_influence_threads_matches_serial(workers: int):
    passable, initial = _influence_inputs()
    expected = diffuse_influence(passable, initial, steps=5, side_weight=0.2)

    result = influence_threads(passable, initial, steps=5, side_weight=0.2, workers=workers)

    assert np.array_equal(result, expected)


@pytest.mark.parametrize("workers", _WORKERS)
def test_utility_threads_matches_serial(workers: int):
    considerations, weights = _utility_inputs()
    expected = score_actions(considerations, weights)

    result = utility_threads(considerations, weights, workers=workers)

    assert np.array_equal(result.best_action, expected.best_action)
    assert np.array_equal(result.best_score, expected.best_score)


@pytest.mark.parametrize("workers", _WORKERS)
@pytest.mark.parametrize("schedule", ["static", "chunked"])
def test_astar_threads_matches_serial(workers: int, schedule: str):
    passable, starts, goals = _astar_inputs()
    expected = shortest_path_lengths(passable, starts, goals)

    result = astar_threads(passable, starts, goals, workers=workers, schedule=schedule)

    assert np.array_equal(result, expected)


def test_astar_threads_static_allows_more_workers_than_agents():
    passable = np.ones((3, 3), dtype=np.bool_)
    starts = np.array([[0, 0]], dtype=np.int64)
    goals = np.array([[2, 2]], dtype=np.int64)
    expected = shortest_path_lengths(passable, starts, goals)

    result = astar_threads(passable, starts, goals, workers=_LIMIT, schedule="static")

    assert np.array_equal(result, expected)


def test_threads_rejects_zero_workers():
    passable, initial = _influence_inputs()

    with pytest.raises(ValueError, match="workers"):
        influence_threads(passable, initial, steps=1, side_weight=0.1, workers=0)


def test_threads_rejects_more_workers_than_the_thread_limit():
    passable, initial = _influence_inputs()

    with pytest.raises(ValueError, match="NUMBA_NUM_THREADS"):
        influence_threads(passable, initial, steps=1, side_weight=0.1, workers=_LIMIT + 1)


def test_astar_threads_rejects_unknown_schedule():
    passable, starts, goals = _astar_inputs()

    with pytest.raises(ValueError, match="schedule"):
        astar_threads(passable, starts, goals, workers=1, schedule="random")


def _run_processes(considerations: FloatArray, weights: FloatArray, workers: int) -> UtilityResult:
    run = utility_processes_setup(considerations, weights, workers)
    try:
        return utility_processes_compute(run)
    finally:
        utility_processes_teardown(run)


@pytest.mark.parametrize("workers", [1, 2])
def test_utility_processes_matches_serial(workers: int):
    considerations, weights = _utility_inputs()

    expected = score_actions(considerations, weights)
    result = _run_processes(considerations, weights, workers)

    assert np.array_equal(result.best_action, expected.best_action)
    assert np.array_equal(result.best_score, expected.best_score)


def test_utility_processes_compute_can_run_twice_per_setup():
    considerations, weights = _utility_inputs()
    expected = score_actions(considerations, weights)
    run = utility_processes_setup(considerations, weights, 1)

    try:
        first = utility_processes_compute(run)
        second = utility_processes_compute(run)
    finally:
        utility_processes_teardown(run)

    assert np.array_equal(first.best_action, expected.best_action)
    assert np.array_equal(second.best_score, expected.best_score)


def test_processes_more_workers_than_agents_still_match():
    considerations = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    weights = np.array([1.0, -1.0], dtype=np.float64)
    expected = score_actions(considerations, weights)

    result = _run_processes(considerations, weights, workers=4)

    assert np.array_equal(result.best_action, expected.best_action)
    assert np.array_equal(result.best_score, expected.best_score)


def test_processes_teardown_unlinks_shared_memory():
    considerations, weights = _utility_inputs()
    run = utility_processes_setup(considerations, weights, 1)
    names = [
        run.considerations.name,
        run.weights.name,
        run.actions.name,
        run.scores.name,
    ]

    utility_processes_teardown(run)

    for name in names:
        with pytest.raises(FileNotFoundError):
            SharedMemory(name)


def test_processes_rejects_zero_workers():
    considerations, weights = _utility_inputs()

    with pytest.raises(ValueError, match="workers"):
        utility_processes_setup(considerations, weights, 0)


def test_processes_validate_inputs_like_the_serial_kernel():
    considerations, weights = _utility_inputs()
    bad = considerations.copy()
    bad[0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="finite"):
        utility_processes_setup(bad, weights, 1)


def test_threads_validate_inputs_like_the_serial_kernels():
    passable, initial = _influence_inputs()
    bad_initial = initial.copy()
    bad_initial[0, 0] = np.inf

    with pytest.raises(ValueError, match="finite"):
        influence_threads(passable, bad_initial, steps=1, side_weight=0.1, workers=1)
    with pytest.raises(ValueError, match="3D"):
        utility_threads(np.ones((4, 4), dtype=np.float64), np.ones(4, dtype=np.float64), workers=1)
    with pytest.raises(ValueError, match="blocked"):
        astar_threads(
            passable,
            np.array([[1, 1]], dtype=np.int64),
            np.array([[0, 0]], dtype=np.int64),
            workers=1,
            schedule="chunked",
        )
