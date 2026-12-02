"""tests for the serial influence map diffusion stencil."""

from __future__ import annotations

import numpy as np
import pytest

from budgetick._types import BoolArray, FloatArray
from budgetick.influence_map import diffuse_influence

_SEED = 1234


def _open_grid(height: int, width: int) -> BoolArray:
    return np.ones((height, width), dtype=np.bool_)


def _empty_values(height: int, width: int) -> FloatArray:
    return np.zeros((height, width), dtype=np.float64)


def _reference(
    passable: BoolArray, initial: FloatArray, steps: int, side_weight: float
) -> FloatArray:
    """Plain numpy version of the same stencil, used only as a correctness check."""
    current = np.where(passable, initial, 0.0)
    center_weight = 1.0 - 4.0 * side_weight
    for _ in range(steps):
        padded = np.pad(current, 1, mode="constant")
        neighbours = padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
        following = center_weight * current + side_weight * neighbours
        current = np.where(passable, following, 0.0)
    return current


def test_one_step_spreads_to_four_neighbours():
    passable = _open_grid(3, 3)
    initial = _empty_values(3, 3)
    initial[1, 1] = 1.0

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.2)

    expected = np.array([[0.0, 0.2, 0.0], [0.2, 0.2, 0.2], [0.0, 0.2, 0.0]], dtype=np.float64)
    np.testing.assert_allclose(result, expected)


def test_one_step_center_weight():
    passable = _open_grid(3, 3)
    initial = _empty_values(3, 3)
    initial[1, 1] = 1.0

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.1)

    expected = np.array([[0.0, 0.1, 0.0], [0.1, 0.6, 0.1], [0.0, 0.1, 0.0]], dtype=np.float64)
    np.testing.assert_allclose(result, expected)


def test_two_steps_spread_to_corners():
    passable = _open_grid(3, 3)
    initial = _empty_values(3, 3)
    initial[1, 1] = 1.0

    result = diffuse_influence(passable, initial, steps=2, side_weight=0.2)

    expected = np.full((3, 3), 0.08, dtype=np.float64)
    expected[1, 1] = 0.2
    np.testing.assert_allclose(result, expected)


def test_blocked_cell_stays_zero_and_blocks_its_contribution():
    passable = np.array(
        [[True, True, True], [True, False, True], [True, True, True]], dtype=np.bool_
    )
    initial = _empty_values(3, 3)
    initial[0, 0] = 1.0

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.2)

    expected = np.array([[0.2, 0.2, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    np.testing.assert_allclose(result, expected)


def test_blocked_source_does_not_leak():
    passable = np.array([[True, False, True]], dtype=np.bool_)
    initial = np.array([[0.0, 5.0, 0.0]], dtype=np.float64)

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.1)
    result_zero = diffuse_influence(passable, initial, steps=0, side_weight=0.1)

    np.testing.assert_array_equal(result, np.zeros((1, 3), dtype=np.float64))
    np.testing.assert_array_equal(result_zero, np.zeros((1, 3), dtype=np.float64))


def test_blocked_cell_value_is_zeroed():
    passable = np.array([[False]], dtype=np.bool_)
    initial = np.array([[5.0]], dtype=np.float64)

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.2)

    assert result[0, 0] == 0.0


def test_single_cell_grid():
    passable = _open_grid(1, 1)
    initial = np.array([[1.0]], dtype=np.float64)

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.2)

    np.testing.assert_allclose(result, np.array([[0.2]], dtype=np.float64))


def test_one_row_grid():
    passable = _open_grid(1, 3)
    initial = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.1)

    np.testing.assert_allclose(result, np.array([[0.1, 0.6, 0.1]], dtype=np.float64))


def test_one_column_grid():
    passable = _open_grid(3, 1)
    initial = np.array([[0.0], [1.0], [0.0]], dtype=np.float64)

    result = diffuse_influence(passable, initial, steps=1, side_weight=0.1)

    np.testing.assert_allclose(result, np.array([[0.1], [0.6], [0.1]], dtype=np.float64))


def test_zero_steps_returns_a_copy():
    passable = _open_grid(2, 2)
    initial = _empty_values(2, 2)
    initial[0, 0] = 1.0

    result = diffuse_influence(passable, initial, steps=0, side_weight=0.2)

    np.testing.assert_array_equal(result, initial)
    assert result is not initial
    assert not np.shares_memory(result, initial)


def test_converts_initial_to_float64():
    passable = _open_grid(2, 2)
    initial = np.array([[0, 1], [0, 0]], dtype=np.int64)

    result = diffuse_influence(passable, initial, steps=0, side_weight=0.2)

    assert result.dtype == np.float64


def test_does_not_modify_inputs():
    passable = _open_grid(3, 3)
    initial = _empty_values(3, 3)
    initial[1, 1] = 1.0
    passable_before = passable.copy()
    initial_before = initial.copy()

    diffuse_influence(passable, initial, steps=3, side_weight=0.2)

    np.testing.assert_array_equal(passable, passable_before)
    np.testing.assert_array_equal(initial, initial_before)


def test_matches_reference_on_random_grids():
    rng = np.random.default_rng(_SEED)
    for _ in range(5):
        passable = rng.random((4, 5)) > 0.3
        initial = rng.random((4, 5))
        for steps in range(4):
            for side_weight in (0.1, 0.2):
                result = diffuse_influence(passable, initial, steps, side_weight)
                expected = _reference(passable, initial, steps, side_weight)
                np.testing.assert_allclose(result, expected, rtol=0.0, atol=1e-12)


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="same shape"):
        diffuse_influence(_open_grid(2, 3), _empty_values(3, 2), steps=1, side_weight=0.2)


def test_rejects_negative_steps():
    with pytest.raises(ValueError, match="steps"):
        diffuse_influence(_open_grid(2, 2), _empty_values(2, 2), steps=-1, side_weight=0.2)


def test_rejects_side_weight_out_of_range():
    with pytest.raises(ValueError, match="side_weight"):
        diffuse_influence(_open_grid(2, 2), _empty_values(2, 2), steps=1, side_weight=0.3)


def test_rejects_non_2d_passable():
    with pytest.raises(ValueError, match="2D"):
        diffuse_influence(np.ones(3, dtype=np.bool_), _empty_values(3, 1), steps=1, side_weight=0.2)


def test_rejects_non_2d_initial():
    with pytest.raises(ValueError, match="2D"):
        diffuse_influence(_open_grid(2, 2), np.zeros(4, dtype=np.float64), steps=1, side_weight=0.2)


def test_rejects_empty_grid():
    with pytest.raises(ValueError, match="empty"):
        diffuse_influence(
            np.zeros((0, 0), dtype=np.bool_),
            np.zeros((0, 0), dtype=np.float64),
            steps=1,
            side_weight=0.2,
        )


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_initial(bad: float):
    initial = _empty_values(2, 2)
    initial[0, 0] = bad

    with pytest.raises(ValueError, match="finite"):
        diffuse_influence(_open_grid(2, 2), initial, steps=1, side_weight=0.2)
