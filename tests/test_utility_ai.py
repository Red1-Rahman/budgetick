"""tests for the serial utility scoring kernel."""

from __future__ import annotations

import numpy as np
import pytest

from budgetick._types import FloatArray, IntArray
from budgetick.utility_ai import UtilityResult, score_actions

_SEED = 4321


def _reference(considerations: FloatArray, weights: FloatArray) -> tuple[IntArray, FloatArray]:
    """Plain numpy version of the same weighted sum, used only as a correctness check."""
    scores = np.einsum("ijk,k->ij", considerations, weights)
    best_action = np.argmax(scores, axis=1)
    best_score = scores[np.arange(scores.shape[0]), best_action]
    return best_action.astype(np.int64), best_score


def test_hand_computed_scores():
    considerations = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 1.0], [0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.25, 0.75], dtype=np.float64)

    result = score_actions(considerations, weights)

    assert isinstance(result, UtilityResult)
    assert result.best_action.tolist() == [1, 0]
    np.testing.assert_allclose(result.best_score, [0.75, 1.0])
    assert result.best_action.dtype == np.int64
    assert result.best_score.dtype == np.float64


def test_tie_keeps_first_action():
    considerations = np.ones((2, 3, 1), dtype=np.float64)
    weights = np.ones(1, dtype=np.float64)

    result = score_actions(considerations, weights)

    assert result.best_action.tolist() == [0, 0]
    np.testing.assert_allclose(result.best_score, [1.0, 1.0])


def test_single_agent_action_and_consideration():
    considerations = np.array([[[0.5]]], dtype=np.float64)
    weights = np.array([2.0], dtype=np.float64)

    result = score_actions(considerations, weights)

    assert result.best_action.tolist() == [0]
    np.testing.assert_allclose(result.best_score, [1.0])


def test_zero_weights_give_zero_scores():
    considerations = np.arange(12, dtype=np.float64).reshape(2, 3, 2)
    weights = np.zeros(2, dtype=np.float64)

    result = score_actions(considerations, weights)

    assert result.best_action.tolist() == [0, 0]
    np.testing.assert_allclose(result.best_score, [0.0, 0.0])


def test_allows_negative_values():
    considerations = np.array([[[-1.0], [-2.0]]], dtype=np.float64)
    weights = np.array([2.0], dtype=np.float64)

    result = score_actions(considerations, weights)

    assert result.best_action.tolist() == [0]
    np.testing.assert_allclose(result.best_score, [-2.0])


def test_matches_numpy_reference_on_random_inputs():
    rng = np.random.default_rng(_SEED)
    for _ in range(50):
        agents = int(rng.integers(1, 7))
        actions = int(rng.integers(1, 6))
        count = int(rng.integers(1, 5))
        considerations = rng.random((agents, actions, count))
        weights = rng.random(count)

        result = score_actions(considerations, weights)
        expected_action, expected_score = _reference(considerations, weights)

        assert result.best_action.tolist() == expected_action.tolist()
        np.testing.assert_allclose(result.best_score, expected_score, rtol=1e-12, atol=1e-12)


def test_accepts_non_contiguous_inputs():
    considerations = np.asfortranarray(np.arange(8, dtype=np.float64).reshape(2, 2, 2))
    weights = np.array([1.0, 0.0], dtype=np.float64)

    result = score_actions(considerations, weights)

    assert result.best_action.tolist() == [1, 1]
    np.testing.assert_allclose(result.best_score, [2.0, 6.0])


def test_does_not_modify_inputs():
    considerations = np.arange(12, dtype=np.float64).reshape(2, 3, 2)
    weights = np.array([0.5, 0.25], dtype=np.float64)
    considerations_before = considerations.copy()
    weights_before = weights.copy()

    score_actions(considerations, weights)

    assert np.array_equal(considerations, considerations_before)
    assert np.array_equal(weights, weights_before)


def test_rejects_2d_considerations():
    considerations = np.ones((2, 2), dtype=np.float64)
    weights = np.ones(2, dtype=np.float64)

    with pytest.raises(ValueError, match="3D"):
        score_actions(considerations, weights)


def test_rejects_2d_weights():
    considerations = np.ones((2, 2, 2), dtype=np.float64)
    weights = np.ones((2, 2), dtype=np.float64)

    with pytest.raises(ValueError, match="1D"):
        score_actions(considerations, weights)


def test_rejects_consideration_count_mismatch():
    considerations = np.ones((2, 2, 3), dtype=np.float64)
    weights = np.ones(2, dtype=np.float64)

    with pytest.raises(ValueError, match="weights"):
        score_actions(considerations, weights)


def test_rejects_empty_considerations():
    considerations = np.zeros((0, 2, 2), dtype=np.float64)
    weights = np.ones(2, dtype=np.float64)

    with pytest.raises(ValueError, match="empty"):
        score_actions(considerations, weights)


def test_rejects_empty_weights():
    considerations = np.ones((2, 2, 2), dtype=np.float64)
    weights = np.zeros(0, dtype=np.float64)

    with pytest.raises(ValueError, match="empty"):
        score_actions(considerations, weights)


def test_rejects_non_finite_considerations():
    considerations = np.ones((2, 2, 2), dtype=np.float64)
    considerations[0, 0, 0] = np.nan
    weights = np.ones(2, dtype=np.float64)

    with pytest.raises(ValueError, match="finite"):
        score_actions(considerations, weights)


def test_rejects_non_finite_weights():
    considerations = np.ones((2, 2, 1), dtype=np.float64)
    weights = np.array([np.inf], dtype=np.float64)

    with pytest.raises(ValueError, match="finite"):
        score_actions(considerations, weights)
