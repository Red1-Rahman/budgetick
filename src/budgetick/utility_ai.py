# src/budgetick/utility_ai.py
"""Serial utility scoring for a fixed set of actions per agent."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from budgetick._types import FloatArray, IntArray

__all__ = ["UtilityResult", "score_actions"]

# cache=False keeps JIT cold start measurable. With the installed numba stubs,
# bare @njit is typed as _JITWrapper; passing cache=False makes mypy see the
# Dispatcher with the real signature, so it checks the calls.


@dataclass(frozen=True, slots=True)
class UtilityResult:
    """Best action and its utility for every agent."""

    best_action: IntArray
    best_score: FloatArray


@njit(cache=False)
def _action_score(
    considerations: FloatArray, weights: FloatArray, agent: int, action: int
) -> float:
    """Weighted sum of one action's considerations. Requires a 3D array and 1D weights."""
    total = 0.0
    for index in range(weights.shape[0]):
        total += considerations[agent, action, index] * weights[index]
    return total


@njit(cache=False)
def _score_actions(considerations: FloatArray, weights: FloatArray) -> tuple[IntArray, FloatArray]:
    """Score every action and keep the first highest one. Requires finite, non-empty inputs."""
    agent_count, action_count, _ = considerations.shape
    best_action = np.zeros(agent_count, dtype=np.int64)
    best_score = np.full(agent_count, -np.inf, dtype=np.float64)
    for agent in range(agent_count):
        for action in range(action_count):
            score = _action_score(considerations, weights, agent, action)
            if score > best_score[agent]:
                best_score[agent] = score
                best_action[agent] = action
    return best_action, best_score


def _validated_inputs(
    considerations: FloatArray, weights: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Convert and check scoring inputs. Raises ValueError on bad input."""
    values = np.ascontiguousarray(considerations, dtype=np.float64)
    coefficients = np.ascontiguousarray(weights, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("considerations must be a 3D array")
    if coefficients.ndim != 1:
        raise ValueError("weights must be a 1D array")
    if values.size == 0:
        raise ValueError("considerations must not be empty")
    if coefficients.size == 0:
        raise ValueError("weights must not be empty")
    if values.shape[2] != coefficients.shape[0]:
        raise ValueError(
            f"considerations has {values.shape[2]} values per action, "
            f"but weights has {coefficients.shape[0]}"
        )
    if not np.isfinite(values).all():
        raise ValueError("considerations must contain only finite numbers")
    if not np.isfinite(coefficients).all():
        raise ValueError("weights must contain only finite numbers")
    return values, coefficients


def score_actions(considerations: FloatArray, weights: FloatArray) -> UtilityResult:
    """Return the highest-utility action for each agent.

    ``considerations`` has shape ``(agents, actions, considerations)`` and holds one
    value per consideration, such as distance or health. ``weights`` holds one weight
    per consideration. An action's utility is the weighted sum of its considerations.
    Ties keep the lowest action index. Inputs must be finite and non-empty.
    """
    values, coefficients = _validated_inputs(considerations, weights)
    best_action, best_score = _score_actions(values, coefficients)
    return UtilityResult(best_action=best_action, best_score=best_score)
