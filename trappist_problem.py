"""Minimal pymoo problem definition for the fixed-sequence TRAPPIST-1 case."""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any

import numpy as np
from pymoo.core.problem import ElementwiseProblem

from evaluator_adapter import ESAEvaluatorAdapter


CONTINUOUS_VARIABLES = 27
SEQUENCE_VARIABLES = 7


class TrappistContinuousProblem(ElementwiseProblem):
    """Expose ESA's first 27 variables as a constrained pymoo problem.

    The visiting sequence is deliberately fixed to the sequence in ESA's
    example.  This milestone prepares a safe continuous baseline; sequence
    optimisation is outside this class for now.
    """

    def __init__(self, adapter: ESAEvaluatorAdapter | None = None) -> None:
        self.adapter = adapter if adapter is not None else ESAEvaluatorAdapter()
        lower, upper = self.adapter.bounds
        if len(lower) < CONTINUOUS_VARIABLES or len(upper) < CONTINUOUS_VARIABLES:
            raise ValueError("Adapter must expose ESA bounds for the first 27 variables")
        lower = lower[:CONTINUOUS_VARIABLES]
        upper = upper[:CONTINUOUS_VARIABLES]

        self.fixed_sequence = tuple(self.adapter.example[-SEQUENCE_VARIABLES:])
        self.example_continuous = tuple(self.adapter.example[:CONTINUOUS_VARIABLES])
        self.continuous_lower_bounds = tuple(lower)
        self.continuous_upper_bounds = tuple(upper)

        super().__init__(
            n_var=CONTINUOUS_VARIABLES,
            n_obj=2,
            n_ieq_constr=1,
            n_eq_constr=1,
            xl=np.asarray(lower, dtype=float),
            xu=np.asarray(upper, dtype=float),
        )

    def decode(self, continuous_candidate: Any) -> tuple[Any, ...]:
        """Append the fixed ESA example sequence to a 27-value candidate."""

        try:
            values = tuple(continuous_candidate)
        except (TypeError, ValueError) as exc:
            raise ValueError("Continuous candidate must contain exactly 27 values") from exc
        if len(values) != CONTINUOUS_VARIABLES:
            raise ValueError("Continuous candidate must contain exactly 27 values")
        return values + self.fixed_sequence

    def _evaluate(self, x, out, *args, **kwargs):
        result = self.adapter.evaluate(self.decode(x))
        out["F"] = np.asarray(result.objectives, dtype=float)
        # pymoo uses G <= 0 for inequalities and H == 0 for equalities.
        out["G"] = np.asarray([result.inequality_constraint], dtype=float)
        out["H"] = np.asarray([result.equality_constraint], dtype=float)


def initialize_population(
    problem: TrappistContinuousProblem,
    n_samples: int,
    seed: int | None = None,
    perturbation_fraction: float = 0.05,
) -> np.ndarray:
    """Return an initial continuous population containing ESA's exact example.

    Row zero is the unmodified ESA example.  Remaining rows receive independent
    uniform perturbations bounded by ``perturbation_fraction`` of each variable's
    ESA range, followed by clipping to the declared bounds.
    """

    if isinstance(n_samples, bool) or not isinstance(n_samples, Integral) or n_samples < 1:
        raise ValueError("n_samples must be a positive integer")
    if not isinstance(perturbation_fraction, Real) or not np.isfinite(perturbation_fraction):
        raise ValueError("perturbation_fraction must be finite and non-negative")
    if perturbation_fraction < 0:
        raise ValueError("perturbation_fraction must be non-negative")

    lower = np.asarray(problem.continuous_lower_bounds, dtype=float)
    upper = np.asarray(problem.continuous_upper_bounds, dtype=float)
    example = np.asarray(problem.example_continuous, dtype=float)
    population = np.empty((int(n_samples), CONTINUOUS_VARIABLES), dtype=float)
    population[0] = example
    if n_samples > 1:
        rng = np.random.default_rng(seed)
        span = upper - lower
        perturbations = rng.uniform(
            -float(perturbation_fraction),
            float(perturbation_fraction),
            size=(int(n_samples) - 1, CONTINUOUS_VARIABLES),
        ) * span
        population[1:] = np.clip(example + perturbations, lower, upper)
    return population


def initialize_mixed_population(
    problem: TrappistContinuousProblem,
    seed: int | None = None,
    *,
    small_count: int = 15,
    large_count: int = 4,
    small_fraction: float = 0.001,
    large_fraction: float = 0.02,
) -> np.ndarray:
    """Return one exact example plus small- and large-perturbation rows.

    The returned population has ``1 + small_count + large_count`` rows.  The
    first row is the exact ESA example; the next rows use ``small_fraction``
    perturbations and the final rows use ``large_fraction`` perturbations.
    Every value is clipped to the continuous ESA bounds.
    """

    for name, count in (("small_count", small_count), ("large_count", large_count)):
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    for name, fraction in (("small_fraction", small_fraction), ("large_fraction", large_fraction)):
        if not isinstance(fraction, Real) or not np.isfinite(fraction) or fraction < 0:
            raise ValueError(f"{name} must be finite and non-negative")

    lower = np.asarray(problem.continuous_lower_bounds, dtype=float)
    upper = np.asarray(problem.continuous_upper_bounds, dtype=float)
    example = np.asarray(problem.example_continuous, dtype=float)
    rng = np.random.default_rng(seed)
    span = upper - lower
    rows = [example]
    for count, fraction in ((small_count, small_fraction), (large_count, large_fraction)):
        if count:
            perturbations = rng.uniform(
                -float(fraction),
                float(fraction),
                size=(int(count), CONTINUOUS_VARIABLES),
            ) * span
            rows.append(np.clip(example + perturbations, lower, upper))
    return np.vstack(rows)


__all__ = [
    "CONTINUOUS_VARIABLES",
    "SEQUENCE_VARIABLES",
    "TrappistContinuousProblem",
    "initialize_population",
    "initialize_mixed_population",
]
