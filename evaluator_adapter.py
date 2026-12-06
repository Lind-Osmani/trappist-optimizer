"""Defensive interface to ESA's TRAPPIST-1 tour evaluator.

The ESA evaluator remains the source of truth for the mathematical problem.  This
module only validates inputs, normalises its return shape, and converts failures
into a finite, explicitly infeasible result suitable for a constrained optimiser.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import math
from numbers import Real
from pathlib import Path
from typing import Any, Iterable


_ESA_FILE = Path(__file__).with_name(
    "spoc-trappist-tour-trappist-tour-1679042673855.py"
)


@dataclass(frozen=True)
class EvaluationResult:
    """Normalised ESA result.

    ``objectives`` and the two constraint fields retain the ESA convention:
    objectives are minimised, the equality constraint must equal zero, and the
    inequality constraint is feasible when it is less than or equal to zero.
    For a rejected or failed evaluation, all numeric fields contain the finite
    deterministic penalty and ``feasible``/``valid`` are both ``False``.
    """

    objectives: tuple[float, float]
    equality_constraint: float
    inequality_constraint: float
    feasible: bool
    valid: bool
    error: str | None = None

    @property
    def constraints(self) -> tuple[float, float]:
        """Return constraints in ESA order: equality, then inequality."""

        return (self.equality_constraint, self.inequality_constraint)


def _load_esa_problem() -> Any:
    """Load and instantiate ESA's original ``trappist_tour`` class."""

    spec = importlib.util.spec_from_file_location("esa_trappist_evaluator", _ESA_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load ESA evaluator from {_ESA_FILE}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        evaluator_class = module.trappist_tour
    except AttributeError as exc:
        raise ImportError("ESA evaluator does not expose trappist_tour") from exc
    return evaluator_class()


class ESAEvaluatorAdapter:
    """Small, defensive wrapper around ESA's evaluator.

    ``evaluator`` is injectable solely to make failure paths unit-testable.  In
    normal use it is omitted and the untouched ESA file is loaded from this
    repository.
    """

    expected_variables = 34
    sequence_variables = 7
    penalty_value = 1.0e30

    def __init__(self, evaluator: Any | None = None) -> None:
        self._evaluator = evaluator if evaluator is not None else _load_esa_problem()

        lower, upper = self._evaluator.get_bounds()
        if len(lower) != self.expected_variables or len(upper) != self.expected_variables:
            raise ValueError("ESA evaluator returned bounds with the wrong length")
        self._lower_bounds = tuple(float(value) for value in lower)
        self._upper_bounds = tuple(float(value) for value in upper)
        if any(lower_value > upper_value for lower_value, upper_value in zip(self._lower_bounds, self._upper_bounds)):
            raise ValueError("ESA evaluator returned invalid bounds")

        example = tuple(self._evaluator.example())
        self.validate(example)
        self._example = example

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Return ESA's lower and upper bounds as immutable tuples."""

        return self._lower_bounds, self._upper_bounds

    @property
    def example(self) -> tuple[Any, ...]:
        """Return ESA's exact example decision vector."""

        return self._example

    def validate(self, candidate: Iterable[Any]) -> tuple[Any, ...]:
        """Validate a candidate and return it unchanged as a tuple.

        A ``ValueError`` is raised for malformed input.  Integer-valued floats
        in the final seven positions are accepted because ESA's own example
        encodes its sequence as ``0.0`` through ``6.0``; fractional values are
        rejected rather than silently truncated.
        """

        try:
            values = tuple(candidate)
        except (TypeError, ValueError) as exc:
            raise ValueError("Candidate must be an iterable of 34 numeric values") from exc

        if len(values) != self.expected_variables:
            raise ValueError(f"Candidate must contain exactly {self.expected_variables} variables")

        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"Candidate variable {index} is not numeric")
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Candidate variable {index} is not numeric") from exc
            if not math.isfinite(numeric_value):
                raise ValueError(f"Candidate variable {index} is not finite")
            if numeric_value < self._lower_bounds[index] or numeric_value > self._upper_bounds[index]:
                raise ValueError(f"Candidate variable {index} is outside ESA bounds")

        sequence = values[-self.sequence_variables :]
        indices: list[int] = []
        for offset, value in enumerate(sequence):
            numeric_value = float(value)
            if not numeric_value.is_integer():
                raise ValueError(f"Planet index {offset} must be an integer")
            indices.append(int(numeric_value))
        if sorted(indices) != list(range(self.sequence_variables)):
            raise ValueError("Final seven variables must be a permutation of integers 0 through 6")

        return values

    @classmethod
    def _penalty(cls, reason: str) -> EvaluationResult:
        """Create the deterministic finite result used for invalid evaluations."""

        value = cls.penalty_value
        return EvaluationResult(
            objectives=(value, value),
            equality_constraint=value,
            inequality_constraint=value,
            feasible=False,
            valid=False,
            error=reason,
        )

    @staticmethod
    def is_feasible(
        equality_constraint: Real,
        inequality_constraint: Real,
    ) -> bool:
        """Apply ESA's explicit feasibility convention to raw constraints."""

        try:
            equality = float(equality_constraint)
            inequality = float(inequality_constraint)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(equality) or not math.isfinite(inequality):
            return False
        return equality == 0.0 and inequality <= 0.0

    def evaluate(self, candidate: Iterable[Any]) -> EvaluationResult:
        """Validate and evaluate a candidate without allowing ordinary failures to escape."""

        try:
            values = self.validate(candidate)
            raw = self._evaluator.fitness(values)
            if isinstance(raw, (str, bytes)) or len(raw) != 4:
                raise ValueError("ESA evaluator returned a result with the wrong shape")

            numeric = []
            for index, value in enumerate(raw):
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(f"ESA evaluator returned a non-numeric value at index {index}")
                converted = float(value)
                if not math.isfinite(converted):
                    raise ValueError(f"ESA evaluator returned a non-finite value at index {index}")
                numeric.append(converted)

            objectives = (numeric[0], numeric[1])
            equality_constraint = numeric[2]
            inequality_constraint = numeric[3]
            return EvaluationResult(
                objectives=objectives,
                equality_constraint=equality_constraint,
                inequality_constraint=inequality_constraint,
                feasible=self.is_feasible(equality_constraint, inequality_constraint),
                valid=True,
            )
        except Exception as exc:
            return self._penalty(f"Evaluation rejected: {type(exc).__name__}: {exc}")


__all__ = ["ESAEvaluatorAdapter", "EvaluationResult"]
