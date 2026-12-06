"""Small reproducible NSGA-II experiment for the fixed-sequence baseline."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

from evaluator_adapter import ESAEvaluatorAdapter, EvaluationResult
from pareto import dominates
from trappist_problem import TrappistContinuousProblem, initialize_population


DEFAULT_SEED = 42
DEFAULT_POPULATION_SIZE = 10
DEFAULT_MAX_EVALUATIONS = 40


@dataclass(frozen=True)
class CandidateRecord:
    vector: tuple[float, ...]
    objectives: tuple[float, float]
    equality_constraint: float
    inequality_constraint: float

    @classmethod
    def from_result(cls, vector: Any, result: EvaluationResult) -> "CandidateRecord":
        return cls(
            vector=tuple(float(value) for value in vector),
            objectives=tuple(float(value) for value in result.objectives),
            equality_constraint=float(result.equality_constraint),
            inequality_constraint=float(result.inequality_constraint),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "vector": list(self.vector),
            "objectives": list(self.objectives),
            "equality_constraint": self.equality_constraint,
            "inequality_constraint": self.inequality_constraint,
        }


class ExamplePerturbedSampling(Sampling):
    """Pymoo sampling adapter for the exact example plus bounded perturbations."""

    def __init__(self, seed: int, perturbation_fraction: float = 0.05) -> None:
        super().__init__()
        self.seed = seed
        self.perturbation_fraction = perturbation_fraction

    def _do(self, problem, n_samples, **kwargs):
        return initialize_population(
            problem,
            n_samples=int(n_samples),
            seed=self.seed,
            perturbation_fraction=self.perturbation_fraction,
        )


class RecordingAdapter:
    """Delegate to the ESA adapter while recording every optimizer evaluation."""

    def __init__(self, adapter: ESAEvaluatorAdapter) -> None:
        self._adapter = adapter
        self.bounds = adapter.bounds
        self.example = adapter.example
        self.evaluations: list[tuple[tuple[float, ...], EvaluationResult]] = []

    def evaluate(self, candidate) -> EvaluationResult:
        vector = tuple(float(value) for value in candidate)
        result = self._adapter.evaluate(vector)
        self.evaluations.append((vector, result))
        return result


def _record_is_consistent(record: CandidateRecord, result: EvaluationResult) -> bool:
    return (
        result.valid
        and result.feasible
        and np.allclose(result.objectives, record.objectives, rtol=1e-10, atol=1e-8)
        and math.isclose(
            result.equality_constraint,
            record.equality_constraint,
            rel_tol=1e-10,
            abs_tol=1e-8,
        )
        and math.isclose(
            result.inequality_constraint,
            record.inequality_constraint,
            rel_tol=1e-10,
            abs_tol=1e-8,
        )
    )


def _non_dominated(records: list[CandidateRecord]) -> list[CandidateRecord]:
    result = []
    for candidate in records:
        if not any(
            other is not candidate and dominates(other.objectives, candidate.objectives)
            for other in records
        ):
            result.append(candidate)
    return result


def _record_or_none(records: list[CandidateRecord], objective_index: int) -> CandidateRecord | None:
    if not records:
        return None
    return min(records, key=lambda record: record.objectives[objective_index])


def run_experiment(
    output_path: str | Path = Path("results") / "nsga2_seed42.json",
    *,
    seed: int = DEFAULT_SEED,
    population_size: int = DEFAULT_POPULATION_SIZE,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
    perturbation_fraction: float = 0.05,
) -> dict[str, Any]:
    """Run the bounded 40-evaluation fixed-sequence NSGA-II experiment."""

    if population_size < 1:
        raise ValueError("population_size must be positive")
    if max_evaluations < population_size:
        raise ValueError("max_evaluations must be at least population_size")

    base_adapter = ESAEvaluatorAdapter()
    example_vector = tuple(float(value) for value in base_adapter.example)
    recording_adapter = RecordingAdapter(base_adapter)
    problem = TrappistContinuousProblem(adapter=recording_adapter)
    algorithm = NSGA2(
        pop_size=population_size,
        sampling=ExamplePerturbedSampling(
            seed=seed,
            perturbation_fraction=perturbation_fraction,
        ),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )

    start_time = time.perf_counter()
    minimize(
        problem,
        algorithm,
        termination=("n_evals", max_evaluations),
        seed=seed,
        verbose=False,
    )
    runtime_seconds = time.perf_counter() - start_time

    optimization_evaluations = len(recording_adapter.evaluations)
    if optimization_evaluations > max_evaluations:
        raise RuntimeError(
            f"Optimization evaluated {optimization_evaluations} candidates; "
            f"budget was {max_evaluations}"
        )

    feasible_candidates = [
        CandidateRecord.from_result(vector, result)
        for vector, result in recording_adapter.evaluations
        if result.valid and result.feasible
    ]
    non_dominated = _non_dominated(feasible_candidates)

    # Preserve and independently validate the exact ESA baseline.
    example_result = base_adapter.evaluate(example_vector)
    if not example_result.valid or not example_result.feasible:
        raise RuntimeError("ESA example unexpectedly became infeasible")
    example_record = CandidateRecord.from_result(example_vector, example_result)

    validation_evaluations = 1
    for record in feasible_candidates:
        validation_result = base_adapter.evaluate(record.vector)
        validation_evaluations += 1
        if not _record_is_consistent(record, validation_result):
            raise RuntimeError("Saved feasible candidate failed validation")

    best_delta_v = _record_or_none(feasible_candidates, 0)
    best_travel_time = _record_or_none(feasible_candidates, 1)
    improves_example = any(
        dominates(record.objectives, example_record.objectives)
        for record in feasible_candidates
        if record.vector != example_record.vector
    )

    configuration = {
        "algorithm": "NSGA2",
        "pymoo_version": "0.6.1.6",
        "population_size": population_size,
        "max_evaluations": max_evaluations,
        "seed": seed,
        "serial": True,
        "fixed_sequence": list(example_vector[-7:]),
        "sampling": {
            "type": "ESA example plus bounded perturbations",
            "perturbation_fraction": perturbation_fraction,
        },
        "crossover": {"type": "SBX", "probability": 0.9, "eta": 15},
        "mutation": {"type": "PolynomialMutation", "eta": 20},
        "eliminate_duplicates": True,
    }
    result_payload = {
        "configuration": configuration,
        "optimization_evaluations": optimization_evaluations,
        "optimization_runtime_seconds": runtime_seconds,
        "validation_evaluations": validation_evaluations,
        "example": example_record.to_json(),
        "feasible_candidates": [record.to_json() for record in feasible_candidates],
        "non_dominated_feasible": [record.to_json() for record in non_dominated],
        "best_delta_v": best_delta_v.to_json() if best_delta_v else None,
        "best_travel_time": best_travel_time.to_json() if best_travel_time else None,
        "improves_upon_example": improves_example,
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result_payload, indent=2) + "\n", encoding="utf-8")
    return result_payload


if __name__ == "__main__":
    payload = run_experiment()
    print(json.dumps(payload, indent=2))
