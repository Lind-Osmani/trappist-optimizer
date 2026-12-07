"""Feasibility-aware local Δv refinement around ESA's example trajectory."""

from __future__ import annotations

from pathlib import Path
import json
import math
import time
from typing import Any, Iterable

import numpy as np

from evaluator_adapter import ESAEvaluatorAdapter, EvaluationResult
from nsga2_runner import CandidateRecord, _non_dominated, _record_is_consistent


REFERENCE_POINT = (2500.0, 4000.0)
FLIGHT_TIME_INDICES = tuple(range(2, 27, 4))
LOCAL_PARAMETER_INDICES = tuple(
    index
    for block_start in range(3, 27, 4)
    for index in (block_start, block_start + 1, block_start + 2)
)
LOCAL_PARAMETER_BLOCKS = tuple(
    tuple(block_start + offset for offset in range(3))
    for block_start in range(3, 27, 4)
)


def _record_from_json(data: dict[str, Any]) -> CandidateRecord:
    return CandidateRecord(
        vector=tuple(float(value) for value in data["vector"]),
        objectives=tuple(float(value) for value in data["objectives"]),
        equality_constraint=float(data["equality_constraint"]),
        inequality_constraint=float(data["inequality_constraint"]),
    )


def hypervolume_2d(
    records: Iterable[CandidateRecord],
    reference_point: tuple[float, float] = REFERENCE_POINT,
) -> float:
    """Compute minimization hypervolume for feasible 2D records.

    Only points strictly better than both reference coordinates contribute.
    The sweep is intentionally small and dependency-free for this two-objective
    report.
    """

    reference_dv, reference_time = reference_point
    points = {
        (record.objectives[0], record.objectives[1])
        for record in records
        if record.objectives[0] < reference_dv and record.objectives[1] < reference_time
    }
    if not points:
        return 0.0

    ordered = sorted(points)
    hypervolume = 0.0
    best_time = reference_time
    for index, (delta_v, travel_time) in enumerate(ordered):
        next_delta_v = ordered[index + 1][0] if index + 1 < len(ordered) else reference_dv
        best_time = min(best_time, travel_time)
        hypervolume += max(0.0, next_delta_v - delta_v) * max(0.0, reference_time - best_time)
    return hypervolume


def perturb_candidate(
    candidate: Iterable[float],
    indices: Iterable[int],
    step_fractions: dict[int, float],
    directions: dict[int, float],
    lower_bounds: Iterable[float],
    upper_bounds: Iterable[float],
) -> tuple[float, ...]:
    """Apply a bounded coordinate/block perturbation and preserve all other values."""

    values = np.asarray(tuple(candidate), dtype=float).copy()
    lower = np.asarray(tuple(lower_bounds), dtype=float)
    upper = np.asarray(tuple(upper_bounds), dtype=float)
    span = upper - lower
    for index in indices:
        values[index] = np.clip(
            values[index] + directions[index] * step_fractions[index] * span[index],
            lower[index],
            upper[index],
        )
    return tuple(float(value) for value in values)


class FeasibilityAwareLocalSearch:
    """Adaptive local search which accepts only feasible Δv improvements."""

    def __init__(
        self,
        adapter: ESAEvaluatorAdapter | None = None,
        *,
        seed: int = 42,
        max_evaluations: int = 300,
        initial_step_fraction: float = 0.01,
        success_factor: float = 1.25,
        failure_factor: float = 0.5,
        block_probability: float = 0.25,
    ) -> None:
        if max_evaluations < 1:
            raise ValueError("max_evaluations must be positive")
        if initial_step_fraction <= 0 or success_factor <= 1 or not 0 < failure_factor < 1:
            raise ValueError("Invalid adaptive step parameters")
        if not 0 <= block_probability <= 1:
            raise ValueError("block_probability must be between zero and one")

        self.adapter = adapter if adapter is not None else ESAEvaluatorAdapter()
        self.seed = seed
        self.max_evaluations = max_evaluations
        self.initial_step_fraction = initial_step_fraction
        self.success_factor = success_factor
        self.failure_factor = failure_factor
        self.block_probability = block_probability

        lower, upper = self.adapter.bounds
        self.lower_bounds = tuple(float(value) for value in lower)
        self.upper_bounds = tuple(float(value) for value in upper)
        self.example = tuple(float(value) for value in self.adapter.example)

    def _trial_indices(self, rng: np.random.Generator, iteration: int) -> tuple[int, ...]:
        if rng.random() < self.block_probability:
            return LOCAL_PARAMETER_BLOCKS[iteration % len(LOCAL_PARAMETER_BLOCKS)]
        return (LOCAL_PARAMETER_INDICES[iteration % len(LOCAL_PARAMETER_INDICES)],)

    def run(self) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed)
        steps = {index: self.initial_step_fraction for index in LOCAL_PARAMETER_INDICES}
        current_vector = self.example
        current_result = self.adapter.evaluate(current_vector)
        if not current_result.valid or not current_result.feasible:
            raise RuntimeError("ESA example must be feasible before local refinement")

        evaluations = 1
        feasible_evaluations = 1
        accepted_improvements = 0
        feasible_records = [CandidateRecord.from_result(current_vector, current_result)]
        start_time = time.perf_counter()

        iteration = 0
        while evaluations < self.max_evaluations:
            indices = self._trial_indices(rng, iteration)
            directions = {
                index: float(rng.choice(np.array([-1.0, 1.0])))
                for index in indices
            }
            trial_vector = perturb_candidate(
                current_vector,
                indices,
                steps,
                directions,
                self.lower_bounds,
                self.upper_bounds,
            )
            trial_result = self.adapter.evaluate(trial_vector)
            evaluations += 1

            is_feasible = trial_result.valid and trial_result.feasible
            if is_feasible:
                feasible_evaluations += 1
                feasible_records.append(CandidateRecord.from_result(trial_vector, trial_result))

            if is_feasible and trial_result.objectives[0] < current_result.objectives[0]:
                current_vector = trial_vector
                current_result = trial_result
                accepted_improvements += 1
                for index in indices:
                    steps[index] = min(steps[index] * self.success_factor, 0.25)
            else:
                for index in indices:
                    steps[index] = max(steps[index] * self.failure_factor, 1e-8)
            iteration += 1

        runtime_seconds = time.perf_counter() - start_time
        best_record = CandidateRecord.from_result(current_vector, current_result)
        non_dominated = _non_dominated(feasible_records)
        return {
            "best_record": best_record,
            "non_dominated": non_dominated,
            "feasible_records": feasible_records,
            "optimizer_evaluations": evaluations,
            "feasible_evaluations": feasible_evaluations,
            "accepted_improvements": accepted_improvements,
            "runtime_seconds": runtime_seconds,
            "final_step_fractions": steps,
        }


def _load_first_nsga2_records(path: Path) -> tuple[list[CandidateRecord], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    records = [_record_from_json(item) for item in data.get("feasible_candidates", [])]
    return records, data


def run_refinement_experiment(
    output_path: str | Path = Path("results") / "local_refinement_seed42.json",
    *,
    seed: int = 42,
    max_evaluations: int = 300,
) -> dict[str, Any]:
    """Run and persist the reproducible 300-evaluation local refinement."""

    search = FeasibilityAwareLocalSearch(seed=seed, max_evaluations=max_evaluations)
    outcome = search.run()
    example_record = CandidateRecord.from_result(search.example, search.adapter.evaluate(search.example))

    validation_evaluations = 1
    example_validation = search.adapter.evaluate(search.example)
    validation_evaluations += 1
    if not _record_is_consistent(example_record, example_validation):
        raise RuntimeError("ESA example failed validation")
    for record in outcome["non_dominated"]:
        validation_result = search.adapter.evaluate(record.vector)
        validation_evaluations += 1
        if not _record_is_consistent(record, validation_result):
            raise RuntimeError("Saved non-dominated candidate failed validation")

    baseline_path = Path("results") / "nsga2_seed42.json"
    nsga_records, nsga_data = _load_first_nsga2_records(baseline_path)
    hypervolume_before_example = hypervolume_2d([example_record])
    hypervolume_before_nsga2 = hypervolume_2d(nsga_records)
    hypervolume_after = hypervolume_2d(outcome["non_dominated"])
    dominates_example = any(
        record.objectives[0] < example_record.objectives[0]
        and record.objectives[1] <= example_record.objectives[1]
        for record in outcome["non_dominated"]
    )

    configuration = {
        "algorithm": "adaptive feasibility-aware coordinate/block local search",
        "seed": seed,
        "max_evaluations": max_evaluations,
        "fixed_sequence": list(search.example[-7:]),
        "fixed_flight_time_indices": list(FLIGHT_TIME_INDICES),
        "refined_parameter_indices": list(LOCAL_PARAMETER_INDICES),
        "initial_step_fraction": search.initial_step_fraction,
        "success_factor": search.success_factor,
        "failure_factor": search.failure_factor,
        "block_probability": search.block_probability,
        "serial": True,
        "reference_point": list(REFERENCE_POINT),
    }
    payload = {
        "configuration": configuration,
        "optimizer_evaluations": outcome["optimizer_evaluations"],
        "feasible_evaluations": outcome["feasible_evaluations"],
        "accepted_improvements": outcome["accepted_improvements"],
        "validation_evaluations": validation_evaluations,
        "runtime_seconds": outcome["runtime_seconds"],
        "example": example_record.to_json(),
        "best_feasible": outcome["best_record"].to_json(),
        "nondominated_feasible": [record.to_json() for record in outcome["non_dominated"]],
        "hypervolume": {
            "before_example": hypervolume_before_example,
            "before_first_nsga2": hypervolume_before_nsga2,
            "after_refinement": hypervolume_after,
            "reference_point": list(REFERENCE_POINT),
        },
        "comparison": {
            "first_nsga2_result_file": str(baseline_path),
            "first_nsga2_optimizer_evaluations": nsga_data.get("optimization_evaluations"),
            "first_nsga2_feasible_count": len(nsga_records),
            "first_nsga2_nondominated_count": len(nsga_data.get("non_dominated_feasible", [])),
            "refinement_dominates_example": dominates_example,
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    print(json.dumps(run_refinement_experiment(), indent=2))
