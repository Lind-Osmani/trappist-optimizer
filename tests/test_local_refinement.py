import math
import unittest

import numpy as np

from evaluator_adapter import ESAEvaluatorAdapter, EvaluationResult
from local_refinement import (
    FLIGHT_TIME_INDICES,
    LOCAL_PARAMETER_INDICES,
    FeasibilityAwareLocalSearch,
    hypervolume_2d,
    perturb_candidate,
)
from nsga2_runner import CandidateRecord


class AlwaysRejectingAdapter:
    def __init__(self, real_adapter):
        self.bounds = real_adapter.bounds
        self.example = real_adapter.example

    def evaluate(self, candidate):
        if tuple(candidate) == tuple(self.example):
            return EvaluationResult((100.0, 200.0), 0.0, -1.0, True, True)
        return EvaluationResult((1.0e30, 1.0e30), 1.0e30, 1.0e30, False, False, "rejected")


class TestLocalRefinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = ESAEvaluatorAdapter()

    def test_refinement_indices_exclude_times_and_sequence(self):
        self.assertTrue(set(FLIGHT_TIME_INDICES).isdisjoint(LOCAL_PARAMETER_INDICES))
        self.assertTrue(all(index < 27 for index in LOCAL_PARAMETER_INDICES))
        self.assertEqual(len(LOCAL_PARAMETER_INDICES), 18)

    def test_perturbation_preserves_fixed_values(self):
        candidate = self.adapter.example
        steps = {index: 0.01 for index in LOCAL_PARAMETER_INDICES}
        directions = {index: 1.0 for index in LOCAL_PARAMETER_INDICES}
        perturbed = perturb_candidate(
            candidate,
            (3, 4, 5),
            steps,
            directions,
            self.adapter.bounds[0],
            self.adapter.bounds[1],
        )

        self.assertEqual(perturbed[-7:], candidate[-7:])
        for index in FLIGHT_TIME_INDICES:
            self.assertEqual(perturbed[index], candidate[index])
        self.assertNotEqual(perturbed[3], candidate[3])

    def test_hypervolume_uses_minimization_reference_region(self):
        records = [
            CandidateRecord((0.0,) * 34, (2.0, 3.0), 0.0, -1.0),
            CandidateRecord((1.0,) * 34, (3.0, 4.0), 0.0, -1.0),
        ]

        self.assertAlmostEqual(hypervolume_2d(records, (5.0, 5.0)), 6.0)
        self.assertEqual(hypervolume_2d(records, (1.0, 1.0)), 0.0)

    def test_infeasible_trials_are_never_accepted(self):
        search = FeasibilityAwareLocalSearch(
            adapter=AlwaysRejectingAdapter(self.adapter),
            seed=42,
            max_evaluations=8,
        )
        outcome = search.run()

        self.assertEqual(outcome["optimizer_evaluations"], 8)
        self.assertEqual(outcome["feasible_evaluations"], 1)
        self.assertEqual(outcome["accepted_improvements"], 0)
        self.assertEqual(outcome["best_record"].vector, tuple(self.adapter.example))


if __name__ == "__main__":
    unittest.main()
