import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluator_adapter import ESAEvaluatorAdapter
from nsga2_runner import (
    CandidateRecord,
    ExamplePerturbedSampling,
    MixedPerturbedSampling,
    _non_dominated,
    run_experiment,
)
from trappist_problem import TrappistContinuousProblem


class TestNSGA2Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = ESAEvaluatorAdapter()
        cls.problem = TrappistContinuousProblem(adapter=cls.adapter)

    def test_sampling_contains_example_and_uses_problem_dimension(self):
        sampling = ExamplePerturbedSampling(seed=42, perturbation_fraction=0.01)
        population = sampling._do(self.problem, 10)

        self.assertEqual(population.shape, (10, 27))
        np.testing.assert_array_equal(population[0], self.adapter.example[:27])
        self.assertTrue(np.all(population >= self.problem.xl))
        self.assertTrue(np.all(population <= self.problem.xu))

    def test_mixed_sampling_has_exact_small_and_large_groups(self):
        sampling = MixedPerturbedSampling(seed=42)
        population = sampling._do(self.problem, 20)
        span = self.problem.xu - self.problem.xl
        example = np.asarray(self.problem.example_continuous)

        self.assertEqual(population.shape, (20, 27))
        np.testing.assert_array_equal(population[0], example)
        self.assertTrue(np.all(np.abs(population[1:16] - example) <= 0.001 * span + 1e-12))
        self.assertTrue(np.all(np.abs(population[16:] - example) <= 0.02 * span + 1e-12))
        for row in population:
            self.adapter.validate(self.problem.decode(row))

    def test_non_dominated_filter_uses_minimization(self):
        records = [
            CandidateRecord((0.0,) * 34, (10.0, 20.0), 0.0, -1.0),
            CandidateRecord((1.0,) * 34, (12.0, 21.0), 0.0, -1.0),
            CandidateRecord((2.0,) * 34, (9.0, 25.0), 0.0, -1.0),
        ]

        nondominated = _non_dominated(records)

        self.assertEqual(nondominated, [records[0], records[2]])

    def test_small_run_writes_configuration_and_budget(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "result.json"
            payload = run_experiment(output_path, seed=42, population_size=10, max_evaluations=40)

            self.assertLessEqual(payload["optimization_evaluations"], 40)
            self.assertEqual(payload["configuration"]["population_size"], 10)
            self.assertEqual(payload["configuration"]["max_evaluations"], 40)
            self.assertEqual(payload["configuration"]["seed"], 42)
            self.assertTrue(payload["example"]["vector"][-7:] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            self.assertTrue(output_path.exists())
            self.assertEqual(json.loads(output_path.read_text(encoding="utf-8")), payload)


if __name__ == "__main__":
    unittest.main()
