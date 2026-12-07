import unittest

import numpy as np

from evaluator_adapter import ESAEvaluatorAdapter, EvaluationResult
from trappist_problem import TrappistContinuousProblem, initialize_population


class RecordingAdapter:
    def __init__(self, bounds, example, result):
        self.bounds = bounds
        self.example = example
        self.result = result
        self.last_candidate = None

    def evaluate(self, candidate):
        self.last_candidate = tuple(candidate)
        return self.result


class TestTrappistContinuousProblem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = ESAEvaluatorAdapter()
        cls.problem = TrappistContinuousProblem(adapter=cls.adapter)

    def test_problem_exposes_only_continuous_variables(self):
        self.assertEqual(self.problem.n_var, 27)
        np.testing.assert_array_equal(self.problem.xl, self.adapter.bounds[0][:27])
        np.testing.assert_array_equal(self.problem.xu, self.adapter.bounds[1][:27])

    def test_decode_appends_exact_example_sequence(self):
        decoded = self.problem.decode(self.adapter.example[:27])

        self.assertEqual(len(decoded), 34)
        self.assertEqual(decoded[:27], self.adapter.example[:27])
        self.assertEqual(decoded[-7:], self.adapter.example[-7:])

    def test_example_evaluation_preserves_esa_values(self):
        out = {}
        self.problem._evaluate(np.asarray(self.adapter.example[:27]), out)

        np.testing.assert_allclose(out["F"], [2378.9924055772212, 3469.8267032589047])
        np.testing.assert_allclose(out["G"], [-635763351.2476916])
        np.testing.assert_allclose(out["H"], [0.0])

    def test_raw_constraints_are_mapped_to_pymoo_conventions(self):
        expected = EvaluationResult(
            objectives=(10.0, 20.0),
            equality_constraint=2.5,
            inequality_constraint=4.5,
            feasible=False,
            valid=True,
        )
        fake = RecordingAdapter(self.adapter.bounds, self.adapter.example, expected)
        problem = TrappistContinuousProblem(adapter=fake)
        out = {}
        problem._evaluate(np.asarray(self.adapter.example[:27]), out)

        self.assertEqual(fake.last_candidate[-7:], self.adapter.example[-7:])
        np.testing.assert_array_equal(out["F"], [10.0, 20.0])
        np.testing.assert_array_equal(out["G"], [4.5])
        np.testing.assert_array_equal(out["H"], [2.5])

    def test_initialization_contains_example_and_bounded_perturbations(self):
        population = initialize_population(self.problem, n_samples=8, seed=123, perturbation_fraction=0.01)

        self.assertEqual(population.shape, (8, 27))
        np.testing.assert_array_equal(population[0], self.adapter.example[:27])
        self.assertTrue(np.all(population >= self.problem.xl))
        self.assertTrue(np.all(population <= self.problem.xu))
        span = self.problem.xu - self.problem.xl
        self.assertTrue(np.all(np.abs(population[1:] - population[0]) <= 0.01 * span + 1e-12))

    def test_initialization_is_reproducible_for_a_seed(self):
        first = initialize_population(self.problem, n_samples=4, seed=9)
        second = initialize_population(self.problem, n_samples=4, seed=9)

        np.testing.assert_array_equal(first, second)


if __name__ == "__main__":
    unittest.main()
