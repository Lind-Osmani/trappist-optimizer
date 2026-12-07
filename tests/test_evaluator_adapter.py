import hashlib
import math
from pathlib import Path
import unittest

from evaluator_adapter import ESAEvaluatorAdapter


class FakeEvaluator:
    def __init__(self, bounds, example, output=None, error=None):
        self._bounds = bounds
        self._example = example
        self.output = output
        self.error = error

    def get_bounds(self):
        return self._bounds

    def example(self):
        return self._example

    def fitness(self, _candidate):
        if self.error is not None:
            raise self.error
        return self.output


class TestESAEvaluatorAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = ESAEvaluatorAdapter()

    def test_example_reproduces_esa_result(self):
        result = self.adapter.evaluate(self.adapter.example)

        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.objectives[0], 2378.9924055772212, places=9)
        self.assertAlmostEqual(result.objectives[1], 3469.8267032589047, places=9)
        self.assertEqual(result.equality_constraint, 0)
        self.assertAlmostEqual(result.inequality_constraint, -635763351.2476916, places=6)

    def test_example_is_feasible(self):
        result = self.adapter.evaluate(self.adapter.example)

        self.assertTrue(self.adapter.is_feasible(*result.constraints))
        self.assertTrue(result.feasible)

    def test_feasibility_rejects_non_finite_constraints(self):
        self.assertFalse(self.adapter.is_feasible(0.0, math.inf))
        self.assertFalse(self.adapter.is_feasible(math.nan, -1.0))

    def test_bounds_and_example_are_exposed(self):
        lower, upper = self.adapter.bounds

        self.assertEqual(len(lower), 34)
        self.assertEqual(len(upper), 34)
        self.assertEqual(len(self.adapter.example), 34)
        self.assertEqual(tuple(self.adapter.example[-7:]), (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0))

    def test_incorrect_vector_length_is_rejected(self):
        with self.assertRaises(ValueError):
            self.adapter.validate(self.adapter.example[:-1])

    def test_duplicate_planet_indices_are_rejected(self):
        candidate = list(self.adapter.example)
        candidate[-1] = candidate[-2]

        with self.assertRaises(ValueError):
            self.adapter.validate(candidate)

    def test_non_integer_planet_indices_are_rejected(self):
        candidate = list(self.adapter.example)
        candidate[-1] = 5.5

        with self.assertRaises(ValueError):
            self.adapter.validate(candidate)

    def test_non_finite_inputs_are_rejected(self):
        for value in (math.nan, math.inf, -math.inf):
            candidate = list(self.adapter.example)
            candidate[0] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.adapter.validate(candidate)

    def test_invalid_input_evaluation_returns_finite_infeasible_penalty(self):
        result = self.adapter.evaluate(self.adapter.example[:-1])

        self.assertFalse(result.valid)
        self.assertFalse(result.feasible)
        self.assertTrue(all(math.isfinite(value) for value in result.objectives + result.constraints))
        self.assertEqual(result.objectives, (ESAEvaluatorAdapter.penalty_value,) * 2)

    def _adapter_with_fake(self, output=None, error=None):
        fake = FakeEvaluator(self.adapter.bounds, self.adapter.example, output=output, error=error)
        return ESAEvaluatorAdapter(evaluator=fake)

    def test_esa_exception_returns_infeasible_penalty(self):
        result = self._adapter_with_fake(error=RuntimeError("simulated ESA failure")).evaluate(
            self.adapter.example
        )

        self.assertFalse(result.valid)
        self.assertFalse(result.feasible)
        self.assertIn("RuntimeError", result.error)

    def test_malformed_output_returns_infeasible_penalty(self):
        result = self._adapter_with_fake(output=(1.0, 2.0)).evaluate(self.adapter.example)

        self.assertFalse(result.valid)
        self.assertFalse(result.feasible)

    def test_non_finite_output_returns_infeasible_penalty(self):
        result = self._adapter_with_fake(output=(1.0, math.inf, 0.0, -1.0)).evaluate(
            self.adapter.example
        )

        self.assertFalse(result.valid)
        self.assertFalse(result.feasible)
        self.assertTrue(all(math.isfinite(value) for value in result.objectives + result.constraints))

    def test_valid_fake_output_preserves_objectives_and_constraints(self):
        result = self._adapter_with_fake(output=(12.5, 42.25, 0.0, -3.0)).evaluate(
            self.adapter.example
        )

        self.assertEqual(result.objectives, (12.5, 42.25))
        self.assertEqual(result.constraints, (0.0, -3.0))
        self.assertTrue(result.valid)
        self.assertTrue(result.feasible)

    def test_evaluator_file_hash_is_unchanged(self):
        evaluator_path = Path(__file__).parents[1] / "spoc-trappist-tour-trappist-tour-1679042673855.py"
        digest = hashlib.sha256(evaluator_path.read_bytes()).hexdigest()

        self.assertEqual(
            digest,
            "8a94c049e709c5b59d98062feeeb08f4ceab25ce026561161b508fb28a2c0f7e",
        )


if __name__ == "__main__":
    unittest.main()
