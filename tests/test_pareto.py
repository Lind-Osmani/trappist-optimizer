import unittest

from pareto import dominates


class TestParetoDominance(unittest.TestCase):
    def test_a_dominates_b(self):
        A = (2400, 2000)
        B = (2600, 2800)

        self.assertTrue(dominates(A, B))

    def test_non_dominated_trajectories(self):
        A = (2400, 2000)
        B = (2000, 2600)

        self.assertFalse(dominates(A, B))
        self.assertFalse(dominates(B, A))

    def test_identical_trajectories(self):
        A = (2400, 2000)
        B = (2400, 2000)

        self.assertFalse(dominates(A, B))
        self.assertFalse(dominates(B, A))

    def test_mismatched_objective_dimensions(self):
        A = (2000, 1500)
        B = (2100, 1800, 500)

        with self.assertRaises(ValueError):
            dominates(A, B)

    def test_equal_time_better_delta_v(self):
        A = (1800, 2400)
        B = (2000, 2400)

        self.assertTrue(dominates(A, B))

    def test_empty_objective_vectors(self):
        A = ()
        B = ()

        with self.assertRaises(ValueError):
            dominates(A, B)