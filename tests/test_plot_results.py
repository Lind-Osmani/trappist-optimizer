import json
import tempfile
import unittest
from pathlib import Path

from plot_results import create_figure, load_experiment_results, objective_points


class TestPlotResults(unittest.TestCase):
    def test_loads_actual_result_structures_and_normalizes_points(self):
        results = load_experiment_results(Path("results"))
        points = objective_points(results)

        self.assertEqual(set(points), {"esa_example", "nsga2_feasible", "local_refinement"})
        self.assertEqual(len(points["esa_example"]), 1)
        self.assertEqual(len(points["nsga2_feasible"]), 20)
        self.assertEqual(len(points["local_refinement"]), 1)
        self.assertEqual(points["esa_example"][0], (3469.8267032589047, 2378.9924055772212))
        self.assertEqual(points["local_refinement"][0], (3469.8267032589047, 2108.74827978052))

    def test_generation_writes_png_and_svg_without_changing_json(self):
        results = load_experiment_results(Path("results"))
        before = (Path("results/local_refinement_seed42.json")).read_bytes()
        with tempfile.TemporaryDirectory() as temporary_directory:
            png_path, svg_path = create_figure(results, temporary_directory)
            self.assertTrue(png_path.is_file())
            self.assertTrue(svg_path.is_file())
            self.assertGreater(png_path.stat().st_size, 10_000)
            self.assertGreater(svg_path.stat().st_size, 1_000)
        self.assertEqual(Path("results/local_refinement_seed42.json").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
