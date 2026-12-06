
import importlib.util
from pathlib import Path

# Locate ESA's original evaluator
file_path = Path(__file__).parent / "spoc-trappist-tour-trappist-tour-1679042673855.py"

# Load the evaluator
spec = importlib.util.spec_from_file_location("esa_evaluator", file_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# Create the TRAPPIST-1 problem
problem = module.trappist_tour()

# Retrieve ESA's example trajectory
trajectory = problem.example()

# Evaluate the trajectory
result = problem.fitness(trajectory)

print("Decision variables:", len(trajectory))
print("Evaluation result:", result)
