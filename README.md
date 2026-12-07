# TRAPPIST-1 Tour Trajectory Optimization

This project studies the ESA TRAPPIST-1 Tour optimization problem using the
official ESA evaluator supplied with the project. The implementation provides a
defensive evaluator adapter, a fixed-sequence continuous `pymoo` problem, two
small NSGA-II experiments, and a feasibility-aware local refinement around the
ESA example trajectory.

The saved experiments are reproducible research artifacts, not a claim of a
global optimum. The optimization is deliberately conservative so that every
candidate can be checked against ESA's original model.

## Problem formulation

The ESA evaluator minimizes two objectives:

1. total delta-v, in m/s;
2. total flight time, in days.

The complete decision vector has 34 entries:

- 27 continuous variables: the initial direction and first-leg time, followed
  by six encounter blocks of `[beta, rp/rP, eta, T]`;
- seven sequence entries identifying the planets visited.

The final seven entries must be an integer permutation of `0` through `6`.
The evaluator returns `(delta_v, flight_time, equality, inequality)`. Feasibility
is `equality == 0` and `inequality <= 0`; the inequality represents the ESA
safe-distance constraint. Bounds are taken directly from the ESA evaluator.

## ESA evaluator integration

`evaluator_adapter.py` loads the untouched
`spoc-trappist-tour-trappist-tour-1679042673855.py` module dynamically and uses
its `trappist_tour` class, `get_bounds()`, `example()`, and `fitness()` methods.
It validates exact vector length, numeric finite values, declared bounds, and
the final permutation before calling ESA. Ordinary evaluation failures,
malformed outputs, and non-finite outputs become a deterministic finite penalty
(`1e30`) marked invalid and infeasible. Valid ESA objectives and raw constraint
values are preserved.

The evaluator SHA-256 verified for this submission is:

```text
8a94c049e709c5b59d98062feeeb08f4ceab25ce026561161b508fb28a2c0f7e
```

## Optimization methodology

`trappist_problem.py` exposes only the first 27 continuous variables through a
`pymoo.ElementwiseProblem`. Before each evaluation it appends the exact ESA
example sequence `[0, 1, 2, 3, 4, 5, 6]`. The problem has two objectives, one
inequality constraint (`G <= 0`), and one equality constraint (`H == 0`).

### NSGA-II exploration

The NSGA-II runs are separate experiments, not stages of a hybrid algorithm.
Both use seed 42, serial evaluation, real-valued SBX crossover (`probability
0.9`, `eta=15`), polynomial mutation (`eta=20`), duplicate elimination, and
the fixed ESA sequence.

The original baseline run used population 10, a 40-evaluation budget, and
bounded perturbations of 5% of each variable range. Its JSON report contains
four feasible saved candidates and did not improve the ESA example.

The controlled mixed-initialization run used population 20 and a 200-evaluation
budget. Its population was one exact ESA example, 15 perturbations at fraction
0.001 of each range, and four perturbations at fraction 0.02. The run recorded
109 feasible evaluations and saved 16 feasible non-dominated candidates.

### Adaptive local refinement

`local_refinement.py` is a separate 300-evaluation experiment starting from
the exact ESA example. It keeps all seven flight-time variables and the planet
sequence fixed, and perturbs the 18 beta, flyby-radius-ratio, and eta entries.
Coordinate and three-parameter block steps adapt by a success factor of 1.25
or a failure factor of 0.5. Only valid, feasible candidates that reduce
delta-v replace the current best. The run used seed 42, initial step fraction
0.01, and block-selection probability 0.25. It recorded 132 accepted
improvements and 300 feasible evaluations.

## Results

The verified ESA baseline and local-refinement result are:

| Solution | Delta-v (m/s) | Flight time (days) | Equality | Inequality |
| --- | ---: | ---: | ---: | ---: |
| ESA example | 2378.9924055772212 | 3469.8267032589047 | 0 | -635763351.2476916 |
| Local refinement | 2108.74827978052 | 3469.8267032589047 | 0 | -635764005.7879283 |

The refinement reduces delta-v by approximately 270.244 m/s (11.36%) while
holding flight time constant. It dominates the ESA example in the recorded
objective comparison, but it is not a proof of global optimality.

### Hypervolume

The two-dimensional minimization hypervolume uses the ESA scoring reference
point `(2500 m/s, 4000 days)`. The reported values are:

- ESA example: `64154.995265834`;
- refined solution: `207431.21436438634`;
- ratio: approximately `3.23x`.

Hypervolume is reference-point dependent: changing either reference coordinate
changes the measured area. Since local refinement held flight time fixed, its
final non-dominated archive contains one candidate; no complete Pareto frontier
is claimed.

## Visualization

`plot_results.py` reads the actual saved JSON structures and writes a two-panel
objective-space figure with the ESA example, all serialized feasible NSGA-II
candidates, the local-refinement result, and the reference boundaries:

- [PNG figure](results/figures/optimization_results.png)
- [SVG figure](results/figures/optimization_results.svg)

Run it from the repository root with:

```bash
conda run -n trappist-esa python plot_results.py
```

The plot uses flight time on the horizontal axis and delta-v on the vertical
axis. It intentionally does not interpolate a Pareto curve.

## Installation and reproducibility

The tested runtime is Conda environment `trappist-esa` with Python 3.11,
PyKEP 2.6.4, pymoo 0.6.1.6, NumPy, SciPy, and Matplotlib. The inspected
versions are recorded in [environment.yml](environment.yml). The environment
file is a reproducibility specification; it was not used to recreate or modify
the environment during this documentation pass.

`requirements.txt` retains the exact pip pin for `pymoo`; PyKEP is a compiled
Conda dependency and is intentionally specified in `environment.yml` rather
than treated as a pip-only requirement. PyCharm's Python 3.13 `.venv` is not
the project runtime: it lacks the compatible PyKEP/pymoo combination. Use the
Python 3.11 Conda interpreter instead:

```bash
# Existing environment
/Users/blertosmani/miniforge3/envs/trappist-esa/bin/python -m unittest discover -s tests -v

# Equivalent Conda invocation
conda run -n trappist-esa python -m unittest discover -s tests -v
```

The optimization and plotting entry points are:

```bash
conda run -n trappist-esa python nsga2_runner.py
conda run -n trappist-esa python -c "from nsga2_runner import run_controlled_experiment; run_controlled_experiment()"
conda run -n trappist-esa python local_refinement.py
conda run -n trappist-esa python plot_results.py
```

The first three commands regenerate their default result paths, so use an
explicit alternate output path when preserving an existing artifact is
important. The submission evidence already exists and does not need to be
regenerated.

## Project structure

```text
.
├── evaluator_adapter.py                  # ESA loading, validation, penalties
├── trappist_problem.py                   # 27-variable pymoo wrapper
├── pareto.py                             # Pareto dominance predicate
├── nsga2_runner.py                       # 40- and 200-evaluation NSGA-II runs
├── local_refinement.py                   # 300-evaluation adaptive refinement
├── plot_results.py                       # PNG/SVG result visualization
├── spoc-trappist-tour-*.py               # Untouched official ESA evaluator
├── requirements.txt                      # pymoo pip pin
├── environment.yml                       # Conda/PyKEP runtime specification
├── tests/                                # unittest regression and focused tests
└── results/
    ├── nsga2_seed42.json                 # submission evidence
    ├── local_refinement_seed42.json      # submission evidence
    └── figures/                          # submission evidence figures
```

The mixed NSGA-II report (`results/nsga2_mixed_seed42.json`) remains a useful
local experiment artifact but is not one of the four selected submission
evidence files.

## Limitations and future work

- The planetary sequence is fixed to the ESA example; permutation optimization
  was not attempted.
- Local refinement fixes all seven flight times and therefore explores only a
  restricted continuous neighborhood.
- NSGA-II budgets were intentionally small (40 and 200 evaluations), and the
  saved archives are not a complete Pareto frontier.
- The local search is a straightforward feasibility-aware coordinate/block
  method, not the full research triplet-boosting algorithm.
- Results are numerical findings for the tested seeds and configurations, not
  global-optimality guarantees.
- Hypervolume comparisons are meaningful only with the stated reference point
  and objective conventions.
