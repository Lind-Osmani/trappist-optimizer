"""Publication-style objective-space plots for the saved TRAPPIST-1 runs.

The three JSON reports use slightly different top-level names for their
candidate archives.  This module loads the structures produced by the
experiments, normalises only the objective pairs needed for plotting, and
never recomputes or edits an optimisation result.
"""

from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_FIGURE_DIR = DEFAULT_RESULTS_DIR / "figures"
RESULT_FILES = {
    "initial_nsga2": "nsga2_seed42.json",
    "mixed_nsga2": "nsga2_mixed_seed42.json",
    "local_refinement": "local_refinement_seed42.json",
}
REFERENCE_POINT = (4000.0, 2500.0)  # (travel time, delta-v) for plotting


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def load_experiment_results(results_dir: str | Path = DEFAULT_RESULTS_DIR) -> dict[str, dict[str, Any]]:
    """Load the three existing experiment reports without changing them."""

    directory = Path(results_dir)
    loaded: dict[str, dict[str, Any]] = {}
    for label, filename in RESULT_FILES.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing experiment result: {path}")
        loaded[label] = _read_json(path)
    return loaded


def _objective_pair(record: dict[str, Any]) -> tuple[float, float]:
    objectives = record.get("objectives")
    if not isinstance(objectives, list | tuple) or len(objectives) != 2:
        raise ValueError("Candidate record must contain two objectives")
    delta_v, travel_time = (float(objectives[0]), float(objectives[1]))
    return travel_time, delta_v


def _archive(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Find the candidate archive used by a saved report.

    These keys correspond to the actual report structures: both NSGA-II files
    contain ``feasible_candidates`` while local refinement stores
    ``nondominated_feasible``.  The fallback keeps the loader useful for the
    single-candidate ``best_feasible`` structure as well.
    """

    for key in ("feasible_candidates", "nondominated_feasible", "non_dominated_feasible"):
        records = payload.get(key)
        if isinstance(records, list):
            return [record for record in records if isinstance(record, dict)]
    best = payload.get("best_feasible")
    return [best] if isinstance(best, dict) else []


def objective_points(results: dict[str, dict[str, Any]]) -> dict[str, list[tuple[float, float]]]:
    """Return plotting points as ``(travel time days, delta-v m/s)``."""

    local = results["local_refinement"]
    example = local.get("example")
    improved = local.get("best_feasible")
    if not isinstance(example, dict) or not isinstance(improved, dict):
        raise ValueError("Local-refinement report lacks example or best_feasible")
    return {
        "esa_example": [_objective_pair(example)],
        "nsga2_feasible": [
            _objective_pair(record)
            for label in ("initial_nsga2", "mixed_nsga2")
            for record in _archive(results[label])
        ],
        "local_refinement": [_objective_pair(improved)],
    }


def _comparison_rows(results: dict[str, dict[str, Any]]) -> list[tuple[str, float, float, float]]:
    local = results["local_refinement"]
    example = local["example"]
    improved = local["best_feasible"]
    hypervolume = local.get("hypervolume", {})
    return [
        (
            "ESA example",
            float(example["objectives"][0]),
            float(example["objectives"][1]),
            float(hypervolume["before_example"]),
        ),
        (
            "Local refinement",
            float(improved["objectives"][0]),
            float(improved["objectives"][1]),
            float(hypervolume["after_refinement"]),
        ),
    ]


def print_comparison_table(results: dict[str, dict[str, Any]]) -> None:
    """Print the requested compact baseline/improvement comparison."""

    print("Comparison (objectives minimized)")
    print(f"{'Solution':<20} {'Delta-v (m/s)':>16} {'Flight time (days)':>20} {'Hypervolume':>16}")
    for label, delta_v, travel_time, hypervolume in _comparison_rows(results):
        print(f"{label:<20} {delta_v:16.6f} {travel_time:20.6f} {hypervolume:16.6f}")


def _plot_category(ax, points: Iterable[tuple[float, float]], **kwargs: Any) -> None:
    points = list(points)
    if not points:
        return
    x_values, y_values = zip(*points)
    ax.scatter(x_values, y_values, **kwargs)


def create_figure(
    results: dict[str, dict[str, Any]],
    output_dir: str | Path = DEFAULT_FIGURE_DIR,
) -> tuple[Path, Path]:
    """Create and save the full and zoomed objective-space panels."""

    points = objective_points(results)
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), constrained_layout=True)
    full, zoom = axes

    # Colorblind-friendly blue/orange/teal palette.
    colors = {"nsga": "#0072B2", "esa": "#D55E00", "local": "#009E73", "reference": "#4D4D4D"}
    _plot_category(
        full,
        points["nsga2_feasible"],
        s=38,
        marker="o",
        color=colors["nsga"],
        alpha=0.72,
        edgecolors="white",
        linewidths=0.45,
        zorder=2,
    )
    _plot_category(
        zoom,
        points["nsga2_feasible"],
        s=42,
        marker="o",
        color=colors["nsga"],
        alpha=0.78,
        edgecolors="white",
        linewidths=0.45,
        zorder=2,
    )
    for axis in (full, zoom):
        _plot_category(
            axis,
            points["esa_example"],
            s=180,
            marker="*",
            color=colors["esa"],
            edgecolors="black",
            linewidths=0.7,
            zorder=5,
        )
        _plot_category(
            axis,
            points["local_refinement"],
            s=100,
            marker="D",
            color=colors["local"],
            edgecolors="black",
            linewidths=0.7,
            zorder=6,
        )
        axis.axvline(REFERENCE_POINT[0], color=colors["reference"], linestyle="--", linewidth=1.0, alpha=0.85)
        axis.axhline(REFERENCE_POINT[1], color=colors["reference"], linestyle="--", linewidth=1.0, alpha=0.85)
        axis.scatter(
            [REFERENCE_POINT[0]],
            [REFERENCE_POINT[1]],
            marker="+",
            color=colors["reference"],
            s=95,
            linewidths=1.5,
            zorder=4,
        )
        axis.set_xlabel("Flight time (days)")
        axis.set_ylabel("Δv (m/s)")
        axis.grid(True, linestyle=":", linewidth=0.65, alpha=0.6)
        axis.set_axisbelow(True)

    all_points = [point for category in points.values() for point in category]
    x_values, y_values = zip(*all_points)
    full.set_xlim(min(min(x_values), REFERENCE_POINT[0]) - 100, max(x_values + (REFERENCE_POINT[0],)) + 100)
    full.set_ylim(0, max(y_values + (REFERENCE_POINT[1],)) * 1.06)
    full.set_title("A  Full objective space")

    zoom.set_xlim(3000, 4100)
    zoom.set_ylim(0, 3000)
    zoom.set_title("B  Reference-region detail")

    # Direct labels make the two key trajectories unambiguous in the zoomed
    # panel while the legend retains the category mapping for all panels.
    esa_x, esa_y = points["esa_example"][0]
    local_x, local_y = points["local_refinement"][0]
    zoom.annotate("ESA baseline", (esa_x, esa_y), xytext=(10, 10), textcoords="offset points", fontsize=8.5)
    zoom.annotate("Improved", (local_x, local_y), xytext=(10, -16), textcoords="offset points", fontsize=8.5)

    legend_handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=colors["esa"], markeredgecolor="black", markersize=12, label="ESA example"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["nsga"], markeredgecolor="white", markersize=7, label="NSGA-II feasible solutions"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=colors["local"], markeredgecolor="black", markersize=7, label="Local-refinement solution"),
        Line2D([0], [0], marker="+", color=colors["reference"], markersize=9, label="Reference point (4000 days, 2500 m/s)"),
    ]
    full.legend(handles=legend_handles, loc="upper left", frameon=True, framealpha=0.94, fontsize=8.5)
    figure.suptitle("TRAPPIST-1 tour optimization results", fontsize=14, fontweight="bold")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    png_path = output_path / "optimization_results.png"
    svg_path = output_path / "optimization_results.svg"
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(svg_path, bbox_inches="tight")
    plt.close(figure)
    return png_path, svg_path


def main() -> None:
    results = load_experiment_results()
    png_path, svg_path = create_figure(results)
    print_comparison_table(results)
    print(f"Saved PNG: {png_path}")
    print(f"Saved SVG: {svg_path}")


if __name__ == "__main__":
    main()
