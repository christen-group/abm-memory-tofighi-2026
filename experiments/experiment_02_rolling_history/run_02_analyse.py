import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DURATIONS = (
    12,
    24,
    60,
    120,
    240,
)

IMPLEMENTATIONS = (
    "baseline",
    "selective_history",
    "rolling_history",
)

LABELS = {
    "baseline": "Baseline",
    "selective_history": "Selective historical access",
    "rolling_history": "Bounded rolling history",
}

EXPERIMENT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "development"
    / "experiment_02_rolling_history"
)

RUNTIME_DIRECTORY = (
    EXPERIMENT_DIRECTORY
    / "repeated_duration_sweep"
)

MEMORY_DIRECTORY = (
    EXPERIMENT_DIRECTORY
    / "repeated_memory_sweep"
)

FIGURES_DIRECTORY = (
    EXPERIMENT_DIRECTORY
    / "final_figures"
)

COMBINED_SUMMARY_PATH = (
    EXPERIMENT_DIRECTORY
    / "experiment_02_summary.csv"
)


def read_csv_rows(
    input_path: Path,
) -> list[dict[str, str]]:
    """Read all rows from one CSV file."""

    if not input_path.exists():
        raise FileNotFoundError(
            f"Required result file not found: {input_path}"
        )

    with input_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as input_file:
        return list(csv.DictReader(input_file))


def find_implementation_row(
    rows: list[dict[str, str]],
    implementation: str,
) -> dict[str, str]:
    """Find one implementation row in a summary file."""

    for row in rows:
        if row["implementation"] == implementation:
            return row

    raise ValueError(
        f"Implementation '{implementation}' "
        "was not found in the summary."
    )


def percentage_reduction(
    reference_value: float,
    variant_value: float,
) -> float:
    """Calculate percentage reduction relative to a reference."""

    if reference_value <= 0.0:
        return 0.0

    return (
        (reference_value - variant_value)
        / reference_value
        * 100.0
    )


def speedup(
    reference_value: float,
    variant_value: float,
) -> float:
    """Calculate reference runtime divided by variant runtime."""

    if variant_value <= 0.0:
        return 0.0

    return reference_value / variant_value


def create_asymmetric_error_values(
    medians: list[float],
    first_quartiles: list[float],
    third_quartiles: list[float],
) -> np.ndarray:
    """Create lower and upper IQR error distances."""

    median_values = np.asarray(
        medians,
        dtype=float,
    )

    q1_values = np.asarray(
        first_quartiles,
        dtype=float,
    )

    q3_values = np.asarray(
        third_quartiles,
        dtype=float,
    )

    return np.vstack(
        (
            median_values - q1_values,
            q3_values - median_values,
        )
    )


def read_runtime_results(
) -> dict[str, dict[str, list[float]]]:
    """Read repeated runtime summaries for all durations."""

    results = {
        implementation: {
            "median": [],
            "q1": [],
            "q3": [],
        }
        for implementation in IMPLEMENTATIONS
    }

    for months in DURATIONS:
        summary_path = (
            RUNTIME_DIRECTORY
            / f"duration_{months}_months"
            / "summary.csv"
        )

        rows = read_csv_rows(summary_path)

        for implementation in IMPLEMENTATIONS:
            row = find_implementation_row(
                rows,
                implementation,
            )

            results[implementation]["median"].append(
                float(row["median_simulation_seconds"])
            )

            results[implementation]["q1"].append(
                float(row["q1_simulation_seconds"])
            )

            results[implementation]["q3"].append(
                float(row["q3_simulation_seconds"])
            )

    return results


def read_memory_results(
) -> dict[str, dict[str, list[float]]]:
    """Read repeated memory summaries for all durations."""

    results = {
        implementation: {
            "peak_median": [],
            "peak_q1": [],
            "peak_q3": [],
            "final_median": [],
            "retained": [],
        }
        for implementation in IMPLEMENTATIONS
    }

    for months in DURATIONS:
        summary_path = (
            MEMORY_DIRECTORY
            / f"duration_{months}_months"
            / "memory_summary.csv"
        )

        rows = read_csv_rows(summary_path)

        for implementation in IMPLEMENTATIONS:
            row = find_implementation_row(
                rows,
                implementation,
            )

            results[implementation]["peak_median"].append(
                float(row["median_peak_memory_increase_mb"])
            )

            results[implementation]["peak_q1"].append(
                float(row["q1_peak_memory_increase_mb"])
            )

            results[implementation]["peak_q3"].append(
                float(row["q3_peak_memory_increase_mb"])
            )

            results[implementation]["final_median"].append(
                float(row["median_final_memory_increase_mb"])
            )

            results[implementation]["retained"].append(
                float(row["median_retained_array_memory_mb"])
            )

    return results


def create_combined_summary(
    runtime_results: dict[
        str,
        dict[str, list[float]],
    ],
    memory_results: dict[
        str,
        dict[str, list[float]],
    ],
) -> list[dict[str, Any]]:
    """Create one combined summary row per duration."""

    rows: list[dict[str, Any]] = []

    for index, months in enumerate(DURATIONS):
        baseline_runtime = (
            runtime_results["baseline"]["median"][index]
        )

        selective_runtime = (
            runtime_results[
                "selective_history"
            ]["median"][index]
        )

        rolling_runtime = (
            runtime_results[
                "rolling_history"
            ]["median"][index]
        )

        baseline_peak = (
            memory_results[
                "baseline"
            ]["peak_median"][index]
        )

        selective_peak = (
            memory_results[
                "selective_history"
            ]["peak_median"][index]
        )

        rolling_peak = (
            memory_results[
                "rolling_history"
            ]["peak_median"][index]
        )

        baseline_final = (
            memory_results[
                "baseline"
            ]["final_median"][index]
        )

        selective_final = (
            memory_results[
                "selective_history"
            ]["final_median"][index]
        )

        rolling_final = (
            memory_results[
                "rolling_history"
            ]["final_median"][index]
        )

        baseline_retained = (
            memory_results[
                "baseline"
            ]["retained"][index]
        )

        selective_retained = (
            memory_results[
                "selective_history"
            ]["retained"][index]
        )

        rolling_retained = (
            memory_results[
                "rolling_history"
            ]["retained"][index]
        )

        rows.append(
            {
                "months": months,
                "baseline_median_runtime_seconds": baseline_runtime,
                "selective_median_runtime_seconds": selective_runtime,
                "rolling_median_runtime_seconds": rolling_runtime,
                "rolling_vs_baseline_runtime_speedup": speedup(
                    baseline_runtime,
                    rolling_runtime,
                ),
                "rolling_vs_baseline_runtime_reduction_percent": (
                    percentage_reduction(
                        baseline_runtime,
                        rolling_runtime,
                    )
                ),
                "rolling_vs_selective_runtime_speedup": speedup(
                    selective_runtime,
                    rolling_runtime,
                ),
                "rolling_vs_selective_runtime_reduction_percent": (
                    percentage_reduction(
                        selective_runtime,
                        rolling_runtime,
                    )
                ),
                "baseline_median_peak_memory_mb": baseline_peak,
                "selective_median_peak_memory_mb": selective_peak,
                "rolling_median_peak_memory_mb": rolling_peak,
                "rolling_vs_selective_peak_reduction_percent": (
                    percentage_reduction(
                        selective_peak,
                        rolling_peak,
                    )
                ),
                "baseline_median_final_memory_mb": baseline_final,
                "selective_median_final_memory_mb": selective_final,
                "rolling_median_final_memory_mb": rolling_final,
                "rolling_vs_selective_final_reduction_percent": (
                    percentage_reduction(
                        selective_final,
                        rolling_final,
                    )
                ),
                "baseline_retained_arrays_mb": baseline_retained,
                "selective_retained_arrays_mb": selective_retained,
                "rolling_retained_arrays_mb": rolling_retained,
                "rolling_vs_selective_retained_reduction_percent": (
                    percentage_reduction(
                        selective_retained,
                        rolling_retained,
                    )
                ),
            }
        )

    return rows


def save_combined_summary(
    rows: list[dict[str, Any]],
) -> None:
    """Save the combined Experiment 2 summary."""

    COMBINED_SUMMARY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with COMBINED_SUMMARY_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def print_summary(
    rows: list[dict[str, Any]],
) -> None:
    """Print the central Experiment 2 results."""

    print("\nExperiment 2 summary")

    for row in rows:
        print(
            f"\n{row['months']} months:"
        )

        print(
            "  Rolling runtime reduction vs selective:",
            f"{row['rolling_vs_selective_runtime_reduction_percent']:.2f}%",
        )

        print(
            "  Rolling runtime speedup vs selective:",
            f"{row['rolling_vs_selective_runtime_speedup']:.3f}x",
        )

        print(
            "  Rolling peak-memory reduction vs selective:",
            f"{row['rolling_vs_selective_peak_reduction_percent']:.2f}%",
        )

        print(
            "  Rolling retained-memory reduction vs selective:",
            f"{row['rolling_vs_selective_retained_reduction_percent']:.2f}%",
        )


def plot_runtime_comparison(
    runtime_results: dict[
        str,
        dict[str, list[float]],
    ],
) -> Path:
    """Plot median runtime and IQR for all implementations."""

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    for implementation in IMPLEMENTATIONS:
        values = runtime_results[
            implementation
        ]

        error_values = (
            create_asymmetric_error_values(
                medians=values["median"],
                first_quartiles=values["q1"],
                third_quartiles=values["q3"],
            )
        )

        axis.errorbar(
            DURATIONS,
            values["median"],
            yerr=error_values,
            marker="o",
            capsize=4,
            label=LABELS[implementation],
        )

    axis.set_yscale("log")

    axis.set_title(
        "Experiment 2: Runtime by simulation duration"
    )

    axis.set_xlabel(
        "Simulation duration (months)"
    )

    axis.set_ylabel(
        "Median simulation runtime "
        "(seconds, logarithmic scale)"
    )

    axis.set_xticks(DURATIONS)

    axis.grid(
        True,
        alpha=0.3,
    )

    axis.legend()

    figure.tight_layout()

    FIGURES_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FIGURES_DIRECTORY
        / "runtime_comparison.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
    )

    plt.close(figure)

    return output_path


def plot_memory_comparison(
    memory_results: dict[
        str,
        dict[str, list[float]],
    ],
) -> Path:
    """Plot peak, final, and retained memory."""

    figure, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(18, 5.5),
    )

    peak_axis = axes[0]
    final_axis = axes[1]
    retained_axis = axes[2]

    for implementation in IMPLEMENTATIONS:
        values = memory_results[
            implementation
        ]

        peak_error_values = (
            create_asymmetric_error_values(
                medians=values["peak_median"],
                first_quartiles=values["peak_q1"],
                third_quartiles=values["peak_q3"],
            )
        )

        peak_axis.errorbar(
            DURATIONS,
            values["peak_median"],
            yerr=peak_error_values,
            marker="o",
            capsize=4,
            label=LABELS[implementation],
        )

        final_axis.plot(
            DURATIONS,
            values["final_median"],
            marker="o",
            label=LABELS[implementation],
        )

        retained_axis.plot(
            DURATIONS,
            values["retained"],
            marker="o",
            label=LABELS[implementation],
        )

    peak_axis.set_title(
        "Sampled peak process memory"
    )

    peak_axis.set_ylabel(
        "Median memory increase (MiB)"
    )

    final_axis.set_title(
        "Final process memory"
    )

    final_axis.set_ylabel(
        "Median memory increase (MiB)"
    )

    retained_axis.set_title(
        "Retained NumPy-array payload"
    )

    retained_axis.set_ylabel(
        "Retained payload (MiB)"
    )

    for axis in axes:
        axis.set_xlabel(
            "Simulation duration (months)"
        )

        axis.set_xticks(DURATIONS)

        axis.grid(
            True,
            alpha=0.3,
        )

    peak_axis.legend()

    figure.suptitle(
        "Experiment 2: Process and retained-memory comparison"
    )

    figure.tight_layout()

    FIGURES_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FIGURES_DIRECTORY
        / "memory_comparison.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
    )

    plt.close(figure)

    return output_path


def main() -> None:
    """Analyse Experiment 2 and generate final outputs."""

    runtime_results = (
        read_runtime_results()
    )

    memory_results = (
        read_memory_results()
    )

    combined_rows = (
        create_combined_summary(
            runtime_results=runtime_results,
            memory_results=memory_results,
        )
    )

    save_combined_summary(
        combined_rows
    )

    print_summary(
        combined_rows
    )

    runtime_figure = (
        plot_runtime_comparison(
            runtime_results
        )
    )

    memory_figure = (
        plot_memory_comparison(
            memory_results
        )
    )

    print(
        "\nSaved combined summary to:",
        COMBINED_SUMMARY_PATH.resolve(),
    )

    print(
        "Saved runtime figure to:",
        runtime_figure.resolve(),
    )

    print(
        "Saved memory figure to:",
        memory_figure.resolve(),
    )


if __name__ == "__main__":
    main()
