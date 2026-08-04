import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from prototype.benchmarking.data_movement import (
    CapitalHistoryMovementEstimate,
    estimate_capital_history_movement,
)
from prototype.config import SimulationConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DURATIONS = (
    12,
    24,
    60,
    120,
    240,
)

EXPERIMENT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "development"
    / "experiment_01_selective_history"
)

RUNTIME_DIRECTORY = (
    EXPERIMENT_DIRECTORY
    / "repeated_duration_sweep"
)

MEMORY_DIRECTORY = (
    EXPERIMENT_DIRECTORY
    / "repeated_memory_sweep"
)

DATA_MOVEMENT_PATH = (
    EXPERIMENT_DIRECTORY
    / "data_materialisation_summary.csv"
)

FIGURES_DIRECTORY = (
    EXPERIMENT_DIRECTORY
    / "final_figures"
)


def create_config(
    months: int,
) -> SimulationConfig:
    """Create the controlled Experiment 1 configuration."""

    return SimulationConfig(
        n_households=2_000,
        n_individuals=4_000,
        n_firms=500,
        n_industries=10,
        n_months=months,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        unemployment_benefit=1_200.0,
        random_seed=42,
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
        return list(
            csv.DictReader(input_file)
        )


def find_implementation_row(
    rows: list[dict[str, str]],
    implementation: str,
) -> dict[str, str]:
    """Find one implementation in a summary file."""

    for row in rows:
        if (
            row["implementation"]
            == implementation
        ):
            return row

    raise ValueError(
        f"Implementation '{implementation}' "
        "was not found in the summary."
    )


# ------------------------------------------------------------------
# Logical data-materialisation analysis
# ------------------------------------------------------------------


def print_estimate(
    estimate: CapitalHistoryMovementEstimate,
) -> None:
    """Print the central logical data-movement results."""

    print(
        f"\n{estimate.months} months:"
    )

    print(
        "  Baseline history cubes materialised:",
        (
            f"{estimate.baseline_materialised_mib_total:.2f} "
            "MiB"
        ),
    )

    print(
        "  Historical data logically required:",
        (
            f"{estimate.selective_required_mib_total:.2f} "
            "MiB"
        ),
    )

    print(
        "  Avoided temporary materialisation:",
        (
            f"{estimate.avoided_materialisation_mib_total:.2f} "
            "MiB"
        ),
    )

    print(
        "  Materialisation amplification:",
        (
            f"{estimate.materialisation_amplification:.2f}x"
        ),
    )


def save_data_movement_estimates(
    estimates: list[
        CapitalHistoryMovementEstimate
    ],
) -> None:
    """Save logical data-materialisation estimates."""

    DATA_MOVEMENT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = [
        asdict(estimate)
        for estimate in estimates
    ]

    with DATA_MOVEMENT_PATH.open(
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


def calculate_data_movement(
) -> list[CapitalHistoryMovementEstimate]:
    """Calculate data movement for all tested durations."""

    estimates: list[
        CapitalHistoryMovementEstimate
    ] = []

    for months in DURATIONS:
        estimate = (
            estimate_capital_history_movement(
                create_config(months)
            )
        )

        estimates.append(estimate)
        print_estimate(estimate)

    save_data_movement_estimates(estimates)

    return estimates


# ------------------------------------------------------------------
# Runtime result loading
# ------------------------------------------------------------------


def read_runtime_results(
) -> dict[str, dict[str, list[float]]]:
    """Read repeated runtime summaries for all durations."""

    results = {
        "baseline": {
            "median": [],
            "q1": [],
            "q3": [],
        },
        "selective_history": {
            "median": [],
            "q1": [],
            "q3": [],
        },
    }

    for months in DURATIONS:
        summary_path = (
            RUNTIME_DIRECTORY
            / f"duration_{months}_months"
            / "summary.csv"
        )

        rows = read_csv_rows(summary_path)

        for implementation in results:
            row = find_implementation_row(
                rows,
                implementation,
            )

            results[implementation][
                "median"
            ].append(
                float(
                    row[
                        "median_simulation_seconds"
                    ]
                )
            )

            results[implementation][
                "q1"
            ].append(
                float(
                    row[
                        "q1_simulation_seconds"
                    ]
                )
            )

            results[implementation][
                "q3"
            ].append(
                float(
                    row[
                        "q3_simulation_seconds"
                    ]
                )
            )

    return results


# ------------------------------------------------------------------
# Memory result loading
# ------------------------------------------------------------------


def read_memory_results(
) -> dict[str, dict[str, list[float]]]:
    """Read repeated memory summaries for all durations."""

    results = {
        "baseline": {
            "peak_median": [],
            "peak_q1": [],
            "peak_q3": [],
            "retained": [],
        },
        "selective_history": {
            "peak_median": [],
            "peak_q1": [],
            "peak_q3": [],
            "retained": [],
        },
    }

    for months in DURATIONS:
        summary_path = (
            MEMORY_DIRECTORY
            / f"duration_{months}_months"
            / "memory_summary.csv"
        )

        rows = read_csv_rows(summary_path)

        for implementation in results:
            row = find_implementation_row(
                rows,
                implementation,
            )

            results[implementation][
                "peak_median"
            ].append(
                float(
                    row[
                        "median_peak_memory_increase_mb"
                    ]
                )
            )

            results[implementation][
                "peak_q1"
            ].append(
                float(
                    row[
                        "q1_peak_memory_increase_mb"
                    ]
                )
            )

            results[implementation][
                "peak_q3"
            ].append(
                float(
                    row[
                        "q3_peak_memory_increase_mb"
                    ]
                )
            )

            results[implementation][
                "retained"
            ].append(
                float(
                    row[
                        "median_retained_array_memory_mb"
                    ]
                )
            )

    return results


# ------------------------------------------------------------------
# Figure 1: runtime
# ------------------------------------------------------------------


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


def plot_runtime_comparison(
    runtime_results: dict[
        str,
        dict[str, list[float]],
    ],
) -> Path:
    """Plot median runtime and IQR for both implementations."""

    figure, axis = plt.subplots(
        figsize=(9, 5.5)
    )

    labels = {
        "baseline": "Baseline",
        "selective_history": (
            "Selective historical access"
        ),
    }

    for implementation, label in labels.items():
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
            label=label,
        )

    # A logarithmic scale keeps the short and long
    # simulations visible in the same chart.
    axis.set_yscale("log")

    axis.set_title(
        "Experiment 1: Runtime by simulation duration"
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


# ------------------------------------------------------------------
# Figure 2: memory and logical data movement
# ------------------------------------------------------------------


def plot_memory_and_data_movement(
    memory_results: dict[
        str,
        dict[str, list[float]],
    ],
    movement_estimates: list[
        CapitalHistoryMovementEstimate
    ],
) -> Path:
    """Plot measured memory and estimated data materialisation."""

    figure, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(14, 5.5),
    )

    memory_axis = axes[0]
    movement_axis = axes[1]

    labels = {
        "baseline": "Baseline peak memory",
        "selective_history": (
            "Selective peak memory"
        ),
    }

    for implementation, label in labels.items():
        values = memory_results[
            implementation
        ]

        error_values = (
            create_asymmetric_error_values(
                medians=values[
                    "peak_median"
                ],
                first_quartiles=values[
                    "peak_q1"
                ],
                third_quartiles=values[
                    "peak_q3"
                ],
            )
        )

        memory_axis.errorbar(
            DURATIONS,
            values["peak_median"],
            yerr=error_values,
            marker="o",
            capsize=4,
            label=label,
        )

    # Both implementations retain exactly the same
    # NumPy-array payload, so one reference line is enough.
    memory_axis.plot(
        DURATIONS,
        memory_results["baseline"][
            "retained"
        ],
        marker="s",
        linestyle="--",
        label="Retained arrays (both)",
    )

    memory_axis.set_title(
        "Measured process and retained memory"
    )

    memory_axis.set_xlabel(
        "Simulation duration (months)"
    )

    memory_axis.set_ylabel(
        "Memory increase or retained payload (MiB)"
    )

    memory_axis.set_xticks(DURATIONS)

    memory_axis.grid(
        True,
        alpha=0.3,
    )

    memory_axis.legend()

    baseline_materialised = [
        estimate.baseline_materialised_mib_total
        for estimate in movement_estimates
    ]

    selective_required = [
        estimate.selective_required_mib_total
        for estimate in movement_estimates
    ]

    movement_axis.plot(
        DURATIONS,
        baseline_materialised,
        marker="o",
        label=(
            "Baseline history cubes materialised"
        ),
    )

    movement_axis.plot(
        DURATIONS,
        selective_required,
        marker="o",
        label=(
            "Historical data logically required"
        ),
    )

    movement_axis.set_yscale("log")

    movement_axis.set_title(
        "Logical historical data handled"
    )

    movement_axis.set_xlabel(
        "Simulation duration (months)"
    )

    movement_axis.set_ylabel(
        "Cumulative historical payload "
        "(MiB, logarithmic scale)"
    )

    movement_axis.set_xticks(DURATIONS)

    movement_axis.grid(
        True,
        alpha=0.3,
    )

    movement_axis.legend()

    figure.suptitle(
        "Experiment 1: Memory and data-materialisation comparison"
    )

    figure.tight_layout()

    FIGURES_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        FIGURES_DIRECTORY
        / "memory_and_data_movement.png"
    )

    figure.savefig(
        output_path,
        dpi=200,
    )

    plt.close(figure)

    return output_path


def main() -> None:
    """Analyse Experiment 1 and generate final figures."""

    movement_estimates = (
        calculate_data_movement()
    )

    runtime_results = (
        read_runtime_results()
    )

    memory_results = (
        read_memory_results()
    )

    runtime_figure = (
        plot_runtime_comparison(
            runtime_results
        )
    )

    memory_figure = (
        plot_memory_and_data_movement(
            memory_results=memory_results,
            movement_estimates=(
                movement_estimates
            ),
        )
    )

    print(
        "\nSaved data-materialisation estimates to:",
        DATA_MOVEMENT_PATH.resolve(),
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