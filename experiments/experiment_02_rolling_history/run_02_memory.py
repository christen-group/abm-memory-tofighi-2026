import csv
import subprocess
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "development"
    / "experiment_02_rolling_history"
    / "repeated_memory_sweep"
)

DURATIONS = (
    12,
    24,
    60,
    120,
    240,
)

REPETITIONS = 10


def run_duration_case(
    months: int,
) -> Path:
    """Measure all three implementations repeatedly for one duration."""

    scenario_name = f"duration_{months}_months"

    output_directory = (
        OUTPUT_ROOT
        / scenario_name
    )

    command = [
        sys.executable,
        "-m",
        "prototype.benchmarking.repeated_memory_runner",
        "--scenario",
        scenario_name,
        "--implementations",
        "baseline",
        "selective_history",
        "rolling_history",
        "--repetitions",
        str(REPETITIONS),
        "--households",
        "2000",
        "--individuals",
        "4000",
        "--firms",
        "500",
        "--industries",
        "10",
        "--months",
        str(months),
        "--consumption-window",
        "3",
        "--wage-markup-window",
        "6",
        "--reservation-wage-window",
        "6",
        "--unemployment-benefit",
        "1200.0",
        "--seed",
        "42",
        "--output-dir",
        str(output_directory),
    ]

    print(
        f"\n{'=' * 60}\n"
        f"Running Experiment 2 memory benchmark: "
        f"{months} months\n"
        f"{'=' * 60}"
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    return (
        output_directory
        / "memory_summary.csv"
    )


def read_summary(
    summary_path: Path,
) -> dict[str, dict[str, str]]:
    """Read the memory summary row for every implementation."""

    with summary_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as input_file:
        reader = csv.DictReader(input_file)

        return {
            row["implementation"]: row
            for row in reader
        }


def percentage_reduction(
    reference_value: float,
    variant_value: float,
) -> float:
    """Calculate percentage reduction relative to a reference."""

    if reference_value <= 0.0:
        return 0.0

    return (
        (
            reference_value
            - variant_value
        )
        / reference_value
        * 100.0
    )


def create_comparison_row(
    months: int,
    summaries: dict[
        str,
        dict[str, str],
    ],
) -> dict[str, Any]:
    """Create one memory comparison across all implementations."""

    baseline = summaries["baseline"]

    selective = summaries[
        "selective_history"
    ]

    rolling = summaries[
        "rolling_history"
    ]

    baseline_peak = float(
        baseline[
            "median_peak_memory_increase_mb"
        ]
    )

    selective_peak = float(
        selective[
            "median_peak_memory_increase_mb"
        ]
    )

    rolling_peak = float(
        rolling[
            "median_peak_memory_increase_mb"
        ]
    )

    baseline_final = float(
        baseline[
            "median_final_memory_increase_mb"
        ]
    )

    selective_final = float(
        selective[
            "median_final_memory_increase_mb"
        ]
    )

    rolling_final = float(
        rolling[
            "median_final_memory_increase_mb"
        ]
    )

    baseline_retained = float(
        baseline[
            "median_retained_array_memory_mb"
        ]
    )

    selective_retained = float(
        selective[
            "median_retained_array_memory_mb"
        ]
    )

    rolling_retained = float(
        rolling[
            "median_retained_array_memory_mb"
        ]
    )

    return {
        "months": months,
        "repetitions_per_implementation": (
            REPETITIONS
        ),
        "baseline_median_peak_mb": (
            baseline_peak
        ),
        "selective_median_peak_mb": (
            selective_peak
        ),
        "rolling_median_peak_mb": (
            rolling_peak
        ),
        "rolling_vs_baseline_peak_difference_mb": (
            baseline_peak
            - rolling_peak
        ),
        "rolling_vs_baseline_peak_reduction_percent": (
            percentage_reduction(
                reference_value=baseline_peak,
                variant_value=rolling_peak,
            )
        ),
        "rolling_vs_selective_peak_difference_mb": (
            selective_peak
            - rolling_peak
        ),
        "rolling_vs_selective_peak_reduction_percent": (
            percentage_reduction(
                reference_value=selective_peak,
                variant_value=rolling_peak,
            )
        ),
        "baseline_peak_iqr_mb": float(
            baseline[
                "iqr_peak_memory_increase_mb"
            ]
        ),
        "selective_peak_iqr_mb": float(
            selective[
                "iqr_peak_memory_increase_mb"
            ]
        ),
        "rolling_peak_iqr_mb": float(
            rolling[
                "iqr_peak_memory_increase_mb"
            ]
        ),
        "baseline_median_final_mb": (
            baseline_final
        ),
        "selective_median_final_mb": (
            selective_final
        ),
        "rolling_median_final_mb": (
            rolling_final
        ),
        "rolling_vs_baseline_final_difference_mb": (
            baseline_final
            - rolling_final
        ),
        "rolling_vs_baseline_final_reduction_percent": (
            percentage_reduction(
                reference_value=baseline_final,
                variant_value=rolling_final,
            )
        ),
        "rolling_vs_selective_final_difference_mb": (
            selective_final
            - rolling_final
        ),
        "rolling_vs_selective_final_reduction_percent": (
            percentage_reduction(
                reference_value=selective_final,
                variant_value=rolling_final,
            )
        ),
        "baseline_retained_arrays_mb": (
            baseline_retained
        ),
        "selective_retained_arrays_mb": (
            selective_retained
        ),
        "rolling_retained_arrays_mb": (
            rolling_retained
        ),
        "rolling_vs_baseline_retained_difference_mb": (
            baseline_retained
            - rolling_retained
        ),
        "rolling_vs_baseline_retained_reduction_percent": (
            percentage_reduction(
                reference_value=baseline_retained,
                variant_value=rolling_retained,
            )
        ),
        "rolling_vs_selective_retained_difference_mb": (
            selective_retained
            - rolling_retained
        ),
        "rolling_vs_selective_retained_reduction_percent": (
            percentage_reduction(
                reference_value=selective_retained,
                variant_value=rolling_retained,
            )
        ),
    }


def save_comparisons(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save combined memory results."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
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


def print_comparison(
    row: dict[str, Any],
) -> None:
    """Print the central memory results for one duration."""

    print(
        f"\n{row['months']} months:"
    )

    print(
        "  Baseline median peak:",
        f"{row['baseline_median_peak_mb']:.2f} MiB",
    )

    print(
        "  Selective median peak:",
        f"{row['selective_median_peak_mb']:.2f} MiB",
    )

    print(
        "  Rolling median peak:",
        f"{row['rolling_median_peak_mb']:.2f} MiB",
    )

    print(
        "  Rolling peak reduction vs selective:",
        f"{row['rolling_vs_selective_peak_reduction_percent']:.2f}%",
    )

    print(
        "  Baseline retained arrays:",
        f"{row['baseline_retained_arrays_mb']:.2f} MiB",
    )

    print(
        "  Selective retained arrays:",
        f"{row['selective_retained_arrays_mb']:.2f} MiB",
    )

    print(
        "  Rolling retained arrays:",
        f"{row['rolling_retained_arrays_mb']:.2f} MiB",
    )

    print(
        "  Rolling retained reduction vs selective:",
        f"{row['rolling_vs_selective_retained_reduction_percent']:.2f}%",
    )


def main() -> None:
    """Run and combine repeated memory measurements."""

    comparison_rows: list[
        dict[str, Any]
    ] = []

    for months in DURATIONS:
        summary_path = run_duration_case(
            months
        )

        summaries = read_summary(
            summary_path
        )

        comparison_row = (
            create_comparison_row(
                months=months,
                summaries=summaries,
            )
        )

        comparison_rows.append(
            comparison_row
        )

        print_comparison(
            comparison_row
        )

    combined_summary_path = (
        OUTPUT_ROOT
        / "memory_comparison_summary.csv"
    )

    save_comparisons(
        rows=comparison_rows,
        output_path=combined_summary_path,
    )

    print(
        "\nCombined Experiment 2 memory comparison:",
        combined_summary_path.resolve(),
    )


if __name__ == "__main__":
    main()