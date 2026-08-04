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
    / "experiment_01_selective_history"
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
    """Measure both implementations repeatedly for one duration."""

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
        f"Running repeated memory benchmark: {months} months\n"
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
    """Read baseline and selective-history memory summaries."""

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


def create_comparison_row(
    months: int,
    summaries: dict[
        str,
        dict[str, str],
    ],
) -> dict[str, Any]:
    """Create one direct memory comparison."""

    baseline = summaries["baseline"]
    selective = summaries[
        "selective_history"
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

    peak_difference = (
        baseline_peak
        - selective_peak
    )

    if baseline_peak > 0.0:
        peak_reduction_percent = (
            peak_difference
            / baseline_peak
            * 100.0
        )
    else:
        peak_reduction_percent = 0.0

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
        "peak_difference_mb": (
            peak_difference
        ),
        "peak_reduction_percent": (
            peak_reduction_percent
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
        "baseline_median_final_mb": float(
            baseline[
                "median_final_memory_increase_mb"
            ]
        ),
        "selective_median_final_mb": float(
            selective[
                "median_final_memory_increase_mb"
            ]
        ),
        "baseline_retained_arrays_mb": float(
            baseline[
                "median_retained_array_memory_mb"
            ]
        ),
        "selective_retained_arrays_mb": float(
            selective[
                "median_retained_array_memory_mb"
            ]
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
    """Print the central memory results."""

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
        "  Peak difference:",
        f"{row['peak_difference_mb']:.2f} MiB",
    )

    print(
        "  Retained arrays:",
        f"{row['baseline_retained_arrays_mb']:.2f} MiB",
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
        "\nCombined memory comparison:",
        combined_summary_path.resolve(),
    )


if __name__ == "__main__":
    main()