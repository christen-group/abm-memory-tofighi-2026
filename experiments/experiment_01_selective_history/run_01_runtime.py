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
    / "repeated_duration_sweep"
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
    """Run both implementations repeatedly for one duration."""

    scenario_name = f"duration_{months}_months"

    output_directory = (
        OUTPUT_ROOT
        / scenario_name
    )

    command = [
        sys.executable,
        "-m",
        "prototype.benchmarking.repeated_runner",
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
        f"Running repeated benchmark: {months} months\n"
        f"{'=' * 60}"
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    return output_directory / "summary.csv"


def read_summary(
    summary_path: Path,
) -> dict[str, dict[str, str]]:
    """Read the baseline and selective-history summary rows."""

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
    """Create one direct baseline-versus-variant comparison."""

    baseline = summaries["baseline"]
    selective = summaries[
        "selective_history"
    ]

    baseline_runtime = float(
        baseline["median_simulation_seconds"]
    )

    selective_runtime = float(
        selective["median_simulation_seconds"]
    )

    speedup_factor = (
        baseline_runtime
        / selective_runtime
    )

    runtime_reduction_percent = (
        (
            baseline_runtime
            - selective_runtime
        )
        / baseline_runtime
        * 100.0
    )

    return {
        "months": months,
        "repetitions_per_implementation": (
            REPETITIONS
        ),
        "baseline_median_seconds": (
            baseline_runtime
        ),
        "selective_median_seconds": (
            selective_runtime
        ),
        "speedup_factor": speedup_factor,
        "runtime_reduction_percent": (
            runtime_reduction_percent
        ),
        "baseline_runtime_iqr_seconds": float(
            baseline["iqr_simulation_seconds"]
        ),
        "selective_runtime_iqr_seconds": float(
            selective[
                "iqr_simulation_seconds"
            ]
        ),
        "baseline_median_cpu_seconds": float(
            baseline["median_cpu_seconds"]
        ),
        "selective_median_cpu_seconds": float(
            selective["median_cpu_seconds"]
        ),
    }


def save_comparisons(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save combined results for every duration."""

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
    """Print the central result for one duration."""

    print(
        f"\n{row['months']} months:"
    )

    print(
        "  Baseline median:",
        f"{row['baseline_median_seconds']:.6f} s",
    )

    print(
        "  Selective median:",
        f"{row['selective_median_seconds']:.6f} s",
    )

    print(
        "  Runtime reduction:",
        f"{row['runtime_reduction_percent']:.2f}%",
    )

    print(
        "  Speedup:",
        f"{row['speedup_factor']:.3f}x",
    )


def main() -> None:
    """Run and combine the repeated duration measurements."""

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
        / "duration_comparison_summary.csv"
    )

    save_comparisons(
        rows=comparison_rows,
        output_path=combined_summary_path,
    )

    print(
        "\nCombined duration comparison:",
        combined_summary_path.resolve(),
    )


if __name__ == "__main__":
    main()