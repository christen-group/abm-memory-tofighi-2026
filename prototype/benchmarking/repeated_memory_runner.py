import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_arguments() -> argparse.Namespace:
    """Read repeated memory-benchmark settings."""

    parser = argparse.ArgumentParser(
        description=(
            "Measure implementations repeatedly "
            "in fresh Python processes."
        )
    )

    parser.add_argument("--scenario", required=True)

    parser.add_argument(
        "--implementations",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--households",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--individuals",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--firms",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--industries",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--months",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--consumption-window",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--wage-markup-window",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--reservation-wage-window",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--unemployment-benefit",
        type=float,
        default=1_200.0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    return parser.parse_args()


def build_worker_command(
    arguments: argparse.Namespace,
    implementation: str,
    repetition: int,
    output_path: Path,
) -> list[str]:
    """Build one fresh memory-worker command."""

    return [
        sys.executable,
        "-m",
        "prototype.benchmarking.memory_worker",
        "--implementation",
        implementation,
        "--scenario",
        arguments.scenario,
        "--households",
        str(arguments.households),
        "--individuals",
        str(arguments.individuals),
        "--firms",
        str(arguments.firms),
        "--industries",
        str(arguments.industries),
        "--months",
        str(arguments.months),
        "--consumption-window",
        str(arguments.consumption_window),
        "--wage-markup-window",
        str(arguments.wage_markup_window),
        "--reservation-wage-window",
        str(arguments.reservation_wage_window),
        "--unemployment-benefit",
        str(arguments.unemployment_benefit),
        "--seed",
        str(arguments.seed),
        "--repetition",
        str(repetition),
        "--output",
        str(output_path),
    ]


def flatten_result(
    result: dict[str, Any],
) -> dict[str, Any]:
    """Flatten environment metadata for CSV output."""

    row = {
        key: value
        for key, value in result.items()
        if key != "environment"
    }

    for key, value in result.get(
        "environment",
        {},
    ).items():
        row[f"environment_{key}"] = value

    return row


def validate_results(
    results: list[dict[str, Any]],
) -> None:
    """Verify output equivalence and memory consistency.

    Economic outputs must match across all implementations and
    repetitions. Retained array memory must remain consistent within
    each implementation.

    Baseline and selective-history storage must remain identical.
    Rolling history may retain less memory, but never more.
    """

    if not results:
        raise ValueError(
            "No memory measurements were produced."
        )

    output_fields = (
        "final_total_consumption",
        "final_total_capital_stock",
        "final_average_reservation_wage",
    )

    output_reference = results[0]

    # All implementations must produce the same economic outputs.
    for result in results[1:]:
        for field in output_fields:
            np.testing.assert_allclose(
                result[field],
                output_reference[field],
                rtol=1e-12,
                atol=1e-9,
                err_msg=(
                    f"Output mismatch for {field}: "
                    f"{result['implementation']}, "
                    f"repetition {result['repetition']}"
                ),
            )

    retained_memory_by_implementation: dict[
        str,
        float,
    ] = {}

    # Retained array payload must be stable across repetitions
    # of the same implementation.
    for result in results:
        implementation = result[
            "implementation"
        ]

        retained_memory = float(
            result["retained_array_memory_mb"]
        )

        if implementation not in (
            retained_memory_by_implementation
        ):
            retained_memory_by_implementation[
                implementation
            ] = retained_memory
            continue

        np.testing.assert_allclose(
            retained_memory,
            retained_memory_by_implementation[
                implementation
            ],
            rtol=1e-12,
            atol=1e-9,
            err_msg=(
                "Retained array payload changed between "
                f"repetitions of {implementation}."
            ),
        )

    baseline_retained = (
        retained_memory_by_implementation.get(
            "baseline"
        )
    )

    selective_retained = (
        retained_memory_by_implementation.get(
            "selective_history"
        )
    )

    rolling_retained = (
        retained_memory_by_implementation.get(
            "rolling_history"
        )
    )

    # Experiment 1 changes access only, so retained storage
    # must remain identical to the baseline.
    if (
        baseline_retained is not None
        and selective_retained is not None
    ):
        np.testing.assert_allclose(
            selective_retained,
            baseline_retained,
            rtol=1e-12,
            atol=1e-9,
            err_msg=(
                "Selective-history retained memory differs "
                "from the baseline."
            ),
        )

    # Experiment 2 is allowed to retain less memory, but it
    # should not retain more than selective historical access.
    if (
        rolling_retained is not None
        and selective_retained is not None
        and rolling_retained
        > selective_retained + 1e-9
    ):
        raise AssertionError(
            "Rolling-history retained memory exceeds "
            "selective-history retained memory: "
            f"{rolling_retained:.6f} MiB versus "
            f"{selective_retained:.6f} MiB."
        )

def save_rows(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save dictionaries as a CSV file."""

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


def create_summary_rows(
    results: list[dict[str, Any]],
    implementations: list[str],
) -> list[dict[str, Any]]:
    """Calculate memory summary statistics."""

    summary_rows: list[dict[str, Any]] = []

    for implementation in implementations:
        implementation_results = [
            result
            for result in results
            if result["implementation"]
            == implementation
        ]

        peak_values = np.array(
            [
                result["peak_memory_increase_mb"]
                for result in implementation_results
            ],
            dtype=float,
        )

        final_values = np.array(
            [
                result["final_memory_increase_mb"]
                for result in implementation_results
            ],
            dtype=float,
        )

        retained_values = np.array(
            [
                result["retained_array_memory_mb"]
                for result in implementation_results
            ],
            dtype=float,
        )

        peak_q1, peak_median, peak_q3 = (
            np.percentile(
                peak_values,
                [25, 50, 75],
            )
        )

        summary_rows.append(
            {
                "implementation": implementation,
                "scenario": (
                    implementation_results[0][
                        "scenario"
                    ]
                ),
                "repetitions": len(
                    implementation_results
                ),
                "months": (
                    implementation_results[0][
                        "months"
                    ]
                ),
                "median_peak_memory_increase_mb": float(
                    peak_median
                ),
                "q1_peak_memory_increase_mb": float(
                    peak_q1
                ),
                "q3_peak_memory_increase_mb": float(
                    peak_q3
                ),
                "iqr_peak_memory_increase_mb": float(
                    peak_q3 - peak_q1
                ),
                "minimum_peak_memory_increase_mb": float(
                    peak_values.min()
                ),
                "maximum_peak_memory_increase_mb": float(
                    peak_values.max()
                ),
                "median_final_memory_increase_mb": float(
                    np.median(final_values)
                ),
                "median_retained_array_memory_mb": float(
                    np.median(retained_values)
                ),
            }
        )

    return summary_rows


def main() -> None:
    """Run repeated fresh-process memory measurements."""

    arguments = parse_arguments()

    worker_directory = (
        arguments.output_dir
        / "worker_runs"
    )

    worker_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    results: list[dict[str, Any]] = []

    for repetition in range(
        1,
        arguments.repetitions + 1,
    ):
        if repetition % 2 == 1:
            execution_order = list(
                arguments.implementations
            )
        else:
            execution_order = list(
                reversed(
                    arguments.implementations
                )
            )

        print(
            f"\nMemory repetition {repetition}: "
            + " -> ".join(execution_order)
        )

        for implementation in execution_order:
            output_path = (
                worker_directory
                / (
                    f"{arguments.scenario}_"
                    f"{implementation}_"
                    f"repetition_{repetition:02d}.json"
                )
            )

            command = build_worker_command(
                arguments=arguments,
                implementation=implementation,
                repetition=repetition,
                output_path=output_path,
            )

            subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                check=True,
            )

            with output_path.open(
                "r",
                encoding="utf-8",
            ) as input_file:
                result = json.load(input_file)

            results.append(result)

            print(
                f"  {implementation}: "
                f"{result['peak_memory_increase_mb']:.2f} MiB peak, "
                f"{result['retained_array_memory_mb']:.2f} MiB retained"
            )

    validate_results(results)

    raw_rows = [
        flatten_result(result)
        for result in results
    ]

    raw_path = (
        arguments.output_dir
        / "raw_memory_measurements.csv"
    )

    save_rows(
        rows=raw_rows,
        output_path=raw_path,
    )

    summary_rows = create_summary_rows(
        results=results,
        implementations=list(
            arguments.implementations
        ),
    )

    summary_path = (
        arguments.output_dir
        / "memory_summary.csv"
    )

    save_rows(
        rows=summary_rows,
        output_path=summary_path,
    )

    print(
        "\nAll outputs and retained-array payloads matched."
    )

    print(
        "Memory summary:",
        summary_path.resolve(),
    )


if __name__ == "__main__":
    main()
