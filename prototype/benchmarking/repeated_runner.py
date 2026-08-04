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
    """Read repeated-benchmark settings."""

    parser = argparse.ArgumentParser(
        description=(
            "Run benchmark implementations repeatedly "
            "in fresh Python processes."
        )
    )

    parser.add_argument(
        "--scenario",
        required=True,
    )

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
    """Build the command for one fresh worker process."""

    return [
        sys.executable,
        "-m",
        "prototype.benchmarking.worker",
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

    environment = result.get(
        "environment",
        {},
    )

    for key, value in environment.items():
        row[f"environment_{key}"] = value

    return row


def validate_output_summaries(
    results: list[dict[str, Any]],
) -> None:
    """Check that all deterministic runs reach equivalent outputs."""

    if not results:
        raise ValueError(
            "No benchmark results were produced."
        )

    reference = results[0]

    output_fields = (
        "final_total_consumption",
        "final_total_capital_stock",
        "final_average_reservation_wage",
    )

    for result in results[1:]:
        for field in output_fields:
            np.testing.assert_allclose(
                result[field],
                reference[field],
                rtol=1e-12,
                atol=1e-9,
                err_msg=(
                    f"Output mismatch for {field}: "
                    f"{result['implementation']}, "
                    f"repetition {result['repetition']}"
                ),
            )


def save_raw_results(
    results: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save every individual worker measurement."""

    rows = [
        flatten_result(result)
        for result in results
    ]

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


def percentile_values(
    values: np.ndarray,
) -> tuple[float, float, float]:
    """Return the first quartile, median, and third quartile."""

    first_quartile, median, third_quartile = (
        np.percentile(
            values,
            [25, 50, 75],
        )
    )

    return (
        float(first_quartile),
        float(median),
        float(third_quartile),
    )


def create_summary_rows(
    results: list[dict[str, Any]],
    implementations: list[str],
) -> list[dict[str, Any]]:
    """Calculate summary statistics for each implementation."""

    summary_rows: list[dict[str, Any]] = []

    for implementation in implementations:
        implementation_results = [
            result
            for result in results
            if result["implementation"]
            == implementation
        ]

        runtime_values = np.array(
            [
                result["simulation_seconds"]
                for result in implementation_results
            ],
            dtype=float,
        )

        cpu_values = np.array(
            [
                result["cpu_seconds"]
                for result in implementation_results
            ],
            dtype=float,
        )

        runtime_q1, runtime_median, runtime_q3 = (
            percentile_values(runtime_values)
        )

        cpu_q1, cpu_median, cpu_q3 = (
            percentile_values(cpu_values)
        )

        if runtime_values.size > 1:
            runtime_standard_deviation = float(
                runtime_values.std(ddof=1)
            )
        else:
            runtime_standard_deviation = 0.0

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
                "median_simulation_seconds": (
                    runtime_median
                ),
                "q1_simulation_seconds": runtime_q1,
                "q3_simulation_seconds": runtime_q3,
                "iqr_simulation_seconds": (
                    runtime_q3 - runtime_q1
                ),
                "minimum_simulation_seconds": float(
                    runtime_values.min()
                ),
                "maximum_simulation_seconds": float(
                    runtime_values.max()
                ),
                "mean_simulation_seconds": float(
                    runtime_values.mean()
                ),
                "standard_deviation_seconds": (
                    runtime_standard_deviation
                ),
                "median_seconds_per_month": (
                    runtime_median
                    / implementation_results[0][
                        "months"
                    ]
                    if implementation_results[0][
                        "months"
                    ]
                    > 0
                    else 0.0
                ),
                "median_cpu_seconds": cpu_median,
                "q1_cpu_seconds": cpu_q1,
                "q3_cpu_seconds": cpu_q3,
                "iqr_cpu_seconds": (
                    cpu_q3 - cpu_q1
                ),
            }
        )

    return summary_rows


def save_summary(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save aggregated benchmark statistics."""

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


def main() -> None:
    """Launch repeated benchmark workers and summarise them."""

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
        # Alternate execution order to avoid always
        # favouring the implementation that runs second.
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
            f"\nRepetition {repetition}: "
            + " → ".join(execution_order)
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
                f"{result['simulation_seconds']:.6f} seconds"
            )

    validate_output_summaries(results)

    raw_results_path = (
        arguments.output_dir
        / "raw_measurements.csv"
    )

    save_raw_results(
        results=results,
        output_path=raw_results_path,
    )

    summary_rows = create_summary_rows(
        results=results,
        implementations=list(
            arguments.implementations
        ),
    )

    summary_path = (
        arguments.output_dir
        / "summary.csv"
    )

    save_summary(
        rows=summary_rows,
        output_path=summary_path,
    )

    print(
        "\nAll deterministic output summaries matched."
    )

    print(
        "Raw measurements:",
        raw_results_path.resolve(),
    )

    print(
        "Summary:",
        summary_path.resolve(),
    )


if __name__ == "__main__":
    main()