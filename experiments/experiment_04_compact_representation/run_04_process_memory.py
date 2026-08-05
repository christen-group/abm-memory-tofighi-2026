from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "development"
    / "experiment_04_compact_representation"
    / "process_memory"
)

SCENARIO = "experiment_04_process_memory_240_months"

IMPLEMENTATIONS = (
    "rolling_history",
    "compact_integer",
    "mixed_precision",
)

REPETITIONS = 10

CONFIGURATION = {
    "households": 2_000,
    "individuals": 4_000,
    "firms": 500,
    "industries": 10,
    "months": 240,
    "consumption_window": 3,
    "wage_markup_window": 6,
    "reservation_wage_window": 6,
    "unemployment_benefit": 1_200.0,
    "seed": 42,
}

MIXED_PRECISION_RTOL = 1.0e-5
MIXED_PRECISION_ATOL = 1.0e-3


def parse_arguments() -> argparse.Namespace:
    """Read optional execution controls."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the Experiment 4 process-memory comparison in "
            "fresh Python processes."
        )
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Discard matching worker JSON files and rerun every case.",
    )

    return parser.parse_args()


def execution_order(
    repetition: int,
) -> tuple[str, ...]:
    """Cycle through all six implementation orders."""

    permutations = tuple(
        itertools.permutations(
            IMPLEMENTATIONS
        )
    )

    return permutations[
        (repetition - 1)
        % len(permutations)
    ]


def build_worker_command(
    implementation: str,
    repetition: int,
    output_path: Path,
) -> list[str]:
    """Build one fresh-process memory-worker command."""

    return [
        sys.executable,
        "-m",
        "prototype.benchmarking.memory_worker",
        "--implementation",
        implementation,
        "--scenario",
        SCENARIO,
        "--households",
        str(CONFIGURATION["households"]),
        "--individuals",
        str(CONFIGURATION["individuals"]),
        "--firms",
        str(CONFIGURATION["firms"]),
        "--industries",
        str(CONFIGURATION["industries"]),
        "--months",
        str(CONFIGURATION["months"]),
        "--consumption-window",
        str(CONFIGURATION["consumption_window"]),
        "--wage-markup-window",
        str(CONFIGURATION["wage_markup_window"]),
        "--reservation-wage-window",
        str(CONFIGURATION["reservation_wage_window"]),
        "--unemployment-benefit",
        str(CONFIGURATION["unemployment_benefit"]),
        "--seed",
        str(CONFIGURATION["seed"]),
        "--repetition",
        str(repetition),
        "--output",
        str(output_path),
    ]


def result_matches_case(
    result: dict[str, Any],
    implementation: str,
    repetition: int,
) -> bool:
    """Check whether an existing result belongs to this case."""

    expected = {
        "implementation": implementation,
        "scenario": SCENARIO,
        "repetition": repetition,
        "households": CONFIGURATION["households"],
        "individuals": CONFIGURATION["individuals"],
        "firms": CONFIGURATION["firms"],
        "industries": CONFIGURATION["industries"],
        "months": CONFIGURATION["months"],
        "random_seed": CONFIGURATION["seed"],
    }

    return all(
        result.get(key) == value
        for key, value in expected.items()
    )


def run_or_load_case(
    implementation: str,
    repetition: int,
    output_path: Path,
    force: bool,
) -> dict[str, Any]:
    """Run one memory worker or reuse a matching result."""

    if output_path.exists() and not force:
        with output_path.open(
            "r",
            encoding="utf-8",
        ) as input_file:
            result = json.load(
                input_file
            )

        if result_matches_case(
            result=result,
            implementation=implementation,
            repetition=repetition,
        ):
            print(
                f"  {implementation}: reused peak increase "
                f"{result['peak_memory_increase_mb']:.4f} MiB"
            )
            return result

        raise ValueError(
            "Existing worker result does not match the current case: "
            f"{output_path}. Rerun with --force."
        )

    output_path.unlink(
        missing_ok=True
    )

    subprocess.run(
        build_worker_command(
            implementation=implementation,
            repetition=repetition,
            output_path=output_path,
        ),
        cwd=PROJECT_ROOT,
        check=True,
    )

    with output_path.open(
        "r",
        encoding="utf-8",
    ) as input_file:
        result = json.load(
            input_file
        )

    if not result_matches_case(
        result=result,
        implementation=implementation,
        repetition=repetition,
    ):
        raise ValueError(
            f"Worker produced an unexpected result: {output_path}"
        )

    print(
        f"  {implementation}: peak increase "
        f"{result['peak_memory_increase_mb']:.4f} MiB"
    )

    return result


def output_vector(
    result: dict[str, Any],
) -> np.ndarray:
    """Return the deterministic model-level outputs."""

    return np.array(
        [
            result["final_total_consumption"],
            result["final_total_capital_stock"],
            result["final_average_reservation_wage"],
        ],
        dtype=np.float64,
    )


def validate_outputs(
    results: list[dict[str, Any]],
) -> None:
    """Validate repeat determinism and implementation agreement."""

    grouped = {
        implementation: [
            result
            for result in results
            if result["implementation"] == implementation
        ]
        for implementation in IMPLEMENTATIONS
    }

    for implementation, implementation_results in grouped.items():
        if len(implementation_results) != REPETITIONS:
            raise ValueError(
                f"Expected {REPETITIONS} measurements for "
                f"{implementation}, received "
                f"{len(implementation_results)}."
            )

        reference = output_vector(
            implementation_results[0]
        )

        for result in implementation_results[1:]:
            np.testing.assert_allclose(
                output_vector(result),
                reference,
                rtol=0.0,
                atol=0.0,
                err_msg=(
                    "A deterministic output changed between "
                    f"repetitions of {implementation}."
                ),
            )

    rolling = output_vector(
        grouped["rolling_history"][0]
    )

    compact = output_vector(
        grouped["compact_integer"][0]
    )

    mixed = output_vector(
        grouped["mixed_precision"][0]
    )

    np.testing.assert_allclose(
        compact,
        rolling,
        rtol=1.0e-12,
        atol=1.0e-9,
        err_msg=(
            "Compact-integer outputs differ from rolling history."
        ),
    )

    np.testing.assert_allclose(
        mixed,
        compact,
        rtol=MIXED_PRECISION_RTOL,
        atol=MIXED_PRECISION_ATOL,
        err_msg=(
            "Mixed-precision outputs exceed the validated "
            "diagnostic tolerance."
        ),
    )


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


def percentile_values(
    values: np.ndarray,
) -> tuple[float, float, float]:
    """Return first quartile, median, and third quartile."""

    q1, median, q3 = np.percentile(
        values,
        [25, 50, 75],
    )

    return (
        float(q1),
        float(median),
        float(q3),
    )


def metric_statistics(
    results: list[dict[str, Any]],
    field_name: str,
) -> dict[str, float]:
    """Calculate robust descriptive statistics for one metric."""

    values = np.array(
        [
            float(result[field_name])
            for result in results
        ],
        dtype=np.float64,
    )

    q1, median, q3 = percentile_values(
        values
    )

    return {
        "median": median,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": (
            float(values.std(ddof=1))
            if values.size > 1
            else 0.0
        ),
    }


def create_summary_rows(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarise process-memory metrics per implementation."""

    rows: list[dict[str, Any]] = []

    for implementation in IMPLEMENTATIONS:
        implementation_results = [
            result
            for result in results
            if result["implementation"] == implementation
        ]

        peak = metric_statistics(
            implementation_results,
            "peak_memory_increase_mb",
        )

        final = metric_statistics(
            implementation_results,
            "final_memory_increase_mb",
        )

        retained = metric_statistics(
            implementation_results,
            "retained_array_memory_mb",
        )

        baseline_rss = metric_statistics(
            implementation_results,
            "baseline_process_memory_bytes",
        )

        rows.append(
            {
                "implementation": implementation,
                "scenario": SCENARIO,
                "repetitions": len(implementation_results),
                "months": CONFIGURATION["months"],
                "median_peak_memory_increase_mb": peak["median"],
                "q1_peak_memory_increase_mb": peak["q1"],
                "q3_peak_memory_increase_mb": peak["q3"],
                "iqr_peak_memory_increase_mb": peak["iqr"],
                "minimum_peak_memory_increase_mb": peak["minimum"],
                "maximum_peak_memory_increase_mb": peak["maximum"],
                "mean_peak_memory_increase_mb": peak["mean"],
                "std_peak_memory_increase_mb": peak["standard_deviation"],
                "median_final_memory_increase_mb": final["median"],
                "q1_final_memory_increase_mb": final["q1"],
                "q3_final_memory_increase_mb": final["q3"],
                "iqr_final_memory_increase_mb": final["iqr"],
                "median_worker_retained_array_memory_mb": (
                    retained["median"]
                ),
                "iqr_worker_retained_array_memory_mb": (
                    retained["iqr"]
                ),
                "median_baseline_process_memory_bytes": (
                    baseline_rss["median"]
                ),
            }
        )

    return rows


def percentage_change(
    reference_value: float,
    candidate_value: float,
) -> float:
    """Return candidate change relative to a reference."""

    if reference_value == 0.0:
        return 0.0

    return float(
        100.0
        * (
            candidate_value
            - reference_value
        )
        / reference_value
    )


def add_comparisons(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add peak and final-memory comparisons to both controls."""

    by_name = {
        str(row["implementation"]): row
        for row in rows
    }

    rolling_peak = float(
        by_name["rolling_history"][
            "median_peak_memory_increase_mb"
        ]
    )

    compact_peak = float(
        by_name["compact_integer"][
            "median_peak_memory_increase_mb"
        ]
    )

    rolling_final = float(
        by_name["rolling_history"][
            "median_final_memory_increase_mb"
        ]
    )

    compact_final = float(
        by_name["compact_integer"][
            "median_final_memory_increase_mb"
        ]
    )

    enriched: list[dict[str, Any]] = []

    for row in rows:
        peak = float(
            row["median_peak_memory_increase_mb"]
        )

        final = float(
            row["median_final_memory_increase_mb"]
        )

        enriched.append(
            {
                **row,
                "peak_change_vs_rolling_percent": percentage_change(
                    rolling_peak,
                    peak,
                ),
                "peak_change_vs_compact_integer_percent": (
                    percentage_change(
                        compact_peak,
                        peak,
                    )
                ),
                "final_change_vs_rolling_percent": percentage_change(
                    rolling_final,
                    final,
                ),
                "final_change_vs_compact_integer_percent": (
                    percentage_change(
                        compact_final,
                        final,
                    )
                ),
            }
        )

    return enriched


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write dictionaries to a UTF-8 CSV file."""

    if not rows:
        raise ValueError(
            f"Cannot write empty CSV: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


def write_report(
    path: Path,
    summary_rows: list[dict[str, Any]],
) -> None:
    """Write a concise Markdown process-memory report."""

    lines = [
        "# Experiment 4 Process-Memory Comparison",
        "",
        "## Configuration",
        "",
        f"- Households: {CONFIGURATION['households']:,}",
        f"- Individuals: {CONFIGURATION['individuals']:,}",
        f"- Firms: {CONFIGURATION['firms']:,}",
        f"- Industries: {CONFIGURATION['industries']}",
        f"- Months: {CONFIGURATION['months']}",
        f"- Repetitions: {REPETITIONS}",
        f"- Random seed: {CONFIGURATION['seed']}",
        "- Every measurement ran in a fresh Python process.",
        "- Resident memory was sampled every 0.001 seconds.",
        "- Execution order cycled through all six permutations.",
        "",
        "## Sampled Process Memory",
        "",
        "| Implementation | Median peak increase MiB | Peak IQR MiB | "
        "Median final increase MiB | Final IQR MiB | "
        "Peak change vs rolling |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in summary_rows:
        lines.append(
            "| "
            f"`{row['implementation']}` | "
            f"{float(row['median_peak_memory_increase_mb']):.4f} | "
            f"{float(row['iqr_peak_memory_increase_mb']):.4f} | "
            f"{float(row['median_final_memory_increase_mb']):.4f} | "
            f"{float(row['iqr_final_memory_increase_mb']):.4f} | "
            f"{float(row['peak_change_vs_rolling_percent']):+.2f}% |"
        )

    compact = next(
        row
        for row in summary_rows
        if row["implementation"] == "compact_integer"
    )

    mixed = next(
        row
        for row in summary_rows
        if row["implementation"] == "mixed_precision"
    )

    lines.extend(
        [
            "",
            "## Direct Comparisons",
            "",
            (
                "- Compact integers changed the median sampled peak "
                f"increase by "
                f"{float(compact['peak_change_vs_rolling_percent']):+.2f}% "
                "relative to rolling history."
            ),
            (
                "- Mixed precision changed the median sampled peak "
                f"increase by "
                f"{float(mixed['peak_change_vs_rolling_percent']):+.2f}% "
                "relative to rolling history."
            ),
            (
                "- Mixed precision changed the median sampled peak "
                f"increase by "
                f"{float(mixed['peak_change_vs_compact_integer_percent']):+.2f}% "
                "relative to compact integers."
            ),
            "",
            "## Measurement Boundary",
            "",
            "Peak and final process memory are resident-set-size measurements "
            "relative to each fresh worker's pre-model baseline. They include "
            "Python, NumPy, allocator, temporary-array, and operating-system "
            "effects and are sampled rather than exact.",
            "",
            "The worker's retained-array value covers its existing time-series "
            "monitoring scope and is not the authoritative full retained-payload "
            "figure for Experiment 4. The separate retained-memory analysis "
            "counts static state, permanent initial arrays, and bounded working "
            "histories explicitly and should be used for representation-level "
            "claims.",
            "",
        ]
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    """Run all fresh-process process-memory measurements."""

    arguments = parse_arguments()

    worker_directory = (
        OUTPUT_ROOT
        / "worker_runs"
    )

    worker_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    results: list[dict[str, Any]] = []

    for repetition in range(
        1,
        REPETITIONS + 1,
    ):
        order = execution_order(
            repetition
        )

        print(
            f"\nMemory repetition {repetition}: "
            + " -> ".join(order)
        )

        for implementation in order:
            output_path = (
                worker_directory
                / (
                    f"{SCENARIO}_"
                    f"{implementation}_"
                    f"repetition_{repetition:02d}.json"
                )
            )

            result = run_or_load_case(
                implementation=implementation,
                repetition=repetition,
                output_path=output_path,
                force=arguments.force,
            )

            results.append(
                result
            )

    validate_outputs(
        results
    )

    raw_rows = [
        flatten_result(result)
        for result in results
    ]

    summary_rows = add_comparisons(
        create_summary_rows(
            results
        )
    )

    raw_path = (
        OUTPUT_ROOT
        / "raw_process_memory_measurements.csv"
    )

    summary_path = (
        OUTPUT_ROOT
        / "process_memory_summary.csv"
    )

    json_path = (
        OUTPUT_ROOT
        / "process_memory_summary.json"
    )

    report_path = (
        OUTPUT_ROOT
        / "process_memory_report.md"
    )

    write_csv(
        path=raw_path,
        rows=raw_rows,
    )

    write_csv(
        path=summary_path,
        rows=summary_rows,
    )

    json_path.write_text(
        json.dumps(
            {
                "scenario": SCENARIO,
                "configuration": CONFIGURATION,
                "repetitions": REPETITIONS,
                "sampling_interval_seconds": 0.001,
                "mixed_precision_rtol": MIXED_PRECISION_RTOL,
                "mixed_precision_atol": MIXED_PRECISION_ATOL,
                "summary": summary_rows,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    write_report(
        path=report_path,
        summary_rows=summary_rows,
    )

    print(
        "\nAll deterministic and mixed-precision output checks passed."
    )
    print(
        f"Wrote: {raw_path}"
    )
    print(
        f"Wrote: {summary_path}"
    )
    print(
        f"Wrote: {json_path}"
    )
    print(
        f"Wrote: {report_path}"
    )


if __name__ == "__main__":
    main()
