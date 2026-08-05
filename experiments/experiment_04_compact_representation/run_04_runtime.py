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
    / "runtime"
)

SCENARIO = "experiment_04_runtime_240_months"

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
            "Run the Experiment 4 runtime comparison in fresh "
            "Python processes."
        )
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Discard existing worker JSON files and rerun every case."
        ),
    )

    return parser.parse_args()


def execution_order(
    repetition: int,
) -> tuple[str, ...]:
    """Return a balanced implementation order for one repetition.

    The six permutations are cycled so that no implementation is always
    measured first, second, or last.
    """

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
    """Build one fresh-process benchmark command."""

    return [
        sys.executable,
        "-m",
        "prototype.benchmarking.worker",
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
        str(
            CONFIGURATION[
                "consumption_window"
            ]
        ),
        "--wage-markup-window",
        str(
            CONFIGURATION[
                "wage_markup_window"
            ]
        ),
        "--reservation-wage-window",
        str(
            CONFIGURATION[
                "reservation_wage_window"
            ]
        ),
        "--unemployment-benefit",
        str(
            CONFIGURATION[
                "unemployment_benefit"
            ]
        ),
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
    """Check whether an existing worker result belongs to this case."""

    expected = {
        "implementation": implementation,
        "scenario": SCENARIO,
        "repetition": repetition,
        "households": CONFIGURATION[
            "households"
        ],
        "individuals": CONFIGURATION[
            "individuals"
        ],
        "firms": CONFIGURATION[
            "firms"
        ],
        "industries": CONFIGURATION[
            "industries"
        ],
        "months": CONFIGURATION[
            "months"
        ],
        "random_seed": CONFIGURATION[
            "seed"
        ],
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
    """Run one worker or reuse a matching completed result."""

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
                f"  {implementation}: reused "
                f"{result['simulation_seconds']:.6f} seconds"
            )
            return result

        raise ValueError(
            "Existing worker result does not match the current "
            f"case: {output_path}. Rerun with --force."
        )

    output_path.unlink(
        missing_ok=True
    )

    command = build_worker_command(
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
        f"  {implementation}: "
        f"{result['simulation_seconds']:.6f} seconds"
    )

    return result


def output_vector(
    result: dict[str, Any],
) -> np.ndarray:
    """Return the three deterministic model-level outputs."""

    return np.array(
        [
            result[
                "final_total_consumption"
            ],
            result[
                "final_total_capital_stock"
            ],
            result[
                "final_average_reservation_wage"
            ],
        ],
        dtype=np.float64,
    )


def validate_results(
    results: list[dict[str, Any]],
) -> None:
    """Validate deterministic repeats and expected numerical agreement."""

    if not results:
        raise ValueError(
            "No runtime measurements were produced."
        )

    grouped = {
        implementation: [
            result
            for result in results
            if result["implementation"]
            == implementation
        ]
        for implementation in IMPLEMENTATIONS
    }

    for implementation, implementation_results in grouped.items():
        if len(
            implementation_results
        ) != REPETITIONS:
            raise ValueError(
                f"Expected {REPETITIONS} measurements for "
                f"{implementation}, received "
                f"{len(implementation_results)}."
            )

        reference = output_vector(
            implementation_results[0]
        )

        for result in implementation_results[
            1:
        ]:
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

    rolling_reference = output_vector(
        grouped["rolling_history"][
            0
        ]
    )

    compact_reference = output_vector(
        grouped["compact_integer"][
            0
        ]
    )

    mixed_reference = output_vector(
        grouped["mixed_precision"][
            0
        ]
    )

    # Integer compaction is exact.
    np.testing.assert_allclose(
        compact_reference,
        rolling_reference,
        rtol=1.0e-12,
        atol=1.0e-9,
        err_msg=(
            "Compact-integer outputs differ from rolling history."
        ),
    )

    # Mixed precision is intentionally approximate and is checked using
    # the same diagnostic tolerance as the trajectory validation.
    np.testing.assert_allclose(
        mixed_reference,
        compact_reference,
        rtol=MIXED_PRECISION_RTOL,
        atol=MIXED_PRECISION_ATOL,
        err_msg=(
            "Mixed-precision outputs exceed the validated diagnostic "
            "tolerance."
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
        row[
            f"environment_{key}"
        ] = value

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


def raw_summary_rows(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Calculate descriptive statistics for each implementation."""

    rows: list[
        dict[str, Any]
    ] = []

    for implementation in IMPLEMENTATIONS:
        implementation_results = [
            result
            for result in results
            if result["implementation"]
            == implementation
        ]

        simulation_values = np.array(
            [
                result[
                    "simulation_seconds"
                ]
                for result in implementation_results
            ],
            dtype=np.float64,
        )

        initialization_values = np.array(
            [
                result[
                    "initialization_seconds"
                ]
                for result in implementation_results
            ],
            dtype=np.float64,
        )

        q1, median, q3 = percentile_values(
            simulation_values
        )

        init_q1, init_median, init_q3 = (
            percentile_values(
                initialization_values
            )
        )

        rows.append(
            {
                "implementation": implementation,
                "scenario": SCENARIO,
                "repetitions": len(
                    implementation_results
                ),
                "months": CONFIGURATION[
                    "months"
                ],
                "median_simulation_seconds": median,
                "q1_simulation_seconds": q1,
                "q3_simulation_seconds": q3,
                "iqr_simulation_seconds": (
                    q3 - q1
                ),
                "minimum_simulation_seconds": float(
                    simulation_values.min()
                ),
                "maximum_simulation_seconds": float(
                    simulation_values.max()
                ),
                "mean_simulation_seconds": float(
                    simulation_values.mean()
                ),
                "standard_deviation_seconds": float(
                    simulation_values.std(
                        ddof=1
                    )
                ),
                "median_seconds_per_month": (
                    median
                    / CONFIGURATION[
                        "months"
                    ]
                ),
                "median_initialization_seconds": init_median,
                "q1_initialization_seconds": init_q1,
                "q3_initialization_seconds": init_q3,
                "iqr_initialization_seconds": (
                    init_q3 - init_q1
                ),
            }
        )

    return rows


def add_control_comparisons(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add speedups and runtime changes relative to both controls."""

    by_name = {
        str(
            row["implementation"]
        ): row
        for row in rows
    }

    rolling_median = float(
        by_name[
            "rolling_history"
        ][
            "median_simulation_seconds"
        ]
    )

    compact_median = float(
        by_name[
            "compact_integer"
        ][
            "median_simulation_seconds"
        ]
    )

    enriched: list[
        dict[str, Any]
    ] = []

    for row in rows:
        median = float(
            row[
                "median_simulation_seconds"
            ]
        )

        enriched.append(
            {
                **row,
                "speedup_vs_rolling": (
                    rolling_median
                    / median
                ),
                "runtime_change_vs_rolling_percent": (
                    100.0
                    * (
                        median
                        - rolling_median
                    )
                    / rolling_median
                ),
                "speedup_vs_compact_integer": (
                    compact_median
                    / median
                ),
                "runtime_change_vs_compact_integer_percent": (
                    100.0
                    * (
                        median
                        - compact_median
                    )
                    / compact_median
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
            fieldnames=list(
                rows[0]
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def write_report(
    path: Path,
    summary_rows: list[dict[str, Any]],
) -> None:
    """Write the runtime comparison as Markdown."""

    lines = [
        "# Experiment 4 Runtime Comparison",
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
        "- Execution order cycled through all six implementation permutations.",
        "",
        "## Simulation Runtime",
        "",
        "| Implementation | Median s | Q1 s | Q3 s | IQR s | "
        "Change vs rolling | Speedup vs rolling |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for row in summary_rows:
        change = float(
            row[
                "runtime_change_vs_rolling_percent"
            ]
        )

        lines.append(
            "| "
            f"`{row['implementation']}` | "
            f"{float(row['median_simulation_seconds']):.6f} | "
            f"{float(row['q1_simulation_seconds']):.6f} | "
            f"{float(row['q3_simulation_seconds']):.6f} | "
            f"{float(row['iqr_simulation_seconds']):.6f} | "
            f"{change:+.2f}% | "
            f"{float(row['speedup_vs_rolling']):.3f}× |"
        )

    mixed = next(
        row
        for row in summary_rows
        if row["implementation"]
        == "mixed_precision"
    )

    compact = next(
        row
        for row in summary_rows
        if row["implementation"]
        == "compact_integer"
    )

    lines.extend(
        [
            "",
            "## Direct Variant Comparisons",
            "",
            (
                "- Compact integers changed median simulation runtime by "
                f"{float(compact['runtime_change_vs_rolling_percent']):+.2f}% "
                "relative to rolling history."
            ),
            (
                "- Mixed precision changed median simulation runtime by "
                f"{float(mixed['runtime_change_vs_rolling_percent']):+.2f}% "
                "relative to rolling history."
            ),
            (
                "- Mixed precision changed median simulation runtime by "
                f"{float(mixed['runtime_change_vs_compact_integer_percent']):+.2f}% "
                "relative to compact integers."
            ),
            "",
            "## Interpretation Boundary",
            "",
            "The benchmark measures simulation time after model construction. "
            "Positive percentage changes indicate slower execution; negative "
            "changes indicate faster execution. The result must be interpreted "
            "together with the IQR because dtype conversion and range checks "
            "can introduce overhead even when retained memory is lower.",
            "",
        ]
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def main() -> None:
    """Run all fresh-process runtime measurements."""

    arguments = parse_arguments()

    worker_directory = (
        OUTPUT_ROOT
        / "worker_runs"
    )

    worker_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    results: list[
        dict[str, Any]
    ] = []

    for repetition in range(
        1,
        REPETITIONS + 1,
    ):
        order = execution_order(
            repetition
        )

        print(
            f"\nRuntime repetition {repetition}: "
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

    validate_results(
        results
    )

    raw_rows = [
        flatten_result(
            result
        )
        for result in results
    ]

    summary_rows = add_control_comparisons(
        raw_summary_rows(
            results
        )
    )

    raw_path = (
        OUTPUT_ROOT
        / "raw_runtime_measurements.csv"
    )

    summary_path = (
        OUTPUT_ROOT
        / "runtime_summary.csv"
    )

    report_path = (
        OUTPUT_ROOT
        / "runtime_report.md"
    )

    json_path = (
        OUTPUT_ROOT
        / "runtime_summary.json"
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
        "\nAll deterministic and mixed-precision "
        "output checks passed."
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
