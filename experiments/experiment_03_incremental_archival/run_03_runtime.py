from __future__ import annotations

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
    / "experiment_03_incremental_archival"
    / "repeated_duration_sweep"
)

DURATIONS = (
    12,
    24,
    60,
    120,
    240,
)

STRATEGIES = (
    "no_archive",
    "raw_snapshot",
    "compressed_snapshot",
    "delta",
    "checkpointed_delta",
)

REPETITIONS = 10
COMPRESSION_LEVEL = 6
CHECKPOINT_INTERVAL = 12
BYTES_PER_MEBIBYTE = 1024**2


def run_duration_case(
    months: int,
) -> Path:
    """Run every archive strategy repeatedly for one duration."""

    scenario_name = (
        f"duration_{months}_months"
    )

    output_directory = (
        OUTPUT_ROOT
        / scenario_name
    )

    summary_path = (
        output_directory
        / "summary.csv"
    )

    if summary_path.exists():
        print(
            f"\n{'=' * 70}\n"
            f"Reusing completed Experiment 3 benchmark: "
            f"{months} months\n"
            f"{'=' * 70}"
        )

        return summary_path

    command = [
        sys.executable,
        "-m",
        (
            "prototype.benchmarking."
            "repeated_archive_runner"
        ),
        "--scenario",
        scenario_name,
        "--strategies",
        *STRATEGIES,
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
        "--compression-level",
        str(COMPRESSION_LEVEL),
        "--checkpoint-interval",
        str(CHECKPOINT_INTERVAL),
        "--output-dir",
        str(output_directory),
    ]

    print(
        f"\n{'=' * 70}\n"
        f"Running Experiment 3 archive benchmark: "
        f"{months} months\n"
        f"{'=' * 70}"
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    return summary_path


def read_summary(
    summary_path: Path,
) -> dict[str, dict[str, str]]:
    """Read the summary row for every archive strategy."""

    with summary_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as input_file:
        reader = csv.DictReader(
            input_file
        )

        return {
            row["strategy"]: row
            for row in reader
        }


def optional_float(
    value: str | None,
) -> float | None:
    """Convert a CSV value to float when available."""

    if value is None:
        return None

    stripped = value.strip()

    if not stripped:
        return None

    return float(stripped)


def percentage_increase(
    reference_value: float,
    variant_value: float,
) -> float:
    """Calculate percentage increase relative to a control."""

    if reference_value == 0.0:
        return 0.0

    return (
        (
            variant_value
            - reference_value
        )
        / reference_value
        * 100.0
    )


def percentage_reduction(
    reference_value: float,
    variant_value: float,
) -> float:
    """Calculate percentage reduction relative to a reference."""

    if reference_value == 0.0:
        return 0.0

    return (
        (
            reference_value
            - variant_value
        )
        / reference_value
        * 100.0
    )


def create_comparison_rows(
    months: int,
    summaries: dict[
        str,
        dict[str, str],
    ],
) -> list[dict[str, Any]]:
    """Create one combined result row per strategy."""

    control = summaries[
        "no_archive"
    ]

    raw_snapshot = summaries[
        "raw_snapshot"
    ]

    control_end_to_end = float(
        control[
            "median_end_to_end_seconds"
        ]
    )

    raw_snapshot_stored_bytes = int(
        raw_snapshot[
            "stored_dynamic_bytes"
        ]
    )

    comparison_rows: list[
        dict[str, Any]
    ] = []

    for strategy in STRATEGIES:
        summary = summaries[
            strategy
        ]

        median_end_to_end = float(
            summary[
                "median_end_to_end_seconds"
            ]
        )

        stored_dynamic_bytes = int(
            summary[
                "stored_dynamic_bytes"
            ]
        )

        if strategy == "no_archive":
            archive_overhead_seconds = 0.0
            archive_overhead_percent = 0.0
            reduction_vs_raw_percent = None
        else:
            archive_overhead_seconds = (
                median_end_to_end
                - control_end_to_end
            )

            archive_overhead_percent = (
                percentage_increase(
                    reference_value=(
                        control_end_to_end
                    ),
                    variant_value=(
                        median_end_to_end
                    ),
                )
            )

            reduction_vs_raw_percent = (
                percentage_reduction(
                    reference_value=(
                        raw_snapshot_stored_bytes
                    ),
                    variant_value=(
                        stored_dynamic_bytes
                    ),
                )
            )

        comparison_rows.append(
            {
                "months": months,
                "strategy": strategy,
                "repetitions": REPETITIONS,
                "compression_level": (
                    COMPRESSION_LEVEL
                ),
                "checkpoint_interval": (
                    CHECKPOINT_INTERVAL
                ),
                "median_model_step_seconds": float(
                    summary[
                        "median_model_step_seconds"
                    ]
                ),
                "iqr_model_step_seconds": float(
                    summary[
                        "iqr_model_step_seconds"
                    ]
                ),
                (
                    "median_simulation_loop_"
                    "seconds"
                ): float(
                    summary[
                        "median_simulation_loop_"
                        "seconds"
                    ]
                ),
                (
                    "iqr_simulation_loop_"
                    "seconds"
                ): float(
                    summary[
                        "iqr_simulation_loop_"
                        "seconds"
                    ]
                ),
                "median_end_to_end_seconds": (
                    median_end_to_end
                ),
                "iqr_end_to_end_seconds": float(
                    summary[
                        "iqr_end_to_end_seconds"
                    ]
                ),
                "archive_overhead_seconds": (
                    archive_overhead_seconds
                ),
                "archive_overhead_percent": (
                    archive_overhead_percent
                ),
                (
                    "median_archive_record_"
                    "seconds"
                ): float(
                    summary[
                        "median_archive_record_"
                        "seconds"
                    ]
                ),
                (
                    "iqr_archive_record_"
                    "seconds"
                ): float(
                    summary[
                        "iqr_archive_record_"
                        "seconds"
                    ]
                ),
                (
                    "median_archive_seconds_"
                    "per_record"
                ): float(
                    summary[
                        "median_archive_seconds_"
                        "per_record"
                    ]
                ),
                "raw_dynamic_bytes": int(
                    summary[
                        "raw_dynamic_bytes"
                    ]
                ),
                "stored_dynamic_bytes": (
                    stored_dynamic_bytes
                ),
                "stored_dynamic_mib": (
                    stored_dynamic_bytes
                    / BYTES_PER_MEBIBYTE
                ),
                "static_payload_bytes": int(
                    summary[
                        "static_payload_bytes"
                    ]
                ),
                "total_payload_bytes": int(
                    summary[
                        "total_payload_bytes"
                    ]
                ),
                "total_directory_bytes": int(
                    summary[
                        "total_directory_bytes"
                    ]
                ),
                "total_directory_mib": (
                    int(
                        summary[
                            "total_directory_bytes"
                        ]
                    )
                    / BYTES_PER_MEBIBYTE
                ),
                "buffered_dynamic_bytes": int(
                    summary[
                        "buffered_dynamic_bytes"
                    ]
                ),
                (
                    "dynamic_compression_"
                    "ratio"
                ): optional_float(
                    summary[
                        "median_dynamic_"
                        "compression_ratio"
                    ]
                ),
                (
                    "stored_reduction_vs_"
                    "raw_percent"
                ): reduction_vs_raw_percent,
                (
                    "median_full_"
                    "reconstruction_seconds"
                ): optional_float(
                    summary[
                        "median_full_"
                        "reconstruction_seconds"
                    ]
                ),
                (
                    "iqr_full_"
                    "reconstruction_seconds"
                ): optional_float(
                    summary[
                        "iqr_full_"
                        "reconstruction_seconds"
                    ]
                ),
                (
                    "median_single_month_"
                    "reconstruction_seconds"
                ): optional_float(
                    summary[
                        "median_single_month_"
                        "reconstruction_seconds"
                    ]
                ),
                (
                    "iqr_single_month_"
                    "reconstruction_seconds"
                ): optional_float(
                    summary[
                        "iqr_single_month_"
                        "reconstruction_seconds"
                    ]
                ),
                "final_state_digest": (
                    summary[
                        "final_state_digest"
                    ]
                ),
                "final_total_consumption": float(
                    summary[
                        "final_total_consumption"
                    ]
                ),
                (
                    "final_total_capital_"
                    "stock"
                ): float(
                    summary[
                        "final_total_capital_"
                        "stock"
                    ]
                ),
                (
                    "final_average_"
                    "reservation_wage"
                ): float(
                    summary[
                        "final_average_"
                        "reservation_wage"
                    ]
                ),
            }
        )

    return comparison_rows


def save_comparisons(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save the combined duration and strategy results."""

    if not rows:
        raise ValueError(
            "Cannot save an empty comparison."
        )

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
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def print_duration_comparison(
    months: int,
    rows: list[dict[str, Any]],
) -> None:
    """Print the central results for one duration."""

    print(
        f"\n{months} months:"
    )

    for row in rows:
        strategy = row[
            "strategy"
        ]

        print(
            f"\n  {strategy}:"
        )

        print(
            "    Median end-to-end:",
            (
                f"{row['median_end_to_end_seconds']:.6f} s"
            ),
        )

        if strategy == "no_archive":
            continue

        print(
            "    Archive overhead:",
            (
                f"{row['archive_overhead_seconds']:.6f} s "
                f"({row['archive_overhead_percent']:.2f}%)"
            ),
        )

        print(
            "    Stored dynamic data:",
            (
                f"{row['stored_dynamic_mib']:.3f} MiB"
            ),
        )

        print(
            "    Reduction versus raw:",
            (
                f"{row['stored_reduction_vs_raw_percent']:.2f}%"
            ),
        )

        compression_ratio = row[
            "dynamic_compression_ratio"
        ]

        if compression_ratio is not None:
            print(
                "    Compression ratio:",
                f"{compression_ratio:.3f}x",
            )

        full_reconstruction = row[
            "median_full_reconstruction_seconds"
        ]

        single_reconstruction = row[
            (
                "median_single_month_"
                "reconstruction_seconds"
            )
        ]

        if full_reconstruction is not None:
            print(
                "    Full reconstruction:",
                f"{full_reconstruction:.6f} s",
            )

        if single_reconstruction is not None:
            print(
                "    Single-month access:",
                f"{single_reconstruction:.6f} s",
            )


def main() -> None:
    """Run and combine the repeated duration measurements."""

    comparison_rows: list[
        dict[str, Any]
    ] = []

    for months in DURATIONS:
        summary_path = (
            run_duration_case(
                months
            )
        )

        summaries = read_summary(
            summary_path
        )

        duration_rows = (
            create_comparison_rows(
                months=months,
                summaries=summaries,
            )
        )

        comparison_rows.extend(
            duration_rows
        )

        print_duration_comparison(
            months=months,
            rows=duration_rows,
        )

    combined_summary_path = (
        OUTPUT_ROOT
        / "duration_strategy_summary.csv"
    )

    save_comparisons(
        rows=comparison_rows,
        output_path=combined_summary_path,
    )

    print(
        "\nCombined Experiment 3 comparison:",
        combined_summary_path.resolve(),
    )


if __name__ == "__main__":
    main()