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
    / "experiment_03_incremental_archival"
    / "checkpoint_interval_sweep"
)

CHECKPOINT_INTERVALS = (
    3,
    6,
    12,
    24,
    60,
)

REPETITIONS = 10
MONTHS = 240
COMPRESSION_LEVEL = 6
BYTES_PER_MEBIBYTE = 1024**2


def run_case(
    strategy: str,
    case_name: str,
    checkpoint_interval: int,
) -> Path:
    """Run one repeated checkpoint benchmark case."""

    output_directory = (
        OUTPUT_ROOT
        / case_name
    )

    summary_path = (
        output_directory
        / "summary.csv"
    )

    if summary_path.exists():
        print(
            f"\nReusing completed case: "
            f"{case_name}"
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
        case_name,
        "--strategies",
        strategy,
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
        str(MONTHS),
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
        str(checkpoint_interval),
        "--output-dir",
        str(output_directory),
    ]

    print(
        f"\n{'=' * 70}\n"
        f"Running checkpoint case: {case_name}\n"
        f"Strategy: {strategy}\n"
        f"Checkpoint interval: "
        f"{checkpoint_interval}\n"
        f"{'=' * 70}"
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    return summary_path


def read_single_summary(
    summary_path: Path,
) -> dict[str, str]:
    """Read the single strategy row from a summary."""

    with summary_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as input_file:
        rows = list(
            csv.DictReader(
                input_file
            )
        )

    if len(rows) != 1:
        raise RuntimeError(
            "Expected exactly one strategy "
            f"summary in {summary_path}, "
            f"found {len(rows)}."
        )

    return rows[0]


def percentage_change(
    reference_value: float,
    variant_value: float,
) -> float:
    """Calculate signed percentage change."""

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


def create_result_row(
    case_name: str,
    strategy: str,
    checkpoint_interval: int | None,
    summary: dict[str, str],
    delta_summary: dict[str, str],
) -> dict[str, Any]:
    """Create one combined checkpoint comparison row."""

    stored_dynamic_bytes = int(
        summary[
            "stored_dynamic_bytes"
        ]
    )

    delta_stored_dynamic_bytes = int(
        delta_summary[
            "stored_dynamic_bytes"
        ]
    )

    single_month_seconds = float(
        summary[
            (
                "median_single_month_"
                "reconstruction_seconds"
            )
        ]
    )

    delta_single_month_seconds = float(
        delta_summary[
            (
                "median_single_month_"
                "reconstruction_seconds"
            )
        ]
    )

    full_reconstruction_seconds = float(
        summary[
            (
                "median_full_"
                "reconstruction_seconds"
            )
        ]
    )

    delta_full_reconstruction_seconds = float(
        delta_summary[
            (
                "median_full_"
                "reconstruction_seconds"
            )
        ]
    )

    return {
        "case": case_name,
        "strategy": strategy,
        "checkpoint_interval_months": (
            checkpoint_interval
        ),
        "months": MONTHS,
        "repetitions": REPETITIONS,
        "compression_level": (
            COMPRESSION_LEVEL
        ),
        "median_end_to_end_seconds": float(
            summary[
                "median_end_to_end_seconds"
            ]
        ),
        "iqr_end_to_end_seconds": float(
            summary[
                "iqr_end_to_end_seconds"
            ]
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
        (
            "storage_change_vs_delta_"
            "percent"
        ): percentage_change(
            reference_value=(
                delta_stored_dynamic_bytes
            ),
            variant_value=(
                stored_dynamic_bytes
            ),
        ),
        "total_directory_bytes": int(
            summary[
                "total_directory_bytes"
            ]
        ),
        "dynamic_compression_ratio": float(
            summary[
                (
                    "median_dynamic_"
                    "compression_ratio"
                )
            ]
        ),
        (
            "median_full_"
            "reconstruction_seconds"
        ): full_reconstruction_seconds,
        (
            "full_reconstruction_change_"
            "vs_delta_percent"
        ): percentage_change(
            reference_value=(
                delta_full_reconstruction_seconds
            ),
            variant_value=(
                full_reconstruction_seconds
            ),
        ),
        (
            "median_single_month_"
            "reconstruction_seconds"
        ): single_month_seconds,
        (
            "single_month_speedup_"
            "vs_delta"
        ): (
            delta_single_month_seconds
            / single_month_seconds
            if single_month_seconds > 0.0
            else 0.0
        ),
        "final_state_digest": (
            summary[
                "final_state_digest"
            ]
        ),
    }


def save_rows(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save the combined checkpoint comparison."""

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


def print_result(
    row: dict[str, Any],
) -> None:
    """Print one central checkpoint result."""

    interval = row[
        "checkpoint_interval_months"
    ]

    label = (
        "No checkpoints"
        if interval is None
        else f"Every {interval} months"
    )

    print(
        f"\n{label}:"
    )

    print(
        "  Stored dynamic history:",
        f"{row['stored_dynamic_mib']:.3f} MiB",
    )

    print(
        "  Storage change vs delta:",
        (
            f"{row['storage_change_vs_delta_percent']:.3f}%"
        ),
    )

    print(
        "  Median archive time:",
        (
            f"{row['median_archive_record_seconds']:.6f} s"
        ),
    )

    print(
        "  Full reconstruction:",
        (
            f"{row['median_full_reconstruction_seconds']:.6f} s"
        ),
    )

    print(
        "  Single-month access:",
        (
            f"{row['median_single_month_reconstruction_seconds']:.6f} s"
        ),
    )

    print(
        "  Single-month speedup vs delta:",
        (
            f"{row['single_month_speedup_vs_delta']:.3f}x"
        ),
    )


def main() -> None:
    """Run and combine the checkpoint-interval measurements."""

    delta_summary_path = run_case(
        strategy="delta",
        case_name=(
            "delta_control_240_months"
        ),
        checkpoint_interval=12,
    )

    delta_summary = read_single_summary(
        delta_summary_path
    )

    rows: list[
        dict[str, Any]
    ] = []

    delta_row = create_result_row(
        case_name=(
            "delta_control_240_months"
        ),
        strategy="delta",
        checkpoint_interval=None,
        summary=delta_summary,
        delta_summary=delta_summary,
    )

    rows.append(
        delta_row
    )

    print_result(
        delta_row
    )

    for checkpoint_interval in (
        CHECKPOINT_INTERVALS
    ):
        case_name = (
            "checkpointed_delta_"
            f"{checkpoint_interval:03d}_months"
        )

        summary_path = run_case(
            strategy="checkpointed_delta",
            case_name=case_name,
            checkpoint_interval=(
                checkpoint_interval
            ),
        )

        summary = read_single_summary(
            summary_path
        )

        row = create_result_row(
            case_name=case_name,
            strategy=(
                "checkpointed_delta"
            ),
            checkpoint_interval=(
                checkpoint_interval
            ),
            summary=summary,
            delta_summary=delta_summary,
        )

        rows.append(
            row
        )

        print_result(
            row
        )

    digests = {
        row["final_state_digest"]
        for row in rows
    }

    if len(digests) != 1:
        raise RuntimeError(
            "Checkpoint cases produced "
            "different final model states."
        )

    combined_path = (
        OUTPUT_ROOT
        / "checkpoint_interval_summary.csv"
    )

    save_rows(
        rows=rows,
        output_path=combined_path,
    )

    print(
        "\nCombined checkpoint comparison:",
        combined_path.resolve(),
    )


if __name__ == "__main__":
    main()