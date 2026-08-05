from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from prototype.archival.file_archive import (
    CHECKPOINTED_DELTA,
    COMPRESSED_SNAPSHOT,
    DELTA,
    RAW_SNAPSHOT,
)
from prototype.benchmarking.archive_worker import (
    NO_ARCHIVE,
)


SUPPORTED_STRATEGIES = {
    NO_ARCHIVE,
    RAW_SNAPSHOT,
    COMPRESSED_SNAPSHOT,
    DELTA,
    CHECKPOINTED_DELTA,
}


def parse_arguments() -> argparse.Namespace:
    """Read repeated archive-benchmark settings."""

    parser = argparse.ArgumentParser(
        description=(
            "Run archive strategies repeatedly in "
            "fresh Python processes."
        )
    )

    parser.add_argument(
        "--scenario",
        required=True,
    )

    parser.add_argument(
        "--strategies",
        nargs="+",
        required=True,
        choices=sorted(SUPPORTED_STRATEGIES),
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
        "--compression-level",
        type=int,
        default=6,
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    arguments = parser.parse_args()

    if arguments.repetitions < 1:
        parser.error(
            "Repetitions must be at least 1."
        )

    if len(set(arguments.strategies)) != len(
        arguments.strategies
    ):
        parser.error(
            "Archive strategies must be unique."
        )

    return arguments


def rotated_order(
    strategies: list[str],
    repetition: int,
) -> list[str]:
    """Rotate execution order between repetitions."""

    shift = (
        (repetition - 1)
        % len(strategies)
    )

    return (
        strategies[shift:]
        + strategies[:shift]
    )


def run_worker(
    arguments: argparse.Namespace,
    strategy: str,
    repetition: int,
    output_path: Path,
    archive_root: Path,
) -> None:
    """Run one strategy in a fresh Python process."""

    command = [
        sys.executable,
        "-m",
        "prototype.benchmarking.archive_worker",
        "--strategy",
        strategy,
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
        "--compression-level",
        str(arguments.compression_level),
        "--checkpoint-interval",
        str(arguments.checkpoint_interval),
        "--repetition",
        str(repetition),
        "--archive-root",
        str(archive_root),
        "--output",
        str(output_path),
    ]

    subprocess.run(
        command,
        check=True,
    )


def read_result(
    path: Path,
) -> dict[str, Any]:
    """Read one worker result."""

    with path.open(
        "r",
        encoding="utf-8",
    ) as input_file:
        return json.load(input_file)

def read_reusable_result(
    path: Path,
    arguments: argparse.Namespace,
    strategy: str,
    repetition: int,
) -> dict[str, Any] | None:
    """Return a valid existing worker result when available."""

    if not path.exists():
        return None

    try:
        result = read_result(
            path
        )

        expected_values = {
            "strategy": strategy,
            "scenario": arguments.scenario,
            "repetition": repetition,
            "households": arguments.households,
            "individuals": arguments.individuals,
            "firms": arguments.firms,
            "industries": arguments.industries,
            "months": arguments.months,
            "random_seed": arguments.seed,
            "compression_level": (
                arguments.compression_level
            ),
            "checkpoint_interval": (
                arguments.checkpoint_interval
            ),
        }

        for field, expected_value in (
            expected_values.items()
        ):
            if result.get(field) != expected_value:
                raise ValueError(
                    "Existing worker result does not "
                    "match the requested benchmark."
                )

    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ):
        path.unlink(
            missing_ok=True
        )

        return None

    return result

def validate_results(
    results: list[dict[str, Any]],
    strategies: list[str],
    repetitions: int,
    months: int,
) -> None:
    """Validate correctness and deterministic archive sizes."""

    expected_result_count = (
        len(strategies)
        * repetitions
    )

    if len(results) != expected_result_count:
        raise RuntimeError(
            "Unexpected number of worker results. "
            f"Expected {expected_result_count}, "
            f"received {len(results)}."
        )

    grouped_by_repetition: dict[
        int,
        dict[str, dict[str, Any]],
    ] = {}

    for result in results:
        repetition = int(
            result["repetition"]
        )

        strategy = str(
            result["strategy"]
        )

        grouped_by_repetition.setdefault(
            repetition,
            {},
        )[strategy] = result

    reference_digest: str | None = None
    reference_outputs: tuple[
        float,
        float,
        float,
    ] | None = None

    archived_size_reference: dict[
        str,
        tuple[
            int,
            int,
            int,
            int,
        ],
    ] = {}

    for repetition in range(
        1,
        repetitions + 1,
    ):
        repetition_results = (
            grouped_by_repetition.get(
                repetition,
                {},
            )
        )

        if set(repetition_results) != set(
            strategies
        ):
            raise RuntimeError(
                "Missing strategies for repetition "
                f"{repetition}. Found: "
                f"{sorted(repetition_results)}."
            )

        repetition_raw_bytes: int | None = None
        repetition_static_bytes: int | None = None

        for strategy in strategies:
            result = repetition_results[
                strategy
            ]

            digest = str(
                result["final_state_digest"]
            )

            outputs = (
                float(
                    result[
                        "final_total_consumption"
                    ]
                ),
                float(
                    result[
                        "final_total_capital_stock"
                    ]
                ),
                float(
                    result[
                        "final_average_reservation_wage"
                    ]
                ),
            )

            if reference_digest is None:
                reference_digest = digest
                reference_outputs = outputs

            if digest != reference_digest:
                raise RuntimeError(
                    "Final model-state digest differs "
                    f"for {strategy}, repetition "
                    f"{repetition}."
                )

            if outputs != reference_outputs:
                raise RuntimeError(
                    "Final aggregate outputs differ "
                    f"for {strategy}, repetition "
                    f"{repetition}."
                )

            if strategy == NO_ARCHIVE:
                zero_fields = (
                    "archive_record_count",
                    "raw_dynamic_bytes",
                    "stored_dynamic_bytes",
                    "static_payload_bytes",
                    "total_payload_bytes",
                    "total_directory_bytes",
                    "buffered_dynamic_bytes",
                )

                for field in zero_fields:
                    if int(result[field]) != 0:
                        raise RuntimeError(
                            "No-archive result contains "
                            f"non-zero '{field}'."
                        )

                if int(
                    result[
                        "reconstructed_month_count"
                    ]
                ) != 0:
                    raise RuntimeError(
                        "No-archive result unexpectedly "
                        "reconstructed months."
                    )

                continue

            if not bool(
                result[
                    "final_reconstruction_exact"
                ]
            ):
                raise RuntimeError(
                    "Dynamic reconstruction failed "
                    f"for {strategy}, repetition "
                    f"{repetition}."
                )

            if not bool(
                result[
                    "static_reconstruction_exact"
                ]
            ):
                raise RuntimeError(
                    "Static reconstruction failed "
                    f"for {strategy}, repetition "
                    f"{repetition}."
                )

            expected_records = months + 1

            if int(
                result[
                    "archive_record_count"
                ]
            ) != expected_records:
                raise RuntimeError(
                    "Unexpected archive record count "
                    f"for {strategy}."
                )

            if int(
                result[
                    "reconstructed_month_count"
                ]
            ) != expected_records:
                raise RuntimeError(
                    "Unexpected reconstructed month "
                    f"count for {strategy}."
                )

            raw_bytes = int(
                result["raw_dynamic_bytes"]
            )

            static_bytes = int(
                result["static_payload_bytes"]
            )

            if repetition_raw_bytes is None:
                repetition_raw_bytes = (
                    raw_bytes
                )
                repetition_static_bytes = (
                    static_bytes
                )
            else:
                if raw_bytes != repetition_raw_bytes:
                    raise RuntimeError(
                        "Raw represented trajectory "
                        "size differs between archive "
                        "strategies."
                    )

                if (
                    static_bytes
                    != repetition_static_bytes
                ):
                    raise RuntimeError(
                        "Static archive size differs "
                        "between strategies."
                    )

            size_signature = (
                raw_bytes,
                int(
                    result[
                        "stored_dynamic_bytes"
                    ]
                ),
                static_bytes,
                int(
                    result[
                        "total_directory_bytes"
                    ]
                ),
            )

            previous_signature = (
                archived_size_reference.get(
                    strategy
                )
            )

            if previous_signature is None:
                archived_size_reference[
                    strategy
                ] = size_signature
            elif (
                size_signature
                != previous_signature
            ):
                raise RuntimeError(
                    "Deterministic archive sizes differ "
                    "between repetitions for strategy "
                    f"'{strategy}'."
                )

            buffered_bytes = int(
                result[
                    "buffered_dynamic_bytes"
                ]
            )

            if strategy in {
                RAW_SNAPSHOT,
                COMPRESSED_SNAPSHOT,
            }:
                if buffered_bytes != 0:
                    raise RuntimeError(
                        f"{strategy} unexpectedly "
                        "retained a previous snapshot."
                    )
            elif buffered_bytes > raw_bytes:
                raise RuntimeError(
                    f"{strategy} buffered more than "
                    "one raw trajectory payload."
                )

            if (
                strategy == RAW_SNAPSHOT
                and int(
                    result[
                        "stored_dynamic_bytes"
                    ]
                )
                != raw_bytes
            ):
                raise RuntimeError(
                    "Raw snapshot archive did not "
                    "store the raw trajectory size."
                )


def median(
    values: list[float],
) -> float:
    """Return the median of numeric values."""

    return float(
        statistics.median(values)
    )


def interquartile_range(
    values: list[float],
) -> float:
    """Return the 75th minus 25th percentile."""

    if len(values) == 1:
        return 0.0

    return float(
        np.percentile(values, 75)
        - np.percentile(values, 25)
    )


def optional_values(
    rows: list[dict[str, Any]],
    field: str,
) -> list[float]:
    """Extract non-null numeric values."""

    return [
        float(row[field])
        for row in rows
        if row[field] is not None
    ]


def optional_median(
    values: list[float],
) -> float | None:
    """Return a median or None for unavailable metrics."""

    if not values:
        return None

    return median(values)


def optional_iqr(
    values: list[float],
) -> float | None:
    """Return an IQR or None for unavailable metrics."""

    if not values:
        return None

    return interquartile_range(
        values
    )


def create_summary_rows(
    results: list[dict[str, Any]],
    strategies: list[str],
    repetitions: int,
) -> list[dict[str, Any]]:
    """Create one statistical summary per strategy."""

    summary_rows: list[
        dict[str, Any]
    ] = []

    for strategy in strategies:
        rows = [
            result
            for result in results
            if result["strategy"] == strategy
        ]

        initialization = optional_values(
            rows,
            "initialization_seconds",
        )

        model_step = optional_values(
            rows,
            "model_step_seconds",
        )

        simulation_loop = optional_values(
            rows,
            "simulation_loop_seconds",
        )

        end_to_end = optional_values(
            rows,
            "end_to_end_seconds",
        )

        archive_record = optional_values(
            rows,
            "archive_record_seconds",
        )

        full_reconstruction = optional_values(
            rows,
            "full_reconstruction_seconds",
        )

        single_reconstruction = optional_values(
            rows,
            "single_month_reconstruction_seconds",
        )

        first = rows[0]

        compression_ratio = (
            optional_values(
                rows,
                "dynamic_compression_ratio",
            )
        )

        summary_rows.append(
            {
                "strategy": strategy,
                "repetitions": repetitions,
                "median_initialization_seconds": (
                    median(initialization)
                ),
                "iqr_initialization_seconds": (
                    interquartile_range(
                        initialization
                    )
                ),
                "median_model_step_seconds": (
                    median(model_step)
                ),
                "iqr_model_step_seconds": (
                    interquartile_range(
                        model_step
                    )
                ),
                "median_simulation_loop_seconds": (
                    median(simulation_loop)
                ),
                "iqr_simulation_loop_seconds": (
                    interquartile_range(
                        simulation_loop
                    )
                ),
                "median_end_to_end_seconds": (
                    median(end_to_end)
                ),
                "iqr_end_to_end_seconds": (
                    interquartile_range(
                        end_to_end
                    )
                ),
                "median_archive_record_seconds": (
                    median(archive_record)
                ),
                "iqr_archive_record_seconds": (
                    interquartile_range(
                        archive_record
                    )
                ),
                "median_archive_seconds_per_record": (
                    median(
                        optional_values(
                            rows,
                            (
                                "archive_seconds_"
                                "per_record"
                            ),
                        )
                    )
                ),
                "raw_dynamic_bytes": int(
                    first["raw_dynamic_bytes"]
                ),
                "stored_dynamic_bytes": int(
                    first[
                        "stored_dynamic_bytes"
                    ]
                ),
                "static_payload_bytes": int(
                    first[
                        "static_payload_bytes"
                    ]
                ),
                "total_payload_bytes": int(
                    first[
                        "total_payload_bytes"
                    ]
                ),
                "total_directory_bytes": int(
                    first[
                        "total_directory_bytes"
                    ]
                ),
                "buffered_dynamic_bytes": int(
                    first[
                        "buffered_dynamic_bytes"
                    ]
                ),
                "median_dynamic_compression_ratio": (
                    optional_median(
                        compression_ratio
                    )
                ),
                "median_full_reconstruction_seconds": (
                    optional_median(
                        full_reconstruction
                    )
                ),
                "iqr_full_reconstruction_seconds": (
                    optional_iqr(
                        full_reconstruction
                    )
                ),
                (
                    "median_single_month_"
                    "reconstruction_seconds"
                ): optional_median(
                    single_reconstruction
                ),
                (
                    "iqr_single_month_"
                    "reconstruction_seconds"
                ): optional_iqr(
                    single_reconstruction
                ),
                "final_state_digest": (
                    first["final_state_digest"]
                ),
                "final_total_consumption": float(
                    first[
                        "final_total_consumption"
                    ]
                ),
                "final_total_capital_stock": float(
                    first[
                        "final_total_capital_stock"
                    ]
                ),
                (
                    "final_average_"
                    "reservation_wage"
                ): float(
                    first[
                        "final_average_"
                        "reservation_wage"
                    ]
                ),
            }
        )

    return summary_rows


def flatten_result(
    result: dict[str, Any],
) -> dict[str, Any]:
    """Convert nested environment metadata to CSV text."""

    flattened = dict(result)

    flattened["environment"] = json.dumps(
        flattened["environment"],
        sort_keys=True,
    )

    return flattened


def write_csv(
    rows: list[dict[str, Any]],
    path: Path,
) -> None:
    """Write dictionaries to a CSV file."""

    if not rows:
        raise ValueError(
            "Cannot write an empty CSV file."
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
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def print_summary(
    rows: list[dict[str, Any]],
) -> None:
    """Print central benchmark results."""

    print("\nArchive benchmark summary")

    for row in rows:
        strategy = row["strategy"]

        print(f"\n{strategy}:")

        print(
            "  Median end-to-end:",
            (
                f"{row['median_end_to_end_seconds']:.6f} s"
            ),
        )

        print(
            "  Median archive time:",
            (
                f"{row['median_archive_record_seconds']:.6f} s"
            ),
        )

        print(
            "  Stored dynamic bytes:",
            row["stored_dynamic_bytes"],
        )

        ratio = row[
            "median_dynamic_compression_ratio"
        ]

        if ratio is not None:
            print(
                "  Compression ratio:",
                f"{ratio:.3f}x",
            )

        reconstruction = row[
            "median_full_reconstruction_seconds"
        ]

        if reconstruction is not None:
            print(
                "  Full reconstruction:",
                f"{reconstruction:.6f} s",
            )


def main() -> None:
    """Run, validate, summarise, and save all repetitions."""

    arguments = parse_arguments()

    output_directory = (
        arguments.output_dir.resolve()
    )

    worker_results_directory = (
        output_directory
        / "worker_results"
    )

    archive_root = (
        output_directory
        / "temporary_archives"
    )

    worker_results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    archive_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    strategies = list(
        arguments.strategies
    )

    results: list[
        dict[str, Any]
    ] = []

    for repetition in range(
        1,
        arguments.repetitions + 1,
    ):
        order = rotated_order(
            strategies=strategies,
            repetition=repetition,
        )

        print(
            f"\nRepetition {repetition}/"
            f"{arguments.repetitions}: "
            f"{', '.join(order)}"
        )

        for strategy in order:
            output_path = (
                worker_results_directory
                / (
                    f"repetition_{repetition:02d}_"
                    f"{strategy}.json"
                )
            )

            existing_result = (
                read_reusable_result(
                    path=output_path,
                    arguments=arguments,
                    strategy=strategy,
                    repetition=repetition,
                )
            )

            if existing_result is not None:
                print(
                    "  Reusing completed result:",
                    (
                        f"repetition {repetition}, "
                        f"{strategy}"
                    ),
                )

                results.append(
                    existing_result
                )

                continue

            run_worker(
                arguments=arguments,
                strategy=strategy,
                repetition=repetition,
                output_path=output_path,
                archive_root=archive_root,
            )

            results.append(
                read_result(
                    output_path
                )
            )

    validate_results(
        results=results,
        strategies=strategies,
        repetitions=arguments.repetitions,
        months=arguments.months,
    )

    summary_rows = create_summary_rows(
        results=results,
        strategies=strategies,
        repetitions=arguments.repetitions,
    )

    raw_rows = [
        flatten_result(result)
        for result in sorted(
            results,
            key=lambda item: (
                int(item["repetition"]),
                strategies.index(
                    item["strategy"]
                ),
            ),
        )
    ]

    write_csv(
        rows=raw_rows,
        path=(
            output_directory
            / "raw_measurements.csv"
        ),
    )

    write_csv(
        rows=summary_rows,
        path=(
            output_directory
            / "summary.csv"
        ),
    )

    print_summary(
        summary_rows
    )

    print(
        "\nRaw measurements:",
        (
            output_directory
            / "raw_measurements.csv"
        ).resolve(),
    )

    print(
        "Summary:",
        (
            output_directory
            / "summary.csv"
        ).resolve(),
    )


if __name__ == "__main__":
    main()