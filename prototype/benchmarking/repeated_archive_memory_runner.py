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
    """Read repeated archive-memory benchmark settings."""

    parser = argparse.ArgumentParser(
        description=(
            "Measure archive strategies repeatedly "
            "in fresh Python processes."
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
    """Run one memory measurement in a fresh process."""

    command = [
        sys.executable,
        "-m",
        (
            "prototype.benchmarking."
            "archive_memory_worker"
        ),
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
    """Return a matching completed worker result when available."""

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
    """Validate correctness and deterministic memory inputs."""

    expected_count = (
        len(strategies)
        * repetitions
    )

    if len(results) != expected_count:
        raise RuntimeError(
            "Unexpected number of memory results. "
            f"Expected {expected_count}, "
            f"received {len(results)}."
        )

    reference_digest: str | None = None

    reference_outputs: tuple[
        float,
        float,
        float,
    ] | None = None

    strategy_size_signatures: dict[
        str,
        tuple[int, int, int, int],
    ] = {}

    reference_retained_memory: (
        float | None
    ) = None

    for result in results:
        strategy = str(
            result["strategy"]
        )

        repetition = int(
            result["repetition"]
        )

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
                "Final model outputs differ "
                f"for {strategy}, repetition "
                f"{repetition}."
            )

        retained_memory = float(
            result[
                "retained_array_memory_mb"
            ]
        )

        if reference_retained_memory is None:
            reference_retained_memory = (
                retained_memory
            )

        elif (
            retained_memory
            != reference_retained_memory
        ):
            raise RuntimeError(
                "Retained rolling-history memory "
                "differs between archive strategies."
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

        if int(
            result["archive_record_count"]
        ) != months + 1:
            raise RuntimeError(
                "Unexpected archive record count "
                f"for {strategy}."
            )

        size_signature = (
            int(
                result["raw_dynamic_bytes"]
            ),
            int(
                result["stored_dynamic_bytes"]
            ),
            int(
                result["static_payload_bytes"]
            ),
            int(
                result["total_directory_bytes"]
            ),
        )

        previous_signature = (
            strategy_size_signatures.get(
                strategy
            )
        )

        if previous_signature is None:
            strategy_size_signatures[
                strategy
            ] = size_signature

        elif (
            size_signature
            != previous_signature
        ):
            raise RuntimeError(
                "Archive size differs between "
                f"repetitions for '{strategy}'."
            )

        buffered_fraction = float(
            result[
                "buffered_snapshot_fraction"
            ]
        )

        if strategy in {
            RAW_SNAPSHOT,
            COMPRESSED_SNAPSHOT,
        }:
            if buffered_fraction != 0.0:
                raise RuntimeError(
                    f"{strategy} unexpectedly "
                    "buffered a previous snapshot."
                )

        elif not np.isclose(
            buffered_fraction,
            1.0,
        ):
            raise RuntimeError(
                f"{strategy} did not buffer exactly "
                "one raw snapshot."
            )


def median(
    values: list[float],
) -> float:
    """Return the median."""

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


def numeric_values(
    rows: list[dict[str, Any]],
    field: str,
) -> list[float]:
    """Extract one numeric field."""

    return [
        float(row[field])
        for row in rows
    ]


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

        peak_increase = numeric_values(
            rows,
            "peak_memory_increase_mb",
        )

        final_increase = numeric_values(
            rows,
            "final_memory_increase_mb",
        )

        retained_arrays = numeric_values(
            rows,
            "retained_array_memory_mb",
        )

        first = rows[0]

        summary_rows.append(
            {
                "strategy": strategy,
                "repetitions": repetitions,
                (
                    "median_peak_memory_"
                    "increase_mb"
                ): median(
                    peak_increase
                ),
                (
                    "iqr_peak_memory_"
                    "increase_mb"
                ): interquartile_range(
                    peak_increase
                ),
                (
                    "median_final_memory_"
                    "increase_mb"
                ): median(
                    final_increase
                ),
                (
                    "iqr_final_memory_"
                    "increase_mb"
                ): interquartile_range(
                    final_increase
                ),
                (
                    "median_retained_array_"
                    "memory_mb"
                ): median(
                    retained_arrays
                ),
                (
                    "iqr_retained_array_"
                    "memory_mb"
                ): interquartile_range(
                    retained_arrays
                ),
                "archive_record_count": int(
                    first[
                        "archive_record_count"
                    ]
                ),
                "raw_dynamic_bytes": int(
                    first[
                        "raw_dynamic_bytes"
                    ]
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
                (
                    "buffered_dynamic_"
                    "memory_mb"
                ): float(
                    first[
                        "buffered_dynamic_"
                        "memory_mb"
                    ]
                ),
                "raw_bytes_per_snapshot": float(
                    first[
                        "raw_bytes_per_snapshot"
                    ]
                ),
                (
                    "buffered_snapshot_"
                    "fraction"
                ): float(
                    first[
                        "buffered_snapshot_"
                        "fraction"
                    ]
                ),
                "final_state_digest": (
                    first[
                        "final_state_digest"
                    ]
                ),
                "final_total_consumption": float(
                    first[
                        "final_total_consumption"
                    ]
                ),
                (
                    "final_total_capital_"
                    "stock"
                ): float(
                    first[
                        "final_total_capital_"
                        "stock"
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
    """Convert environment metadata to CSV text."""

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
    """Write dictionaries to CSV."""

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
    """Print central memory results."""

    print(
        "\nArchive memory benchmark summary"
    )

    for row in rows:
        print(
            f"\n{row['strategy']}:"
        )

        print(
            "  Median peak increase:",
            (
                f"{row['median_peak_memory_increase_mb']:.3f} MiB"
            ),
        )

        print(
            "  Median final increase:",
            (
                f"{row['median_final_memory_increase_mb']:.3f} MiB"
            ),
        )

        print(
            "  Retained rolling arrays:",
            (
                f"{row['median_retained_array_memory_mb']:.3f} MiB"
            ),
        )

        print(
            "  Buffered dynamic state:",
            (
                f"{row['buffered_dynamic_memory_mb']:.3f} MiB"
            ),
        )


def main() -> None:
    """Run, validate, summarise, and save measurements."""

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