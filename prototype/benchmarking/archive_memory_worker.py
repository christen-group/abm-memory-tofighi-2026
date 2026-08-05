from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from pathlib import Path

import psutil

from prototype.archival.file_archive import (
    IncrementalFileArchive,
)
from prototype.archival.snapshot import (
    capture_dynamic_state,
    capture_static_state,
)
from prototype.benchmarking.archive_worker import (
    NO_ARCHIVE,
    SUPPORTED_BENCHMARK_STRATEGIES,
    create_config,
    environment_metadata,
    snapshot_digest,
)
from prototype.benchmarking.benchmark import (
    PeakMemoryMonitor,
    capture_outputs,
    create_model,
)
from prototype.benchmarking.implementations import (
    get_implementation,
)
from prototype.benchmarking.monitoring import (
    BYTES_PER_MEBIBYTE,
    retained_array_bytes,
)


def parse_arguments() -> argparse.Namespace:
    """Read one archive memory-benchmark case."""

    parser = argparse.ArgumentParser(
        description=(
            "Measure the memory usage of one "
            "incremental archive strategy in a "
            "fresh Python process."
        )
    )

    parser.add_argument(
        "--strategy",
        required=True,
        choices=sorted(
            SUPPORTED_BENCHMARK_STRATEGIES
        ),
    )

    parser.add_argument(
        "--scenario",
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
        "--repetition",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--archive-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return parser.parse_args()


def remove_existing_directory(
    directory: Path,
) -> None:
    """Remove stale archive data from an earlier run."""

    if directory.exists():
        shutil.rmtree(directory)


def main() -> None:
    """Run one fresh-process archive memory measurement."""

    arguments = parse_arguments()
    config = create_config(arguments)

    implementation = get_implementation(
        "rolling_history"
    )

    archive_directory = (
        arguments.archive_root
        / (
            f"{arguments.scenario}_"
            f"{arguments.strategy}_"
            f"repetition_{arguments.repetition}"
        )
    )

    remove_existing_directory(
        archive_directory
    )

    gc.collect()

    process = psutil.Process(
        os.getpid()
    )

    baseline_rss = (
        process.memory_info().rss
    )

    peak_monitor = PeakMemoryMonitor(
        process=process,
        interval_seconds=0.001,
    )

    archive: (
        IncrementalFileArchive | None
    ) = None

    peak_monitor.start()

    try:
        model = create_model(
            config=config,
            household_class=(
                implementation.household_class
            ),
            firm_class=(
                implementation.firm_class
            ),
            individual_class=(
                implementation.individual_class
            ),
        )

        if arguments.strategy != NO_ARCHIVE:
            archive = IncrementalFileArchive(
                directory=archive_directory,
                strategy=arguments.strategy,
                compression_level=(
                    arguments.compression_level
                ),
                checkpoint_interval=(
                    arguments.checkpoint_interval
                ),
            )

            archive.record(model)

        for _ in range(
            config.n_months
        ):
            model.step()

            if archive is not None:
                archive.record(model)

    finally:
        peak_monitor.stop()

    final_rss = (
        process.memory_info().rss
    )

    retained_bytes = retained_array_bytes(
        model.households.ts,
        model.firms.ts,
        model.individuals.ts,
    )

    outputs = capture_outputs(
        model
    )

    expected_dynamic_digest = (
        snapshot_digest(
            capture_dynamic_state(model)
        )
    )

    expected_static_digest = (
        snapshot_digest(
            capture_static_state(model)
        )
    )

    archive_record_count = 0
    raw_dynamic_bytes = 0
    stored_dynamic_bytes = 0
    static_payload_bytes = 0
    total_payload_bytes = 0
    total_directory_bytes = 0
    buffered_dynamic_bytes = 0

    final_reconstruction_exact = True
    static_reconstruction_exact = True

    if archive is not None:
        archive_record_count = (
            config.n_months + 1
        )

        raw_dynamic_bytes = (
            archive.raw_dynamic_bytes
        )

        stored_dynamic_bytes = (
            archive.stored_dynamic_bytes
        )

        static_payload_bytes = (
            archive.static_payload_bytes
        )

        total_payload_bytes = (
            archive.total_payload_bytes
        )

        total_directory_bytes = (
            archive.total_directory_bytes
        )

        buffered_dynamic_bytes = (
            archive.buffered_dynamic_bytes
        )

        reopened = (
            IncrementalFileArchive.open(
                archive_directory
            )
        )

        reconstructed_final = (
            reopened.reconstruct(
                config.n_months
            )
        )

        reconstructed_static = (
            reopened.reconstruct_static()
        )

        final_reconstruction_exact = (
            snapshot_digest(
                reconstructed_final
            )
            == expected_dynamic_digest
        )

        static_reconstruction_exact = (
            snapshot_digest(
                reconstructed_static
            )
            == expected_static_digest
        )

    raw_bytes_per_snapshot = (
        raw_dynamic_bytes
        / archive_record_count
        if archive_record_count > 0
        else 0.0
    )

    buffered_snapshot_fraction = (
        buffered_dynamic_bytes
        / raw_bytes_per_snapshot
        if raw_bytes_per_snapshot > 0
        else 0.0
    )

    result = {
        "strategy": arguments.strategy,
        "scenario": arguments.scenario,
        "repetition": arguments.repetition,
        "households": config.n_households,
        "individuals": config.n_individuals,
        "firms": config.n_firms,
        "industries": config.n_industries,
        "months": config.n_months,
        "random_seed": config.random_seed,
        "compression_level": (
            arguments.compression_level
        ),
        "checkpoint_interval": (
            arguments.checkpoint_interval
        ),
        "baseline_process_memory_bytes": (
            baseline_rss
        ),
        "peak_process_memory_bytes": (
            peak_monitor.peak_rss
        ),
        "final_process_memory_bytes": (
            final_rss
        ),
        "peak_memory_increase_mb": (
            max(
                0,
                peak_monitor.peak_rss
                - baseline_rss,
            )
            / BYTES_PER_MEBIBYTE
        ),
        "final_memory_increase_mb": (
            max(
                0,
                final_rss
                - baseline_rss,
            )
            / BYTES_PER_MEBIBYTE
        ),
        "retained_array_memory_mb": (
            retained_bytes
            / BYTES_PER_MEBIBYTE
        ),
        "archive_record_count": (
            archive_record_count
        ),
        "raw_dynamic_bytes": (
            raw_dynamic_bytes
        ),
        "stored_dynamic_bytes": (
            stored_dynamic_bytes
        ),
        "static_payload_bytes": (
            static_payload_bytes
        ),
        "total_payload_bytes": (
            total_payload_bytes
        ),
        "total_directory_bytes": (
            total_directory_bytes
        ),
        "buffered_dynamic_bytes": (
            buffered_dynamic_bytes
        ),
        "buffered_dynamic_memory_mb": (
            buffered_dynamic_bytes
            / BYTES_PER_MEBIBYTE
        ),
        "raw_bytes_per_snapshot": (
            raw_bytes_per_snapshot
        ),
        "buffered_snapshot_fraction": (
            buffered_snapshot_fraction
        ),
        "final_reconstruction_exact": (
            final_reconstruction_exact
        ),
        "static_reconstruction_exact": (
            static_reconstruction_exact
        ),
        "final_state_digest": (
            expected_dynamic_digest
        ),
        "final_total_consumption": float(
            outputs.household_consumption.sum()
        ),
        "final_total_capital_stock": float(
            outputs.firm_capital_stock.sum()
        ),
        "final_average_reservation_wage": float(
            outputs.individual_reservation_wage.mean()
        ),
        "environment": environment_metadata(),
    }

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with arguments.output.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            result,
            output_file,
            indent=2,
        )

    remove_existing_directory(
        archive_directory
    )


if __name__ == "__main__":
    main()