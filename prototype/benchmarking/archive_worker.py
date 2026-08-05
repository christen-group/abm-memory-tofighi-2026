from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from prototype.archival.file_archive import (
    CHECKPOINTED_DELTA,
    COMPRESSED_SNAPSHOT,
    DELTA,
    RAW_SNAPSHOT,
    IncrementalFileArchive,
)
from prototype.archival.snapshot import (
    capture_dynamic_state,
    capture_static_state,
)
from prototype.benchmarking.benchmark import (
    capture_outputs,
    create_model,
)
from prototype.benchmarking.implementations import (
    get_implementation,
)
from prototype.config import SimulationConfig


NO_ARCHIVE = "no_archive"

SUPPORTED_BENCHMARK_STRATEGIES = {
    NO_ARCHIVE,
    RAW_SNAPSHOT,
    COMPRESSED_SNAPSHOT,
    DELTA,
    CHECKPOINTED_DELTA,
}


def parse_arguments() -> argparse.Namespace:
    """Read one archive benchmark case from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark one historical archive strategy "
            "in a fresh Python process."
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


def create_config(
    arguments: argparse.Namespace,
) -> SimulationConfig:
    """Create the requested deterministic simulation configuration."""

    return SimulationConfig(
        n_households=arguments.households,
        n_individuals=arguments.individuals,
        n_firms=arguments.firms,
        n_industries=arguments.industries,
        n_months=arguments.months,
        consumption_window=(
            arguments.consumption_window
        ),
        wage_markup_window=(
            arguments.wage_markup_window
        ),
        reservation_wage_window=(
            arguments.reservation_wage_window
        ),
        unemployment_benefit=(
            arguments.unemployment_benefit
        ),
        random_seed=arguments.seed,
    )


def environment_metadata() -> dict[str, Any]:
    """Describe the software and machine used for the run."""

    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "numpy_version": np.__version__,
        "operating_system": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": psutil.cpu_count(
            logical=True
        ),
        "physical_cpu_count": psutil.cpu_count(
            logical=False
        ),
        "total_memory_bytes": (
            psutil.virtual_memory().total
        ),
    }


def snapshot_digest(
    snapshot: dict[str, np.ndarray],
) -> str:
    """Create a deterministic digest of one reconstructed state."""

    digest = hashlib.sha256()

    for field_name in sorted(snapshot):
        array = np.ascontiguousarray(
            snapshot[field_name]
        )

        digest.update(
            field_name.encode("utf-8")
        )

        digest.update(
            array.dtype.str.encode("ascii")
        )

        digest.update(
            repr(array.shape).encode("ascii")
        )

        digest.update(
            array.tobytes(order="C")
        )

    return digest.hexdigest()


def remove_existing_directory(
    directory: Path,
) -> None:
    """Remove stale temporary archive data."""

    if directory.exists():
        shutil.rmtree(directory)


def main() -> None:
    """Run one fresh-process archive benchmark."""

    arguments = parse_arguments()
    config = create_config(arguments)

    implementation = get_implementation(
        "rolling_history"
    )

    initialization_start = (
        time.perf_counter()
    )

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

    initialization_seconds = (
        time.perf_counter()
        - initialization_start
    )

    archive: (
        IncrementalFileArchive | None
    ) = None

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

    initial_archive_record_seconds = 0.0
    monthly_archive_record_seconds = 0.0
    model_step_seconds = 0.0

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

        initial_record_start = (
            time.perf_counter()
        )

        archive.record(model)

        initial_archive_record_seconds = (
            time.perf_counter()
            - initial_record_start
        )

    simulation_loop_start = (
        time.perf_counter()
    )

    for _ in range(config.n_months):
        model_step_start = (
            time.perf_counter()
        )

        model.step()

        model_step_seconds += (
            time.perf_counter()
            - model_step_start
        )

        if archive is not None:
            record_start = (
                time.perf_counter()
            )

            archive.record(model)

            monthly_archive_record_seconds += (
                time.perf_counter()
                - record_start
            )

    simulation_loop_seconds = (
        time.perf_counter()
        - simulation_loop_start
    )

    archive_record_seconds = (
        initial_archive_record_seconds
        + monthly_archive_record_seconds
    )

    end_to_end_seconds = (
        initial_archive_record_seconds
        + simulation_loop_seconds
    )

    outputs = capture_outputs(model)

    final_expected_digest = (
        snapshot_digest(
            capture_dynamic_state(model)
        )
    )

    static_expected_digest = (
        snapshot_digest(
            capture_static_state(model)
        )
    )

    raw_dynamic_bytes = 0
    stored_dynamic_bytes = 0
    static_payload_bytes = 0
    total_payload_bytes = 0
    total_directory_bytes = 0
    buffered_dynamic_bytes = 0

    full_reconstruction_seconds: (
        float | None
    ) = None

    single_month_reconstruction_seconds: (
        float | None
    ) = None

    single_month_access_target: (
        int | None
    ) = None

    reconstructed_month_count = 0
    final_reconstruction_exact = True
    static_reconstruction_exact = True

    if archive is not None:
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

        single_month_access_target = max(
            0,
            config.n_months - 1,
        )

        single_start = (
            time.perf_counter()
        )

        reopened.reconstruct(
            single_month_access_target
        )

        single_month_reconstruction_seconds = (
            time.perf_counter()
            - single_start
        )

        final_reconstructed_snapshot: (
            dict[str, np.ndarray] | None
        ) = None

        full_start = time.perf_counter()

        for (
            reconstructed_month,
            reconstructed_snapshot,
        ) in reopened.iter_reconstructed():
            reconstructed_month_count += 1

            if (
                reconstructed_month
                == config.n_months
            ):
                final_reconstructed_snapshot = (
                    reconstructed_snapshot
                )

        full_reconstruction_seconds = (
            time.perf_counter()
            - full_start
        )

        if final_reconstructed_snapshot is None:
            raise RuntimeError(
                "The final archived month was not "
                "reconstructed."
            )

        final_reconstruction_exact = (
            snapshot_digest(
                final_reconstructed_snapshot
            )
            == final_expected_digest
        )

        static_reconstruction_exact = (
            snapshot_digest(
                reopened.reconstruct_static()
            )
            == static_expected_digest
        )

    archive_record_count = (
        config.n_months + 1
        if archive is not None
        else 0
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
        "initialization_seconds": (
            initialization_seconds
        ),
        "model_step_seconds": (
            model_step_seconds
        ),
        "simulation_loop_seconds": (
            simulation_loop_seconds
        ),
        "end_to_end_seconds": (
            end_to_end_seconds
        ),
        "seconds_per_month": (
            simulation_loop_seconds
            / config.n_months
            if config.n_months > 0
            else 0.0
        ),
        "initial_archive_record_seconds": (
            initial_archive_record_seconds
        ),
        "monthly_archive_record_seconds": (
            monthly_archive_record_seconds
        ),
        "archive_record_seconds": (
            archive_record_seconds
        ),
        "archive_record_count": (
            archive_record_count
        ),
        "archive_seconds_per_record": (
            archive_record_seconds
            / archive_record_count
            if archive_record_count > 0
            else 0.0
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
        "dynamic_compression_ratio": (
            raw_dynamic_bytes
            / stored_dynamic_bytes
            if stored_dynamic_bytes > 0
            else None
        ),
        "full_reconstruction_seconds": (
            full_reconstruction_seconds
        ),
        "single_month_reconstruction_seconds": (
            single_month_reconstruction_seconds
        ),
        "single_month_access_target": (
            single_month_access_target
        ),
        "reconstructed_month_count": (
            reconstructed_month_count
        ),
        "final_reconstruction_exact": (
            final_reconstruction_exact
        ),
        "static_reconstruction_exact": (
            static_reconstruction_exact
        ),
        "final_state_digest": (
            final_expected_digest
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