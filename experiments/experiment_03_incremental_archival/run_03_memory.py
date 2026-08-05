from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "experiment_03_incremental_archival"
    / "memory_240_months"
)

STRATEGIES = (
    "no_archive",
    "raw_snapshot",
    "compressed_snapshot",
    "delta",
    "checkpointed_delta",
)

REPETITIONS = 10
MONTHS = 240
COMPRESSION_LEVEL = 6
CHECKPOINT_INTERVAL = 12


def main() -> None:
    """Run the final Experiment 3 memory benchmark."""

    command = [
        sys.executable,
        "-m",
        (
            "prototype.benchmarking."
            "repeated_archive_memory_runner"
        ),
        "--scenario",
        "memory_240_months",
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
        str(CHECKPOINT_INTERVAL),
        "--output-dir",
        str(OUTPUT_DIRECTORY),
    ]

    print(
        f"\n{'=' * 70}\n"
        "Running Experiment 3 memory benchmark\n"
        f"Duration: {MONTHS} months\n"
        f"Repetitions: {REPETITIONS}\n"
        f"{'=' * 70}"
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    print(
        "\nExperiment 3 memory summary:",
        (
            OUTPUT_DIRECTORY
            / "summary.csv"
        ).resolve(),
    )


if __name__ == "__main__":
    main()
