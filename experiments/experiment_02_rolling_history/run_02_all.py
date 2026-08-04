"""Run all or selected stages of Experiment 2.

Examples
--------
Run the complete Experiment 2 workflow:

    python -m experiments.experiment_02_rolling_history.run_02_all

Generate figures again without rerunning measurements:

    python -m experiments.experiment_02_rolling_history.run_02_all \
        --steps analysis

Run only tests and analysis:

    python -m experiments.experiment_02_rolling_history.run_02_all \
        --steps tests analysis
"""

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

AVAILABLE_STEPS = (
    "tests",
    "runtime",
    "memory",
    "analysis",
)


def run_command(
    description: str,
    command: list[str],
) -> None:
    """Run one workflow stage and stop if it fails."""

    print(
        f"\n{'=' * 70}\n"
        f"{description}\n"
        f"{'=' * 70}"
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )


def run_tests() -> None:
    """Run the automated test suite."""

    run_command(
        description="Running automated tests",
        command=[
            sys.executable,
            "-m",
            "pytest",
            "-q",
        ],
    )


def run_runtime_experiment() -> None:
    """Run the repeated Experiment 2 runtime measurements."""

    run_command(
        description=(
            "Running Experiment 2 runtime measurements"
        ),
        command=[
            sys.executable,
            "-m",
            (
                "experiments."
                "experiment_02_rolling_history."
                "run_02_runtime"
            ),
        ],
    )


def run_memory_experiment() -> None:
    """Run the repeated Experiment 2 memory measurements."""

    run_command(
        description=(
            "Running Experiment 2 memory measurements"
        ),
        command=[
            sys.executable,
            "-m",
            (
                "experiments."
                "experiment_02_rolling_history."
                "run_02_memory"
            ),
        ],
    )


def run_analysis() -> None:
    """Calculate Experiment 2 metrics and generate figures."""

    run_command(
        description="Analysing Experiment 2 results",
        command=[
            sys.executable,
            "-m",
            (
                "experiments."
                "experiment_02_rolling_history."
                "run_02_analyse"
            ),
        ],
    )


def parse_arguments() -> argparse.Namespace:
    """Read the selected workflow stages."""

    parser = argparse.ArgumentParser(
        description=(
            "Run all or selected stages of "
            "Experiment 2."
        )
    )

    parser.add_argument(
        "--steps",
        nargs="+",
        choices=AVAILABLE_STEPS,
        default=list(AVAILABLE_STEPS),
        help=(
            "Stages to run. By default, tests, "
            "runtime, memory, and analysis are run."
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Run the selected stages in the correct order."""

    arguments = parse_arguments()
    selected_steps = set(arguments.steps)

    workflow: tuple[
        tuple[str, Callable[[], None]],
        ...,
    ] = (
        ("tests", run_tests),
        ("runtime", run_runtime_experiment),
        ("memory", run_memory_experiment),
        ("analysis", run_analysis),
    )

    for step_name, step_function in workflow:
        if step_name in selected_steps:
            step_function()

    print(
        "\nExperiment 2 workflow completed successfully."
    )


if __name__ == "__main__":
    main()