from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_MODULE = (
    "experiments."
    "experiment_04_compact_representation"
)

STEPS = (
    (
        "Dtype and value-range audit",
        f"{EXPERIMENT_MODULE}.run_04_audit",
        False,
    ),
    (
        "Trajectory validation",
        f"{EXPERIMENT_MODULE}.run_04_trajectory",
        False,
    ),
    (
        "Retained-memory comparison",
        f"{EXPERIMENT_MODULE}.run_04_retained_memory",
        False,
    ),
    (
        "Runtime benchmark",
        f"{EXPERIMENT_MODULE}.run_04_runtime",
        True,
    ),
    (
        "Process-memory benchmark",
        f"{EXPERIMENT_MODULE}.run_04_process_memory",
        True,
    ),
    (
        "Consolidated analysis",
        f"{EXPERIMENT_MODULE}.run_04_analyse",
        False,
    ),
)


def parse_arguments() -> argparse.Namespace:
    """Read optional execution controls."""

    parser = argparse.ArgumentParser(
        description=(
            "Run the complete Experiment 4 workflow in the "
            "required order."
        )
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Force fresh runtime and process-memory worker "
            "measurements instead of reusing matching results."
        ),
    )

    return parser.parse_args()


def run_step(
    title: str,
    module_name: str,
    supports_force: bool,
    force: bool,
) -> None:
    """Run one Experiment 4 module and stop on failure."""

    command = [
        sys.executable,
        "-m",
        module_name,
    ]

    if force and supports_force:
        command.append(
            "--force"
        )

    print()
    print(
        "=" * 72
    )
    print(
        title
    )
    print(
        "=" * 72
    )
    print(
        "Command:",
        " ".join(command),
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    """Execute the complete Experiment 4 pipeline."""

    arguments = parse_arguments()

    print(
        "Starting Experiment 4 complete workflow."
    )
    print(
        f"Project root: {PROJECT_ROOT}"
    )
    print(
        "Runtime and process-memory worker reuse: "
        + (
            "disabled"
            if arguments.force
            else "enabled"
        )
    )

    for (
        title,
        module_name,
        supports_force,
    ) in STEPS:
        if module_name.endswith("run_04_analyse"):
            # The measurement steps write to results/development/...; the analysis
            # reads results/experiment_04_compact_representation/.
            import shutil
            shutil.copytree(
                PROJECT_ROOT / "results" / "development" / "experiment_04_compact_representation",
                PROJECT_ROOT / "results" / "experiment_04_compact_representation",
                dirs_exist_ok=True,
            )
        run_step(
            title=title,
            module_name=module_name,
            supports_force=supports_force,
            force=arguments.force,
        )

    print()
    print(
        "=" * 72
    )
    print(
        "Experiment 4 workflow completed successfully."
    )
    print(
        "=" * 72
    )
    print(
        "Development results:"
    )
    print(
        PROJECT_ROOT
        / "results"
        / "development"
        / "experiment_04_compact_representation"
    )
    print(
        "Documentation:"
    )
    print(
        PROJECT_ROOT
        / "thesis"
        / "documentation"
        / "experiment_04_compact_representation.md"
    )


if __name__ == "__main__":
    main()
