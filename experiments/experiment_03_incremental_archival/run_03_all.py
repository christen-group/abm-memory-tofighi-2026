from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_DIRECTORY = (
    PROJECT_ROOT
    / "experiments"
    / "experiment_03_incremental_archival"
)

STEPS = (
    (
        "Runtime and storage benchmark",
        "run_03_runtime.py",
    ),
    (
        "Memory benchmark",
        "run_03_memory.py",
    ),
    (
        "Checkpoint-interval benchmark",
        "run_03_checkpoint_sweep.py",
    ),
    (
        "Final analysis",
        "run_03_analyse.py",
    ),
)


def run_step(
    title: str,
    script_name: str,
) -> None:
    """Run one Experiment 3 stage."""

    script_path = (
        EXPERIMENT_DIRECTORY
        / script_name
    )

    if not script_path.exists():
        raise FileNotFoundError(
            "Experiment 3 script was not found:\n"
            f"{script_path}"
        )

    print(
        f"\n{'=' * 70}\n"
        f"{title}\n"
        f"Script: {script_name}\n"
        f"{'=' * 70}"
    )

    subprocess.run(
        [
            sys.executable,
            str(script_path),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def main() -> None:
    """Run the complete Experiment 3 workflow."""

    print(
        "\nStarting complete Experiment 3 workflow."
    )

    for title, script_name in STEPS:
        run_step(
            title=title,
            script_name=script_name,
        )

    print(
        f"\n{'=' * 70}\n"
        "Experiment 3 workflow completed successfully.\n"
        f"{'=' * 70}"
    )


if __name__ == "__main__":
    main()