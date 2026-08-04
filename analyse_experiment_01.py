import csv
from dataclasses import asdict
from pathlib import Path

from prototype.benchmarking.data_movement import (
    CapitalHistoryMovementEstimate,
    estimate_capital_history_movement,
)
from prototype.config import SimulationConfig


DURATIONS = (
    12,
    24,
    60,
    120,
    240,
)

OUTPUT_PATH = (
    Path("results")
    / "development"
    / "experiment_01_selective_history"
    / "data_materialisation_summary.csv"
)


def create_config(
    months: int,
) -> SimulationConfig:
    """Create the same controlled configuration as Experiment 1."""

    return SimulationConfig(
        n_households=2_000,
        n_individuals=4_000,
        n_firms=500,
        n_industries=10,
        n_months=months,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        unemployment_benefit=1_200.0,
        random_seed=42,
    )


def print_estimate(
    estimate: CapitalHistoryMovementEstimate,
) -> None:
    """Print the central logical data-movement results."""

    print(
        f"\n{estimate.months} months:"
    )

    print(
        "  Baseline history cube materialised:",
        f"{estimate.baseline_materialised_mib_total:.2f} MiB",
    )

    print(
        "  Historical data logically required:",
        f"{estimate.selective_required_mib_total:.2f} MiB",
    )

    print(
        "  Avoided temporary materialisation:",
        f"{estimate.avoided_materialisation_mib_total:.2f} MiB",
    )

    print(
        "  Materialisation amplification:",
        f"{estimate.materialisation_amplification:.2f}x",
    )


def save_estimates(
    estimates: list[
        CapitalHistoryMovementEstimate
    ],
) -> None:
    """Save all estimates as CSV."""

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = [
        asdict(estimate)
        for estimate in estimates
    ]

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Calculate Experiment 1 logical data movement."""

    estimates: list[
        CapitalHistoryMovementEstimate
    ] = []

    for months in DURATIONS:
        estimate = (
            estimate_capital_history_movement(
                create_config(months)
            )
        )

        estimates.append(estimate)
        print_estimate(estimate)

    save_estimates(estimates)

    print(
        "\nSaved data-materialisation estimates to:",
        OUTPUT_PATH.resolve(),
    )


if __name__ == "__main__":
    main()