import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from prototype.benchmarking.benchmark import (
    run_performance_measurement,
)
from prototype.benchmarking.implementations import (
    get_implementation,
)
from prototype.config import SimulationConfig


def parse_arguments() -> argparse.Namespace:
    """Read benchmark-case settings from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Run one performance measurement "
            "in a fresh Python process."
        )
    )

    parser.add_argument(
        "--implementation",
        required=True,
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
        "--repetition",
        type=int,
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
    """Construct the selected simulation configuration."""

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


def main() -> None:
    """Run one performance measurement and save it as JSON."""

    arguments = parse_arguments()
    config = create_config(arguments)

    implementation = get_implementation(
        arguments.implementation
    )

    measurement = run_performance_measurement(
        config=config,
        household_class=(
            implementation.household_class
        ),
        firm_class=implementation.firm_class,
        individual_class=(
            implementation.individual_class
        ),
    )

    outputs = measurement.outputs

    result = {
        "implementation": implementation.name,
        "scenario": arguments.scenario,
        "repetition": arguments.repetition,
        "households": config.n_households,
        "individuals": config.n_individuals,
        "firms": config.n_firms,
        "industries": config.n_industries,
        "months": config.n_months,
        "random_seed": config.random_seed,
        "initialization_seconds": (
            measurement.initialization_seconds
        ),
        "simulation_seconds": (
            measurement.simulation_seconds
        ),
        "seconds_per_month": (
            measurement.simulation_seconds
            / config.n_months
            if config.n_months > 0
            else 0.0
        ),
        "cpu_seconds": measurement.cpu_seconds,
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


if __name__ == "__main__":
    main()