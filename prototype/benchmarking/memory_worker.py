import argparse
import gc
import json
import os
from pathlib import Path

import psutil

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
from prototype.benchmarking.worker import (
    create_config,
    environment_metadata,
)
from prototype.simulation import Simulation


def parse_arguments() -> argparse.Namespace:
    """Read one memory-measurement case from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Measure one implementation's memory usage "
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


def main() -> None:
    """Run one fresh-process memory measurement."""

    arguments = parse_arguments()
    config = create_config(arguments)

    implementation = get_implementation(
        arguments.implementation
    )

    gc.collect()

    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss

    # A short sampling interval helps detect temporary
    # NumPy allocations. It remains a sampled measurement.
    peak_monitor = PeakMemoryMonitor(
        process=process,
        interval_seconds=0.001,
    )

    peak_monitor.start()

    try:
        model = create_model(
            config=config,
            household_class=(
                implementation.household_class
            ),
            firm_class=implementation.firm_class,
            individual_class=(
                implementation.individual_class
            ),
        )

        simulation = Simulation(model)

        # No monthly callback is used. The monitor runs
        # independently in a background thread.
        simulation.run()

    finally:
        peak_monitor.stop()

    final_rss = process.memory_info().rss

    retained_bytes = retained_array_bytes(
        model.households.ts,
        model.firms.ts,
        model.individuals.ts,
    )

    outputs = capture_outputs(model)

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
                final_rss - baseline_rss,
            )
            / BYTES_PER_MEBIBYTE
        ),
        "retained_array_memory_mb": (
            retained_bytes
            / BYTES_PER_MEBIBYTE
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


if __name__ == "__main__":
    main()