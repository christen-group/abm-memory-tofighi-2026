import csv
import gc
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import psutil

from prototype.agents.firms import Firms
from prototype.agents.households import Households
from prototype.agents.individuals import Individuals
from prototype.benchmarking.monitoring import (
    BYTES_PER_MEBIBYTE,
    MemoryTracePoint,
    MemoryTraceRecorder,
    retained_array_bytes,
)
from prototype.config import SimulationConfig
from prototype.model import MiniModel
from prototype.simulation import Simulation


@dataclass(frozen=True)
class BenchmarkResult:
    """Summary measurements for one benchmark case."""

    implementation: str
    scenario: str

    households: int
    individuals: int
    firms: int
    industries: int
    months: int

    initialization_seconds: float
    simulation_seconds: float
    seconds_per_month: float
    cpu_seconds: float

    peak_memory_increase_mb: float
    retained_array_memory_mb: float

    final_total_consumption: float
    final_total_capital_stock: float
    final_average_reservation_wage: float


@dataclass(frozen=True)
class ModelOutputs:
    """Complete outputs used to compare separate runs."""

    household_consumption: np.ndarray
    firm_capital_stock: np.ndarray
    firm_wage_markup: np.ndarray
    individual_employee_income: np.ndarray
    individual_reservation_wage: np.ndarray


@dataclass(frozen=True)
class PerformanceMeasurement:
    """Runtime measurements from an unmonitored run."""

    initialization_seconds: float
    simulation_seconds: float
    cpu_seconds: float
    outputs: ModelOutputs


@dataclass(frozen=True)
class MemoryMeasurement:
    """Memory measurements from a separately traced run."""

    peak_memory_increase_mb: float
    retained_array_memory_mb: float
    trace_points: list[MemoryTracePoint]
    outputs: ModelOutputs


class PeakMemoryMonitor:
    """Sample process memory in a background thread."""

    def __init__(
        self,
        process: psutil.Process,
        interval_seconds: float = 0.005,
    ) -> None:
        self.process = process
        self.interval_seconds = interval_seconds

        self.peak_rss = (
            self.process.memory_info().rss
        )

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start sampling process memory."""

        self._thread = threading.Thread(
            target=self._sample_memory,
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:
        """Stop sampling and wait for the thread."""

        self._stop_event.set()

        if self._thread is not None:
            self._thread.join()

        # Take one final measurement in case the last
        # allocation occurred between sampling intervals.
        current_rss = self.process.memory_info().rss

        self.peak_rss = max(
            self.peak_rss,
            current_rss,
        )

    def _sample_memory(self) -> None:
        """Repeatedly sample resident process memory."""

        while not self._stop_event.wait(
            self.interval_seconds
        ):
            current_rss = (
                self.process.memory_info().rss
            )

            self.peak_rss = max(
                self.peak_rss,
                current_rss,
            )


def capture_outputs(
    model: MiniModel,
) -> ModelOutputs:
    """Copy complete final model outputs."""

    return ModelOutputs(
        household_consumption=(
            model.households.ts.current(
                "consumption"
            ).copy()
        ),
        firm_capital_stock=(
            model.firms.ts.current(
                "capital_stock"
            ).copy()
        ),
        firm_wage_markup=(
            model.firms.ts.current(
                "wage_markup"
            ).copy()
        ),
        individual_employee_income=(
            model.individuals.ts.current(
                "employee_income"
            ).copy()
        ),
        individual_reservation_wage=(
            model.individuals.ts.current(
                "reservation_wage"
            ).copy()
        ),
    )


def assert_outputs_equal(
    first: ModelOutputs,
    second: ModelOutputs,
) -> None:
    """Verify that two benchmark runs are equivalent."""

    np.testing.assert_allclose(
        first.household_consumption,
        second.household_consumption,
    )

    np.testing.assert_allclose(
        first.firm_capital_stock,
        second.firm_capital_stock,
    )

    np.testing.assert_allclose(
        first.firm_wage_markup,
        second.firm_wage_markup,
    )

    np.testing.assert_allclose(
        first.individual_employee_income,
        second.individual_employee_income,
    )

    np.testing.assert_allclose(
        first.individual_reservation_wage,
        second.individual_reservation_wage,
    )


def create_model(
    config: SimulationConfig,
    household_class: type[Households],
    firm_class: type[Firms],
    individual_class: type[Individuals],
) -> MiniModel:
    """Create one selected model implementation."""

    return MiniModel(
        config=config,
        household_class=household_class,
        firm_class=firm_class,
        individual_class=individual_class,
    )


def run_performance_measurement(
    config: SimulationConfig,
    household_class: type[Households],
    firm_class: type[Firms],
    individual_class: type[Individuals],
) -> PerformanceMeasurement:
    """Measure runtime without memory tracing."""

    gc.collect()

    process = psutil.Process(os.getpid())

    initialization_start = time.perf_counter()

    model = create_model(
        config=config,
        household_class=household_class,
        firm_class=firm_class,
        individual_class=individual_class,
    )

    simulation = Simulation(model)

    initialization_seconds = (
        time.perf_counter()
        - initialization_start
    )

    cpu_before = process.cpu_times()
    simulation_start = time.perf_counter()

    # No callback is passed here. Only the model
    # execution is included in simulation_seconds.
    simulation.run()

    simulation_seconds = (
        time.perf_counter()
        - simulation_start
    )

    cpu_after = process.cpu_times()

    cpu_seconds = (
        cpu_after.user
        - cpu_before.user
        + cpu_after.system
        - cpu_before.system
    )

    return PerformanceMeasurement(
        initialization_seconds=(
            initialization_seconds
        ),
        simulation_seconds=simulation_seconds,
        cpu_seconds=cpu_seconds,
        outputs=capture_outputs(model),
    )


def run_memory_measurement(
    config: SimulationConfig,
    scenario_name: str,
    implementation: str,
    household_class: type[Households],
    firm_class: type[Firms],
    individual_class: type[Individuals],
) -> MemoryMeasurement:
    """Trace memory in a separate simulation run."""

    gc.collect()

    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss

    peak_monitor = PeakMemoryMonitor(process)
    peak_monitor.start()

    try:
        model = create_model(
            config=config,
            household_class=household_class,
            firm_class=firm_class,
            individual_class=individual_class,
        )

        simulation = Simulation(model)

        memory_recorder = MemoryTraceRecorder(
            scenario=scenario_name,
            implementation=implementation,
            baseline_rss=baseline_rss,
        )

        # Record the state immediately after model
        # initialisation as simulation month zero.
        memory_recorder.record(model)

        # Callback overhead occurs only in this separate
        # memory run and is not used as runtime evidence.
        simulation.run(
            on_month_end=memory_recorder.record
        )

    finally:
        peak_monitor.stop()

    retained_bytes = retained_array_bytes(
        model.households.ts,
        model.firms.ts,
        model.individuals.ts,
    )

    peak_memory_increase_mb = (
        max(
            0,
            peak_monitor.peak_rss
            - baseline_rss,
        )
        / BYTES_PER_MEBIBYTE
    )

    return MemoryMeasurement(
        peak_memory_increase_mb=(
            peak_memory_increase_mb
        ),
        retained_array_memory_mb=(
            retained_bytes
            / BYTES_PER_MEBIBYTE
        ),
        trace_points=memory_recorder.points,
        outputs=capture_outputs(model),
    )


def run_benchmark(
    config: SimulationConfig,
    scenario_name: str,
    implementation: str = "baseline",
    household_class: type[Households] = Households,
    firm_class: type[Firms] = Firms,
    individual_class: type[Individuals] = Individuals,
) -> tuple[
    BenchmarkResult,
    list[MemoryTracePoint],
]:
    """Run separate memory and performance measurements."""

    # The memory run is separate because its callbacks
    # and history traversal would distort runtime.
    memory_measurement = run_memory_measurement(
        config=config,
        scenario_name=scenario_name,
        implementation=implementation,
        household_class=household_class,
        firm_class=firm_class,
        individual_class=individual_class,
    )

    performance_measurement = (
        run_performance_measurement(
            config=config,
            household_class=household_class,
            firm_class=firm_class,
            individual_class=individual_class,
        )
    )

    # Both independent runs must reach the same result.
    assert_outputs_equal(
        memory_measurement.outputs,
        performance_measurement.outputs,
    )

    if config.n_months > 0:
        seconds_per_month = (
            performance_measurement.simulation_seconds
            / config.n_months
        )
    else:
        seconds_per_month = 0.0

    outputs = performance_measurement.outputs

    result = BenchmarkResult(
        implementation=implementation,
        scenario=scenario_name,
        households=config.n_households,
        individuals=config.n_individuals,
        firms=config.n_firms,
        industries=config.n_industries,
        months=config.n_months,
        initialization_seconds=(
            performance_measurement
            .initialization_seconds
        ),
        simulation_seconds=(
            performance_measurement
            .simulation_seconds
        ),
        seconds_per_month=seconds_per_month,
        cpu_seconds=(
            performance_measurement.cpu_seconds
        ),
        peak_memory_increase_mb=(
            memory_measurement
            .peak_memory_increase_mb
        ),
        retained_array_memory_mb=(
            memory_measurement
            .retained_array_memory_mb
        ),
        final_total_consumption=float(
            outputs.household_consumption.sum()
        ),
        final_total_capital_stock=float(
            outputs.firm_capital_stock.sum()
        ),
        final_average_reservation_wage=float(
            outputs
            .individual_reservation_wage
            .mean()
        ),
    )

    return (
        result,
        memory_measurement.trace_points,
    )


def save_summary_results(
    results: list[BenchmarkResult],
    output_path: Path,
) -> None:
    """Save benchmark summaries as CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not results:
        raise ValueError(
            "No benchmark results were provided."
        )

    rows = [
        asdict(result)
        for result in results
    ]

    with output_path.open(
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


def save_memory_trace(
    points: list[MemoryTracePoint],
    output_path: Path,
) -> None:
    """Save monthly memory measurements as CSV."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not points:
        raise ValueError(
            "No memory trace points were provided."
        )

    rows = [
        asdict(point)
        for point in points
    ]

    with output_path.open(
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