"""One run of Experiment 5 (equal historical output) in a fresh Python process.

Every output case writes the same information, the complete dynamic state of
months 0..n, in the same raw-snapshot file format of the incremental archive.
The cases differ only in retention (complete or rolling histories) and in when
the output is written (incrementally during the run, or at the end from the
retained histories, as the INET Oxford macromodel writes HDF5 at the end).

Cases
  baseline_no_output            reference: baseline, nothing written
  rolling_no_output             reference: rolling history, nothing written
  baseline_export_at_end        baseline; complete history written after the run
  baseline_incremental_raw      baseline; raw snapshot written every month
  rolling_incremental_raw       rolling history; raw snapshot written every month
  rolling_incremental_delta12   rolling history; compressed XOR deltas, 12-month checkpoints

Modes
  runtime   wall-clock time, no memory sampling
  memory    process resident memory sampled every 0.001 s (separate run)
  traced    peak of the memory Python and NumPy allocate (tracemalloc; separate run)

After the measured part, the archive is read back month by month and hashed,
so that the runner can check that all output cases wrote identical histories.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from prototype.archival.file_archive import (  # noqa: E402
    CHECKPOINTED_DELTA,
    RAW_SNAPSHOT,
    IncrementalFileArchive,
)
from prototype.archival.snapshot import POPULATION_NAMES  # noqa: E402
from prototype.benchmarking.benchmark import PeakMemoryMonitor, create_model  # noqa: E402
from prototype.benchmarking.implementations import get_implementation  # noqa: E402
from prototype.benchmarking.monitoring import retained_array_bytes  # noqa: E402
from prototype.config import SimulationConfig  # noqa: E402

MIB = 1024**2

# case -> (implementation, output strategy or None, when the output is written)
CASES = {
    "baseline_no_output": ("baseline", None, None),
    "rolling_no_output": ("rolling_history", None, None),
    "baseline_export_at_end": ("baseline", RAW_SNAPSHOT, "end"),
    "baseline_incremental_raw": ("baseline", RAW_SNAPSHOT, "incremental"),
    "rolling_incremental_raw": ("rolling_history", RAW_SNAPSHOT, "incremental"),
    "rolling_incremental_delta12": ("rolling_history", CHECKPOINTED_DELTA, "incremental"),
}


# --- read-only views of the baseline model at an earlier month ---------------
class _TimeSeriesAtMonth:
    def __init__(self, time_series, month: int) -> None:
        self.data = time_series.data
        self._month = month

    def current(self, name: str):
        return self.data[name][self._month]


class _PopulationAtMonth:
    def __init__(self, population, month: int) -> None:
        self._population = population
        self.ts = _TimeSeriesAtMonth(population.ts, month)

    def __getattr__(self, name: str):
        return getattr(self._population, name)


class _ModelAtMonth:
    """The baseline model as it was at `month`, read from its complete histories."""

    def __init__(self, model, month: int) -> None:
        self._model = model
        self.month = month
        for population_name in POPULATION_NAMES:
            setattr(self, population_name, _PopulationAtMonth(getattr(model, population_name), month))

    def __getattr__(self, name: str):
        return getattr(self._model, name)


def export_complete_history(model, archive: IncrementalFileArchive, n_months: int) -> None:
    """Write months 0..n from the retained complete histories (baseline only)."""
    for population_name in POPULATION_NAMES:
        for field, history in getattr(model, population_name).ts.data.items():
            if len(history) != n_months + 1:
                raise RuntimeError(
                    f"{population_name}.{field} holds {len(history)} values, "
                    f"expected {n_months + 1}: export at the end is not possible."
                )
    for month in range(n_months + 1):
        archive.record(_ModelAtMonth(model, month))


def archive_digest(archive_directory: Path) -> str:
    """Hash of all reconstructed monthly states, in order (not timed)."""
    archive = IncrementalFileArchive.open(archive_directory)
    digest = hashlib.sha256()
    for month in archive.months:
        state = archive.reconstruct(month)
        for name in sorted(state):
            array = np.ascontiguousarray(state[name])
            digest.update(name.encode())
            digest.update(array.dtype.str.encode())
            digest.update(repr(array.shape).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def directory_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--mode", required=True, choices=["runtime", "memory", "traced"])
    parser.add_argument("--months", type=int, default=240)
    parser.add_argument("--repetition", type=int, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--households", type=int, default=2_000)
    parser.add_argument("--individuals", type=int, default=4_000)
    parser.add_argument("--firms", type=int, default=500)
    parser.add_argument("--industries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compression-level", type=int, default=6)
    parser.add_argument("--checkpoint-interval", type=int, default=12)
    args = parser.parse_args()

    implementation_name, strategy, when = CASES[args.case]
    implementation = get_implementation(implementation_name)
    config = SimulationConfig(
        n_households=args.households,
        n_individuals=args.individuals,
        n_firms=args.firms,
        n_industries=args.industries,
        n_months=args.months,
        random_seed=args.seed,
    )

    archive_directory = args.archive_root / f"{args.case}_{args.mode}_rep{args.repetition}"
    if archive_directory.exists():
        shutil.rmtree(archive_directory)

    process = psutil.Process()
    monitor = None
    gc.collect()
    reference_rss = process.memory_info().rss
    if args.mode == "memory":
        monitor = PeakMemoryMonitor(process, interval_seconds=0.001)
        monitor.start()
    traced_start = 0
    if args.mode == "traced":
        tracemalloc.start()
        traced_start, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()

    model = create_model(
        config=config,
        household_class=implementation.household_class,
        firm_class=implementation.firm_class,
        individual_class=implementation.individual_class,
    )

    archive = None
    if strategy is not None:
        archive = IncrementalFileArchive(
            directory=archive_directory,
            strategy=strategy,
            compression_level=args.compression_level,
            checkpoint_interval=args.checkpoint_interval,
        )

    output_seconds = 0.0
    start = time.perf_counter()
    if when == "incremental":
        t = time.perf_counter()
        archive.record(model)
        output_seconds += time.perf_counter() - t
    for _ in range(config.n_months):
        model.step()
        if when == "incremental":
            t = time.perf_counter()
            archive.record(model)
            output_seconds += time.perf_counter() - t
    simulation_end = time.perf_counter()
    if when == "end":
        export_complete_history(model, archive, config.n_months)
        output_seconds = time.perf_counter() - simulation_end
    end_to_end_seconds = time.perf_counter() - start

    traced_peak = None
    if args.mode == "traced":
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        traced_peak = (peak - traced_start) / MIB
    final_rss = process.memory_info().rss
    peak_rss = None
    if monitor is not None:
        monitor.stop()
        peak_rss = monitor.peak_rss

    retained_history = retained_array_bytes(model.households.ts, model.firms.ts, model.individuals.ts)

    result = {
        "case": args.case,
        "mode": args.mode,
        "repetition": args.repetition,
        "implementation": implementation_name,
        "output_strategy": strategy or "none",
        "output_written": when or "none",
        "months": args.months,
        "end_to_end_seconds": end_to_end_seconds,
        "output_seconds": output_seconds,
        "simulation_seconds": end_to_end_seconds - output_seconds,
        "peak_increase_mib": None if peak_rss is None else (peak_rss - reference_rss) / MIB,
        "final_increase_mib": (final_rss - reference_rss) / MIB,
        "traced_peak_increase_mib": traced_peak,
        "retained_history_mib": retained_history / MIB,
        "archive_stored_dynamic_mib": None,
        "archive_directory_mib": None,
        "archived_months": None,
        "output_digest": None,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "logical_cpus": psutil.cpu_count(logical=True),
    }

    if archive is not None:
        result["archive_stored_dynamic_mib"] = archive.stored_dynamic_bytes / MIB
        result["archive_directory_mib"] = directory_bytes(archive_directory) / MIB
        result["archived_months"] = len(archive.months)
        del archive
        result["output_digest"] = archive_digest(archive_directory)
        shutil.rmtree(archive_directory)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
