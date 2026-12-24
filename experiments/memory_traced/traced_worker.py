"""One fresh-process run with Python's allocation tracing (tracemalloc).

Same arguments and configuration as prototype.benchmarking.memory_worker, but
instead of sampling the operating system's resident memory, the peak of the
memory that Python and NumPy actually allocate is traced (NumPy reports its
array allocations to tracemalloc). This measure does not depend on how the
operating system accounts for freed pages, so it is comparable across platforms.
"""

from __future__ import annotations

import gc
import json
import sys
import tracemalloc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from prototype.benchmarking.benchmark import capture_outputs, create_model  # noqa: E402
from prototype.benchmarking.implementations import get_implementation  # noqa: E402
from prototype.benchmarking.memory_worker import create_config, parse_arguments  # noqa: E402
from prototype.benchmarking.monitoring import retained_array_bytes  # noqa: E402
from prototype.simulation import Simulation  # noqa: E402

MIB = 1024**2


def main() -> None:
    arguments = parse_arguments()
    config = create_config(arguments)
    implementation = get_implementation(arguments.implementation)

    gc.collect()
    tracemalloc.start()
    start_current, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()

    model = create_model(
        config=config,
        household_class=implementation.household_class,
        firm_class=implementation.firm_class,
        individual_class=implementation.individual_class,
    )
    Simulation(model).run()

    final_current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    retained = retained_array_bytes(model.households.ts, model.firms.ts, model.individuals.ts)
    outputs = capture_outputs(model)

    result = {
        "implementation": implementation.name,
        "scenario": arguments.scenario,
        "repetition": arguments.repetition,
        "months": config.n_months,
        "traced_peak_increase_mib": (peak - start_current) / MIB,
        "traced_final_increase_mib": (final_current - start_current) / MIB,
        "retained_arrays_mib": retained / MIB,
        "outputs": outputs,
    }
    Path(arguments.output).parent.mkdir(parents=True, exist_ok=True)
    Path(arguments.output).write_text(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
