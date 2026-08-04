# Experiment 2: Bounded Rolling History

## Objective and theoretical basis

The baseline time-series implementation stores every value appended during the
simulation in a Python list. Because many time-series fields contain NumPy
arrays whose dimensions depend on the number of agents and industries, retained
memory grows with the number of simulated months.

Several model calculations, however, require only:

- the current value;
- the previous value;
- a bounded recent window;
- or a fixed delayed value.

Experiment 2 tests whether field-specific bounded working histories can reduce
retained memory and duration-dependent runtime while preserving the simulated
economic trajectory.

The experiment focuses on **active computational history in memory**. It does
not attempt to preserve a complete in-memory archive for later reporting.
Complete result storage would require a separate selective or disk-backed
archival mechanism.

## Relationship to the Oxford model

The Oxford model's `TimeSeries` class stores named time series as lists in a
dictionary. New values are appended over time, and methods such as
`initial()`, `current()`, `prev()`, and `historic()` access values based on
their list positions. Complete histories are also converted into NumPy arrays
for HDF5 output.

The prototype reproduces the central memory-growth mechanism relevant to this
experiment:

```python
self.data[name] = [initial_value]
self.data[name].append(new_value)
```

This makes the prototype suitable for testing bounded computational histories,
although it does not reproduce the complete Oxford output and lifecycle
infrastructure.

## Observed baseline behaviour

The baseline `BaselineTimeSeries` retains every appended value:

```python
def append(self, name: str, value: Any) -> None:
    self.data[name].append(value)
```

Consequently, retained array memory grows with:

- simulation duration;
- the number of agents;
- the number of industries;
- the number and dimensionality of stored fields.

Experiment 1 improved one historical access pattern without changing retained
storage. Experiment 2 instead changes how much working history remains in
memory.

## Hypothesis

Bounded rolling histories were expected to:

- preserve all tested current economic outputs;
- preserve initial-value and absolute-length semantics;
- retain only the recent values required by each calculation;
- make retained array memory approximately independent of simulation duration;
- substantially reduce peak and final process memory;
- improve runtime by preventing calculations from traversing increasingly long
  histories.

## Retention requirements

A source-code audit identified every historical access in the prototype. Each
field received a retention limit based on its computational dependency.

| Population | Field | Active retention requirement |
|---|---|---:|
| Households | `income` | 2 values |
| Households | `consumption` | `max(2, consumption_window)` |
| Households | `target_consumption` | 2 values |
| Firms | `capital_stock` | 2 values |
| Firms | `used_capital` | 2 values |
| Firms | `capital_purchases` | `max(2, maximum capital delay + 1)` |
| Firms | `desired_labour_inputs` | `max(2, wage_markup_window)` |
| Firms | `labour_inputs` | `max(2, wage_markup_window)` |
| Firms | `wage_markup` | 2 values |
| Individuals | `employee_income` | `max(2, reservation_wage_window)` |
| Individuals | `reservation_wage` | 2 values |

A minimum of two values was retained to preserve current/previous semantics.
Original initial values were stored separately and therefore remained
available after older active-history entries had been removed.

## Implemented changes

### Rolling time-series storage

A new `RollingTimeSeries` class stores:

- field-specific retention limits;
- permanent initial values;
- bounded active histories;
- absolute numbers of values ever stored.

When a new value is appended, entries beyond the configured limit are removed:

```python
history.append(value)
self.total_lengths[name] += 1

excess_values = len(history) - limit

if excess_values > 0:
    del history[:excess_values]
```

The class provides:

- `initial()` for the permanent original value;
- `current()` and `previous()` for recent values;
- `historic()` for the retained computational window;
- `length()` for the absolute number of values ever stored;
- `retained_length()` for the number currently held in memory;
- `override_current()` and `reset()`.

Separating absolute length from retained length prevents bounded storage from
changing the model's interpretation of elapsed simulation time.

### Rolling agent variants

Three new agent classes inherit from the existing implementations:

- `RollingHistoryHouseholds`;
- `RollingHistoryFirms`;
- `RollingHistoryIndividuals`.

The rolling firm implementation inherits from Experiment 1's
`SelectiveHistoryFirms`. It therefore combines:

1. selective access to delayed capital purchases; and
2. bounded retention of the underlying working histories.

This makes `selective_history` versus `rolling_history` the most direct
comparison for isolating the effect of bounded storage.

### Shared benchmark integration

The rolling implementation was registered as:

```text
rolling_history
```

The runtime and memory runners compare:

- `baseline`;
- `selective_history`;
- `rolling_history`.

The shared memory validator was extended so that:

- economic outputs must match across all implementations;
- retained memory must remain stable across repetitions of the same
  implementation;
- baseline and selective-history retained payloads must remain equal;
- rolling history may retain less memory, but not more.

## Correctness validation

Correctness was validated at both storage and model levels.

### Storage semantics

Dedicated tests confirmed that `RollingTimeSeries`:

- preserves the original initial value;
- maintains the absolute number of appended values;
- respects field-specific retention limits;
- returns correct current and previous values;
- supports current-value replacement without increasing length;
- resets to the permanent initial value.

### Month-by-month model equivalence

A baseline and rolling model were advanced side by side for 36 months. After
every month, the tests compared the current arrays of all relevant household,
firm, and individual fields using `numpy.testing.assert_allclose`.

The retained rolling windows were also compared with the corresponding tails
of the complete baseline histories.

All nine automated project tests passed. No differences were observed in the
tested economic trajectory.

## Experimental design

### Benchmark configuration

All benchmark scenarios used the same fixed model dimensions and parameters.

| Parameter | Value |
|---|---:|
| Households | 2,000 |
| Individuals | 4,000 |
| Firms | 500 |
| Industries | 10 |
| Simulation durations | 12, 24, 60, 120, 240 months |
| Consumption window | 3 months |
| Wage-markup window | 6 months |
| Reservation-wage window | 6 months |
| Unemployment benefit | 1,200 |
| Random seed | 42 |

Duration was the only varied scenario parameter.

### Runtime measurement

Each implementation was executed ten times per duration in a fresh Python
process. Execution order was alternated between repetitions.

Runtime and memory were measured in separate runs. Median wall-clock simulation
time was used as the primary runtime metric, and the interquartile range was
retained as a variability measure.

### Memory measurement

Each implementation was measured ten times per duration in a fresh Python
process using the existing process-memory sampler.

The analysis retained:

- sampled peak process-memory increase;
- final process-memory increase;
- deduplicated retained NumPy-array payload.

The retained-array measure directly reflects the model arrays kept alive at the
end of the simulation. It does not represent the complete Python-process
footprint.

## Results

### Runtime

| Months | Baseline median (s) | Selective median (s) | Rolling median (s) | Rolling reduction vs selective | Rolling speedup vs selective |
|---:|---:|---:|---:|---:|---:|
| 12 | 0.019355 | 0.017583 | 0.015590 | 11.34% | 1.128× |
| 24 | 0.043507 | 0.040367 | 0.029758 | 26.28% | 1.356× |
| 60 | 0.192567 | 0.161237 | 0.075612 | 53.11% | 2.132× |
| 120 | 0.621090 | 0.530017 | 0.134467 | 74.63% | 3.942× |
| 240 | 2.401048 | 1.857467 | 0.257348 | 86.15% | 7.218× |

The rolling implementation was faster at every tested duration. The difference
was modest at 12 months and increased strongly as the retained complete
histories grew.

At 240 months, median runtime decreased from approximately 1.857 seconds for
selective historical access to 0.257 seconds for rolling history. This
corresponds to an 86.15% reduction and a 7.22-times speedup.

Compared with the original baseline at 240 months, rolling history reduced
median runtime by 89.28% and achieved a 9.33-times speedup.

![Experiment 2 runtime comparison](../results/experiment_02_rolling_history/figures/runtime_comparison.png)

*Figure 1: Median runtime across the baseline, selective-history, and rolling-history implementations.*

### Retained NumPy-array memory

| Months | Baseline retained (MiB) | Selective retained (MiB) | Rolling retained (MiB) | Rolling reduction vs selective |
|---:|---:|---:|---:|---:|
| 12 | 6.60 | 6.60 | 1.40 | 78.83% |
| 24 | 12.68 | 12.68 | 1.40 | 88.99% |
| 60 | 30.95 | 30.95 | 1.40 | 95.49% |
| 120 | 61.39 | 61.39 | 1.40 | 97.73% |
| 240 | 122.27 | 122.27 | 1.40 | 98.86% |

Baseline and selective-history retained memory increased continuously with
duration and remained identical, as expected.

Rolling-history retained memory remained constant at approximately 1.396 MiB
for every tested duration. At 240 months, this represented a reduction of
approximately 120.88 MiB, or 98.86%, relative to selective historical access.

### Sampled peak process memory

| Months | Baseline peak increase (MiB) | Selective peak increase (MiB) | Rolling peak increase (MiB) | Rolling reduction vs selective |
|---:|---:|---:|---:|---:|
| 12 | 7.73 | 7.41 | 2.86 | 61.40% |
| 24 | 14.83 | 13.65 | 3.33 | 75.60% |
| 60 | 36.31 | 35.30 | 3.72 | 89.45% |
| 120 | 75.66 | 76.58 | 3.82 | 95.01% |
| 240 | 158.02 | 157.05 | 4.00 | 97.45% |

The rolling implementation's median sampled peak increase grew only from
approximately 2.86 MiB at 12 months to 4.00 MiB at 240 months. In contrast,
the complete-history implementations reached approximately 157–158 MiB at
240 months.

### Final process memory

At 240 months:

- baseline final process-memory increase: 124.76 MiB;
- selective-history final increase: 124.71 MiB;
- rolling-history final increase: 3.77 MiB.

Relative to selective historical access, rolling history reduced final
process-memory increase by approximately 96.98%.

![Experiment 2 memory comparison](../results/experiment_02_rolling_history/figures/memory_comparison.png)

*Figure 2: Sampled peak process memory, final process memory, and retained NumPy-array payload across all tested durations.*

## Interpretation

The results strongly support the experiment's hypothesis.

The baseline and selective-history implementations retain one array per field
and timestep. Their retained memory therefore grows approximately linearly with
simulation duration.

The rolling implementation retains only fixed field-specific working windows.
Once those windows are filled, additional simulation months replace older
entries instead of increasing the number of stored arrays. This explains why
its retained NumPy payload remained exactly constant across all tested
durations.

The runtime result follows the same structural distinction. Complete-history
implementations operate on Python lists that continue to grow. Several model
calculations construct or slice histories whose size depends on the number of
stored periods. The rolling implementation bounds this work, so its runtime
grew much more slowly as duration increased.

The comparison between `selective_history` and `rolling_history` is especially
important. Both avoid rebuilding the complete capital-purchase cube. Their
large remaining difference therefore reflects the broader effect of bounded
working histories rather than the Experiment 1 access optimisation alone.

The process-level memory measurements also support the retained-array result.
Unlike Experiment 1, the peak and final memory reductions were large and
increased consistently with duration. The deterministic retained-array payload
provides the most direct evidence, while sampled process memory shows that the
benefit also appears at the operating-system level.

## Architectural implication

The experiment indicates that computational state and result archival should
be treated as separate concerns.

A memory-efficient production design could use:

```text
Permanent initial state
        +
Bounded in-memory computational history
        +
Optional selective or disk-backed result archive
```

Complete result histories could be streamed incrementally to HDF5, retained
only for selected reporting variables, sampled at a lower frequency, or
disabled for intermediate computational fields.

Keeping a second complete archive in RAM would remove most of the memory
benefit demonstrated here.

## Limitations

The benchmark uses a simplified Oxford-inspired prototype rather than the
complete Oxford model. The exact runtime and memory percentages therefore
apply to the tested implementation and configuration.

The prototype includes the Oxford model's central list-of-arrays storage
pattern but not its complete HDF5, reset, equality, aggregation, and output
workflow. The experiment therefore demonstrates the effect of bounded active
history, not a complete production-ready replacement for Oxford's
`TimeSeries`.

The rolling implementation removes old values using Python-list slicing. A
production implementation could use a ring buffer or `collections.deque` to
make bounded retention more explicit and avoid moving list references during
trimming.

Complete in-memory historical output is intentionally not preserved. Models
that require all past values for post-simulation analysis need a separate
archive.

The retained limits were derived from the prototype's current equations.
Additional Oxford fields or future model calculations would require their own
dependency audit before safe limits could be assigned.

Finally, the correctness tests cover the model fields and scenarios implemented
in the prototype. They do not constitute formal proof for every possible
Oxford configuration.

## Reproducibility and result artefacts

The complete Experiment 2 workflow can be executed from the project root with:

```powershell
.\.venv\Scripts\python.exe -m experiments.experiment_02_rolling_history.run_02_all
```

Existing measurements can be validated and analysed again without rerunning
the benchmarks:

```powershell
.\.venv\Scripts\python.exe -m experiments.experiment_02_rolling_history.run_02_all --steps tests analysis
```

The final tracked artefacts are stored under:

```text
results/experiment_02_rolling_history/
├── runtime/
├── memory/
├── experiment_02_summary.csv
└── figures/
```

Temporary worker outputs, audit files, smoke tests, and development-only
measurements remain under `results/development/` and are not part of the final
tracked result set.

## Conclusion

Field-specific bounded working histories preserved the tested economic
trajectory while substantially reducing runtime and memory consumption.

The rolling implementation retained approximately 1.396 MiB of NumPy-array
payload at every tested duration. At 240 months, selective historical access
retained approximately 122.27 MiB. Bounded history therefore reduced retained
array memory by approximately 98.86%.

At the same duration, sampled peak process-memory increase fell from
approximately 157.05 MiB to 4.00 MiB, a reduction of approximately 97.45%.
Final process-memory increase fell from approximately 124.71 MiB to 3.77 MiB,
a reduction of approximately 96.98%.

Median runtime decreased from approximately 1.857 seconds for selective
historical access to 0.257 seconds for rolling history. This corresponds to an
86.15% reduction and a 7.22-times speedup.

Experiment 2 therefore demonstrates that the unbounded retention of active
time-series histories can be a major source of both memory growth and
duration-dependent runtime in an Oxford-inspired economic ABM. Separating
bounded computational history from optional long-term result storage is a
promising architectural direction for improving the scalability of the full
model.
