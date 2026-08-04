# Experiment 1: Selective Historical Access

## Objective and theoretical basis

The baseline firm implementation reconstructs the complete capital-purchase
history as a three-dimensional NumPy array during every simulation month. The
temporary array has the dimensions:

`simulation periods × firms × industries`

The capital-stock calculation does not require the complete reconstructed
history. For each industry, it uses only the historical period determined by
that industry's capital-input delay. Experiment 1 therefore tests whether
accessing only the required historical periods and industry columns can reduce
unnecessary data materialisation while preserving model behaviour.

This experiment changes how existing history is accessed. It does not change
how much historical data is retained.

## Observed baseline behaviour

The baseline implementation creates a complete NumPy array from the stored
capital-purchase history:

```python
complete_purchase_history = np.array(
    self.ts.historic("capital_purchases")[1:]
)
```

The first dimension of this array grows with the number of simulated months.
As a result, an increasingly large temporary history cube is reconstructed
during every capital-stock update, even though the calculation accesses only
one delayed value per firm-industry combination.

## Hypothesis

Selective historical access was expected to:

- preserve all deterministic model outputs;
- reduce temporary historical data materialisation;
- improve runtime as the stored history grows;
- reduce the amount of work attributable to reconstructing complete history;
- leave retained historical memory unchanged.

The final point is intentional. A reduction in retained history is outside the
scope of this experiment and is addressed in Experiment 2.

## Implemented change

A new `SelectiveHistoryFirms` class inherits from the baseline `Firms` class
and overrides only `compute_capital_stock()`.

Instead of reconstructing the complete historical cube, it accesses the
required monthly array directly from the existing history list and selects the
relevant industry column:

```python
required_period = purchase_history[-delay - 1]

delayed_purchases[:, industry] = (
    required_period[:, industry]
)
```

The baseline implementation remains unchanged. Both implementations therefore
use the same model structure, economic equations, deterministic inputs, and
stored histories. The only experimental difference is the historical access
pattern inside the capital-stock calculation.

## Correctness validation

The baseline and selective-history implementations use:

- identical simulation configurations;
- identical deterministic initial conditions;
- identical monthly input streams;
- identical agent assignments;
- identical economic equations;
- identical complete historical storage.

Correctness tests compare the capital-stock arrays after each simulated month
and compare the relevant final model outputs using
`numpy.testing.assert_allclose`.

The repeated benchmark controllers additionally verify that deterministic
summary outputs match across implementations and repetitions. All automated
tests passed, and no output differences were observed.

## Experimental design

### Model configuration

All duration scenarios used the same fixed model dimensions and parameters.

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

The duration was the only scenario parameter varied in Experiment 1. This
isolated the effect of a growing historical time dimension.

### Runtime measurement

Each implementation was executed ten times per duration in a fresh Python
process. The execution order was alternated between repetitions to reduce the
influence of temporal system drift.

Runtime and memory were measured in separate runs. Runtime measurements were
therefore not instrumented with the memory sampler. The primary runtime metric
was the median wall-clock simulation time. The first and third quartiles were
retained to describe variability. Process startup was outside the timed
simulation section.

### Memory measurement

Peak process memory was measured in separate fresh-process runs using a
background resident-set-size sampler with a 1 ms sampling interval. Ten
repetitions were performed per implementation and duration.

The following measures were retained:

- increase from initial to sampled peak process memory;
- increase from initial to final process memory;
- retained NumPy-array payload stored in the model time series.

The retained-array measure counts deduplicated NumPy payloads held by the model.
It is not intended to represent the complete Python-process footprint.

### Logical data-materialisation estimate

A deterministic shape-based analysis estimated the logical NumPy payload
handled by the capital-stock history access.

For the baseline, the estimate sums the complete historical cube reconstructed
during every month. For the selective implementation, it counts only the
historical firm columns required by the available industry delays.

These values represent logical source-data payload materialised or selected by
the operation. They are not measurements of physical DRAM traffic, cache-line
transfers, or simultaneous resident memory.

### Measurement environment

The raw benchmark files record the execution environment. The reported runs
used:

- Python 3.12.10;
- NumPy 2.5.1;
- Windows 11;
- an Intel x64 system with 14 physical and 20 logical CPU cores;
- approximately 15.73 GiB of total system memory.

## Results

### Correctness

All deterministic output summaries matched between the baseline and
selective-history implementations. The automated correctness tests also
confirmed equality of the relevant complete model arrays. The optimisation
therefore preserved the tested model behaviour.

### Runtime

| Months | Baseline median (s) | Selective median (s) | Runtime reduction | Speedup |
|---:|---:|---:|---:|---:|
| 12 | 0.019163 | 0.020218 | -5.51% | 0.948× |
| 24 | 0.050345 | 0.048681 | 3.30% | 1.034× |
| 60 | 0.225763 | 0.192976 | 14.52% | 1.170× |
| 120 | 0.752540 | 0.592255 | 21.30% | 1.271× |
| 240 | 2.848259 | 2.308835 | 18.94% | 1.234× |

For the 12-month scenario, the selective implementation was approximately
5.5% slower by median runtime. At 24 months, it was approximately 3.3% faster.
Because both scenarios completed in only a few hundredths of a second, these
small differences should not be interpreted as stable short-duration
performance effects.

The benefit became clearer as the stored history grew. At 60 months, selective
historical access reduced median runtime by approximately 14.5%. The reduction
increased to approximately 21.3% at 120 months and remained substantial at
approximately 18.9% at 240 months.

The largest speedup was measured at 120 months, where median runtime fell from
approximately 0.753 seconds to 0.592 seconds. At 240 months, median runtime
fell from approximately 2.848 seconds to 2.309 seconds.

![Runtime comparison across all durations](../results/experiment_01_selective_history/figures/runtime_comparison.png)

*Figure 1: Median runtime and interquartile range for the baseline and selective-history implementations across all tested durations.*

### Measured memory

| Months | Baseline median peak increase (MiB) | Selective median peak increase (MiB) | Baseline minus selective (MiB) | Retained arrays, both implementations (MiB) |
|---:|---:|---:|---:|---:|
| 12 | 7.64 | 7.44 | 0.21 | 6.60 |
| 24 | 14.79 | 14.04 | 0.76 | 12.68 |
| 60 | 37.16 | 37.42 | -0.26 | 30.95 |
| 120 | 77.91 | 77.14 | 0.77 | 61.39 |
| 240 | 157.37 | 154.37 | 3.00 | 122.27 |

The retained NumPy-array payload was identical for both implementations at
every duration. This confirms that Experiment 1 does not reduce the stored
history.

Final process-memory increase was also nearly identical between
implementations. Median sampled peak process memory was slightly lower for
selective historical access in four of the five scenarios, but the differences
were small and not fully monotonic. At 60 months, the selective implementation
recorded a marginally higher median peak.

The RSS measurements therefore provide only limited evidence of a reduction
in process-level peak memory.

### Logical historical data materialisation

| Months | Baseline materialised (MiB) | Selective required (MiB) | Avoided (MiB) | Baseline amplification |
|---:|---:|---:|---:|---:|
| 12 | 2.98 | 0.41 | 2.56 | 7.22× |
| 24 | 11.44 | 0.87 | 10.57 | 13.16× |
| 60 | 69.81 | 2.24 | 67.57 | 31.12× |
| 120 | 276.95 | 4.53 | 272.42 | 61.11× |
| 240 | 1103.21 | 9.11 | 1094.10 | 121.11× |

The difference increased strongly with duration. At 240 months, the baseline
cumulatively materialised approximately 1103.21 MiB of historical source data,
while selective access required approximately 9.11 MiB. This corresponds to
approximately 1094.10 MiB of avoided logical materialisation and a reduction
of approximately 99.17%.

During the final month of the 240-month scenario, the baseline handled
9,600,000 bytes of historical source data, compared with 40,000 bytes for the
selective implementation. The final-month baseline payload was therefore
240 times larger for this operation.

![Measured memory and logical data movement](../results/experiment_01_selective_history/figures/memory_and_data_movement.png)

*Figure 2: Measured process and retained memory on the left and cumulative logical historical payload on the right.*

## Interpretation

The runtime results and the logical materialisation estimate support the same
explanation.

The baseline reconstructs an array whose historical dimension grows every
month. Repeating this conversion throughout the simulation causes its
cumulative materialised payload to grow approximately quadratically with
simulation duration.

The selective implementation accesses only the periods and industry columns
required by the delay calculation. Its cumulative required historical payload
therefore grows much more slowly and remains close to linear in the tested
scenarios.

This difference was not important enough to produce a stable runtime advantage
in the shortest scenarios. As history grew, however, the avoided conversion
became increasingly relevant, and the selective implementation produced
consistent runtime improvements.

The unchanged retained-array payload is also consistent with the experimental
design. Both implementations store the same complete history. The optimisation
reduces temporary data handling, not long-lived model state.

The modest and variable RSS differences do not contradict the logical
materialisation result. Peak RSS is an operating-system-level sampled measure
and is affected by sampling timing, allocator reuse, and memory-page
commitment. A short-lived temporary array may not be captured exactly at its
maximum size. The shape-based materialisation estimate is therefore the more
direct measure of the specific history-conversion work targeted by this
experiment.

## Limitations

The experiment uses a simplified Oxford-inspired prototype rather than the
complete Oxford model. The measured percentage improvements therefore apply
directly to the tested implementation and access pattern and should not be
treated as measured whole-model Oxford speedups.

The shortest benchmark scenarios completed in only a few milliseconds and
were sensitive to measurement noise. CPU-time measurements on Windows also
have comparatively coarse resolution for such short runs, so median wall-clock
time was used as the primary runtime measure.

The 1 ms RSS sampler may miss very short-lived allocations. Python and NumPy
allocators may also retain previously requested memory pages, so peak and final
process memory cannot be interpreted as exact measurements of one temporary
array.

The materialisation analysis is deterministic and directly reflects array
shapes and element sizes, but it does not measure physical DRAM transfers,
cache misses, cache-line traffic, or memory-controller activity.

Finally, selective access does not bound historical storage. The complete
capital-purchase history still grows with simulation duration. Reducing that
retained history is the subject of Experiment 2.

## Reproducibility and result artefacts

The complete Experiment 1 workflow can be executed from the project root with:

```powershell
.\.venv\Scripts\python.exe -m experiments.experiment_01_selective_history.run_01_all
```

Individual stages can be selected with `--steps`. For example, the existing
results can be analysed again without rerunning the benchmarks:

```powershell
.\.venv\Scripts\python.exe -m experiments.experiment_01_selective_history.run_01_all --steps analysis
```

The final tracked result artefacts are stored under:

```text
results/experiment_01_selective_history/
├── runtime/
├── memory/
├── data_materialisation_summary.csv
└── figures/
```

The `runtime` and `memory` directories contain the combined summaries and the
raw repeated measurements for every duration. Temporary worker output and
development-only traces remain under `results/development/` and are not part
of the final tracked result set.

## Conclusion

Selective historical access preserved model correctness while improving the
execution efficiency of the capital-stock calculation.

No stable runtime benefit was observed for the shortest scenarios. As the
stored history grew, however, the selective implementation became clearly
faster, with median runtime reductions of approximately 14.5% at 60 months,
21.3% at 120 months, and 18.9% at 240 months.

The optimisation did not change the retained historical model state. Retained
array memory was identical between implementations, and measured process-level
peak-memory differences were small and not fully monotonic.

The primary benefit was the avoidance of unnecessary temporary historical
data handling. At 240 months, the baseline cumulatively materialised
approximately 1103.21 MiB of historical source data, compared with only
9.11 MiB logically required by selective access. This represents a baseline
materialisation amplification of approximately 121.11 and a reduction of
approximately 99.17% in logically handled historical payload.

Selective historical access is therefore a low-complexity and increasingly
valuable optimisation for long-running simulations that retain complete
histories but require only specific delayed values. It is directly relevant to
the corresponding capital-stock access pattern observed in the Oxford model,
although the exact performance percentages apply only to the controlled
prototype. The continued growth of retained historical memory is addressed
separately in Experiment 2.
