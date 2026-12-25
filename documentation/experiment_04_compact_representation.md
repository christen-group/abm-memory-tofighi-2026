# Experiment 4: Field-Specific Compact and Mixed-Precision Representation

## Objective

This experiment investigated whether field-specific integer compaction and selective use of 32-bit floating-point storage could reduce the memory footprint of the Oxford-inspired economic agent-based model without materially changing its simulated trajectory or introducing a runtime penalty.

The research question was:

> To what extent can field-specific integer compaction and selective use of 32-bit floating-point representations reduce the memory footprint of an Oxford-inspired economic ABM while preserving acceptable numerical accuracy and computational performance?

## Compared Implementations

Three implementations were compared:

- `rolling_history`: bounded-history control using the original `int64` and `float64` representations.
- `compact_integer`: bounded histories with compact integer metadata while retaining `float64` numerical state.
- `mixed_precision`: compact integer metadata plus selected numerical fields stored as `float32`.

## Dtype Audit

A 240-month deterministic audit was conducted using:

- 2,000 households
- 4,000 individuals
- 500 firms
- 10 industries
- random seed 42

The audit observed every captured static field once and every captured dynamic field at months 0 through 240.

### Integer policy

The observed ranges would have permitted several identifiers to use `int16`. However, the implementation deliberately used `int32` for identifiers and relationship mappings so that the representation remained suitable for substantially larger simulations and retained support for negative sentinel values.

| Field | Selected dtype |
|---|---|
| `firms.capital_input_delays` | `int8` |
| `firms.states.firm_ids` | `int32` |
| `households.states.household_ids` | `int32` |
| `individuals.states.individual_ids` | `int32` |
| `individuals.states.corresponding_firm_ids` | `int32` |
| `individuals.states.corresponding_household_ids` | `int32` |
| `individuals.states.activity_status` | `int8` unchanged |

### Floating-point policy

The following fields were selected for `float32` storage:

- `firms.capital_purchases`
- `firms.capital_stock`
- `firms.desired_labour_inputs`
- `firms.labour_inputs`
- `firms.used_capital`
- `firms.wage_markup`
- `households.consumption`
- `households.income`
- `households.target_consumption`
- `households.states.consumption_weights`
- `households.states.saving_rates`
- `individuals.employee_income`
- `individuals.reservation_wage`

No floating-point field remained `float64`.

In version 1.0.0, the two labour fields remained `float64` because their values reached approximately \(10^{38}\). This was caused by an error in the update of labour demand, which is now corrected (see `CHANGELOG.md`). The measurements below were made with version 1.0.0.

The implementation applied the dtype policy not only during initialization but also whenever a new value was appended to a rolling history. Explicit checks rejected non-finite values, overflow, and conversion of non-zero values to zero.

## Correctness Validation

### Compact integers

The compact-integer implementation preserved the complete trajectory exactly.

Automated tests verified:

- the selected integer dtypes;
- unchanged static values;
- exact month-by-month equality against `rolling_history`;
- explicit rejection of invalid integer conversions and overflow.

### Mixed precision

Mixed precision was validated over the complete 240-month trajectory against `compact_integer`.

The numerical diagnostic used:

- relative tolerance: \(10^{-5}\)
- absolute tolerance: \(10^{-3}\)

Results:

- dynamic fields with diagnostic failures: 0 of 11
- fields with non-finite values or finite/non-finite mismatches: 0
- maximum relative L2 trajectory deviation: \(5.406087 	imes 10^{-6}\)

Final aggregate deviations at month 240 were:

| Output | Relative error |
|---|---:|
| Total consumption | \(1.1772329 	imes 10^{-8}\) |
| Total capital stock | \(5.7971776 	imes 10^{-10}\) |
| Average reservation wage | \(5.2928505 	imes 10^{-9}\) |

The largest absolute deviations occurred in the two labour fields retained as `float64`. Their absolute values had grown to approximately \(10^{38}\), so their relative trajectory error is the meaningful measure. Their divergence was inherited from upstream state stored as `float32`, rather than from direct conversion of the labour fields.

## Retained-Memory Results

The retained-memory analysis counted unique NumPy array payloads held by:

- static agent state;
- permanent initial values;
- bounded working histories.

The same array object was counted only once.

| Implementation | Static MiB | Permanent initial MiB | Working history MiB | Total MiB | Reduction vs rolling |
|---|---:|---:|---:|---:|---:|
| `rolling_history` | 0.1299 | 0.5074 | 1.3962 | 2.0334 | 0.00% |
| `compact_integer` | 0.0745 | 0.5074 | 1.3962 | 1.9780 | 2.72% |
| `mixed_precision` | 0.0668 | 0.2575 | 0.7210 | 1.0453 | 48.59% |

Integer compaction reduced the total retained payload by only 2.72%, showing that integer metadata represented a relatively small share of the retained state.

Mixed precision reduced the complete retained NumPy payload by 48.59% relative to rolling history and by an additional 47.16% relative to compact integers alone.

The largest reductions came from household consumption histories, household target-consumption histories, individual income histories, and firm capital histories.

## Process-Memory Results

Peak resident memory was measured in fresh Python processes and sampled every 0.001 seconds. Ten repetitions were performed for each implementation, with execution order cycled through all six possible permutations.

| Implementation | Median peak increase MiB | Peak IQR MiB | Median final increase MiB | Final IQR MiB | Peak change vs rolling |
|---|---:|---:|---:|---:|---:|
| `rolling_history` | 3.8574 | 0.3135 | 3.7129 | 0.2324 | 0.00% |
| `compact_integer` | 3.9414 | 0.3750 | 3.7422 | 0.1494 | +2.18% |
| `mixed_precision` | 2.5117 | 0.1514 | 2.5078 | 0.1543 | -34.89% |

Mixed precision reduced the median sampled peak-process increase by 34.89% relative to rolling history and by 36.27% relative to compact integers.

The peak-memory interquartile ranges of `rolling_history` and `mixed_precision` did not overlap, strengthening the evidence that the observed process-level reduction was systematic.

The small apparent increase for `compact_integer` should not be interpreted as a meaningful memory regression. The expected integer saving was smaller than allocator, temporary-array, and sampling variability. The explicit retained-payload measurement is the more appropriate representation-level result for that variant.

## Runtime Results

Runtime was measured in fresh Python processes using ten repetitions and balanced implementation order.

| Implementation | Median s | Q1 s | Q3 s | IQR s | Change vs rolling |
|---|---:|---:|---:|---:|---:|
| `rolling_history` | 0.299165 | 0.266382 | 0.344314 | 0.077932 | 0.00% |
| `compact_integer` | 0.288241 | 0.266477 | 0.320027 | 0.053550 | -3.65% |
| `mixed_precision` | 0.269257 | 0.245592 | 0.383387 | 0.137795 | -10.00% |

The mixed-precision median was 10.00% lower than the rolling-history median. However, the runtime interquartile ranges overlapped substantially. The experiment therefore does not establish a reliable speedup.

The defensible runtime conclusion is that mixed precision introduced no clear systematic penalty under the tested configuration.

## Interpretation

Field-specific mixed precision was the effective optimization.

It:

- approximately halved the explicitly retained NumPy payload;
- materially reduced sampled process-memory growth;
- remained numerically stable over the complete 240-month deterministic trajectory;
- produced no evidence of a systematic runtime penalty.

Integer compaction was exact, scalable, and semantically safe, but it produced only a small total-memory benefit because integer metadata was not the dominant component of retained state.

## Limitations

The findings are limited to:

- the audited fields;
- the observed value ranges;
- the deterministic configuration used in the experiment;
- the selected numerical tolerances;
- the simplified Oxford-inspired prototype.

The retained-payload analysis excludes Python container overhead, allocator overhead, and temporary calculation arrays. The process-memory benchmark includes these effects but uses sampled resident-set-size measurements rather than exact allocation tracing.

The experiment validates compact stored representations. It does not establish that every intermediate operation executed entirely in 32-bit precision, because NumPy may promote some intermediate expressions before the stored result is converted back to the selected dtype.

## Conclusion

Field-specific mixed precision reduced the complete retained NumPy payload by 48.59% and the median sampled peak-process increase by 34.89%, while all dynamic fields remained within the selected trajectory tolerance and final aggregate relative errors remained between approximately \(10^{-8}\) and \(10^{-10}\).

The results support mixed precision as a memory optimization for the tested Oxford-inspired economic ABM. They do not provide sufficient evidence to claim a runtime optimization.
