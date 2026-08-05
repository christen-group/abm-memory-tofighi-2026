# Experiment 4 Runtime Comparison

## Configuration

- Households: 2,000
- Individuals: 4,000
- Firms: 500
- Industries: 10
- Months: 240
- Repetitions: 10
- Random seed: 42
- Every measurement ran in a fresh Python process.
- Execution order cycled through all six implementation permutations.

## Simulation Runtime

| Implementation | Median s | Q1 s | Q3 s | IQR s | Change vs rolling | Speedup vs rolling |
|---|---:|---:|---:|---:|---:|---:|
| `rolling_history` | 0.299165 | 0.266382 | 0.344314 | 0.077932 | +0.00% | 1.000× |
| `compact_integer` | 0.288241 | 0.266477 | 0.320027 | 0.053550 | -3.65% | 1.038× |
| `mixed_precision` | 0.269257 | 0.245592 | 0.383387 | 0.137795 | -10.00% | 1.111× |

## Direct Variant Comparisons

- Compact integers changed median simulation runtime by -3.65% relative to rolling history.
- Mixed precision changed median simulation runtime by -10.00% relative to rolling history.
- Mixed precision changed median simulation runtime by -6.59% relative to compact integers.

## Interpretation Boundary

The benchmark measures simulation time after model construction. Positive percentage changes indicate slower execution; negative changes indicate faster execution. The result must be interpreted together with the IQR because dtype conversion and range checks can introduce overhead even when retained memory is lower.
