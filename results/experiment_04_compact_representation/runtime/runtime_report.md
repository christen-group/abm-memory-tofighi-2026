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
| `rolling_history` | 0.201740 | 0.200468 | 0.202901 | 0.002434 | +0.00% | 1.000× |
| `compact_integer` | 0.204236 | 0.203600 | 0.205531 | 0.001931 | +1.24% | 0.988× |
| `mixed_precision` | 0.280433 | 0.280008 | 0.282255 | 0.002248 | +39.01% | 0.719× |

## Direct Variant Comparisons

- Compact integers changed median simulation runtime by +1.24% relative to rolling history.
- Mixed precision changed median simulation runtime by +39.01% relative to rolling history.
- Mixed precision changed median simulation runtime by +37.31% relative to compact integers.

## Interpretation Boundary

The benchmark measures simulation time after model construction. Positive percentage changes indicate slower execution; negative changes indicate faster execution. The result must be interpreted together with the IQR because dtype conversion and range checks can introduce overhead even when retained memory is lower.
