# Experiment 4 Process-Memory Comparison

## Configuration

- Households: 2,000
- Individuals: 4,000
- Firms: 500
- Industries: 10
- Months: 240
- Repetitions: 10
- Random seed: 42
- Every measurement ran in a fresh Python process.
- Resident memory was sampled every 0.001 seconds.
- Execution order cycled through all six permutations.

## Sampled Process Memory

| Implementation | Median peak increase MiB | Peak IQR MiB | Median final increase MiB | Final IQR MiB | Peak change vs rolling |
|---|---:|---:|---:|---:|---:|
| `rolling_history` | 3.8574 | 0.3135 | 3.7129 | 0.2324 | +0.00% |
| `compact_integer` | 3.9414 | 0.3750 | 3.7422 | 0.1494 | +2.18% |
| `mixed_precision` | 2.5117 | 0.1514 | 2.5078 | 0.1543 | -34.89% |

## Direct Comparisons

- Compact integers changed the median sampled peak increase by +2.18% relative to rolling history.
- Mixed precision changed the median sampled peak increase by -34.89% relative to rolling history.
- Mixed precision changed the median sampled peak increase by -36.27% relative to compact integers.

## Measurement Boundary

Peak and final process memory are resident-set-size measurements relative to each fresh worker's pre-model baseline. They include Python, NumPy, allocator, temporary-array, and operating-system effects and are sampled rather than exact.

The worker's retained-array value covers its existing time-series monitoring scope and is not the authoritative full retained-payload figure for Experiment 4. The separate retained-memory analysis counts static state, permanent initial arrays, and bounded working histories explicitly and should be used for representation-level claims.
