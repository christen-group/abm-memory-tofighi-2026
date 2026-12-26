# Experiment 4 Consolidated Analysis

## Research Question

To what extent can field-specific integer compaction and selective use of 32-bit floating-point representations reduce the memory footprint of an Oxford-inspired economic ABM while preserving acceptable numerical accuracy and computational performance?

## Evaluated Implementations

- `rolling_history`: float64/int64 control.
- `compact_integer`: scalable compact integer metadata with unchanged floating precision.
- `mixed_precision`: compact integers plus selected float32 stored state.

## Representation Policy

Identifier and relationship arrays were stored as `int32` rather than the audit's observed-range `int16` recommendation. This preserved support for substantially larger simulations and negative sentinel values while halving their byte width relative to `int64`.

The mixed-precision implementation stored all 13 audited floating-point fields as `float32`, because every observed value lay within the finite `float32` range.

## Consolidated Results

| Measure | Compact integer | Mixed precision |
|---|---:|---:|
| Retained NumPy payload reduction vs rolling | 2.72% | 49.91% |
| Median sampled peak-process change vs rolling | -12.80% | -43.91% |
| Median simulation-runtime change vs rolling | +1.24% | +39.01% |
| Exact trajectory preservation | Yes | No, tolerance-validated |

## Numerical Accuracy

- Dynamic fields with diagnostic failures: 0 of 11.
- Dynamic fields with non-finite issues: 0.
- Maximum relative L2 trajectory deviation: 4.5715402e-07.
- Final total-consumption relative error: 1.1098793e-08.
- Final total-capital-stock relative error: 5.7971776e-10.
- Final average-reservation-wage relative error: 4.3203966e-09.

## Memory Interpretation

Compact integers reduced the complete retained payload by only 2.72%. Integer metadata therefore represented a relatively small share of retained model state.

Mixed precision reduced the explicitly retained NumPy payload by 49.91% relative to rolling history and by an additional 48.51% relative to compact integers alone.

The independently sampled median peak-process increase fell by 43.91%. The peak-memory IQRs did not overlap, strengthening the evidence that the process-level reduction was systematic.

## Runtime Interpretation

The mixed-precision median simulation time was 39.01% higher than rolling history.

The runtime IQRs did not overlap, providing stronger evidence for a systematic runtime difference.

## Conclusion

Field-specific mixed precision was the effective optimization. It approximately halved the explicitly retained numerical payload and materially reduced sampled process-memory growth while remaining numerically stable over the full 240-month deterministic trajectory. Integer compaction was exact and scalable but produced only a small total-memory reduction because integer metadata was not the dominant component of retained state.

The experiment supports mixed precision as a memory optimization, not as a proven runtime optimization. Its validity is limited to the audited fields, observed value ranges, deterministic configuration, and selected numerical tolerances.
