# Experiment 4 Consolidated Analysis

## Research Question

To what extent can field-specific integer compaction and selective use of 32-bit floating-point representations reduce the memory footprint of an Oxford-inspired economic ABM while preserving acceptable numerical accuracy and computational performance?

## Evaluated Implementations

- `rolling_history`: float64/int64 control.
- `compact_integer`: scalable compact integer metadata with unchanged floating precision.
- `mixed_precision`: compact integers plus selected float32 stored state.

## Representation Policy

Identifier and relationship arrays were stored as `int32` rather than the audit's observed-range `int16` recommendation. This preserved support for substantially larger simulations and negative sentinel values while halving their byte width relative to `int64`.

The mixed-precision implementation stored 11 audited fields as `float32`. `firms.desired_labour_inputs` and `firms.labour_inputs` remained `float64` because their observed values exceeded the finite `float32` range.

## Consolidated Results

| Measure | Compact integer | Mixed precision |
|---|---:|---:|
| Retained NumPy payload reduction vs rolling | 2.72% | 48.59% |
| Median sampled peak-process change vs rolling | +2.18% | -34.89% |
| Median simulation-runtime change vs rolling | -3.65% | -10.00% |
| Exact trajectory preservation | Yes | No, tolerance-validated |

## Numerical Accuracy

- Dynamic fields with diagnostic failures: 0 of 11.
- Dynamic fields with non-finite issues: 0.
- Maximum relative L2 trajectory deviation: 5.406087e-06.
- Final total-consumption relative error: 1.1772329e-08.
- Final total-capital-stock relative error: 5.7971776e-10.
- Final average-reservation-wage relative error: 5.2928505e-09.

The largest absolute errors occurred in the two labour fields that remained float64. Their values grew to approximately 10^38, so the relative trajectory error is the meaningful measure. Their divergence was inherited from upstream float32 state rather than direct conversion.

## Memory Interpretation

Compact integers reduced the complete retained payload by only 2.72%. Integer metadata therefore represented a relatively small share of retained model state.

Mixed precision reduced the explicitly retained NumPy payload by 48.59% relative to rolling history and by an additional 47.16% relative to compact integers alone.

The independently sampled median peak-process increase fell by 34.89%. The peak-memory IQRs did not overlap, strengthening the evidence that the process-level reduction was systematic.

## Runtime Interpretation

The mixed-precision median simulation time was 10.00% lower than rolling history.

However, the runtime IQRs overlapped. The experiment therefore does not establish a reliable speedup, but it also provides no evidence of a systematic runtime penalty.

## Conclusion

Field-specific mixed precision was the effective optimization. It approximately halved the explicitly retained numerical payload and materially reduced sampled process-memory growth while remaining numerically stable over the full 240-month deterministic trajectory. Integer compaction was exact and scalable but produced only a small total-memory reduction because integer metadata was not the dominant component of retained state.

The experiment supports mixed precision as a memory optimization, not as a proven runtime optimization. Its validity is limited to the audited fields, observed value ranges, deterministic configuration, and selected numerical tolerances.
