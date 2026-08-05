# Experiment 4 Mixed-Precision Trajectory Validation

## Configuration

- Control: `compact_integer`
- Candidate: `mixed_precision`
- Households: 2,000
- Individuals: 4,000
- Firms: 500
- Industries: 10
- Months: 240
- Random seed: 42

## Diagnostic Threshold

- `rtol = 1e-05`, `atol = 0.001`
- This is a numerical diagnostic threshold, not by itself a final claim of economic acceptability.

## Achieved Current-State Representation

| Category | Control bytes | Candidate bytes | Saving |
|---|---:|---:|---:|
| Static | 78,090 | 70,050 | 10.30% |
| Dynamic | 532,000 | 270,000 | 49.25% |

These figures describe one captured current state. They do not yet include the different field-specific rolling-history lengths.

## Numerical Stability

- Dynamic fields with a diagnostic failure: 0 of 11
- Dynamic fields with candidate non-finite values or finite/non-finite mismatches: 0

## Largest Dynamic Field Errors

| Field | Maximum absolute error | Maximum relative L2 error | Failed months |
|---|---:|---:|---:|
| `firms.desired_labour_inputs` | 4.2482799e+33 | 5.406087e-06 | 0 |
| `firms.labour_inputs` | 3.9688568e+33 | 5.406087e-06 | 0 |
| `households.income` | 0.079266035 | 2.9387579e-07 | 0 |
| `individuals.employee_income` | 0.058893607 | 3.9345182e-07 | 0 |
| `individuals.reservation_wage` | 0.058893607 | 3.934305e-07 | 0 |
| `households.consumption` | 0.0090637957 | 2.9779605e-07 | 0 |
| `households.target_consumption` | 0.0090637957 | 2.9779605e-07 | 0 |
| `firms.capital_stock` | 0.00029155347 | 1.8460758e-07 | 0 |

## Largest Relative Trajectory Deviations

| Field | Maximum relative L2 error | Maximum relative element error | First failed month |
|---|---:|---:|---:|
| `firms.labour_inputs` | 5.406087e-06 | 5.406087e-06 | — |
| `firms.desired_labour_inputs` | 5.406087e-06 | 5.406087e-06 | — |
| `individuals.employee_income` | 3.9345182e-07 | 1.5628033e-06 | — |
| `individuals.reservation_wage` | 3.934305e-07 | 1.5628033e-06 | — |
| `households.consumption` | 2.9779605e-07 | 1.4205579e-06 | — |
| `households.target_consumption` | 2.9779605e-07 | 1.4205579e-06 | — |
| `households.income` | 2.9387579e-07 | 1.3575703e-06 | — |
| `firms.capital_purchases` | 1.9164047e-07 | 2.4733865e-07 | — |

## Final Aggregates at Month 240

| Output | Control | Candidate | Absolute error | Relative error |
|---|---:|---:|---:|---:|
| Total consumption | 100405809.3 | 100405808.1 | 1.1820103 | 1.1772329e-08 |
| Total capital stock | 1346789.825 | 1346789.826 | 0.00078075798 | 5.7971776e-10 |
| Average reservation wage | 29624.63635 | 29624.63619 | 0.00015679877 | 5.2928505e-09 |

## Interpretation Boundary

This run measures complete deterministic trajectory divergence caused by the selected stored representations. It does not yet establish runtime or full retained-memory effects, and it does not claim that the diagnostic threshold is an economically meaningful tolerance without field-specific interpretation.
