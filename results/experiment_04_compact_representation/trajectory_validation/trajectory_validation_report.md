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
| Dynamic | 532,000 | 266,000 | 50.00% |

These figures describe one captured current state. They do not yet include the different field-specific rolling-history lengths.

## Numerical Stability

- Dynamic fields with a diagnostic failure: 0 of 11
- Dynamic fields with candidate non-finite values or finite/non-finite mismatches: 0

## Largest Dynamic Field Errors

| Field | Maximum absolute error | Maximum relative L2 error | Failed months |
|---|---:|---:|---:|
| `households.income` | 0.097857157 | 2.9708903e-07 | 0 |
| `individuals.employee_income` | 0.070121889 | 3.9483481e-07 | 0 |
| `individuals.reservation_wage` | 0.070121889 | 3.9481342e-07 | 0 |
| `households.consumption` | 0.011344613 | 3.0176048e-07 | 0 |
| `households.target_consumption` | 0.011344613 | 3.0176048e-07 | 0 |
| `firms.capital_stock` | 0.00029155347 | 1.8461824e-07 | 0 |
| `firms.desired_labour_inputs` | 0.00017799671 | 4.5621865e-07 | 0 |
| `firms.labour_inputs` | 0.00017620708 | 4.5715402e-07 | 0 |

## Largest Relative Trajectory Deviations

| Field | Maximum relative L2 error | Maximum relative element error | First failed month |
|---|---:|---:|---:|
| `firms.labour_inputs` | 4.5715402e-07 | 1.7349122e-06 | — |
| `firms.desired_labour_inputs` | 4.5621865e-07 | 1.7147018e-06 | — |
| `individuals.employee_income` | 3.9483481e-07 | 1.5628033e-06 | — |
| `individuals.reservation_wage` | 3.9481342e-07 | 1.5628033e-06 | — |
| `households.consumption` | 3.0176048e-07 | 1.4205579e-06 | — |
| `households.target_consumption` | 3.0176048e-07 | 1.4205579e-06 | — |
| `households.income` | 2.9708903e-07 | 1.3575703e-06 | — |
| `firms.wage_markup` | 1.9616375e-07 | 4.1452721e-06 | — |

## Final Aggregates at Month 240

| Output | Control | Candidate | Absolute error | Relative error |
|---|---:|---:|---:|---:|
| Total consumption | 100405809.3 | 100405808.2 | 1.1143833 | 1.1098793e-08 |
| Total capital stock | 1346789.825 | 1346789.826 | 0.00078075798 | 5.7971776e-10 |
| Average reservation wage | 29624.63635 | 29624.63622 | 0.00012799018 | 4.3203966e-09 |

## Interpretation Boundary

This run measures complete deterministic trajectory divergence caused by the selected stored representations. It does not yet establish runtime or full retained-memory effects, and it does not claim that the diagnostic threshold is an economically meaningful tolerance without field-specific interpretation.
