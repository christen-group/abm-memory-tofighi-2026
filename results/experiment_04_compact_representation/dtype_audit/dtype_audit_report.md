# Experiment 4 Dtype and Value-Range Audit

## Configuration

- Households: 2,000
- Individuals: 4,000
- Firms: 500
- Industries: 10
- Months: 240
- Dynamic states observed: 241
- Random seed: 42

## Aggregate Representation

| Category | Fields | Source bytes per snapshot | Candidate bytes per snapshot | Estimated saving |
|---|---:|---:|---:|---:|
| Static | 9 | 136,160 | 41,050 | 69.85% |
| Dynamic | 11 | 532,000 | 266,000 | 50.00% |

The candidate representation is a theoretical upper-bound audit. Integer recommendations are based on observed ranges while preserving the signedness of signed source fields. Float fields are marked only as float32 candidates; they still require trajectory-level numerical validation before conversion.

## Candidate Counts

- Integer fields audited: 7
- Integer fields with a narrower observed-range candidate: 6
- Float fields audited: 13
- Float32 range-compatible candidate fields: 13

## Largest Estimated Per-Snapshot Savings

| Category | Field | Source dtype | Candidate | Source bytes | Candidate bytes | Saving |
|---|---|---|---|---:|---:|---:|
| dynamic | `households.consumption` | `<f8` | `float32_candidate` | 160,000 | 80,000 | 50.00% |
| dynamic | `households.target_consumption` | `<f8` | `float32_candidate` | 160,000 | 80,000 | 50.00% |
| static | `individuals.states.corresponding_firm_ids` | `<i8` | `int16` | 32,000 | 8,000 | 75.00% |
| static | `individuals.states.corresponding_household_ids` | `<i8` | `int16` | 32,000 | 8,000 | 75.00% |
| static | `individuals.states.individual_ids` | `<i8` | `int16` | 32,000 | 8,000 | 75.00% |
| dynamic | `firms.capital_purchases` | `<f8` | `float32_candidate` | 40,000 | 20,000 | 50.00% |
| dynamic | `firms.capital_stock` | `<f8` | `float32_candidate` | 40,000 | 20,000 | 50.00% |
| dynamic | `firms.used_capital` | `<f8` | `float32_candidate` | 40,000 | 20,000 | 50.00% |
| dynamic | `individuals.employee_income` | `<f8` | `float32_candidate` | 32,000 | 16,000 | 50.00% |
| dynamic | `individuals.reservation_wage` | `<f8` | `float32_candidate` | 32,000 | 16,000 | 50.00% |
| static | `households.states.household_ids` | `<i8` | `int16` | 16,000 | 4,000 | 75.00% |
| dynamic | `households.income` | `<f8` | `float32_candidate` | 16,000 | 8,000 | 50.00% |
| static | `households.states.saving_rates` | `<f8` | `float32_candidate` | 16,000 | 8,000 | 50.00% |
| static | `firms.states.firm_ids` | `<i8` | `int16` | 4,000 | 1,000 | 75.00% |
| dynamic | `firms.desired_labour_inputs` | `<f8` | `float32_candidate` | 4,000 | 2,000 | 50.00% |

## Highest Observed Float32 Cast Errors

| Category | Field | Max absolute error | Max relative error | Underflowed values |
|---|---|---:|---:|---:|
| dynamic | `firms.capital_stock` | 1.52588e-05 | 5.95774e-08 | 0 |
| dynamic | `households.consumption` | 0.000488265 | 5.9553e-08 | 0 |
| dynamic | `households.target_consumption` | 0.000488265 | 5.9553e-08 | 0 |
| dynamic | `firms.used_capital` | 4.76836e-07 | 5.95489e-08 | 0 |
| dynamic | `households.income` | 0.00390548 | 5.95488e-08 | 0 |
| dynamic | `firms.capital_purchases` | 4.76836e-07 | 5.95448e-08 | 0 |
| dynamic | `individuals.employee_income` | 0.00195311 | 5.95434e-08 | 0 |
| dynamic | `individuals.reservation_wage` | 0.00195311 | 5.95434e-08 | 0 |
| dynamic | `firms.desired_labour_inputs` | 7.62929e-06 | 5.94888e-08 | 0 |
| dynamic | `firms.wage_markup` | 4.65657e-10 | 5.94375e-08 | 0 |
| dynamic | `firms.labour_inputs` | 7.62934e-06 | 5.94325e-08 | 0 |
| static | `households.states.saving_rates` | 7.44999e-09 | 5.83033e-08 | 0 |
| static | `households.states.consumption_weights` | 3.66252e-09 | 3.77041e-08 | 0 |

## Interpretation

This audit does not itself approve any dtype conversion. Observed integer ranges may omit future sentinel values or larger production-scale identifiers. Float32 cast error at isolated states also does not capture error propagation through repeated simulation steps. The next stage must therefore define explicit field selections and compare complete trajectories against the rolling-history float64 control.
