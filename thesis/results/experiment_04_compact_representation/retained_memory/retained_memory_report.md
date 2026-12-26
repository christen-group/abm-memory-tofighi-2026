# Experiment 4 Retained-Memory Comparison

## Configuration

- Households: 2,000
- Individuals: 4,000
- Firms: 500
- Industries: 10
- Months: 240
- Random seed: 42

## Final Representation-Managed NumPy Payload

| Implementation | Static MiB | Permanent initial MiB | Working history MiB | Total MiB | Saving vs rolling |
|---|---:|---:|---:|---:|---:|
| `rolling_history` | 0.1299 | 0.5074 | 1.3962 | 2.0334 | 0.00% |
| `compact_integer` | 0.0745 | 0.5074 | 1.3962 | 1.9780 | 2.72% |
| `mixed_precision` | 0.0668 | 0.2575 | 0.7210 | 1.0453 | 48.59% |

## Main Comparisons

- Compact integer representation reduced the final retained payload by 2.72% relative to rolling history.
- Mixed precision reduced the final retained payload by 48.59% relative to rolling history.
- Mixed precision provided an additional reduction of 47.16% relative to compact integers alone.

## Largest Field-Level Reductions

| Category | Field | Rolling bytes | Mixed bytes | Absolute saving | Saving |
|---|---|---:|---:|---:|---:|
| working_history | `households.ts.consumption` | 480,000 | 240,000 | 240,000 | 50.00% |
| working_history | `households.ts.target_consumption` | 320,000 | 160,000 | 160,000 | 50.00% |
| working_history | `individuals.ts.employee_income` | 192,000 | 96,000 | 96,000 | 50.00% |
| permanent_initial | `households.ts.consumption` | 160,000 | 80,000 | 80,000 | 50.00% |
| permanent_initial | `households.ts.target_consumption` | 160,000 | 80,000 | 80,000 | 50.00% |
| working_history | `firms.ts.capital_purchases` | 160,000 | 80,000 | 80,000 | 50.00% |
| working_history | `firms.ts.capital_stock` | 80,000 | 40,000 | 40,000 | 50.00% |
| working_history | `firms.ts.used_capital` | 80,000 | 40,000 | 40,000 | 50.00% |
| working_history | `individuals.ts.reservation_wage` | 64,000 | 32,000 | 32,000 | 50.00% |
| permanent_initial | `firms.ts.capital_purchases` | 40,000 | 20,000 | 20,000 | 50.00% |
| permanent_initial | `firms.ts.capital_stock` | 40,000 | 20,000 | 20,000 | 50.00% |
| permanent_initial | `firms.ts.used_capital` | 40,000 | 20,000 | 20,000 | 50.00% |

## Measurement Boundary

The totals count unique NumPy array payloads explicitly retained by static agent state, permanent initial values, and bounded working histories. The same array object is counted only once. Python dictionary/list overhead, allocator overhead, temporary arrays created during calculations, process peak memory, and shared unchanged input infrastructure are not included.

These retained-payload figures should therefore be interpreted together with the separate process-level peak-memory and runtime benchmarks.
