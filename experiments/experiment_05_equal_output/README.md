# Experiment 5: equal historical output

Compares implementations that produce the **same historical output**: the complete
dynamic state of months 0..n, written in the same raw-snapshot file format of the
incremental archive. The cases differ only in retention (complete or rolling histories)
and in when the output is written.

| Case | Retention | Output |
|---|---|---|
| `baseline_no_output` | complete | none (reference, as in Experiment 2) |
| `rolling_no_output` | rolling | none (reference, as in Experiment 2) |
| `baseline_export_at_end` | complete | written after the run from the retained histories (as the INET Oxford macromodel writes HDF5 at the end) |
| `baseline_incremental_raw` | complete | raw snapshot every month |
| `rolling_incremental_raw` | rolling | raw snapshot every month |
| `rolling_incremental_delta12` | rolling | compressed XOR deltas, 12-month checkpoints |

All cases run in one session, each in a fresh Python process, 10 repetitions, with the
case order rotated between repetitions. Runtime and memory (resident memory sampled
every 0.001 s) are measured in separate runs. After the measured part, every archive is
read back month by month and hashed; the run stops with an error unless all output
cases wrote identical histories.

## Run

From the repository root:

```
python experiments/experiment_05_equal_output/run_05_all.py
```

Quick check: `--months 24 --repetitions 2`. Results go to
`results/experiment_05_equal_output/months_<n>/` (`raw/`, `summary.csv`, `summary.txt`).
