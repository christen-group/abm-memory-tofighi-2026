# Memory-Aware Programming Patterns for Agent-Based Economic Models

Prototype, validation suites, benchmark scripts, and results accompanying:

> **Separating Active State from Historical Output: Memory-Aware Programming Patterns for Agent-Based Economic Models**
> Soheyla Tofighi and Patrik Christen (2026). Preprint: [arXiv:2612.34836](https://arxiv.org/abs/2612.34836).

Archived code and data: [doi:10.5281/zenodo.25582669](https://doi.org/10.5281/zenodo.25582669) (all versions).

This repository is also the software companion to Soheyla Tofighi's bachelor's thesis, [*Memory-Aware Programming for Large-Scale Agent-Based Economic Models*](https://studierendenprojekte.wirtschaft.fhnw.ch/en/view/5094) (FHNW University of Applied Sciences and Arts Northwestern Switzerland, 2026).

---

## Overview

A standalone, array-based economic agent-based model (households, firms, individuals; NumPy structure-of-arrays) that reproduces the data structures and temporal access patterns identified by static inspection of the [INET Oxford macromodel](https://github.com/INET-Complexity/macro-main) (commit `76ac000`), while simplifying its economic behaviour. Four memory-aware strategies are compared against a full-history baseline, and bounded histories are also compared at equal historical output:

| Experiment | Strategy | Main result at 240 months |
|---|---|---|
| 1 | Selective historical access | Logically required historical payload −99.17 %; median runtime −12.94 % |
| 2 | Bounded rolling histories | Retained history 122.27 MiB → 1.396 MiB (−98.86 %); 15.79× faster than the baseline (without archival) |
| 3 | Incremental archival (raw, compressed, XOR-delta, checkpointed XOR-delta) | Full trajectory preserved outside active memory; 12-month checkpoints make late-state access 19.66× faster for +0.43 % storage |
| 4 | Compact numeric representation (compact integers, mixed precision) | Retained array payload −49.91 %; peak allocated memory −48.49 %; median runtime +39.01 %; max. relative L2 deviation 4.57 × 10⁻⁷ |
| 5 | Rolling histories with incremental archival, same historical output as the baseline | 5.19× faster; peak allocated memory 39.2× lower |

A production check measures how much history the unmodified INET Oxford macromodel retains and how far back it reads: keeping only the values within the observed lookback would reduce the retained history by 96.5 %.

These are the results of the current version on a Mac Pro (see `CHANGELOG.md`; it will be released as 1.1.0). The results of the bachelor's thesis (Windows, version 1.0.0) are kept separately in `thesis/`.

## Repository structure

```text
prototype/            Model (agents, time series, simulation), variants, archival, benchmarking
  agents/             Households, firms, individuals (NumPy arrays)
  timeseries.py       Baseline TimeSeries (complete histories)
  variants/           selective_history.py, rolling_history.py, compact_representation.py
  archival/           Snapshot layout, raw/compressed/XOR-delta/checkpointed archives, file archive
  benchmarking/       Runtime and memory workers, repeated runners, plotting
experiments/          One package per experiment (run_0X_all.py drives tests, benchmarks, analysis)
production_check/     Measurement script for the unmodified INET Oxford macromodel
scripts/              One script that runs all experiments
tests/                Correctness and equivalence tests (pytest)
results/              Raw measurements, summaries, and figures of the article (see results/README.md)
thesis/               Results and documentation of the bachelor's thesis, unchanged since version 1.0.0
```

## Reproducing the results

Python 3.12 is required (the results were produced with Python 3.12.16 and NumPy 2.5.5 on macOS 26.7.5).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy psutil pandas matplotlib pytest
```

Run the test suite:

```bash
python -m pytest tests
```

Run everything in one session (about 45 minutes on the Mac Pro; needs an empty or absent `results/` folder, so move the existing one away first):

```bash
mv results results_published
scripts/run_all_experiments.sh .venv/bin/python
```

Or run each experiment from the repository root (tests, benchmarks, and analysis):

```bash
python -m experiments.experiment_01_selective_history.run_01_all
python -m experiments.experiment_02_rolling_history.run_02_all
python -m experiments.experiment_03_incremental_archival.run_03_all
python -m experiments.experiment_04_compact_representation.run_04_all
python -m experiments.experiment_05_equal_output.run_05_all
```

Experiments 1 and 2 accept `--steps` (e.g. `--steps analysis`) to rerun only selected stages; see the docstrings in each `run_0X_all.py` and the notes in `thesis/documentation/`. Runtime and memory values depend on hardware and operating system; correctness checks and payload measurements are deterministic for the fixed seed (42).

## How to cite

Please cite both the article and the archived software release (see `CITATION.cff`).

## License

MIT License (see `LICENSE`).
