# Memory-Aware Programming Patterns for Agent-Based Economic Models

Prototype, validation suites, benchmark scripts, and results accompanying:

> **Separating Active State from Historical Output: Memory-Aware Programming Patterns for Agent-Based Economic Models**
> Soheyla Tofighi and Patrik Christen (2026). Preprint: [arXiv:2612.34836](https://arxiv.org/abs/2612.34836).

Archived code and data: [doi:10.5281/zenodo.25582669](https://doi.org/10.5281/zenodo.25582669) (all versions).

This repository is also the software companion to Soheyla Tofighi's bachelor's thesis, [*Memory-Aware Programming for Large-Scale Agent-Based Economic Models*](https://studierendenprojekte.wirtschaft.fhnw.ch/en/view/5094) (FHNW University of Applied Sciences and Arts Northwestern Switzerland, 2026).

---

## Overview

A standalone, array-based economic agent-based model (households, firms, individuals; NumPy structure-of-arrays) that reproduces the data structures and temporal access patterns identified by static inspection of the [INET Oxford macromodel](https://github.com/INET-Complexity/macro-main) (commit `76ac000`), while simplifying its economic behaviour. Four memory-aware strategies are compared against a full-history baseline:

| Experiment | Strategy | Main result at 240 months |
|---|---|---|
| 1 | Selective historical access | Logically required historical payload −99.17 %; median runtime −18.94 % |
| 2 | Bounded rolling histories | Retained history 122.27 MiB → 1.396 MiB (−98.86 %); 9.33× faster than baseline (no archival) |
| 3 | Incremental archival (raw, compressed, XOR-delta, checkpointed XOR-delta) | Full trajectory preserved outside active memory; 12-month checkpoints make late-state access 11.4× faster for +0.42 % storage |
| 4 | Compact numeric representation (compact integers, mixed precision) | Retained array payload −48.59 %; peak resident-memory increase −34.89 %; max. relative L2 deviation 5.41 × 10⁻⁶ |

## Repository structure

```text
prototype/            Model (agents, time series, simulation), variants, archival, benchmarking
  agents/             Households, firms, individuals (NumPy arrays)
  timeseries.py       Baseline TimeSeries (complete histories)
  variants/           selective_history.py, rolling_history.py, compact_representation.py
  archival/           Snapshot layout, raw/compressed/XOR-delta/checkpointed archives, file archive
  benchmarking/       Runtime and memory workers, repeated runners, plotting
experiments/          One package per experiment (run_0X_all.py drives tests, benchmarks, analysis)
tests/                Correctness and equivalence tests (pytest)
results/              Raw measurements, summaries, and figures for Experiments 1–4
documentation/        Detailed design and methodology notes per experiment
```

## Reproducing the results

Python 3.12 is required (the results were produced with Python 3.12.10 and NumPy 2.5.1 on Windows 11).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy psutil matplotlib pytest
```

Run the test suite:

```bash
python -m pytest tests
```

Run each experiment from the repository root (tests, benchmarks, and analysis):

```bash
python -m experiments.experiment_01_selective_history.run_01_all
python -m experiments.experiment_02_rolling_history.run_02_all
python -m experiments.experiment_03_incremental_archival.run_03_all
python -m experiments.experiment_04_compact_representation.run_04_all
```

Experiments 1 and 2 accept `--steps` (e.g. `--steps analysis`) to rerun only selected stages; see the docstrings in each `run_0X_all.py` and the notes in `documentation/`. Runtime and memory values depend on hardware and operating system; correctness checks and payload measurements are deterministic for the fixed seed (42).

## How to cite

Please cite both the article and the archived software release (see `CITATION.cff`).

## License

MIT License (see `LICENSE`).
