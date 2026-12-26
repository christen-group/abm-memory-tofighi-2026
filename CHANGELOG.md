# Changelog

Versions follow [Semantic Versioning](https://semver.org/). Each GitHub release is archived on Zenodo under the concept DOI [10.5281/zenodo.25582669](https://doi.org/10.5281/zenodo.25582669) (v1.0.0: [10.5281/zenodo.25582670](https://doi.org/10.5281/zenodo.25582670)).

## [Unreleased]

To be released as 1.1.0 when the revised article is submitted.

### Added
- Experiment 5: runtime and memory at equal historical output.
- Allocation tracing (tracemalloc) for Experiments 1, 2, 4 and 5.
- Production check: history growth, deepest reads and larger populations in the unmodified INET Oxford macromodel.
- `scripts/run_all_experiments.sh`: all experiments in one session, with log.
- `results/`: results of the complete rerun on a Mac Pro (26 December 2026) and of the production check.

### Changed
- The results and documentation of the bachelor's thesis (Windows, version 1.0.0) moved unchanged from `results/` and `documentation/` to `thesis/`.

### Fixed
- Prototype: desired labour now follows the month-to-month change of demand. Before, demand relative to its *initial* level was multiplied in every month, so labour demand grew to about 10^38 within 240 months. Only `desired_labour_inputs` and `labour_inputs` are affected; the other nine dynamic fields agree with the previous version to a relative difference below 1e-14.
- Mixed precision: `desired_labour_inputs` and `labour_inputs` are now stored as `float32` as well, because their values lie within its range after the correction. All 13 audited floating-point fields are `float32`.
- Production check: one time step of the INET macromodel is a quarter, so 60 steps are 15 years (not 240 months). The summary counts the banks correctly.

## [1.0.0] – 2026-12

First public release, accompanying the arXiv preprint arXiv:2612.34836.

### Added
- `README.md`, `LICENSE` (MIT), `CITATION.cff`, `CHANGELOG.md`.

### Unchanged
- Prototype, tests, experiment scripts, and measured values are identical to the `thesis-submission` state (commit `eebf581`).

### Changed
- Results: the local path of the Python interpreter recorded with each measurement (in the raw CSV files and their environment metadata) is replaced by `python.exe`, to remove a personal user name. No measured value is changed.
