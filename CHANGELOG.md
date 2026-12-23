# Changelog

Versions follow [Semantic Versioning](https://semver.org/). Each GitHub release is archived on Zenodo.

## [1.0.0] – 2026-12

First public release, accompanying the manuscript submitted to *The Art, Science, and Engineering of Programming* (and its arXiv preprint, arXiv:2612.34836).

### Added
- `README.md`, `LICENSE` (MIT), `CITATION.cff`, `CHANGELOG.md`.

### Unchanged
- Prototype, tests, experiment scripts, and measured values are identical to the `thesis-submission` state (commit `eebf581`).

### Changed
- Results: the local path of the Python interpreter recorded with each measurement (in the raw CSV files and their environment metadata) is replaced by `python.exe`, to remove a personal user name. No measured value is changed.
