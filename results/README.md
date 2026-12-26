# Results of the article

Raw measurements, summaries and figures of the runs reported in the article. The results of the bachelor's thesis (Windows, version 1.0.0) are in `thesis/results/`.

**Experiments 1–5 and traced memory:** one uninterrupted session on 26 December 2026, started with `scripts/run_all_experiments.sh` at commit `f9a0aa4`, on a Mac Pro (2019, 28-core Intel Xeon W, 1.5 TB memory) with macOS 26.7.5, Python 3.12.16, NumPy 2.5.5, pandas 3.1.2 and psutil 7.2.2. The complete terminal output is in `run_log.txt`.

| Folder | Content | Tables and figures in the article |
|---|---|---|
| `experiment_01_selective_history/` | Runtime, resident memory, materialised data | Tables 3, 4 and 14 |
| `experiment_02_rolling_history/` | Runtime, resident memory | Figure 2 |
| `experiment_03_incremental_archival/` | Archive size, runtime, checkpoint intervals | Table 5, Figure 3 |
| `experiment_04_compact_representation/` | Range audit, trajectories, memory, runtime | Tables 6 and 15 |
| `experiment_05_equal_output/` | Runtime and memory at equal historical output | Table 7 |
| `memory_traced/` | Peak allocated memory (tracemalloc) | Tables 4 and 6 |
| `production_check/read_tracking/` | INET Oxford macromodel, deepest read per field, two population sizes | Table 8 |
| `production_check/scale_sweep/` | INET Oxford macromodel, history and step time for six population sizes | Table 9 |

**Production check:** same machine, NumPy 2.3.5 and Numba 0.62.1. The read tracking was run on 26 December 2026, the scale sweep on 24 December 2026.

Notes

- Compared with the output of the scripts, the folders of Experiments 1 and 2 were moved out of `results/development/` and renamed to `runtime/`, `memory/` and `figures/`, local paths were shortened, and the binary profiles of the production check were left out. No measured value was changed.
- Two labels in the `summary.txt` files of the production check are wrong, because the script was corrected afterwards: the model has one bank, not two, and in the scale sweep one step is three months, not four. No measurement is affected.
