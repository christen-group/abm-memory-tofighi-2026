#!/usr/bin/env bash
# Runs Experiments 1-5 one after the other, from a clean results folder, and logs everything.
# Usage (from the repository root): scripts/run_all_experiments.sh .venv/bin/python
# Nothing else should run on the machine meanwhile: the experiments measure runtime.
set -euo pipefail
PY="${1:-python3}"
cd "$(dirname "$0")/.."
if [ -d results ] && [ -n "$(ls -A results 2>/dev/null)" ]; then
  echo "results/ is not empty. Use a fresh clone (or move results/ away) so that no earlier result is reused."; exit 1
fi
mkdir -p results logs
LOG="logs/run_all_$(date +%Y%m%d_%H%M%S).txt"
{
  echo "commit $(git rev-parse HEAD)"; date
  "$PY" -c "import sys, platform, numpy, psutil; print(sys.version); print(platform.platform()); print('numpy', numpy.__version__, 'psutil', psutil.__version__, 'cpus', psutil.cpu_count(logical=False), psutil.cpu_count())"
  for e in 01_selective_history/run_01_all.py 02_rolling_history/run_02_all.py 03_incremental_archival/run_03_all.py 04_compact_representation/run_04_all.py 05_equal_output/run_05_all.py; do
    echo; echo "=== experiment_$e  $(date)"
    "$PY" "experiments/experiment_$e"
  done
  echo; echo "all experiments done: $(date)"
} 2>&1 | tee "$LOG"
