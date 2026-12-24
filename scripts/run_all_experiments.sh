#!/usr/bin/env bash
# Runs Experiments 1-5 and the traced memory measurements one after the other,
# from a clean results folder, logs everything and packs results and logs into one zip.
# Usage (from the repository root): scripts/run_all_experiments.sh .venv/bin/python
# Nothing else should run on the machine meanwhile: the experiments measure runtime.
set -euo pipefail
PY="${1:-python3}"
cd "$(dirname "$0")/.."
if [ -d results ] && [ -n "$(ls -A results 2>/dev/null)" ]; then
  echo "results/ is not empty. Move it away first (for example: mv results results_old; mv logs logs_old)."; exit 1
fi
"$PY" -c "import numpy, psutil, pandas, matplotlib, pytest" || { echo "Missing packages: run  uv pip install --python .venv numpy psutil pandas matplotlib pytest"; exit 1; }
mkdir -p results logs
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="logs/run_all_${STAMP}.txt"
{
  echo "commit $(git rev-parse HEAD)"; date
  "$PY" -c "import sys, platform, numpy, pandas, psutil; print(sys.version); print(platform.platform()); print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'psutil', psutil.__version__, 'cpus', psutil.cpu_count(logical=False), psutil.cpu_count())"
  for e in experiment_01_selective_history/run_01_all.py experiment_02_rolling_history/run_02_all.py experiment_03_incremental_archival/run_03_all.py experiment_04_compact_representation/run_04_all.py experiment_05_equal_output/run_05_all.py memory_traced/run_traced.py; do
    echo; echo "=== $e  $(date)"
    "$PY" "experiments/$e"
  done
  echo; echo "all experiments done: $(date)"
} 2>&1 | tee "$LOG"
zip -qr "results_${STAMP}.zip" results logs
echo "Packed: results_${STAMP}.zip"
