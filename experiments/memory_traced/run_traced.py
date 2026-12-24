"""Traced allocation peaks (tracemalloc) for Experiments 1, 2 and 4.

Every run is a fresh Python process (traced_worker.py) with the configuration
of the original experiments: 2,000 households, 4,000 individuals, 500 firms,
10 industries, seed 42. The implementation order is rotated between
repetitions. Experiment 5 has its own traced mode in its worker.

Usage (from the repository root):
  python experiments/memory_traced/run_traced.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]

CONFIG = ["--households", "2000", "--individuals", "4000", "--firms", "500", "--industries", "10",
          "--consumption-window", "3", "--wage-markup-window", "6", "--reservation-wage-window", "6",
          "--unemployment-benefit", "1200.0", "--seed", "42"]

STUDIES = {
    "history_strategies": (["baseline", "selective_history", "rolling_history"], [12, 24, 60, 120, 240]),
    "compact_representation": (["rolling_history", "compact_integer", "mixed_precision"], [240]),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "memory_traced")
    args = parser.parse_args()

    rows = []
    for study, (implementations, durations) in STUDIES.items():
        for months in durations:
            for repetition in range(args.repetitions):
                shift = repetition % len(implementations)
                for implementation in implementations[shift:] + implementations[:shift]:
                    out = args.output / study / f"months_{months}" / f"{implementation}_rep{repetition:02d}.json"
                    if not out.exists():
                        print(f"{study}  {months:3d} months  rep {repetition}  {implementation}", flush=True)
                        subprocess.run(
                            [sys.executable, str(HERE / "traced_worker.py"),
                             "--implementation", implementation,
                             "--scenario", f"{study}_{months}_months",
                             "--months", str(months), "--repetition", str(repetition),
                             "--output", str(out), *CONFIG],
                            check=True, cwd=PROJECT_ROOT,
                        )
                    r = json.loads(out.read_text())
                    rows.append({"study": study, "months": months, "implementation": implementation,
                                 "repetition": repetition,
                                 "traced_peak_increase_mib": r["traced_peak_increase_mib"],
                                 "traced_final_increase_mib": r["traced_final_increase_mib"],
                                 "retained_arrays_mib": r["retained_arrays_mib"],
                                 "outputs": json.dumps(r["outputs"], sort_keys=True, default=str)})

    with open(args.output / "raw_traced.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    lines = [f"Traced allocation peaks (tracemalloc), {args.repetitions} repetitions", ""]
    for study, (implementations, durations) in STUDIES.items():
        for months in durations:
            for implementation in implementations:
                sel = [r for r in rows if r["study"] == study and r["months"] == months and r["implementation"] == implementation]
                peaks = [r["traced_peak_increase_mib"] for r in sel]
                q = statistics.quantiles(peaks, n=4, method="inclusive")
                summary.append({"study": study, "months": months, "implementation": implementation,
                                "traced_peak_median_mib": statistics.median(peaks),
                                "traced_peak_q1_mib": q[0], "traced_peak_q3_mib": q[2],
                                "traced_final_median_mib": statistics.median(r["traced_final_increase_mib"] for r in sel),
                                "retained_arrays_mib": sel[0]["retained_arrays_mib"],
                                "outputs_identical_across_repetitions": len({r["outputs"] for r in sel}) == 1})
                s = summary[-1]
                lines.append(f"{study:24s} {months:4d} months  {implementation:18s} peak {s['traced_peak_median_mib']:9.2f} MiB "
                             f"[{s['traced_peak_q1_mib']:.2f}, {s['traced_peak_q3_mib']:.2f}]  retained {s['retained_arrays_mib']:8.2f} MiB")
    with open(args.output / "summary_traced.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "summary_traced.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
