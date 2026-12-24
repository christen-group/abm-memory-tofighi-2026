"""Experiment 5: equal historical output, one session, interleaved order.

Runs every case of worker.py in a fresh Python process, first the runtime runs,
then the memory runs. The case order is rotated from repetition to repetition,
so that no case always runs first or last. Then summarises and checks that all
output cases wrote identical histories.

Usage (from the repository root):
  python experiments/experiment_05_equal_output/run_05_all.py
  python experiments/experiment_05_equal_output/run_05_all.py --months 24 --repetitions 2   # quick check
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from worker import CASES  # noqa: E402

CASE_ORDER = list(CASES)
OUTPUT_CASES = [c for c, (_, strategy, _) in CASES.items() if strategy is not None]


def quartiles(values: list[float]) -> tuple[float, float, float]:
    q = statistics.quantiles(values, n=4, method="inclusive")
    return q[0], statistics.median(values), q[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, default=240)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "experiment_05_equal_output")
    args = parser.parse_args()

    raw_directory = args.output / f"months_{args.months}" / "raw"
    raw_directory.mkdir(parents=True, exist_ok=True)
    archive_root = Path(tempfile.mkdtemp(prefix="exp05_archives_"))

    started = time.strftime("%Y-%m-%d %H:%M:%S")
    for mode in ("runtime", "memory", "traced"):
        for repetition in range(args.repetitions):
            shift = repetition % len(CASE_ORDER)
            order = CASE_ORDER[shift:] + CASE_ORDER[:shift]
            for case in order:
                result_file = raw_directory / f"{mode}_{case}_rep{repetition:02d}.json"
                if result_file.exists():
                    continue
                print(f"{time.strftime('%H:%M:%S')}  {mode:7s}  rep {repetition:2d}  {case}", flush=True)
                subprocess.run(
                    [
                        sys.executable, str(HERE / "worker.py"),
                        "--case", case, "--mode", mode,
                        "--months", str(args.months),
                        "--repetition", str(repetition),
                        "--archive-root", str(archive_root),
                        "--output", str(result_file),
                    ],
                    check=True,
                    cwd=PROJECT_ROOT,
                )

    results = [json.loads(p.read_text()) for p in sorted(raw_directory.glob("*.json"))]

    # --- equal output check ------------------------------------------------------
    digests = {r["output_digest"] for r in results if r["output_digest"] is not None}
    months_archived = {r["archived_months"] for r in results if r["archived_months"] is not None}
    equal_output = len(digests) == 1 and months_archived == {args.months + 1}

    # --- summary -----------------------------------------------------------------
    rows = []
    for case in CASE_ORDER:
        runtime = [r for r in results if r["case"] == case and r["mode"] == "runtime"]
        memory = [r for r in results if r["case"] == case and r["mode"] == "memory"]
        row = {"case": case, "repetitions": len(runtime)}
        for key in ("end_to_end_seconds", "simulation_seconds", "output_seconds"):
            q1, med, q3 = quartiles([r[key] for r in runtime])
            row[f"{key}_median"], row[f"{key}_q1"], row[f"{key}_q3"] = med, q1, q3
        q1, med, q3 = quartiles([r["peak_increase_mib"] for r in memory])
        row["peak_increase_mib_median"], row["peak_increase_mib_q1"], row["peak_increase_mib_q3"] = med, q1, q3
        row["final_increase_mib_median"] = statistics.median(r["final_increase_mib"] for r in memory)
        traced = [r for r in results if r["case"] == case and r["mode"] == "traced"]
        q1, med, q3 = quartiles([r["traced_peak_increase_mib"] for r in traced])
        row["traced_peak_mib_median"], row["traced_peak_mib_q1"], row["traced_peak_mib_q3"] = med, q1, q3
        row["retained_history_mib"] = runtime[0]["retained_history_mib"]
        row["archive_directory_mib"] = runtime[0]["archive_directory_mib"]
        row["archive_stored_dynamic_mib"] = runtime[0]["archive_stored_dynamic_mib"]
        rows.append(row)

    baseline_end = next(r for r in rows if r["case"] == "baseline_export_at_end")
    for row in rows:
        row["speedup_vs_baseline_export_at_end"] = (
            baseline_end["end_to_end_seconds_median"] / row["end_to_end_seconds_median"]
        )
        row["peak_ratio_vs_baseline_export_at_end"] = (
            baseline_end["peak_increase_mib_median"] / row["peak_increase_mib_median"]
        )
        row["traced_peak_ratio_vs_baseline_export_at_end"] = (
            baseline_end["traced_peak_mib_median"] / row["traced_peak_mib_median"]
        )

    summary_path = args.output / f"months_{args.months}" / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    info = results[0]
    report = [
        f"Experiment 5, equal historical output: {args.months} months, {args.repetitions} repetitions",
        f"started {started}, finished {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Python {info['python']}, NumPy {info['numpy']}, {info['platform']}, {info['logical_cpus']} logical CPUs",
        f"equal output across {len(OUTPUT_CASES)} output cases: {'YES' if equal_output else 'NO'}"
        f" ({len(digests)} distinct digest(s), archived months {sorted(months_archived)})",
        "",
        f"{'case':30s} {'end-to-end s':>13s} {'output s':>9s} {'RSS peak':>9s} {'traced peak':>12s} {'archive MiB':>12s} {'speedup':>8s} {'traced ratio':>12s}",
    ]
    for row in rows:
        report.append(
            f"{row['case']:30s} {row['end_to_end_seconds_median']:13.3f} {row['output_seconds_median']:9.3f} "
            f"{row['peak_increase_mib_median']:9.2f} {row['traced_peak_mib_median']:12.2f} "
            f"{(row['archive_directory_mib'] or 0):12.2f} {row['speedup_vs_baseline_export_at_end']:8.2f} "
            f"{row['traced_peak_ratio_vs_baseline_export_at_end']:12.2f}"
        )
    report.append("")
    report.append("speedup and traced ratio: relative to baseline_export_at_end (same historical output); "
                  "RSS peak: operating-system resident memory; traced peak: Python and NumPy allocations (tracemalloc)")
    text = "\n".join(report)
    (args.output / f"months_{args.months}" / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    if not equal_output:
        sys.exit("Output cases did not write identical histories.")


if __name__ == "__main__":
    main()
