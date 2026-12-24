"""Measure history growth and historical access in the INET Oxford macromodel.

Production check for Tofighi & Christen, "Separating Active State from Historical
Output". Runs the unmodified macromodel (commit 76ac000, the version inspected in
the article) on the sample data shipped with it, and records per time step:

  - wall-clock time of the step,
  - retained history payload: sum of NumPy-array bytes in all TimeSeries lists
    (each distinct array counted once; scalars counted as 8 bytes),
  - historic() calls and the payload of the histories they hand out
    (the upper bound of what callers can materialise, as in the article's
    shape-based estimate),
  - process resident memory (if psutil is installed).

The model code is not changed: TimeSeries.historic is wrapped to count calls,
and a pre-hook takes the measurements at the start of every step.

Usage (from the folder that holds macro-main):
  uv run --project macro-main --with psutil python profile_macromodel.py \
      --macro-main macro-main --steps 60 --out profile_out

With the default data configuration one time step is 4 months, so 60 steps are
240 months, the longest duration in the article.
"""

from __future__ import annotations

import argparse
import cProfile
import csv
import gc
import io
import logging
import pstats
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    import psutil
except ImportError:  # memory column stays empty
    psutil = None


def payload_bytes(values) -> int:
    """Bytes of the NumPy arrays in a history list, each distinct array once."""
    seen = set()
    total = 0
    for v in values:
        if isinstance(v, np.ndarray):
            if id(v) not in seen:
                seen.add(id(v))
                total += v.nbytes
        elif isinstance(v, (int, float, np.number)):
            total += 8
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--macro-main", type=Path, required=True, help="path to the macro-main clone")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--country", default="FRA")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("profile_out"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.macro_main))
    args.out.mkdir(parents=True, exist_ok=True)
    logging.getLogger().setLevel(logging.ERROR)

    from macro_data import DataWrapper
    from macro_data.configuration_utils import default_data_configuration
    from macromodel.configurations import CountryConfiguration, SimulationConfiguration
    from macromodel.simulation import Simulation
    from macromodel.timeseries import TimeSeries

    # --- data from the sample raw data shipped with the macromodel -------------
    sample = args.macro_main / "tests" / "test_macro_data" / "unit" / "sample_raw_data"
    data_conf = default_data_configuration(countries=[args.country])
    data_conf.prune_date = None
    data = DataWrapper.from_config(configuration=data_conf, raw_data_path=sample, single_hfcs_survey=True)
    months_per_step = getattr(data_conf, "time_unit", None)

    # --- count historic() calls by call site and step --------------------------
    state = {"step": 0}
    calls_per_step = defaultdict(int)
    bytes_per_step = defaultdict(int)
    sites = defaultdict(lambda: [0, 0, 0])  # calls, bytes handed out, longest history
    original_historic = TimeSeries.historic

    def counted_historic(self, item):
        values = original_historic(self, item)
        frame = sys._getframe(1)
        site = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno} {frame.f_code.co_name} [{item}]"
        b = payload_bytes(values)
        s = sites[site]
        s[0] += 1
        s[1] += b
        s[2] = max(s[2], len(values))
        calls_per_step[state["step"]] += 1
        bytes_per_step[state["step"]] += b
        return values

    TimeSeries.historic = counted_historic

    # --- per-step measurements in a pre-hook -----------------------------------
    rows = []
    process = psutil.Process() if psutil else None
    last = {"t": None}

    def retained_history_bytes() -> tuple[int, int]:
        total, n_series = 0, 0
        for obj in gc.get_objects():
            if issubclass(type(obj), TimeSeries):  # type(), not isinstance: weak proxies
                n_series += 1
                for values in obj.dicts.values():
                    total += payload_bytes(values)
        return total, n_series

    def measure(simulation=None, year=None, month=None):
        now = time.perf_counter()
        step = state["step"]
        retained, n_series = retained_history_bytes()
        rows.append({
            "step": step,
            "months": step * months_per_step if months_per_step else "",
            "step_seconds": "" if last["t"] is None else now - last["t"],
            "retained_history_mib": retained / 2**20,
            "timeseries_objects": n_series,
            "historic_calls_previous_step": calls_per_step.get(step - 1, 0),
            "historic_payload_mib_previous_step": bytes_per_step.get(step - 1, 0) / 2**20,
            "rss_mib": process.memory_info().rss / 2**20 if process else "",
        })
        state["step"] += 1
        # measurement time is excluded from the next step's time
        last["t"] = time.perf_counter()

    configuration = SimulationConfiguration(
        country_configurations={args.country: CountryConfiguration()},
        t_max=args.steps,
        seed=args.seed,
    )
    simulation = Simulation.from_datawrapper(datawrapper=data, simulation_configuration=configuration)
    simulation.prehooks.append(measure)

    profiler = cProfile.Profile()
    t0 = time.perf_counter()
    profiler.enable()
    simulation.run()
    profiler.disable()
    total_seconds = time.perf_counter() - t0
    measure()  # state after the last step

    # --- write results ---------------------------------------------------------
    with open(args.out / "per_step.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # retained history per field at the end (largest first)
    fields = []
    for obj in gc.get_objects():
        if issubclass(type(obj), TimeSeries):
            owner = "unknown"
            for d in gc.get_referrers(obj):
                attrs = getattr(d, "__dict__", None)
                if isinstance(attrs, dict) and not isinstance(d, type):  # owner object itself (inline attributes)
                    key = next((k for k, v in attrs.items() if v is obj), None)
                    if key is not None:
                        owner = f"{type(d).__name__}.{key}"
                        break
                if isinstance(d, dict):
                    key = next((k for k, v in d.items() if v is obj), None)
                    holder = next((o for o in gc.get_referrers(d) if getattr(o, "__dict__", None) is d), None)
                    if key is not None and holder is not None:
                        owner = f"{type(holder).__name__}.{key}"
                        break
            for name, values in obj.dicts.items():
                fields.append((owner, name, len(values), payload_bytes(values)))
    with open(args.out / "retained_fields.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timeseries", "field", "values", "retained_mib"])
        for owner, name, n, b in sorted(fields, key=lambda r: -r[3]):
            writer.writerow([owner, name, n, b / 2**20])

    with open(args.out / "historic_sites.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["call_site", "calls", "payload_handed_out_mib", "longest_history"])
        for site, (n, b, longest) in sorted(sites.items(), key=lambda kv: -kv[1][1]):
            writer.writerow([site, n, b / 2**20, longest])

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
    stats.print_stats(40)
    (args.out / "cprofile_top40.txt").write_text(stream.getvalue())
    profiler.dump_stats(args.out / "profile.prof")

    with open(args.out / "summary.txt", "w") as f:
        f.write(f"macro-main: {args.macro_main.resolve()}\n")
        import platform
        from importlib.metadata import version
        f.write(f"python {platform.python_version()}, {platform.platform()}; "
                + ", ".join(f"{p} {version(p)}" for p in ("numpy", "numba", "llvmlite", "pandas", "scipy")) + "\n")
        f.write(f"steps: {args.steps}, months per step: {months_per_step}, country: {args.country}, seed: {args.seed}\n")
        f.write(f"total run time (with profiler): {total_seconds:.2f} s\n")
        f.write(f"retained history at end: {rows[-1]['retained_history_mib']:.2f} MiB\n")
        f.write(f"historic() calls: {sum(s[0] for s in sites.values())}, "
                f"payload handed out: {sum(s[1] for s in sites.values()) / 2**20:.2f} MiB\n")
    print((args.out / "summary.txt").read_text())


if __name__ == "__main__":
    main()
