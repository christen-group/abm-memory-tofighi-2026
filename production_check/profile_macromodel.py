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

With --track-reads (default), every history list is replaced by a sequence that
records how far back it is read, through any access path (historic(), direct
attribute access, indexing, slicing, iteration, conversion with np.array).
initial() is recorded separately, because a rolling history keeps the initial
value apart. The result, dependencies.csv, gives for each field the deepest
lookback that any read reached; retention derived from it is the production
counterpart of the rolling history in the article.

Usage (from the folder that holds macro-main):
  uv run --project macro-main --with psutil python profile_macromodel.py \
      --macro-main macro-main --steps 60 --out profile_out

The economic flows of the model are quarterly, so one time step is a quarter and
60 steps are 15 years.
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

from collections.abc import MutableSequence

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


class TrackedHistory(MutableSequence):
    """A history list that records the deepest lookback of every read."""

    __slots__ = ("data", "record")

    def __init__(self, data, record):
        self.data = data
        self.record = record  # dict: reads, max_lag, whole_reads

    def _note(self, lag):
        r = self.record
        r["reads"] += 1
        if lag > r["max_lag"]:
            r["max_lag"] = lag
        if lag >= len(self.data) - 1 and len(self.data) >= 10:
            r["whole_reads"] += 1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        n = len(self.data)
        if isinstance(index, slice):
            positions = range(*index.indices(n))
            if len(positions):
                self._note(n - 1 - min(positions))
        else:
            i = index + n if index < 0 else index
            self._note(n - 1 - i)
        return self.data[index]

    def __iter__(self):
        if self.data:
            self._note(len(self.data) - 1)
        return iter(self.data)

    def __setitem__(self, index, value):
        self.data[index] = value

    def __delitem__(self, index):
        del self.data[index]

    def insert(self, index, value):
        self.data.insert(index, value)

    def append(self, value):
        self.data.append(value)

    def __repr__(self):
        return repr(self.data)


def raw(values):
    """The underlying list, so that measuring does not count as a read."""
    return values.data if isinstance(values, TrackedHistory) else values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--macro-main", type=Path, required=True, help="path to the macro-main clone")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--country", default="FRA")
    parser.add_argument("--seed", type=int, default=0, help="simulation seed")
    parser.add_argument("--scale", type=int, default=10_000,
                        help="real persons per synthetic agent (macro-main default 10000; smaller = more agents)")
    parser.add_argument("--data-seed", type=int, default=0,
                        help="seed for building the synthetic population (macro-main default: system time)")
    parser.add_argument("--out", type=Path, default=Path("profile_out"))
    parser.add_argument("--no-track-reads", dest="track_reads", action="store_false",
                        help="do not record read depths (plain lists, as in the model)")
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
    data_conf = default_data_configuration(
        countries=[args.country],
        scale=args.scale,
        seed=args.data_seed,
    )
    data_conf.prune_date = None
    data = DataWrapper.from_config(configuration=data_conf, raw_data_path=sample, single_hfcs_survey=True)
    months_per_step = 3  # economic flows are quarterly; the calendar of macro-main itself advances by time_unit = 4 months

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
        b = payload_bytes(raw(values))
        s = sites[site]
        s[0] += 1
        s[1] += b
        s[2] = max(s[2], len(raw(values)))
        calls_per_step[state["step"]] += 1
        bytes_per_step[state["step"]] += b
        return values

    TimeSeries.historic = counted_historic

    # --- read tracking ---------------------------------------------------------
    records = {}  # (id of TimeSeries, field) -> record
    initial_reads = defaultdict(int)

    def record_for(ts_obj, field):
        return records.setdefault((id(ts_obj), field), {"reads": 0, "max_lag": -1, "whole_reads": 0})

    def wrap_all():
        for obj in gc.get_objects():
            if issubclass(type(obj), TimeSeries):
                for field, values in list(obj.dicts.items()):
                    if not isinstance(values, TrackedHistory):
                        obj.dicts[field] = TrackedHistory(values, record_for(obj, field))

    if args.track_reads:
        original_initial = TimeSeries.initial

        def tracked_initial(self, item):
            initial_reads[(id(self), item)] += 1
            return raw(self.dicts[item])[0]

        TimeSeries.initial = tracked_initial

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
                    total += payload_bytes(raw(values))
        return total, n_series

    def measure(simulation=None, year=None, month=None):
        now = time.perf_counter()
        if args.track_reads:
            wrap_all()  # also series created since the last step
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
    if args.track_reads:
        wrap_all()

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
    dependencies = []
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
                plain = raw(values)
                nbytes = payload_bytes(plain)
                fields.append((owner, name, len(plain), nbytes))
                if args.track_reads:
                    r = records.get((id(obj), name), {"reads": 0, "max_lag": -1, "whole_reads": 0})
                    n = len(plain)
                    keep = max(2, r["max_lag"] + 1)  # current and previous, as in the article
                    per_value = nbytes / n if n else 0.0
                    dependencies.append({
                        "timeseries": owner, "field": name, "values": n,
                        "retained_mib": nbytes / 2**20,
                        "reads": r["reads"], "deepest_lookback": r["max_lag"],
                        "whole_history_reads": r["whole_reads"],
                        "initial_reads": initial_reads.get((id(obj), name), 0),
                        "read_via_historic": any(f"[{name}]" in site for site in sites),
                        "values_needed": min(n, keep),
                        "bounded_mib": min(n, keep) * per_value / 2**20,
                    })
    with open(args.out / "retained_fields.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timeseries", "field", "values", "retained_mib"])
        for owner, name, n, b in sorted(fields, key=lambda r: -r[3]):
            writer.writerow([owner, name, n, b / 2**20])

    if args.track_reads:
        with open(args.out / "dependencies.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dependencies[0]))
            writer.writeheader()
            writer.writerows(sorted(dependencies, key=lambda d: -d["retained_mib"]))
        bounded = sum(d["bounded_mib"] for d in dependencies)
        whole = [d for d in dependencies if d["whole_history_reads"] > 0]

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
        f.write(f"steps: {args.steps}, months per step: {months_per_step}, country: {args.country}, seed: {args.seed}, "
                f"scale: {args.scale}, data seed: {args.data_seed}\n")
        pops = {}
        try:
            country = next(iter(simulation.countries.values()))
            for name in ("individuals", "households", "firms", "banks"):
                agent = getattr(country, name, None)
                if agent is None:
                    continue
                n = max(getattr(agent, "n_transactors_buy", 0) or 0, getattr(agent, "n_transactors_sell", 0) or 0)
                if not n and hasattr(agent, "ts"):
                    n = max((len(raw(v)[-1]) for v in agent.ts.dicts.values()
                             if len(raw(v)) and isinstance(raw(v)[-1], np.ndarray) and raw(v)[-1].ndim >= 1), default=None)
                if n is not None:
                    pops[name] = int(n)
        except Exception as error:  # counts are informative only
            pops["error"] = repr(error)
        f.write(f"agents: {pops}\n")
        f.write(f"total run time (with profiler): {total_seconds:.2f} s\n")
        f.write(f"retained history at end: {rows[-1]['retained_history_mib']:.2f} MiB\n")
        f.write(f"historic() calls: {sum(s[0] for s in sites.values())}, "
                f"payload handed out: {sum(s[1] for s in sites.values()) / 2**20:.2f} MiB\n")
        if args.track_reads:
            f.write(f"read tracking: retention from deepest lookback (at least 2 values): {bounded:.2f} MiB; "
                    f"fields read over their whole history: {len(whole)} "
                    f"({sum(d['retained_mib'] for d in whole):.2f} MiB retained)\n")
    print((args.out / "summary.txt").read_text())


if __name__ == "__main__":
    main()
