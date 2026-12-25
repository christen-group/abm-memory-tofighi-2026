# Production check: history growth in the INET Oxford macromodel

`profile_macromodel.py` runs the unmodified INET Oxford macromodel at commit `76ac000`
(the version inspected in the article) on the sample data shipped with it, and records
per time step: step time, retained history payload in all `TimeSeries` objects,
`historic()` calls with the payload they hand out, and process memory. The model code is
not changed; `TimeSeries.historic` is wrapped to count calls.

## Run

```
git clone https://github.com/INET-Complexity/macro-main.git macro-main
git -C macro-main checkout 76ac000
(cd macro-main && uv sync --python 3.12)
uv run --project macro-main --with psutil python profile_macromodel.py --macro-main macro-main --steps 60 --out profile_out
```

The economic flows of the model are quarterly, so one time step is a quarter and 60 steps are 15 years.

On an Intel Mac, `uv sync` fails: torch 2.6 and the locked numba/llvmlite have no builds
for that platform. `requirements-macos-x86_64.txt` holds the locked versions with three
changes (numba 0.62.1, llvmlite 0.45.1, numpy 2.3.5) and without torch, which the model
does not import:

```
cd macro-main
rm -rf .venv
uv venv --python 3.12
uv pip install --python .venv --no-deps -r ../requirements-macos-x86_64.txt
cd ..
macro-main/.venv/bin/python profile_macromodel.py --macro-main macro-main --steps 60 --out profile_out
```

Read tracking (on by default) adds some overhead per step. For step times, run once more with
`--no-track-reads --out profile_out_timing`.

## Larger populations

`--scale` sets how many real persons one synthetic agent represents (macro-main default
10000; smaller means more agents). `--data-seed` fixes the random seed used to build the
synthetic population (macro-main otherwise uses the system time, so repeated runs differ
slightly). A sweep, without read tracking:

```
for s in 10000 5000 2000 1000 500 200 100; do
  macro-main/.venv/bin/python profile_macromodel.py --macro-main macro-main --steps 60 --scale $s --no-track-reads --out scale_$s
done
```

Memory grows with the population: at scale 1000 building the data alone needs more than 7 GB.

## Output (in `profile_out/`)

- `per_step.csv`: step, months, step time, retained history (MiB), `historic()` calls and payload handed out, resident memory
- `dependencies.csv`: for each field, the reads during the run and the deepest lookback any read reached (through any access path: `historic()`, attribute access, indexing, slicing, iteration); `initial()` counted separately; `values_needed` = max(2, deepest lookback + 1) and the retained payload that bounded retention would keep
- `retained_fields.csv`: retained history per agent type and field at the end, largest first
- `historic_sites.csv`: every `historic()` call site with calls, payload handed out and longest history
- `cprofile_top40.txt`, `profile.prof`: cProfile of the whole run
- `summary.txt` (with Python and package versions)
