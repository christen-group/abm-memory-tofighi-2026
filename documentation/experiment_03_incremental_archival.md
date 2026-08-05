# Experiment 3: Incremental Historical Archival

## 1. Objective and Motivation

Experiment 2 demonstrated that the active memory footprint of the
prototype can be bounded by retaining only the historical periods
required by current model calculations. However, economic simulations
may still require the complete historical trajectory for later
analysis, validation, visualisation, or comparison between scenarios.

Retaining the complete trajectory inside the active time-series
structures would reverse the principal memory benefit of the rolling
history design. Experiment 3 therefore investigates whether the
complete simulation history can instead be preserved incrementally
outside the active computational working set.

The experiment separates two responsibilities:

1. Active computational history, which contains only the periods
   required by current model operations.
2. Persistent historical output, which preserves the complete
   trajectory on disk.

The research question for this experiment is:

> To what extent can incremental snapshot and delta-based archival
> preserve the complete trajectory of an Oxford-inspired economic
> agent-based model while limiting active memory usage and balancing
> archive size, output overhead, and reconstruction cost?

## 2. Observed Baseline Behaviour

The Oxford model provides multiple `save_to_h5()` methods and stores
time-series histories in structures that can later be converted into
complete arrays and written to HDF5.

The reviewed implementation did not expose a general incremental
history-writing mechanism in which completed periods are removed from
active memory after being persisted. No configured compression,
resizable chunked history datasets, or systematic delta-based
historical representation was identified in the inspected paths.

Within the prototype, the original baseline time-series implementation
similarly retains every appended period in memory. Experiment 2
replaced this behaviour with bounded rolling histories, but this means
that periods outside the active retention window are no longer
available from the model itself.

Experiment 3 addresses this limitation by adding an independent archive
observer to the rolling-history implementation.

## 3. Hypothesis

Incremental file-backed archival is expected to preserve the complete
trajectory without requiring the model to retain every historical
period in active memory.

The following trade-offs are expected:

- Raw snapshots should provide the fastest and simplest archival and
  reconstruction behaviour but require the greatest storage space.
- Compressed snapshots should reduce storage requirements while adding
  compression and decompression overhead.
- XOR delta encoding may reduce storage further when consecutive model
  states contain similar binary representations, but it requires the
  preceding state during encoding and reconstruction.
- Uncheckpointed delta archives may provide poor random historical
  access because all preceding deltas must be replayed.
- Periodic full checkpoints should improve random access at the cost of
  slightly greater archive size.
- Delta-based strategies should retain at most one previous raw
  snapshot during archival rather than the complete trajectory.

## 4. Implemented Design

### 4.1 Snapshot Definition

A snapshot represents the dynamic model state at the end of one
simulation month.

The archive captures the current value of every registered time-series
field for:

- firms;
- households;
- individuals.

Static arrays, identifiers, mappings, and configuration-dependent
structures are stored separately once rather than duplicated in every
monthly snapshot.

Month zero is archived before the first simulation step. Each completed
simulation month is then recorded immediately. A simulation lasting
`n` months therefore produces `n + 1` archived states.

### 4.2 Deterministic Binary Layout

A deterministic `SnapshotLayout` defines:

- field ordering;
- array data types;
- array shapes;
- byte offsets;
- total payload size.

Each snapshot is converted into a fixed binary payload. Reconstruction
validates field names, data types, shapes, and payload lengths.

The same binary layout is used by every archive strategy so that storage
and performance comparisons are based on identical model information.

### 4.3 Archive Strategies

Five benchmark cases are evaluated.

#### No archive

The rolling-history model runs without historical output. This provides
the control measurement for simulation runtime and process memory.

#### Raw snapshots

Every complete dynamic snapshot is written directly to disk without
compression.

#### Compressed snapshots

Every complete dynamic snapshot is compressed independently using the
same configured compression level.

#### Compressed XOR deltas

Month zero is stored as a complete compressed snapshot. Each later
state is represented by a bitwise XOR between the current and preceding
raw payload. The XOR payload is then compressed.

Bitwise XOR is used instead of numerical subtraction so that floating-
point and integer arrays can be reconstructed exactly at the byte
level.

#### Checkpointed compressed XOR deltas

The archive periodically stores a complete compressed snapshot.
Intermediate months are represented as compressed XOR deltas.

The primary duration benchmark uses a checkpoint interval of 12 months.

### 4.4 Incremental File Format

The prototype archive uses a simple directory-based format containing:

- a JSON manifest;
- one static-state payload;
- one binary file per archived month.

Each monthly entry is written immediately. The complete historical
trajectory is therefore not accumulated inside a Python list or
in-memory archive object.

The manifest is updated atomically. A retry mechanism handles temporary
Windows file-access conflicts during replacement of the manifest file.

This format prioritises implementation clarity and experimental control.
It is not proposed as the final production storage format for the Oxford
model.

## 5. Correctness Validation

The archive implementation is covered by automated tests for:

- deterministic snapshot encoding and decoding;
- independence of captured snapshots from later model updates;
- separate storage of static and dynamic state;
- validation of missing fields, incorrect shapes, incorrect data types,
  and damaged payloads;
- exact reconstruction for all four archive strategies;
- expected snapshot, delta, and checkpoint record patterns;
- rejection of non-consecutive archive writes;
- reopening file-backed archives;
- sequential reconstruction of the complete trajectory;
- read-only behaviour of reopened archives.

Correctness is also checked during every benchmark repetition.

The benchmark verifies that:

- all strategies produce the same final model-state digest;
- final aggregate outputs are identical;
- archived dynamic state is reconstructed exactly;
- archived static state is reconstructed exactly;
- archive sizes remain deterministic between repetitions;
- every run contains the expected `n + 1` states.

## 6. Experimental Setup

### 6.1 Model Configuration

The principal benchmark configuration is:

| Parameter | Value |
|---|---:|
| Households | 2,000 |
| Individuals | 4,000 |
| Firms | 500 |
| Industries | 10 |
| Consumption window | 3 months |
| Wage-markup window | 6 months |
| Reservation-wage window | 6 months |
| Unemployment benefit | 1,200 |
| Random seed | 42 |
| Compression level | 6 |
| Checkpoint interval | 12 months |

The rolling-history implementation from Experiment 2 is used for every
strategy. Only the archival observer changes.

### 6.2 Duration Benchmark

The archive strategies are evaluated for:

- 12 months;
- 24 months;
- 60 months;
- 120 months;
- 240 months.

Each duration and strategy combination is measured ten times in a fresh
Python process.

This produces:

> 5 durations × 5 strategies × 10 repetitions = 250 measurements.

Strategy execution order is rotated between repetitions to reduce
systematic ordering effects.

### 6.3 Runtime and Storage Metrics

The duration benchmark records:

- model-step time;
- complete simulation-loop time;
- end-to-end simulation and archival time;
- archival time per recorded state;
- raw represented trajectory size;
- stored dynamic archive size;
- static payload size;
- complete payload size;
- total directory size;
- compression ratio;
- full sequential reconstruction time;
- single-month reconstruction time.

The no-archive case acts as the runtime control.

### 6.4 Memory Benchmark

The memory benchmark evaluates the 240-month configuration using ten
fresh-process repetitions per strategy.

It records:

- baseline process resident memory;
- peak process resident memory;
- final process resident memory;
- peak increase relative to process baseline;
- final increase relative to process baseline;
- retained rolling-history array memory;
- explicitly buffered archive state;
- archive size on disk.

Process memory is sampled at short intervals and should therefore be
interpreted as sampled peak resident memory rather than exact physical
memory traffic.

## 7. Results

### 7.1 Archive Size

Archive size increased with simulation duration for all four historical
archive strategies. At 240 months, the represented dynamic trajectory
contained 122.272 MiB of uncompressed array data.

| Strategy | Stored dynamic history | Reduction relative to raw |
|---|---:|---:|
| Raw snapshots | 122.272 MiB | 0.00% |
| Compressed snapshots | 107.759 MiB | 11.87% |
| Compressed XOR deltas | 102.534 MiB | 16.14% |
| Checkpointed XOR deltas | 102.969 MiB | 15.79% |

Independent compression of complete snapshots reduced the stored
dynamic history by 11.87% relative to raw snapshots.

Compressed XOR deltas reduced storage by 16.14% relative to raw
snapshots. However, the additional reduction beyond independently
compressed snapshots was only 4.85%. Most of the achieved size reduction
therefore resulted from ordinary compression rather than from delta
encoding itself.

The checkpointed delta archive used 0.424% more dynamic storage than the
uncheckpointed delta archive when using the primary checkpoint interval
of 12 months. This represented only a small storage cost for improved
historical access.

### 7.2 Archival Runtime Overhead

The median 240-month end-to-end measurements were:

| Strategy | Median end-to-end time | Absolute overhead relative to no archive |
|---|---:|---:|
| No archive | 0.277 s | 0.000 s |
| Raw snapshots | 1.679 s | 1.401 s |
| Compressed snapshots | 8.696 s | 8.419 s |
| Compressed XOR deltas | 13.448 s | 13.171 s |
| Checkpointed XOR deltas | 13.360 s | 13.082 s |

Raw snapshots provided the lowest archival overhead. Independent
compression substantially increased execution time, while delta
encoding introduced a further cost for constructing, compressing, and
writing XOR payloads.

The checkpointed and uncheckpointed delta strategies had similar
end-to-end runtime in the principal benchmark. Full checkpoint entries
avoid XOR construction for checkpoint months, but their payloads are
larger than compressed deltas.

Percentage overheads are not emphasised because the rolling-history
control completes very quickly. Small absolute additions therefore
produce extremely large percentage values. Absolute additional seconds
provide the more meaningful practical comparison.

### 7.3 Reconstruction Performance

At 240 months, late single-month access for the uncheckpointed delta
archive required a median of 2.238 seconds. The primary checkpointed
strategy required 0.133 seconds for the same type of access.

The 12-month checkpointed strategy was therefore approximately 16.79
times faster than uncheckpointed delta in the main duration benchmark.

Uncheckpointed random access becomes increasingly expensive because the
archive must reconstruct the state by replaying the preceding delta
chain. A checkpointed archive can begin reconstruction from the nearest
earlier complete snapshot.

Full sequential reconstruction behaves differently. The sequential
decoder already processes each archive entry exactly once, so
checkpoints do not avoid processing the complete trajectory. Their
principal benefit is therefore random historical access rather than
full sequential reconstruction.

### 7.4 Process Memory

The 240-month memory benchmark produced the following median results:

| Strategy | Peak RSS increase | Retained rolling arrays | Explicit archive buffer |
|---|---:|---:|---:|
| No archive | 3.879 MiB | 1.396 MiB | 0.000 MiB |
| Raw snapshots | 5.920 MiB | 1.396 MiB | 0.000 MiB |
| Compressed snapshots | 6.809 MiB | 1.396 MiB | 0.000 MiB |
| Compressed XOR deltas | 7.695 MiB | 1.396 MiB | 0.507 MiB |
| Checkpointed XOR deltas | 7.703 MiB | 1.396 MiB | 0.507 MiB |

All five strategies retained exactly the same 1.396 MiB of bounded
rolling-history arrays. Writing the complete 241-state trajectory to
disk therefore did not cause the active model history to grow again.

The raw and compressed-snapshot strategies retained no previous dynamic
snapshot. Both delta strategies retained exactly one previous raw
snapshot, corresponding to 0.507 MiB.

For the delta strategies, the rolling arrays and explicit archive buffer
together occupied approximately 1.904 MiB. The complete trajectory was
stored externally rather than accumulated in active model memory.

The higher sampled resident-memory values for compressed and delta
strategies reflect temporary compression buffers, binary payloads,
Python allocator behaviour, and operating-system memory management. The
retained-array and explicit-buffer measurements more directly represent
the architectural storage requirements.

### 7.5 Checkpoint-Interval Trade-Off

A focused 240-month benchmark compared pure delta encoding with
checkpoint intervals of 3, 6, 12, 24, and 60 months.

| Checkpoint interval | Storage increase relative to delta | Median single-month access | Speedup relative to delta |
|---|---:|---:|---:|
| None | 0.000% | 1.690 s | 1.00× |
| 3 months | 1.697% | 0.0348 s | 48.53× |
| 6 months | 0.848% | 0.0675 s | 25.04× |
| 12 months | 0.424% | 0.1482 s | 11.41× |
| 24 months | 0.212% | 0.2570 s | 6.58× |
| 60 months | 0.085% | 0.5773 s | 2.93× |

The focused checkpoint sweep was executed independently from the main
duration benchmark. Its absolute medians therefore differ slightly from
the primary 240-month measurements, but both experiments show the same
result: periodic checkpoints substantially improve random access at a
small storage cost.

The 12-month interval increased stored dynamic history by only 0.424%
while making late single-month access 11.41 times faster in the focused
sweep. It therefore provided a strong compromise between storage
efficiency and access performance.

More frequent checkpoints improved access further. A three-month
interval achieved a 48.53-times speedup but increased storage by 1.697%.
Less frequent checkpoints approached the size of pure delta encoding
but provided progressively smaller access improvements.

Checkpointing did not consistently improve full sequential
reconstruction. Pure delta required a median of 1.068 seconds in the
focused sweep, compared with 1.934 seconds for the 12-month checkpoint
case. This confirms that checkpoints primarily benefit random access.

### 7.6 Correctness

All accepted benchmark cases produced identical final-state digests for
the same duration and model configuration.

The runtime, memory, and checkpoint benchmarks shared the same final
digest for the 240-month configuration. Dynamic and static archived
state were reconstructed exactly.

The archive strategy and checkpoint interval therefore affected storage
and performance without changing the simulated trajectory.

## 8. Interpretation

The results demonstrate that bounded active history and complete
historical output can be separated successfully.

Experiment 2 removed complete historical trajectories from the active
time-series structures. Experiment 3 showed that these trajectories can
still be preserved incrementally on disk without reversing the bounded
memory behaviour.

Raw snapshots offered the most favourable runtime and access
performance but required the greatest storage capacity. This strategy
is appropriate when output speed and simple direct access are more
important than archive size.

Independent snapshot compression produced most of the observed storage
reduction. At 240 months, it saved 11.87% relative to raw snapshots.
Delta encoding increased the total reduction to 16.14%, but this was
only a further 4.85% reduction relative to ordinary compressed
snapshots.

The additional storage benefit of delta encoding was therefore modest
compared with its runtime cost. Uncheckpointed delta encoding also
created a substantial random-access disadvantage because historical
states had to be reconstructed through the preceding delta chain.

Periodic checkpoints addressed this disadvantage. A 12-month checkpoint
interval incurred less than half a percent of additional storage while
providing an order-of-magnitude improvement in late historical access.

The preferred archive strategy therefore depends on the expected use
case:

- raw snapshots favour low output overhead and direct access;
- compressed snapshots favour moderate storage savings without delta
  dependencies;
- pure delta favours minimum archive size and sequential processing;
- checkpointed delta favours compact storage combined with practical
  random historical access.

The process-memory results support the central architectural objective.
Every strategy retained the same bounded rolling-history arrays, and
delta encoding required only one additional raw snapshot. The complete
trajectory was preserved externally rather than remaining part of the
active computational working set.

## 9. Limitations

The prototype archive uses one file per simulation month. File-system
metadata and repeated file creation therefore contribute to measured
directory size and runtime.

A production implementation may instead use:

- chunked and resizable HDF5 datasets;
- a single appendable binary container;
- memory-mapped storage;
- a specialised time-series or columnar format.

The experiment uses zlib as a controlled standard-library compressor.
It does not claim that zlib is the optimal compression algorithm for
economic simulation state.

Only the prototype's registered dynamic fields are archived. Although
the snapshot contains the complete state required for the evaluated
trajectory comparison, the archive has not been implemented as a full
restart or fault-tolerance checkpoint system.

The process-memory monitor samples resident memory and may miss
allocations shorter than the sampling interval. Resident memory is also
affected by Python's allocator and operating-system behaviour.

The prototype is smaller and structurally simpler than the complete
Oxford model. Absolute timings should therefore not be extrapolated
directly to production-scale simulations.

The results also depend on the degree of binary similarity between
consecutive states. Different models, field representations, or
compression algorithms may change the relative benefit of delta
encoding.

## 10. Reproducibility and Result Artefacts

Final Experiment 3 results are stored under:

```text
results/experiment_03_incremental_archival/
```

Runtime and storage results are stored under:

```text
results/experiment_03_incremental_archival/
repeated_duration_sweep/
```

Memory results are stored under:

```text
results/experiment_03_incremental_archival/
memory_240_months/
```

Checkpoint-interval results are stored under:

```text
results/experiment_03_incremental_archival/
checkpoint_interval_sweep/
```

Final tables, plots, and the calculated analysis report are stored
under:

```text
results/experiment_03_incremental_archival/
analysis/
```

Each benchmark directory contains raw measurements, statistical
summaries, and individual worker JSON files.

Temporary archives are deleted after each measurement to prevent the
benchmark from retaining hundreds of complete historical trajectories.

The complete Experiment 3 workflow can be reproduced with:

```powershell
.\.venv\Scripts\python.exe `
    experiments\experiment_03_incremental_archival\run_03_all.py
```

Completed measurements are reused when their configuration matches the
requested benchmark.

## 11. Conclusion

Incremental file-backed archival preserved the complete trajectory of
the rolling-history model without restoring unbounded in-memory
history.

At 240 months, raw snapshots stored 122.272 MiB of dynamic history.
Independent compression reduced this by 11.87%, while compressed XOR
deltas reduced it by 16.14%. Delta encoding therefore provided only a
modest additional storage benefit beyond ordinary compression and
introduced substantial archival and random-access overhead.

Periodic checkpoints resolved the main random-access weakness of delta
encoding at minimal storage cost. A 12-month checkpoint interval added
only 0.424% to the pure-delta archive size while providing an
order-of-magnitude improvement in late historical access.

All archive strategies retained the same 1.396 MiB of active rolling
arrays. Delta strategies required one additional 0.507 MiB snapshot,
while the complete 241-state trajectory remained on disk.

The experiment therefore supports a two-level historical-state design:
a bounded in-memory working set for active computation and an
incremental external archive for complete historical output.
