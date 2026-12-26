# Experiment 3 Analysis Summary

## Validation

All expected runtime, storage, memory, and checkpoint cases were
present. Final-state digests were identical between strategies within
each duration. The runtime, memory, and checkpoint benchmarks also
shared the same final-state digest for the 240-month configuration.

Dynamic and static archive reconstruction had already been verified by
the benchmark runners before these summaries were accepted.

## 240-Month Storage Results

| Strategy | Stored dynamic history | Reduction vs raw |
|---|---:|---:|
| Raw snapshots | 122.272 MiB | 0.00% |
| Compressed snapshots | 107.728 MiB | 11.90% |
| Compressed XOR deltas | 102.475 MiB | 16.19% |
| Checkpointed XOR deltas | 102.912 MiB | 15.83% |

Ordinary compression reduced stored dynamic history by
11.90% relative to raw snapshots. Delta encoding
reduced storage by 16.19% relative to raw snapshots, but
its additional reduction beyond independently compressed snapshots was
only 4.88%.

The main 12-month checkpoint strategy used
0.426% more dynamic storage than pure
delta encoding in the primary duration benchmark.

## 240-Month Runtime Results

| Strategy | Median end-to-end time | Absolute overhead vs no archive |
|---|---:|---:|
| No archive | 0.204 s | 0.000 s |
| Raw snapshots | 0.774 s | 0.570 s |
| Compressed snapshots | 4.583 s | 4.379 s |
| Compressed XOR deltas | 8.001 s | 7.797 s |
| Checkpointed XOR deltas | 7.730 s | 7.526 s |

Raw snapshots were the least expensive archival strategy. Compression
and delta encoding exchanged additional execution time for smaller
archives.

Percentage overheads should be interpreted cautiously because the
rolling-history control itself completes rapidly. Absolute additional
seconds provide the clearer practical comparison.

## Reconstruction Results

At 240 months, pure delta single-month access required
0.380 seconds, while the 12-month checkpointed
strategy required 0.019 seconds. The
checkpointed strategy was therefore approximately
20.00 times faster for the selected late historical
month.

Efficient full sequential reconstruction reads every archive entry
once. Checkpoints consequently provide their principal benefit for
random access rather than full sequential reconstruction.

## Memory Results

| Strategy | Peak RSS increase | Retained rolling arrays | Explicit archive buffer |
|---|---:|---:|---:|
| No archive | 14.471 MiB | 1.396 MiB | 0.000 MiB |
| Raw snapshots | 50.318 MiB | 1.396 MiB | 0.000 MiB |
| Compressed snapshots | 35.994 MiB | 1.396 MiB | 0.000 MiB |
| Compressed XOR deltas | 48.543 MiB | 1.396 MiB | 0.507 MiB |
| Checkpointed XOR deltas | 44.408 MiB | 1.396 MiB | 0.507 MiB |

Every strategy retained the same bounded rolling-history arrays. Raw and
compressed snapshots retained no previous dynamic snapshot. Both delta
strategies retained exactly one previous raw snapshot.

For the delta strategy, the rolling arrays and explicitly buffered
snapshot together represented approximately
1.904 MiB. The complete 241-state
trajectory was stored on disk rather than accumulated in active model
memory.

The higher RSS measurements for compressed and delta strategies reflect
temporary compression buffers, Python allocator behaviour, and sampled
resident memory. The explicitly retained arrays and archive buffers
provide the clearer architectural measure.

## Checkpoint Trade-Off

For the focused checkpoint sweep, the 12-month interval increased
storage by 0.426%
relative to pure delta and improved late single-month access by
19.66 times.

More frequent checkpoints improved random access further but increased
storage. Less frequent checkpoints approached pure-delta storage but
provided smaller access-time improvements.

## Overall Finding

Incremental file-backed archival preserved the complete trajectory
without restoring unbounded in-memory history. Raw snapshots provided
the lowest output and reconstruction overhead but used the most storage.
Ordinary compression delivered most of the observed size reduction.
Delta encoding produced only a modest additional storage benefit and
introduced substantial write and random-access costs.

Periodic checkpoints addressed the principal random-access weakness of
delta encoding at minimal storage cost. A 12-month checkpoint interval
provided a strong compromise between archive size and historical access
for the evaluated model.
