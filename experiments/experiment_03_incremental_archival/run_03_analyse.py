from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "experiment_03_incremental_archival"
)

RUNTIME_PATH = (
    RESULT_ROOT
    / "repeated_duration_sweep"
    / "duration_strategy_summary.csv"
)

MEMORY_PATH = (
    RESULT_ROOT
    / "memory_240_months"
    / "summary.csv"
)

CHECKPOINT_PATH = (
    RESULT_ROOT
    / "checkpoint_interval_sweep"
    / "checkpoint_interval_summary.csv"
)

ANALYSIS_ROOT = (
    RESULT_ROOT
    / "analysis"
)

TABLE_ROOT = (
    ANALYSIS_ROOT
    / "tables"
)

PLOT_ROOT = (
    ANALYSIS_ROOT
    / "plots"
)

DURATIONS = (
    12,
    24,
    60,
    120,
    240,
)

STRATEGIES = (
    "no_archive",
    "raw_snapshot",
    "compressed_snapshot",
    "delta",
    "checkpointed_delta",
)

ARCHIVE_STRATEGIES = (
    "raw_snapshot",
    "compressed_snapshot",
    "delta",
    "checkpointed_delta",
)

CHECKPOINT_INTERVALS = (
    3,
    6,
    12,
    24,
    60,
)

STRATEGY_LABELS = {
    "no_archive": "No archive",
    "raw_snapshot": "Raw snapshots",
    "compressed_snapshot": (
        "Compressed snapshots"
    ),
    "delta": "Compressed XOR deltas",
    "checkpointed_delta": (
        "Checkpointed XOR deltas"
    ),
}


def require_file(
    path: Path,
) -> None:
    """Raise a clear error when one result file is missing."""

    if not path.exists():
        raise FileNotFoundError(
            "Required Experiment 3 result file "
            f"was not found:\n{path}"
        )


def load_results() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Load all completed Experiment 3 summaries."""

    for path in (
        RUNTIME_PATH,
        MEMORY_PATH,
        CHECKPOINT_PATH,
    ):
        require_file(path)

    runtime = pd.read_csv(
        RUNTIME_PATH
    )

    memory = pd.read_csv(
        MEMORY_PATH
    )

    checkpoint = pd.read_csv(
        CHECKPOINT_PATH
    )

    return (
        runtime,
        memory,
        checkpoint,
    )


def validate_columns(
    frame: pd.DataFrame,
    required_columns: set[str],
    frame_name: str,
) -> None:
    """Check that a result table contains all required columns."""

    missing_columns = (
        required_columns
        - set(frame.columns)
    )

    if missing_columns:
        raise RuntimeError(
            f"{frame_name} is missing required "
            f"columns: {sorted(missing_columns)}"
        )


def validate_runtime_results(
    runtime: pd.DataFrame,
) -> None:
    """Validate duration, storage, and runtime results."""

    required_columns = {
        "months",
        "strategy",
        "repetitions",
        "median_end_to_end_seconds",
        "iqr_end_to_end_seconds",
        "archive_overhead_seconds",
        "archive_overhead_percent",
        "median_archive_record_seconds",
        "raw_dynamic_bytes",
        "stored_dynamic_bytes",
        "stored_dynamic_mib",
        "total_directory_mib",
        "buffered_dynamic_bytes",
        "dynamic_compression_ratio",
        "stored_reduction_vs_raw_percent",
        "median_full_reconstruction_seconds",
        (
            "median_single_month_"
            "reconstruction_seconds"
        ),
        "final_state_digest",
    }

    validate_columns(
        frame=runtime,
        required_columns=required_columns,
        frame_name="Runtime summary",
    )

    runtime["months"] = (
        runtime["months"].astype(int)
    )

    expected_pairs = {
        (months, strategy)
        for months in DURATIONS
        for strategy in STRATEGIES
    }

    actual_pairs = set(
        zip(
            runtime["months"],
            runtime["strategy"],
        )
    )

    if actual_pairs != expected_pairs:
        missing_pairs = (
            expected_pairs
            - actual_pairs
        )

        unexpected_pairs = (
            actual_pairs
            - expected_pairs
        )

        raise RuntimeError(
            "Runtime duration-strategy cases "
            "are incomplete or unexpected. "
            f"Missing: {sorted(missing_pairs)}. "
            f"Unexpected: {sorted(unexpected_pairs)}."
        )

    if runtime.duplicated(
        subset=[
            "months",
            "strategy",
        ]
    ).any():
        raise RuntimeError(
            "Runtime summary contains duplicate "
            "duration-strategy rows."
        )

    for months in DURATIONS:
        duration_rows = runtime[
            runtime["months"] == months
        ]

        if (
            duration_rows[
                "final_state_digest"
            ].nunique()
            != 1
        ):
            raise RuntimeError(
                "Final-state digests differ between "
                f"strategies at {months} months."
            )

        archived_rows = duration_rows[
            duration_rows["strategy"]
            != "no_archive"
        ]

        if (
            archived_rows[
                "raw_dynamic_bytes"
            ].nunique()
            != 1
        ):
            raise RuntimeError(
                "Raw represented trajectory size "
                "differs between strategies at "
                f"{months} months."
            )

        control_row = duration_rows[
            duration_rows["strategy"]
            == "no_archive"
        ].iloc[0]

        for field in (
            "raw_dynamic_bytes",
            "stored_dynamic_bytes",
            "buffered_dynamic_bytes",
        ):
            if int(
                control_row[field]
            ) != 0:
                raise RuntimeError(
                    "No-archive control contains "
                    f"non-zero '{field}' at "
                    f"{months} months."
                )

        raw_row = duration_rows[
            duration_rows["strategy"]
            == "raw_snapshot"
        ].iloc[0]

        if int(
            raw_row["stored_dynamic_bytes"]
        ) != int(
            raw_row["raw_dynamic_bytes"]
        ):
            raise RuntimeError(
                "Raw snapshot storage does not "
                "equal the raw represented size "
                f"at {months} months."
            )


def validate_memory_results(
    memory: pd.DataFrame,
) -> None:
    """Validate the 240-month memory results."""

    required_columns = {
        "strategy",
        "repetitions",
        "median_peak_memory_increase_mb",
        "iqr_peak_memory_increase_mb",
        "median_final_memory_increase_mb",
        "iqr_final_memory_increase_mb",
        "median_retained_array_memory_mb",
        "buffered_dynamic_bytes",
        "buffered_dynamic_memory_mb",
        "buffered_snapshot_fraction",
        "final_state_digest",
    }

    validate_columns(
        frame=memory,
        required_columns=required_columns,
        frame_name="Memory summary",
    )

    actual_strategies = set(
        memory["strategy"]
    )

    if actual_strategies != set(
        STRATEGIES
    ):
        raise RuntimeError(
            "Memory summary does not contain "
            "exactly the expected strategies."
        )

    if memory.duplicated(
        subset=["strategy"]
    ).any():
        raise RuntimeError(
            "Memory summary contains duplicate "
            "strategy rows."
        )

    if (
        memory[
            "final_state_digest"
        ].nunique()
        != 1
    ):
        raise RuntimeError(
            "Memory benchmark final-state "
            "digests differ between strategies."
        )

    retained_values = memory[
        "median_retained_array_memory_mb"
    ].to_numpy(
        dtype=float
    )

    if not np.allclose(
        retained_values,
        retained_values[0],
    ):
        raise RuntimeError(
            "Retained rolling-history memory "
            "differs between archive strategies."
        )

    memory_by_strategy = (
        memory.set_index(
            "strategy"
        )
    )

    for strategy in (
        "raw_snapshot",
        "compressed_snapshot",
    ):
        buffered_fraction = float(
            memory_by_strategy.loc[
                strategy,
                "buffered_snapshot_fraction",
            ]
        )

        if not np.isclose(
            buffered_fraction,
            0.0,
        ):
            raise RuntimeError(
                f"{strategy} unexpectedly "
                "buffered a previous snapshot."
            )

    for strategy in (
        "delta",
        "checkpointed_delta",
    ):
        buffered_fraction = float(
            memory_by_strategy.loc[
                strategy,
                "buffered_snapshot_fraction",
            ]
        )

        if not np.isclose(
            buffered_fraction,
            1.0,
        ):
            raise RuntimeError(
                f"{strategy} did not buffer "
                "exactly one raw snapshot."
            )


def validate_checkpoint_results(
    checkpoint: pd.DataFrame,
) -> None:
    """Validate the checkpoint-interval sweep."""

    required_columns = {
        "case",
        "strategy",
        "checkpoint_interval_months",
        "months",
        "repetitions",
        "stored_dynamic_bytes",
        "stored_dynamic_mib",
        "storage_change_vs_delta_percent",
        "median_archive_record_seconds",
        "median_full_reconstruction_seconds",
        (
            "median_single_month_"
            "reconstruction_seconds"
        ),
        "single_month_speedup_vs_delta",
        "final_state_digest",
    }

    validate_columns(
        frame=checkpoint,
        required_columns=required_columns,
        frame_name="Checkpoint summary",
    )

    if len(checkpoint) != 6:
        raise RuntimeError(
            "Checkpoint summary must contain "
            "one delta control and five "
            "checkpoint intervals."
        )

    delta_rows = checkpoint[
        checkpoint["strategy"]
        == "delta"
    ]

    if len(delta_rows) != 1:
        raise RuntimeError(
            "Checkpoint summary must contain "
            "exactly one pure-delta control."
        )

    checkpointed_rows = checkpoint[
        checkpoint["strategy"]
        == "checkpointed_delta"
    ]

    actual_intervals = set(
        checkpointed_rows[
            "checkpoint_interval_months"
        ].astype(int)
    )

    if actual_intervals != set(
        CHECKPOINT_INTERVALS
    ):
        raise RuntimeError(
            "Checkpoint summary contains "
            "unexpected checkpoint intervals."
        )

    if (
        checkpoint[
            "final_state_digest"
        ].nunique()
        != 1
    ):
        raise RuntimeError(
            "Checkpoint cases produced "
            "different final-state digests."
        )

    if not (
        checkpoint["months"]
        .astype(int)
        .eq(240)
        .all()
    ):
        raise RuntimeError(
            "Checkpoint sweep contains a "
            "duration other than 240 months."
        )


def validate_cross_result_consistency(
    runtime: pd.DataFrame,
    memory: pd.DataFrame,
    checkpoint: pd.DataFrame,
) -> None:
    """Check that every 240-month benchmark used the same model."""

    runtime_digest = (
        runtime[
            runtime["months"] == 240
        ]["final_state_digest"]
        .iloc[0]
    )

    memory_digest = (
        memory[
            "final_state_digest"
        ].iloc[0]
    )

    checkpoint_digest = (
        checkpoint[
            "final_state_digest"
        ].iloc[0]
    )

    if len(
        {
            runtime_digest,
            memory_digest,
            checkpoint_digest,
        }
    ) != 1:
        raise RuntimeError(
            "The runtime, memory, and checkpoint "
            "benchmarks do not share the same "
            "240-month final-state digest."
        )


def validate_results(
    runtime: pd.DataFrame,
    memory: pd.DataFrame,
    checkpoint: pd.DataFrame,
) -> None:
    """Run all Experiment 3 validation checks."""

    validate_runtime_results(
        runtime
    )

    validate_memory_results(
        memory
    )

    validate_checkpoint_results(
        checkpoint
    )

    validate_cross_result_consistency(
        runtime=runtime,
        memory=memory,
        checkpoint=checkpoint,
    )


def strategy_label(
    strategy: str,
) -> str:
    """Return a readable strategy name."""

    return STRATEGY_LABELS[
        strategy
    ]


def save_figure(
    file_name: str,
) -> None:
    """Save the current figure as PNG and PDF."""

    PLOT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_ROOT
        / f"{file_name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        PLOT_ROOT
        / f"{file_name}.pdf",
        bbox_inches="tight",
    )

    plt.close()


def plot_runtime_series(
    runtime: pd.DataFrame,
    field: str,
    y_label: str,
    title: str,
    file_name: str,
    strategies: tuple[str, ...],
) -> None:
    """Plot one duration-dependent metric."""

    plt.figure(
        figsize=(8.5, 5.2)
    )

    for strategy in strategies:
        rows = (
            runtime[
                runtime["strategy"]
                == strategy
            ]
            .sort_values(
                "months"
            )
        )

        plt.plot(
            rows["months"],
            rows[field],
            marker="o",
            label=strategy_label(
                strategy
            ),
        )

    plt.xlabel(
        "Simulation duration (months)"
    )

    plt.ylabel(
        y_label
    )

    plt.title(
        title
    )

    plt.xticks(
        DURATIONS
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.legend()

    save_figure(
        file_name
    )


def plot_duration_results(
    runtime: pd.DataFrame,
) -> None:
    """Create duration, storage, and reconstruction plots."""

    plot_runtime_series(
        runtime=runtime,
        field="stored_dynamic_mib",
        y_label=(
            "Stored dynamic history (MiB)"
        ),
        title=(
            "Incremental archive size "
            "by simulation duration"
        ),
        file_name=(
            "archive_size_by_duration"
        ),
        strategies=ARCHIVE_STRATEGIES,
    )

    plot_runtime_series(
        runtime=runtime,
        field="median_end_to_end_seconds",
        y_label=(
            "Median end-to-end time (seconds)"
        ),
        title=(
            "Simulation and archival time "
            "by duration"
        ),
        file_name=(
            "end_to_end_time_by_duration"
        ),
        strategies=STRATEGIES,
    )

    plot_runtime_series(
        runtime=runtime,
        field="archive_overhead_seconds",
        y_label=(
            "Median absolute archival "
            "overhead (seconds)"
        ),
        title=(
            "Absolute archival overhead "
            "relative to no archive"
        ),
        file_name=(
            "archive_overhead_by_duration"
        ),
        strategies=ARCHIVE_STRATEGIES,
    )

    plot_runtime_series(
        runtime=runtime,
        field=(
            "median_full_"
            "reconstruction_seconds"
        ),
        y_label=(
            "Median reconstruction time "
            "(seconds)"
        ),
        title=(
            "Full sequential reconstruction "
            "by duration"
        ),
        file_name=(
            "full_reconstruction_by_duration"
        ),
        strategies=ARCHIVE_STRATEGIES,
    )

    plot_runtime_series(
        runtime=runtime,
        field=(
            "median_single_month_"
            "reconstruction_seconds"
        ),
        y_label=(
            "Median access time (seconds)"
        ),
        title=(
            "Late single-month access "
            "by duration"
        ),
        file_name=(
            "single_month_access_by_duration"
        ),
        strategies=ARCHIVE_STRATEGIES,
    )


def plot_memory_results(
    memory: pd.DataFrame,
) -> None:
    """Create the final 240-month memory plots."""

    ordered = (
        memory.set_index(
            "strategy"
        )
        .loc[
            list(STRATEGIES)
        ]
        .reset_index()
    )

    labels = [
        strategy_label(strategy)
        for strategy in ordered[
            "strategy"
        ]
    ]

    x_positions = np.arange(
        len(labels)
    )

    bar_width = 0.38

    plt.figure(
        figsize=(9.5, 5.3)
    )

    plt.bar(
        x_positions
        - bar_width / 2,
        ordered[
            "median_peak_memory_increase_mb"
        ],
        width=bar_width,
        label="Peak RSS increase",
    )

    plt.bar(
        x_positions
        + bar_width / 2,
        ordered[
            "median_final_memory_increase_mb"
        ],
        width=bar_width,
        label="Final RSS increase",
    )

    plt.xlabel(
        "Archive strategy"
    )

    plt.ylabel(
        "Memory increase (MiB)"
    )

    plt.title(
        "Process-memory increase "
        "at 240 months"
    )

    plt.xticks(
        x_positions,
        labels,
        rotation=18,
        ha="right",
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.legend()

    save_figure(
        "process_memory_240_months"
    )

    plt.figure(
        figsize=(9.5, 5.3)
    )

    plt.bar(
        x_positions
        - bar_width / 2,
        ordered[
            "median_retained_array_memory_mb"
        ],
        width=bar_width,
        label="Retained rolling arrays",
    )

    plt.bar(
        x_positions
        + bar_width / 2,
        ordered[
            "buffered_dynamic_memory_mb"
        ],
        width=bar_width,
        label="Archive encoder buffer",
    )

    plt.xlabel(
        "Archive strategy"
    )

    plt.ylabel(
        "Explicit retained state (MiB)"
    )

    plt.title(
        "Explicit in-memory state "
        "at 240 months"
    )

    plt.xticks(
        x_positions,
        labels,
        rotation=18,
        ha="right",
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    plt.legend()

    save_figure(
        "retained_and_buffered_memory"
    )


def ordered_checkpoint_frame(
    checkpoint: pd.DataFrame,
) -> pd.DataFrame:
    """Return checkpoint rows in logical interval order."""

    ordered = checkpoint.copy()

    ordered["plot_order"] = (
        ordered[
            "checkpoint_interval_months"
        ].fillna(0)
    )

    return (
        ordered.sort_values(
            "plot_order"
        )
        .reset_index(
            drop=True
        )
    )


def checkpoint_labels(
    checkpoint: pd.DataFrame,
) -> list[str]:
    """Create readable checkpoint labels."""

    labels: list[str] = []

    for interval in checkpoint[
        "checkpoint_interval_months"
    ]:
        if pd.isna(interval):
            labels.append(
                "None"
            )
        else:
            labels.append(
                str(int(interval))
            )

    return labels


def plot_checkpoint_results(
    checkpoint: pd.DataFrame,
) -> None:
    """Create checkpoint trade-off plots."""

    ordered = ordered_checkpoint_frame(
        checkpoint
    )

    labels = checkpoint_labels(
        ordered
    )

    x_positions = np.arange(
        len(labels)
    )

    plt.figure(
        figsize=(8.5, 5.2)
    )

    plt.bar(
        x_positions,
        ordered[
            "storage_change_vs_delta_percent"
        ],
    )

    plt.xlabel(
        "Checkpoint interval (months)"
    )

    plt.ylabel(
        "Storage increase vs pure delta (%)"
    )

    plt.title(
        "Checkpoint storage cost "
        "at 240 months"
    )

    plt.xticks(
        x_positions,
        labels,
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    save_figure(
        "checkpoint_storage_tradeoff"
    )

    plt.figure(
        figsize=(8.5, 5.2)
    )

    plt.plot(
        x_positions,
        ordered[
            (
                "median_single_month_"
                "reconstruction_seconds"
            )
        ],
        marker="o",
    )

    plt.xlabel(
        "Checkpoint interval (months)"
    )

    plt.ylabel(
        "Median single-month access "
        "time (seconds)"
    )

    plt.title(
        "Checkpoint interval and "
        "late historical access"
    )

    plt.xticks(
        x_positions,
        labels,
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    save_figure(
        "checkpoint_random_access_tradeoff"
    )

    plt.figure(
        figsize=(8.5, 5.2)
    )

    plt.plot(
        x_positions,
        ordered[
            (
                "median_full_"
                "reconstruction_seconds"
            )
        ],
        marker="o",
    )

    plt.xlabel(
        "Checkpoint interval (months)"
    )

    plt.ylabel(
        "Median full reconstruction "
        "time (seconds)"
    )

    plt.title(
        "Checkpoint interval and "
        "full sequential reconstruction"
    )

    plt.xticks(
        x_positions,
        labels,
    )

    plt.grid(
        axis="y",
        alpha=0.3,
    )

    save_figure(
        "checkpoint_full_reconstruction"
    )


def save_tables(
    runtime: pd.DataFrame,
    memory: pd.DataFrame,
    checkpoint: pd.DataFrame,
) -> None:
    """Save concise thesis-ready result tables."""

    TABLE_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    duration_table = runtime[
        [
            "months",
            "strategy",
            "median_end_to_end_seconds",
            "iqr_end_to_end_seconds",
            "archive_overhead_seconds",
            "median_archive_record_seconds",
            "stored_dynamic_mib",
            "stored_reduction_vs_raw_percent",
            "dynamic_compression_ratio",
            (
                "median_full_"
                "reconstruction_seconds"
            ),
            (
                "median_single_month_"
                "reconstruction_seconds"
            ),
        ]
    ].copy()

    duration_table[
        "strategy"
    ] = duration_table[
        "strategy"
    ].map(
        STRATEGY_LABELS
    )

    duration_table.to_csv(
        TABLE_ROOT
        / "duration_results.csv",
        index=False,
    )

    runtime_240 = runtime[
        runtime["months"] == 240
    ][
        [
            "strategy",
            "median_end_to_end_seconds",
            "archive_overhead_seconds",
            "median_archive_record_seconds",
            "stored_dynamic_mib",
            "stored_reduction_vs_raw_percent",
            "dynamic_compression_ratio",
            (
                "median_full_"
                "reconstruction_seconds"
            ),
            (
                "median_single_month_"
                "reconstruction_seconds"
            ),
        ]
    ].copy()

    runtime_240[
        "strategy"
    ] = runtime_240[
        "strategy"
    ].map(
        STRATEGY_LABELS
    )

    runtime_240.to_csv(
        TABLE_ROOT
        / "runtime_storage_240_months.csv",
        index=False,
    )

    memory_table = memory[
        [
            "strategy",
            (
                "median_peak_memory_"
                "increase_mb"
            ),
            (
                "iqr_peak_memory_"
                "increase_mb"
            ),
            (
                "median_final_memory_"
                "increase_mb"
            ),
            (
                "median_retained_array_"
                "memory_mb"
            ),
            (
                "buffered_dynamic_"
                "memory_mb"
            ),
            (
                "buffered_snapshot_"
                "fraction"
            ),
        ]
    ].copy()

    memory_table[
        "strategy"
    ] = memory_table[
        "strategy"
    ].map(
        STRATEGY_LABELS
    )

    memory_table.to_csv(
        TABLE_ROOT
        / "memory_240_months.csv",
        index=False,
    )

    checkpoint_table = (
        ordered_checkpoint_frame(
            checkpoint
        )
    )[
        [
            "strategy",
            "checkpoint_interval_months",
            "stored_dynamic_mib",
            "storage_change_vs_delta_percent",
            "median_archive_record_seconds",
            (
                "median_full_"
                "reconstruction_seconds"
            ),
            (
                "median_single_month_"
                "reconstruction_seconds"
            ),
            "single_month_speedup_vs_delta",
        ]
    ].copy()

    checkpoint_table[
        "strategy"
    ] = checkpoint_table[
        "strategy"
    ].map(
        STRATEGY_LABELS
    )

    checkpoint_table.to_csv(
        TABLE_ROOT
        / "checkpoint_tradeoff.csv",
        index=False,
    )


def percentage_reduction(
    reference_value: float,
    variant_value: float,
) -> float:
    """Calculate reduction relative to a reference."""

    return (
        (
            reference_value
            - variant_value
        )
        / reference_value
        * 100.0
    )


def create_analysis_report(
    runtime: pd.DataFrame,
    memory: pd.DataFrame,
    checkpoint: pd.DataFrame,
) -> Path:
    """Create a calculated Markdown summary."""

    runtime_240 = (
        runtime[
            runtime["months"] == 240
        ]
        .set_index(
            "strategy"
        )
    )

    memory_by_strategy = (
        memory.set_index(
            "strategy"
        )
    )

    checkpoint_12 = checkpoint[
        checkpoint[
            "checkpoint_interval_months"
        ]
        == 12
    ].iloc[0]

    raw_bytes = float(
        runtime_240.loc[
            "raw_snapshot",
            "stored_dynamic_bytes",
        ]
    )

    compressed_bytes = float(
        runtime_240.loc[
            "compressed_snapshot",
            "stored_dynamic_bytes",
        ]
    )

    delta_bytes = float(
        runtime_240.loc[
            "delta",
            "stored_dynamic_bytes",
        ]
    )

    checkpointed_bytes = float(
        runtime_240.loc[
            "checkpointed_delta",
            "stored_dynamic_bytes",
        ]
    )

    compressed_reduction = (
        percentage_reduction(
            reference_value=raw_bytes,
            variant_value=compressed_bytes,
        )
    )

    delta_reduction = (
        percentage_reduction(
            reference_value=raw_bytes,
            variant_value=delta_bytes,
        )
    )

    additional_delta_reduction = (
        percentage_reduction(
            reference_value=compressed_bytes,
            variant_value=delta_bytes,
        )
    )

    checkpoint_storage_increase = (
        (
            checkpointed_bytes
            - delta_bytes
        )
        / delta_bytes
        * 100.0
    )

    delta_single_access = float(
        runtime_240.loc[
            "delta",
            (
                "median_single_month_"
                "reconstruction_seconds"
            ),
        ]
    )

    checkpoint_single_access = float(
        runtime_240.loc[
            "checkpointed_delta",
            (
                "median_single_month_"
                "reconstruction_seconds"
            ),
        ]
    )

    checkpoint_speedup = (
        delta_single_access
        / checkpoint_single_access
    )

    retained_arrays = float(
        memory_by_strategy.loc[
            "delta",
            (
                "median_retained_array_"
                "memory_mb"
            ),
        ]
    )

    delta_buffer = float(
        memory_by_strategy.loc[
            "delta",
            (
                "buffered_dynamic_"
                "memory_mb"
            ),
        ]
    )

    explicitly_retained_delta_state = (
        retained_arrays
        + delta_buffer
    )

    report_path = (
        ANALYSIS_ROOT
        / "experiment_03_analysis.md"
    )

    ANALYSIS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = f"""# Experiment 3 Analysis Summary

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
| Raw snapshots | {runtime_240.loc["raw_snapshot", "stored_dynamic_mib"]:.3f} MiB | 0.00% |
| Compressed snapshots | {runtime_240.loc["compressed_snapshot", "stored_dynamic_mib"]:.3f} MiB | {compressed_reduction:.2f}% |
| Compressed XOR deltas | {runtime_240.loc["delta", "stored_dynamic_mib"]:.3f} MiB | {delta_reduction:.2f}% |
| Checkpointed XOR deltas | {runtime_240.loc["checkpointed_delta", "stored_dynamic_mib"]:.3f} MiB | {runtime_240.loc["checkpointed_delta", "stored_reduction_vs_raw_percent"]:.2f}% |

Ordinary compression reduced stored dynamic history by
{compressed_reduction:.2f}% relative to raw snapshots. Delta encoding
reduced storage by {delta_reduction:.2f}% relative to raw snapshots, but
its additional reduction beyond independently compressed snapshots was
only {additional_delta_reduction:.2f}%.

The main 12-month checkpoint strategy used
{checkpoint_storage_increase:.3f}% more dynamic storage than pure
delta encoding in the primary duration benchmark.

## 240-Month Runtime Results

| Strategy | Median end-to-end time | Absolute overhead vs no archive |
|---|---:|---:|
| No archive | {runtime_240.loc["no_archive", "median_end_to_end_seconds"]:.3f} s | 0.000 s |
| Raw snapshots | {runtime_240.loc["raw_snapshot", "median_end_to_end_seconds"]:.3f} s | {runtime_240.loc["raw_snapshot", "archive_overhead_seconds"]:.3f} s |
| Compressed snapshots | {runtime_240.loc["compressed_snapshot", "median_end_to_end_seconds"]:.3f} s | {runtime_240.loc["compressed_snapshot", "archive_overhead_seconds"]:.3f} s |
| Compressed XOR deltas | {runtime_240.loc["delta", "median_end_to_end_seconds"]:.3f} s | {runtime_240.loc["delta", "archive_overhead_seconds"]:.3f} s |
| Checkpointed XOR deltas | {runtime_240.loc["checkpointed_delta", "median_end_to_end_seconds"]:.3f} s | {runtime_240.loc["checkpointed_delta", "archive_overhead_seconds"]:.3f} s |

Raw snapshots were the least expensive archival strategy. Compression
and delta encoding exchanged additional execution time for smaller
archives.

Percentage overheads should be interpreted cautiously because the
rolling-history control itself completes rapidly. Absolute additional
seconds provide the clearer practical comparison.

## Reconstruction Results

At 240 months, pure delta single-month access required
{delta_single_access:.3f} seconds, while the 12-month checkpointed
strategy required {checkpoint_single_access:.3f} seconds. The
checkpointed strategy was therefore approximately
{checkpoint_speedup:.2f} times faster for the selected late historical
month.

Efficient full sequential reconstruction reads every archive entry
once. Checkpoints consequently provide their principal benefit for
random access rather than full sequential reconstruction.

## Memory Results

| Strategy | Peak RSS increase | Retained rolling arrays | Explicit archive buffer |
|---|---:|---:|---:|
| No archive | {memory_by_strategy.loc["no_archive", "median_peak_memory_increase_mb"]:.3f} MiB | {memory_by_strategy.loc["no_archive", "median_retained_array_memory_mb"]:.3f} MiB | {memory_by_strategy.loc["no_archive", "buffered_dynamic_memory_mb"]:.3f} MiB |
| Raw snapshots | {memory_by_strategy.loc["raw_snapshot", "median_peak_memory_increase_mb"]:.3f} MiB | {memory_by_strategy.loc["raw_snapshot", "median_retained_array_memory_mb"]:.3f} MiB | {memory_by_strategy.loc["raw_snapshot", "buffered_dynamic_memory_mb"]:.3f} MiB |
| Compressed snapshots | {memory_by_strategy.loc["compressed_snapshot", "median_peak_memory_increase_mb"]:.3f} MiB | {memory_by_strategy.loc["compressed_snapshot", "median_retained_array_memory_mb"]:.3f} MiB | {memory_by_strategy.loc["compressed_snapshot", "buffered_dynamic_memory_mb"]:.3f} MiB |
| Compressed XOR deltas | {memory_by_strategy.loc["delta", "median_peak_memory_increase_mb"]:.3f} MiB | {retained_arrays:.3f} MiB | {delta_buffer:.3f} MiB |
| Checkpointed XOR deltas | {memory_by_strategy.loc["checkpointed_delta", "median_peak_memory_increase_mb"]:.3f} MiB | {memory_by_strategy.loc["checkpointed_delta", "median_retained_array_memory_mb"]:.3f} MiB | {memory_by_strategy.loc["checkpointed_delta", "buffered_dynamic_memory_mb"]:.3f} MiB |

Every strategy retained the same bounded rolling-history arrays. Raw and
compressed snapshots retained no previous dynamic snapshot. Both delta
strategies retained exactly one previous raw snapshot.

For the delta strategy, the rolling arrays and explicitly buffered
snapshot together represented approximately
{explicitly_retained_delta_state:.3f} MiB. The complete 241-state
trajectory was stored on disk rather than accumulated in active model
memory.

The higher RSS measurements for compressed and delta strategies reflect
temporary compression buffers, Python allocator behaviour, and sampled
resident memory. The explicitly retained arrays and archive buffers
provide the clearer architectural measure.

## Checkpoint Trade-Off

For the focused checkpoint sweep, the 12-month interval increased
storage by {checkpoint_12["storage_change_vs_delta_percent"]:.3f}%
relative to pure delta and improved late single-month access by
{checkpoint_12["single_month_speedup_vs_delta"]:.2f} times.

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
"""

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    return report_path


def main() -> None:
    """Validate and analyse all Experiment 3 results."""

    (
        runtime,
        memory,
        checkpoint,
    ) = load_results()

    validate_results(
        runtime=runtime,
        memory=memory,
        checkpoint=checkpoint,
    )

    print(
        "Experiment 3 result validation passed."
    )

    save_tables(
        runtime=runtime,
        memory=memory,
        checkpoint=checkpoint,
    )

    plot_duration_results(
        runtime
    )

    plot_memory_results(
        memory
    )

    plot_checkpoint_results(
        checkpoint
    )

    report_path = (
        create_analysis_report(
            runtime=runtime,
            memory=memory,
            checkpoint=checkpoint,
        )
    )

    print(
        "\nExperiment 3 analysis complete."
    )

    print(
        "Tables:",
        TABLE_ROOT.resolve(),
    )

    print(
        "Plots:",
        PLOT_ROOT.resolve(),
    )

    print(
        "Analysis report:",
        report_path.resolve(),
    )


if __name__ == "__main__":
    main()