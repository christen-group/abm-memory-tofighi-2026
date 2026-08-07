from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "experiment_04_compact_representation"
)

OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "analysis"
)

PLOTS_ROOT = (
    OUTPUT_ROOT
    / "plots"
)

TRAJECTORY_SUMMARY_PATH = (
    EXPERIMENT_ROOT
    / "trajectory_validation"
    / "trajectory_summary.json"
)

TRAJECTORY_FIELDS_PATH = (
    EXPERIMENT_ROOT
    / "trajectory_validation"
    / "trajectory_field_summary.csv"
)

RETAINED_MEMORY_PATH = (
    EXPERIMENT_ROOT
    / "retained_memory"
    / "retained_memory_summary.json"
)

RUNTIME_PATH = (
    EXPERIMENT_ROOT
    / "runtime"
    / "runtime_summary.json"
)

PROCESS_MEMORY_PATH = (
    EXPERIMENT_ROOT
    / "process_memory"
    / "process_memory_summary.json"
)


def load_json(
    path: Path,
) -> dict[str, Any]:
    """Load a required JSON artifact."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required result file does not exist: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as input_file:
        return json.load(
            input_file
        )


def load_csv(
    path: Path,
) -> list[dict[str, str]]:
    """Load a required CSV artifact."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required result file does not exist: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
        newline="",
    ) as input_file:
        return list(
            csv.DictReader(
                input_file
            )
        )


def by_implementation(
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Index summary rows by implementation name."""

    return {
        str(
            row["implementation"]
        ): row
        for row in rows
    }


def percent_reduction(
    control: float,
    candidate: float,
) -> float:
    """Return a positive reduction percentage."""

    if control == 0.0:
        return 0.0

    return float(
        100.0
        * (
            control
            - candidate
        )
        / control
    )


def intervals_overlap(
    first_low: float,
    first_high: float,
    second_low: float,
    second_high: float,
) -> bool:
    """Return whether two closed intervals overlap."""

    return not (
        first_high < second_low
        or second_high < first_low
    )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    """Write dictionaries to a UTF-8 CSV file."""

    if not rows:
        raise ValueError(
            f"Cannot write empty CSV: {path}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(
                rows[0]
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

def plot_retained_payload(
    retained_rows: dict[str, dict[str, Any]],
) -> None:
    """Plot retained NumPy-array payload by implementation."""

    implementations = [
        "rolling_history",
        "compact_integer",
        "mixed_precision",
    ]

    labels = [
        "Rolling history",
        "Compact integers",
        "Mixed precision",
    ]

    retained_mib = [
        float(
            retained_rows[implementation]["total_bytes"]
        )
        / (1024 ** 2)
        for implementation in implementations
    ]

    PLOTS_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.figure(
        figsize=(8, 5),
    )

    plt.bar(
        labels,
        retained_mib,
    )

    plt.ylabel(
        "Retained NumPy-array payload (MiB)"
    )

    plt.title(
        "Retained array payload by numeric representation"
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_ROOT
        / "retained_payload_by_representation.png",
        dpi=300,
    )

    plt.savefig(
        PLOTS_ROOT
        / "retained_payload_by_representation.pdf",
    )

    plt.close()

def main() -> None:
    """Consolidate all Experiment 4 evidence."""

    trajectory = load_json(
        TRAJECTORY_SUMMARY_PATH
    )

    trajectory_fields = load_csv(
        TRAJECTORY_FIELDS_PATH
    )

    retained = load_json(
        RETAINED_MEMORY_PATH
    )

    runtime = load_json(
        RUNTIME_PATH
    )

    process_memory = load_json(
        PROCESS_MEMORY_PATH
    )

    retained_rows = by_implementation(
        retained["final_results"]
    )

    runtime_rows = by_implementation(
        runtime["summary"]
    )

    process_rows = by_implementation(
        process_memory["summary"]
    )

    rolling_retained = retained_rows[
        "rolling_history"
    ]

    compact_retained = retained_rows[
        "compact_integer"
    ]

    mixed_retained = retained_rows[
        "mixed_precision"
    ]

    rolling_runtime = runtime_rows[
        "rolling_history"
    ]

    compact_runtime = runtime_rows[
        "compact_integer"
    ]

    mixed_runtime = runtime_rows[
        "mixed_precision"
    ]

    rolling_process = process_rows[
        "rolling_history"
    ]

    compact_process = process_rows[
        "compact_integer"
    ]

    mixed_process = process_rows[
        "mixed_precision"
    ]

    dynamic_fields = [
        row
        for row in trajectory_fields
        if row["category"] == "dynamic"
    ]

    static_fields = [
        row
        for row in trajectory_fields
        if row["category"] == "static"
    ]

    maximum_relative_l2_error = max(
        float(
            row[
                "maximum_relative_l2_error"
            ]
        )
        for row in dynamic_fields
    )

    maximum_absolute_error = max(
        float(
            row[
                "maximum_absolute_error"
            ]
        )
        for row in dynamic_fields
    )

    diagnostic_failed_fields = sum(
        int(
            row[
                "diagnostic_failed_months"
            ]
        )
        > 0
        for row in dynamic_fields
    )

    nonfinite_issue_fields = sum(
        (
            int(
                row[
                    "candidate_nonfinite_count"
                ]
            )
            > 0
        )
        or (
            int(
                row[
                    "nonfinite_mismatch_count"
                ]
            )
            > 0
        )
        for row in dynamic_fields
    )

    control_dynamic_bytes = sum(
        int(
            row[
                "control_bytes_per_snapshot"
            ]
        )
        for row in dynamic_fields
    )

    mixed_dynamic_bytes = sum(
        int(
            row[
                "candidate_bytes_per_snapshot"
            ]
        )
        for row in dynamic_fields
    )

    control_static_bytes = sum(
        int(
            row[
                "control_bytes_per_snapshot"
            ]
        )
        for row in static_fields
    )

    mixed_static_bytes = sum(
        int(
            row[
                "candidate_bytes_per_snapshot"
            ]
        )
        for row in static_fields
    )

    runtime_iqr_overlap = intervals_overlap(
        float(
            rolling_runtime[
                "q1_simulation_seconds"
            ]
        ),
        float(
            rolling_runtime[
                "q3_simulation_seconds"
            ]
        ),
        float(
            mixed_runtime[
                "q1_simulation_seconds"
            ]
        ),
        float(
            mixed_runtime[
                "q3_simulation_seconds"
            ]
        ),
    )

    process_peak_iqr_overlap = intervals_overlap(
        float(
            rolling_process[
                "q1_peak_memory_increase_mb"
            ]
        ),
        float(
            rolling_process[
                "q3_peak_memory_increase_mb"
            ]
        ),
        float(
            mixed_process[
                "q1_peak_memory_increase_mb"
            ]
        ),
        float(
            mixed_process[
                "q3_peak_memory_increase_mb"
            ]
        ),
    )

    final_aggregates = trajectory[
        "final_aggregates"
    ]

    compact_retained_reduction = percent_reduction(
        float(
            rolling_retained[
                "total_bytes"
            ]
        ),
        float(
            compact_retained[
                "total_bytes"
            ]
        ),
    )

    mixed_retained_reduction = percent_reduction(
        float(
            rolling_retained[
                "total_bytes"
            ]
        ),
        float(
            mixed_retained[
                "total_bytes"
            ]
        ),
    )

    mixed_additional_reduction = percent_reduction(
        float(
            compact_retained[
                "total_bytes"
            ]
        ),
        float(
            mixed_retained[
                "total_bytes"
            ]
        ),
    )

    mixed_peak_reduction = percent_reduction(
        float(
            rolling_process[
                "median_peak_memory_increase_mb"
            ]
        ),
        float(
            mixed_process[
                "median_peak_memory_increase_mb"
            ]
        ),
    )

    mixed_final_process_reduction = percent_reduction(
        float(
            rolling_process[
                "median_final_memory_increase_mb"
            ]
        ),
        float(
            mixed_process[
                "median_final_memory_increase_mb"
            ]
        ),
    )

    compact_runtime_change = float(
        compact_runtime[
            "runtime_change_vs_rolling_percent"
        ]
    )

    mixed_runtime_change = float(
        mixed_runtime[
            "runtime_change_vs_rolling_percent"
        ]
    )

    summary_rows = [
        {
            "metric": "compact_integer_retained_payload_reduction_percent",
            "value": compact_retained_reduction,
            "interpretation": (
                "Exact integer compaction produced a small total-memory benefit."
            ),
        },
        {
            "metric": "mixed_precision_retained_payload_reduction_percent",
            "value": mixed_retained_reduction,
            "interpretation": (
                "Primary representation-level memory result."
            ),
        },
        {
            "metric": "mixed_precision_additional_reduction_vs_compact_percent",
            "value": mixed_additional_reduction,
            "interpretation": (
                "Additional benefit from selected float32 storage."
            ),
        },
        {
            "metric": "mixed_precision_peak_process_reduction_percent",
            "value": mixed_peak_reduction,
            "interpretation": (
                "Supporting sampled resident-memory result."
            ),
        },
        {
            "metric": "mixed_precision_final_process_reduction_percent",
            "value": mixed_final_process_reduction,
            "interpretation": (
                "Supporting final resident-memory result."
            ),
        },
        {
            "metric": "compact_integer_runtime_change_percent",
            "value": compact_runtime_change,
            "interpretation": (
                "Negative values indicate lower median runtime."
            ),
        },
        {
            "metric": "mixed_precision_runtime_change_percent",
            "value": mixed_runtime_change,
            "interpretation": (
                "Median was lower, but runtime IQRs overlap."
            ),
        },
        {
            "metric": "maximum_relative_l2_trajectory_error",
            "value": maximum_relative_l2_error,
            "interpretation": (
                "Largest field-level relative trajectory deviation."
            ),
        },
        {
            "metric": "final_total_consumption_relative_error",
            "value": float(
                final_aggregates[
                    "total_consumption_relative_error"
                ]
            ),
            "interpretation": (
                "Final aggregate deviation after 240 months."
            ),
        },
        {
            "metric": "final_total_capital_stock_relative_error",
            "value": float(
                final_aggregates[
                    "total_capital_stock_relative_error"
                ]
            ),
            "interpretation": (
                "Final aggregate deviation after 240 months."
            ),
        },
        {
            "metric": "final_average_reservation_wage_relative_error",
            "value": float(
                final_aggregates[
                    "average_reservation_wage_relative_error"
                ]
            ),
            "interpretation": (
                "Final aggregate deviation after 240 months."
            ),
        },
    ]

    summary = {
        "configuration": trajectory[
            "configuration"
        ],
        "control_implementation": "rolling_history",
        "exact_variant": "compact_integer",
        "approximate_variant": "mixed_precision",
        "diagnostic_rtol": trajectory[
            "diagnostic_rtol"
        ],
        "diagnostic_atol": trajectory[
            "diagnostic_atol"
        ],
        "dynamic_current_state_reduction_percent": (
            percent_reduction(
                float(
                    control_dynamic_bytes
                ),
                float(
                    mixed_dynamic_bytes
                ),
            )
        ),
        "static_current_state_reduction_percent_vs_compact": (
            percent_reduction(
                float(
                    control_static_bytes
                ),
                float(
                    mixed_static_bytes
                ),
            )
        ),
        "compact_retained_payload_reduction_percent": (
            compact_retained_reduction
        ),
        "mixed_retained_payload_reduction_percent": (
            mixed_retained_reduction
        ),
        "mixed_additional_reduction_vs_compact_percent": (
            mixed_additional_reduction
        ),
        "mixed_peak_process_reduction_percent": (
            mixed_peak_reduction
        ),
        "mixed_final_process_reduction_percent": (
            mixed_final_process_reduction
        ),
        "compact_runtime_change_percent": (
            compact_runtime_change
        ),
        "mixed_runtime_change_percent": (
            mixed_runtime_change
        ),
        "runtime_iqr_overlap": (
            runtime_iqr_overlap
        ),
        "process_peak_iqr_overlap": (
            process_peak_iqr_overlap
        ),
        "maximum_relative_l2_trajectory_error": (
            maximum_relative_l2_error
        ),
        "maximum_absolute_field_error": (
            maximum_absolute_error
        ),
        "dynamic_fields_with_diagnostic_failures": (
            diagnostic_failed_fields
        ),
        "dynamic_fields_with_nonfinite_issues": (
            nonfinite_issue_fields
        ),
        "final_aggregates": (
            final_aggregates
        ),
        "selected_float32_fields": [
            "firms.capital_purchases",
            "firms.capital_stock",
            "firms.used_capital",
            "firms.wage_markup",
            "households.consumption",
            "households.income",
            "households.target_consumption",
            "households.states.consumption_weights",
            "households.states.saving_rates",
            "individuals.employee_income",
            "individuals.reservation_wage",
        ],
        "retained_float64_fields": [
            "firms.desired_labour_inputs",
            "firms.labour_inputs",
        ],
        "integer_policy": {
            "firms.capital_input_delays": "int8",
            "firms.states.firm_ids": "int32",
            "households.states.household_ids": "int32",
            "individuals.states.individual_ids": "int32",
            "individuals.states.corresponding_firm_ids": "int32",
            "individuals.states.corresponding_household_ids": "int32",
            "individuals.states.activity_status": "int8 (unchanged)",
        },
    }

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        OUTPUT_ROOT
        / "experiment_04_analysis.json"
    )

    csv_path = (
        OUTPUT_ROOT
        / "experiment_04_key_metrics.csv"
    )

    report_path = (
        OUTPUT_ROOT
        / "experiment_04_analysis.md"
    )

    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    write_csv(
        path=csv_path,
        rows=summary_rows,
    )

    lines = [
        "# Experiment 4 Consolidated Analysis",
        "",
        "## Research Question",
        "",
        (
            "To what extent can field-specific integer compaction and "
            "selective use of 32-bit floating-point representations reduce "
            "the memory footprint of an Oxford-inspired economic ABM while "
            "preserving acceptable numerical accuracy and computational "
            "performance?"
        ),
        "",
        "## Evaluated Implementations",
        "",
        "- `rolling_history`: float64/int64 control.",
        "- `compact_integer`: scalable compact integer metadata with unchanged floating precision.",
        "- `mixed_precision`: compact integers plus selected float32 stored state.",
        "",
        "## Representation Policy",
        "",
        "Identifier and relationship arrays were stored as `int32` rather than "
        "the audit's observed-range `int16` recommendation. This preserved "
        "support for substantially larger simulations and negative sentinel "
        "values while halving their byte width relative to `int64`.",
        "",
        "The mixed-precision implementation stored 11 audited fields as "
        "`float32`. `firms.desired_labour_inputs` and `firms.labour_inputs` "
        "remained `float64` because their observed values exceeded the finite "
        "`float32` range.",
        "",
        "## Consolidated Results",
        "",
        "| Measure | Compact integer | Mixed precision |",
        "|---|---:|---:|",
        (
            "| Retained NumPy payload reduction vs rolling | "
            f"{compact_retained_reduction:.2f}% | "
            f"{mixed_retained_reduction:.2f}% |"
        ),
        (
            "| Median sampled peak-process change vs rolling | "
            f"{float(compact_process['peak_change_vs_rolling_percent']):+.2f}% | "
            f"{float(mixed_process['peak_change_vs_rolling_percent']):+.2f}% |"
        ),
        (
            "| Median simulation-runtime change vs rolling | "
            f"{compact_runtime_change:+.2f}% | "
            f"{mixed_runtime_change:+.2f}% |"
        ),
        (
            "| Exact trajectory preservation | Yes | No, tolerance-validated |"
        ),
        "",
        "## Numerical Accuracy",
        "",
        (
            f"- Dynamic fields with diagnostic failures: "
            f"{diagnostic_failed_fields} of {len(dynamic_fields)}."
        ),
        (
            f"- Dynamic fields with non-finite issues: "
            f"{nonfinite_issue_fields}."
        ),
        (
            f"- Maximum relative L2 trajectory deviation: "
            f"{maximum_relative_l2_error:.8g}."
        ),
        (
            "- Final total-consumption relative error: "
            f"{float(final_aggregates['total_consumption_relative_error']):.8g}."
        ),
        (
            "- Final total-capital-stock relative error: "
            f"{float(final_aggregates['total_capital_stock_relative_error']):.8g}."
        ),
        (
            "- Final average-reservation-wage relative error: "
            f"{float(final_aggregates['average_reservation_wage_relative_error']):.8g}."
        ),
        "",
        "The largest absolute errors occurred in the two labour fields that "
        "remained float64. Their values grew to approximately 10^38, so the "
        "relative trajectory error is the meaningful measure. Their divergence "
        "was inherited from upstream float32 state rather than direct conversion.",
        "",
        "## Memory Interpretation",
        "",
        (
            f"Compact integers reduced the complete retained payload by only "
            f"{compact_retained_reduction:.2f}%. Integer metadata therefore "
            "represented a relatively small share of retained model state."
        ),
        "",
        (
            f"Mixed precision reduced the explicitly retained NumPy payload "
            f"by {mixed_retained_reduction:.2f}% relative to rolling history "
            f"and by an additional {mixed_additional_reduction:.2f}% relative "
            "to compact integers alone."
        ),
        "",
        (
            f"The independently sampled median peak-process increase fell by "
            f"{mixed_peak_reduction:.2f}%. "
            + (
                "The peak-memory IQRs did not overlap, strengthening the "
                "evidence that the process-level reduction was systematic."
                if not process_peak_iqr_overlap
                else
                "The peak-memory IQRs overlapped, so this process-level result "
                "should be treated as supporting rather than conclusive evidence."
            )
        ),
        "",
        "## Runtime Interpretation",
        "",
        (
            f"The mixed-precision median simulation time was "
            f"{abs(mixed_runtime_change):.2f}% "
            f"{'lower' if mixed_runtime_change < 0.0 else 'higher'} than "
            "rolling history."
        ),
        "",
        (
            "However, the runtime IQRs overlapped. The experiment therefore "
            "does not establish a reliable speedup, but it also provides no "
            "evidence of a systematic runtime penalty."
            if runtime_iqr_overlap
            else
            "The runtime IQRs did not overlap, providing stronger evidence "
            "for a systematic runtime difference."
        ),
        "",
        "## Conclusion",
        "",
        (
            "Field-specific mixed precision was the effective optimization. "
            "It approximately halved the explicitly retained numerical payload "
            "and materially reduced sampled process-memory growth while "
            "remaining numerically stable over the full 240-month deterministic "
            "trajectory. Integer compaction was exact and scalable but produced "
            "only a small total-memory reduction because integer metadata was "
            "not the dominant component of retained state."
        ),
        "",
        "The experiment supports mixed precision as a memory optimization, not "
        "as a proven runtime optimization. Its validity is limited to the "
        "audited fields, observed value ranges, deterministic configuration, "
        "and selected numerical tolerances.",
        "",
    ]

    report_path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )

    plot_retained_payload(
        retained_rows=retained_rows,
    )

    print(
        f"Wrote: {json_path}"
    )
    print(
        f"Wrote: {csv_path}"
    )
    print(
        f"Wrote: {report_path}"
    )


if __name__ == "__main__":
    main()
