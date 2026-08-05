from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from prototype.archival.snapshot import (
    capture_dynamic_state,
    capture_static_state,
)
from prototype.benchmarking.benchmark import create_model
from prototype.benchmarking.implementations import get_implementation
from prototype.config import SimulationConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "development"
    / "experiment_04_compact_representation"
    / "trajectory_validation"
)

CONTROL_IMPLEMENTATION = "compact_integer"
CANDIDATE_IMPLEMENTATION = "mixed_precision"

# These thresholds are diagnostic rather than a final statement of
# economic acceptability. The resulting field-level metrics must still
# be interpreted in relation to the model variables and thesis scope.
DIAGNOSTIC_RTOL = 1.0e-5
DIAGNOSTIC_ATOL = 1.0e-3


def standard_config() -> SimulationConfig:
    """Return the full Experiment 4 validation configuration."""

    return SimulationConfig(
        n_households=2_000,
        n_individuals=4_000,
        n_firms=500,
        n_industries=10,
        n_months=240,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        unemployment_benefit=1_200.0,
        random_seed=42,
    )


def create_implementation_model(
    implementation_name: str,
    config: SimulationConfig,
):
    """Create one registered deterministic implementation."""

    implementation = get_implementation(
        implementation_name
    )

    return create_model(
        config=config,
        household_class=implementation.household_class,
        firm_class=implementation.firm_class,
        individual_class=implementation.individual_class,
    )


def finite_max(
    values: np.ndarray,
) -> float:
    """Return a finite maximum, or zero for an empty array."""

    if values.size == 0:
        return 0.0

    return float(
        np.max(values)
    )


def finite_mean(
    values: np.ndarray,
) -> float:
    """Return a finite mean, or zero for an empty array."""

    if values.size == 0:
        return 0.0

    return float(
        np.mean(values)
    )


def comparison_metrics(
    category: str,
    month: int,
    field_name: str,
    control_value: np.ndarray,
    candidate_value: np.ndarray,
) -> dict[str, Any]:
    """Calculate one field's numerical and representation metrics."""

    control_array = np.asarray(
        control_value
    )

    candidate_array = np.asarray(
        candidate_value
    )

    if control_array.shape != candidate_array.shape:
        raise ValueError(
            f"Shape mismatch for '{field_name}' at month {month}: "
            f"{control_array.shape} versus {candidate_array.shape}."
        )

    control_float = control_array.astype(
        np.float64,
        copy=False,
    )

    candidate_float = candidate_array.astype(
        np.float64,
        copy=False,
    )

    control_finite = np.isfinite(
        control_float
    )

    candidate_finite = np.isfinite(
        candidate_float
    )

    nonfinite_mismatch_count = int(
        np.count_nonzero(
            control_finite
            != candidate_finite
        )
    )

    candidate_nonfinite_count = int(
        candidate_array.size
        - np.count_nonzero(
            candidate_finite
        )
    )

    both_finite = (
        control_finite
        & candidate_finite
    )

    finite_control = control_float[
        both_finite
    ]

    finite_candidate = candidate_float[
        both_finite
    ]

    absolute_error = np.abs(
        finite_candidate
        - finite_control
    )

    nonzero_control = (
        finite_control != 0.0
    )

    relative_error = np.divide(
        absolute_error,
        np.abs(
            finite_control
        ),
        out=np.zeros_like(
            absolute_error
        ),
        where=nonzero_control,
    )

    differing_values = int(
        np.count_nonzero(
            finite_candidate
            != finite_control
        )
    )

    total_values = int(
        control_array.size
    )

    exact_fraction = (
        1.0
        if total_values == 0
        else float(
            (
                total_values
                - differing_values
                - nonfinite_mismatch_count
            )
            / total_values
        )
    )

    squared_error = (
        absolute_error
        * absolute_error
    )

    rmse = (
        math.sqrt(
            finite_mean(
                squared_error
            )
        )
        if squared_error.size > 0
        else 0.0
    )

    control_l2 = float(
        np.linalg.norm(
            finite_control.ravel()
        )
    )

    difference_l2 = float(
        np.linalg.norm(
            (
                finite_candidate
                - finite_control
            ).ravel()
        )
    )

    relative_l2_error = (
        difference_l2 / control_l2
        if control_l2 != 0.0
        else (
            0.0
            if difference_l2 == 0.0
            else math.inf
        )
    )

    allclose = bool(
        nonfinite_mismatch_count == 0
        and np.allclose(
            control_float,
            candidate_float,
            rtol=DIAGNOSTIC_RTOL,
            atol=DIAGNOSTIC_ATOL,
            equal_nan=True,
        )
    )

    return {
        "category": category,
        "month": month,
        "field_name": field_name,
        "control_dtype": str(
            control_array.dtype
        ),
        "candidate_dtype": str(
            candidate_array.dtype
        ),
        "shape": "x".join(
            str(size)
            for size in control_array.shape
        ),
        "elements": total_values,
        "control_bytes": int(
            control_array.nbytes
        ),
        "candidate_bytes": int(
            candidate_array.nbytes
        ),
        "representation_saving_percent": (
            0.0
            if control_array.nbytes == 0
            else float(
                100.0
                * (
                    control_array.nbytes
                    - candidate_array.nbytes
                )
                / control_array.nbytes
            )
        ),
        "differing_values": differing_values,
        "exact_fraction": exact_fraction,
        "max_absolute_error": finite_max(
            absolute_error
        ),
        "mean_absolute_error": finite_mean(
            absolute_error
        ),
        "rmse": rmse,
        "max_relative_error_nonzero_control": finite_max(
            relative_error[
                nonzero_control
            ]
        ),
        "mean_relative_error_nonzero_control": finite_mean(
            relative_error[
                nonzero_control
            ]
        ),
        "relative_l2_error": relative_l2_error,
        "candidate_nonfinite_count": candidate_nonfinite_count,
        "nonfinite_mismatch_count": nonfinite_mismatch_count,
        "diagnostic_allclose": allclose,
    }


def compare_snapshots(
    category: str,
    month: int,
    control_snapshot: dict[str, np.ndarray],
    candidate_snapshot: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Compare all fields in two snapshots."""

    control_fields = set(
        control_snapshot
    )

    candidate_fields = set(
        candidate_snapshot
    )

    if control_fields != candidate_fields:
        raise ValueError(
            "Snapshot schemas differ. "
            f"Only in control: {sorted(control_fields - candidate_fields)}. "
            f"Only in candidate: {sorted(candidate_fields - control_fields)}."
        )

    return [
        comparison_metrics(
            category=category,
            month=month,
            field_name=field_name,
            control_value=control_snapshot[
                field_name
            ],
            candidate_value=candidate_snapshot[
                field_name
            ],
        )
        for field_name in sorted(
            control_fields
        )
    ]


def aggregate_outputs(
    month: int,
    control_model,
    candidate_model,
) -> dict[str, Any]:
    """Capture central model-level outputs for one month."""

    control_consumption = float(
        np.sum(
            control_model.households.ts.current(
                "consumption"
            ),
            dtype=np.float64,
        )
    )

    candidate_consumption = float(
        np.sum(
            candidate_model.households.ts.current(
                "consumption"
            ),
            dtype=np.float64,
        )
    )

    control_capital_stock = float(
        np.sum(
            control_model.firms.ts.current(
                "capital_stock"
            ),
            dtype=np.float64,
        )
    )

    candidate_capital_stock = float(
        np.sum(
            candidate_model.firms.ts.current(
                "capital_stock"
            ),
            dtype=np.float64,
        )
    )

    control_reservation_wage = float(
        np.mean(
            control_model.individuals.ts.current(
                "reservation_wage"
            ),
            dtype=np.float64,
        )
    )

    candidate_reservation_wage = float(
        np.mean(
            candidate_model.individuals.ts.current(
                "reservation_wage"
            ),
            dtype=np.float64,
        )
    )

    values = {
        "month": month,
        "control_total_consumption": control_consumption,
        "candidate_total_consumption": candidate_consumption,
        "control_total_capital_stock": control_capital_stock,
        "candidate_total_capital_stock": candidate_capital_stock,
        "control_average_reservation_wage": control_reservation_wage,
        "candidate_average_reservation_wage": candidate_reservation_wage,
    }

    for prefix in (
        "total_consumption",
        "total_capital_stock",
        "average_reservation_wage",
    ):
        control_value = values[
            f"control_{prefix}"
        ]

        candidate_value = values[
            f"candidate_{prefix}"
        ]

        absolute_error = abs(
            candidate_value
            - control_value
        )

        relative_error = (
            absolute_error
            / abs(
                control_value
            )
            if control_value != 0.0
            else (
                0.0
                if absolute_error == 0.0
                else math.inf
            )
        )

        values[
            f"{prefix}_absolute_error"
        ] = absolute_error

        values[
            f"{prefix}_relative_error"
        ] = relative_error

    return values


def summarise_fields(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate month-level records into one row per field."""

    groups: dict[
        tuple[str, str],
        list[dict[str, Any]],
    ] = {}

    for record in records:
        key = (
            str(record["category"]),
            str(record["field_name"]),
        )

        groups.setdefault(
            key,
            [],
        ).append(
            record
        )

    summaries: list[
        dict[str, Any]
    ] = []

    for (
        category,
        field_name,
    ), field_records in sorted(
        groups.items()
    ):
        failed_months = [
            int(record["month"])
            for record in field_records
            if not bool(
                record[
                    "diagnostic_allclose"
                ]
            )
        ]

        summaries.append(
            {
                "category": category,
                "field_name": field_name,
                "control_dtype": field_records[
                    0
                ]["control_dtype"],
                "candidate_dtype": field_records[
                    0
                ]["candidate_dtype"],
                "control_bytes_per_snapshot": field_records[
                    0
                ]["control_bytes"],
                "candidate_bytes_per_snapshot": field_records[
                    0
                ]["candidate_bytes"],
                "representation_saving_percent": field_records[
                    0
                ][
                    "representation_saving_percent"
                ],
                "maximum_absolute_error": max(
                    float(
                        record[
                            "max_absolute_error"
                        ]
                    )
                    for record in field_records
                ),
                "maximum_relative_error_nonzero_control": max(
                    float(
                        record[
                            "max_relative_error_nonzero_control"
                        ]
                    )
                    for record in field_records
                ),
                "maximum_relative_l2_error": max(
                    float(
                        record[
                            "relative_l2_error"
                        ]
                    )
                    for record in field_records
                ),
                "maximum_rmse": max(
                    float(
                        record[
                            "rmse"
                        ]
                    )
                    for record in field_records
                ),
                "minimum_exact_fraction": min(
                    float(
                        record[
                            "exact_fraction"
                        ]
                    )
                    for record in field_records
                ),
                "candidate_nonfinite_count": sum(
                    int(
                        record[
                            "candidate_nonfinite_count"
                        ]
                    )
                    for record in field_records
                ),
                "nonfinite_mismatch_count": sum(
                    int(
                        record[
                            "nonfinite_mismatch_count"
                        ]
                    )
                    for record in field_records
                ),
                "diagnostic_failed_months": len(
                    failed_months
                ),
                "first_diagnostic_failure_month": (
                    min(
                        failed_months
                    )
                    if failed_months
                    else None
                ),
            }
        )

    return summaries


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
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(
                rows[0]
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def write_report(
    path: Path,
    config: SimulationConfig,
    field_summaries: list[dict[str, Any]],
    aggregate_records: list[dict[str, Any]],
) -> None:
    """Write a concise Markdown interpretation report."""

    dynamic_summaries = [
        summary
        for summary in field_summaries
        if summary["category"]
        == "dynamic"
    ]

    static_summaries = [
        summary
        for summary in field_summaries
        if summary["category"]
        == "static"
    ]

    failed_fields = [
        summary
        for summary in dynamic_summaries
        if int(
            summary[
                "diagnostic_failed_months"
            ]
        )
        > 0
    ]

    nonfinite_fields = [
        summary
        for summary in dynamic_summaries
        if int(
            summary[
                "candidate_nonfinite_count"
            ]
        )
        > 0
        or int(
            summary[
                "nonfinite_mismatch_count"
            ]
        )
        > 0
    ]

    largest_absolute = sorted(
        dynamic_summaries,
        key=lambda item: float(
            item[
                "maximum_absolute_error"
            ]
        ),
        reverse=True,
    )

    largest_relative = sorted(
        dynamic_summaries,
        key=lambda item: float(
            item[
                "maximum_relative_l2_error"
            ]
        ),
        reverse=True,
    )

    final_aggregates = aggregate_records[
        -1
    ]

    control_dynamic_bytes = sum(
        int(
            summary[
                "control_bytes_per_snapshot"
            ]
        )
        for summary in dynamic_summaries
    )

    candidate_dynamic_bytes = sum(
        int(
            summary[
                "candidate_bytes_per_snapshot"
            ]
        )
        for summary in dynamic_summaries
    )

    control_static_bytes = sum(
        int(
            summary[
                "control_bytes_per_snapshot"
            ]
        )
        for summary in static_summaries
    )

    candidate_static_bytes = sum(
        int(
            summary[
                "candidate_bytes_per_snapshot"
            ]
        )
        for summary in static_summaries
    )

    dynamic_saving = (
        100.0
        * (
            control_dynamic_bytes
            - candidate_dynamic_bytes
        )
        / control_dynamic_bytes
    )

    static_saving = (
        100.0
        * (
            control_static_bytes
            - candidate_static_bytes
        )
        / control_static_bytes
    )

    lines = [
        "# Experiment 4 Mixed-Precision Trajectory Validation",
        "",
        "## Configuration",
        "",
        f"- Control: `{CONTROL_IMPLEMENTATION}`",
        f"- Candidate: `{CANDIDATE_IMPLEMENTATION}`",
        f"- Households: {config.n_households:,}",
        f"- Individuals: {config.n_individuals:,}",
        f"- Firms: {config.n_firms:,}",
        f"- Industries: {config.n_industries}",
        f"- Months: {config.n_months}",
        f"- Random seed: {config.random_seed}",
        "",
        "## Diagnostic Threshold",
        "",
        (
            f"- `rtol = {DIAGNOSTIC_RTOL:g}`, "
            f"`atol = {DIAGNOSTIC_ATOL:g}`"
        ),
        (
            "- This is a numerical diagnostic threshold, not by itself "
            "a final claim of economic acceptability."
        ),
        "",
        "## Achieved Current-State Representation",
        "",
        "| Category | Control bytes | Candidate bytes | Saving |",
        "|---|---:|---:|---:|",
        (
            f"| Static | {control_static_bytes:,} | "
            f"{candidate_static_bytes:,} | {static_saving:.2f}% |"
        ),
        (
            f"| Dynamic | {control_dynamic_bytes:,} | "
            f"{candidate_dynamic_bytes:,} | {dynamic_saving:.2f}% |"
        ),
        "",
        "These figures describe one captured current state. They do not yet "
        "include the different field-specific rolling-history lengths.",
        "",
        "## Numerical Stability",
        "",
        (
            f"- Dynamic fields with a diagnostic failure: "
            f"{len(failed_fields)} of {len(dynamic_summaries)}"
        ),
        (
            f"- Dynamic fields with candidate non-finite values or "
            f"finite/non-finite mismatches: {len(nonfinite_fields)}"
        ),
        "",
        "## Largest Dynamic Field Errors",
        "",
        "| Field | Maximum absolute error | Maximum relative L2 error | "
        "Failed months |",
        "|---|---:|---:|---:|",
    ]

    for summary in largest_absolute[
        :8
    ]:
        lines.append(
            "| "
            f"`{summary['field_name']}` | "
            f"{float(summary['maximum_absolute_error']):.8g} | "
            f"{float(summary['maximum_relative_l2_error']):.8g} | "
            f"{int(summary['diagnostic_failed_months'])} |"
        )

    lines.extend(
        [
            "",
            "## Largest Relative Trajectory Deviations",
            "",
            "| Field | Maximum relative L2 error | "
            "Maximum relative element error | First failed month |",
            "|---|---:|---:|---:|",
        ]
    )

    for summary in largest_relative[
        :8
    ]:
        first_failure = summary[
            "first_diagnostic_failure_month"
        ]

        lines.append(
            "| "
            f"`{summary['field_name']}` | "
            f"{float(summary['maximum_relative_l2_error']):.8g} | "
            f"{float(summary['maximum_relative_error_nonzero_control']):.8g} | "
            f"{first_failure if first_failure is not None else '—'} |"
        )

    lines.extend(
        [
            "",
            f"## Final Aggregates at Month {config.n_months}",
            "",
            "| Output | Control | Candidate | Absolute error | Relative error |",
            "|---|---:|---:|---:|---:|",
            (
                "| Total consumption | "
                f"{final_aggregates['control_total_consumption']:.10g} | "
                f"{final_aggregates['candidate_total_consumption']:.10g} | "
                f"{final_aggregates['total_consumption_absolute_error']:.8g} | "
                f"{final_aggregates['total_consumption_relative_error']:.8g} |"
            ),
            (
                "| Total capital stock | "
                f"{final_aggregates['control_total_capital_stock']:.10g} | "
                f"{final_aggregates['candidate_total_capital_stock']:.10g} | "
                f"{final_aggregates['total_capital_stock_absolute_error']:.8g} | "
                f"{final_aggregates['total_capital_stock_relative_error']:.8g} |"
            ),
            (
                "| Average reservation wage | "
                f"{final_aggregates['control_average_reservation_wage']:.10g} | "
                f"{final_aggregates['candidate_average_reservation_wage']:.10g} | "
                f"{final_aggregates['average_reservation_wage_absolute_error']:.8g} | "
                f"{final_aggregates['average_reservation_wage_relative_error']:.8g} |"
            ),
            "",
            "## Interpretation Boundary",
            "",
            "This run measures complete deterministic trajectory divergence "
            "caused by the selected stored representations. It does not yet "
            "establish runtime or full retained-memory effects, and it does "
            "not claim that the diagnostic threshold is an economically "
            "meaningful tolerance without field-specific interpretation.",
            "",
        ]
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        "\n".join(
            lines
        ),
        encoding="utf-8",
    )


def main() -> None:
    """Run complete trajectory validation and write result artifacts."""

    config = standard_config()

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    control_model = create_implementation_model(
        implementation_name=CONTROL_IMPLEMENTATION,
        config=config,
    )

    candidate_model = create_implementation_model(
        implementation_name=CANDIDATE_IMPLEMENTATION,
        config=config,
    )

    field_records: list[
        dict[str, Any]
    ] = []

    aggregate_records: list[
        dict[str, Any]
    ] = []

    field_records.extend(
        compare_snapshots(
            category="static",
            month=0,
            control_snapshot=capture_static_state(
                control_model
            ),
            candidate_snapshot=capture_static_state(
                candidate_model
            ),
        )
    )

    field_records.extend(
        compare_snapshots(
            category="dynamic",
            month=0,
            control_snapshot=capture_dynamic_state(
                control_model
            ),
            candidate_snapshot=capture_dynamic_state(
                candidate_model
            ),
        )
    )

    aggregate_records.append(
        aggregate_outputs(
            month=0,
            control_model=control_model,
            candidate_model=candidate_model,
        )
    )

    for month in range(
        1,
        config.n_months + 1,
    ):
        control_model.step()
        candidate_model.step()

        if (
            control_model.month != month
            or candidate_model.month != month
        ):
            raise RuntimeError(
                f"Unexpected model month after step {month}: "
                f"control={control_model.month}, "
                f"candidate={candidate_model.month}."
            )

        field_records.extend(
            compare_snapshots(
                category="dynamic",
                month=month,
                control_snapshot=capture_dynamic_state(
                    control_model
                ),
                candidate_snapshot=capture_dynamic_state(
                    candidate_model
                ),
            )
        )

        aggregate_records.append(
            aggregate_outputs(
                month=month,
                control_model=control_model,
                candidate_model=candidate_model,
            )
        )

    field_summaries = summarise_fields(
        field_records
    )

    monthly_path = (
        OUTPUT_ROOT
        / "trajectory_field_monthly.csv"
    )

    summary_path = (
        OUTPUT_ROOT
        / "trajectory_field_summary.csv"
    )

    aggregates_path = (
        OUTPUT_ROOT
        / "trajectory_aggregates.csv"
    )

    json_path = (
        OUTPUT_ROOT
        / "trajectory_summary.json"
    )

    report_path = (
        OUTPUT_ROOT
        / "trajectory_validation_report.md"
    )

    write_csv(
        path=monthly_path,
        rows=field_records,
    )

    write_csv(
        path=summary_path,
        rows=field_summaries,
    )

    write_csv(
        path=aggregates_path,
        rows=aggregate_records,
    )

    final_aggregates = aggregate_records[
        -1
    ]

    json_summary = {
        "configuration": asdict(
            config
        ),
        "control_implementation": CONTROL_IMPLEMENTATION,
        "candidate_implementation": CANDIDATE_IMPLEMENTATION,
        "diagnostic_rtol": DIAGNOSTIC_RTOL,
        "diagnostic_atol": DIAGNOSTIC_ATOL,
        "dynamic_fields": sum(
            1
            for summary in field_summaries
            if summary["category"]
            == "dynamic"
        ),
        "dynamic_fields_with_diagnostic_failures": sum(
            1
            for summary in field_summaries
            if (
                summary["category"]
                == "dynamic"
                and int(
                    summary[
                        "diagnostic_failed_months"
                    ]
                )
                > 0
            )
        ),
        "dynamic_fields_with_nonfinite_issues": sum(
            1
            for summary in field_summaries
            if (
                summary["category"]
                == "dynamic"
                and (
                    int(
                        summary[
                            "candidate_nonfinite_count"
                        ]
                    )
                    > 0
                    or int(
                        summary[
                            "nonfinite_mismatch_count"
                        ]
                    )
                    > 0
                )
            )
        ),
        "final_aggregates": final_aggregates,
    }

    json_path.write_text(
        json.dumps(
            json_summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    write_report(
        path=report_path,
        config=config,
        field_summaries=field_summaries,
        aggregate_records=aggregate_records,
    )

    print(
        f"Wrote: {monthly_path}"
    )
    print(
        f"Wrote: {summary_path}"
    )
    print(
        f"Wrote: {aggregates_path}"
    )
    print(
        f"Wrote: {json_path}"
    )
    print(
        f"Wrote: {report_path}"
    )


if __name__ == "__main__":
    main()
