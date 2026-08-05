from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from prototype.benchmarking.benchmark import create_model
from prototype.benchmarking.implementations import get_implementation
from prototype.config import SimulationConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "development"
    / "experiment_04_compact_representation"
    / "retained_memory"
)

IMPLEMENTATION_NAMES = (
    "rolling_history",
    "compact_integer",
    "mixed_precision",
)


def standard_config() -> SimulationConfig:
    """Return the full Experiment 4 retained-memory configuration."""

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


def iter_static_arrays(
    model,
) -> Iterable[tuple[str, np.ndarray]]:
    """Yield representation-relevant static arrays."""

    for owner_name in (
        "firms",
        "households",
        "individuals",
    ):
        owner = getattr(
            model,
            owner_name,
        )

        for field_name, value in sorted(
            owner.states.items()
        ):
            if isinstance(
                value,
                np.ndarray,
            ):
                yield (
                    f"{owner_name}.states.{field_name}",
                    value,
                )

    if isinstance(
        model.firms.capital_input_delays,
        np.ndarray,
    ):
        yield (
            "firms.capital_input_delays",
            model.firms.capital_input_delays,
        )


def iter_timeseries(
    model,
) -> Iterable[tuple[str, Any]]:
    """Yield every agent time-series container."""

    yield (
        "firms",
        model.firms.ts,
    )
    yield (
        "households",
        model.households.ts,
    )
    yield (
        "individuals",
        model.individuals.ts,
    )


def array_record(
    *,
    implementation: str,
    month: int,
    category: str,
    field_name: str,
    history_index: int | None,
    array: np.ndarray,
) -> dict[str, Any]:
    """Describe one uniquely retained NumPy array."""

    return {
        "implementation": implementation,
        "month": month,
        "category": category,
        "field_name": field_name,
        "history_index": (
            ""
            if history_index is None
            else history_index
        ),
        "dtype": str(
            array.dtype
        ),
        "shape": "x".join(
            str(size)
            for size in array.shape
        ),
        "elements": int(
            array.size
        ),
        "bytes": int(
            array.nbytes
        ),
        "owns_data": bool(
            array.flags.owndata
        ),
        "contiguous": bool(
            array.flags.c_contiguous
        ),
    }


def collect_retained_arrays(
    model,
    implementation: str,
    month: int,
) -> list[dict[str, Any]]:
    """Collect unique representation-managed NumPy arrays.

    Arrays are counted once by Python object identity. This prevents the
    same initial array from being counted twice when a rolling time
    series references it both as its permanent initial value and as the
    first retained history entry.
    """

    records: list[
        dict[str, Any]
    ] = []

    seen_array_ids: set[
        int
    ] = set()

    def add(
        *,
        category: str,
        field_name: str,
        history_index: int | None,
        value: Any,
    ) -> None:
        if not isinstance(
            value,
            np.ndarray,
        ):
            raise TypeError(
                f"Expected NumPy array for '{field_name}', "
                f"received {type(value).__name__}."
            )

        object_id = id(
            value
        )

        if object_id in seen_array_ids:
            return

        seen_array_ids.add(
            object_id
        )

        records.append(
            array_record(
                implementation=implementation,
                month=month,
                category=category,
                field_name=field_name,
                history_index=history_index,
                array=value,
            )
        )

    for field_name, value in iter_static_arrays(
        model
    ):
        add(
            category="static",
            field_name=field_name,
            history_index=None,
            value=value,
        )

    for owner_name, time_series in iter_timeseries(
        model
    ):
        if not hasattr(
            time_series,
            "initial_values",
        ):
            raise TypeError(
                f"{owner_name} does not use a rolling time series."
            )

        if not hasattr(
            time_series,
            "data",
        ):
            raise TypeError(
                f"{owner_name} time series has no retained data."
            )

        for field_name, value in sorted(
            time_series.initial_values.items()
        ):
            add(
                category="permanent_initial",
                field_name=(
                    f"{owner_name}.ts.{field_name}"
                ),
                history_index=None,
                value=value,
            )

        for field_name, history in sorted(
            time_series.data.items()
        ):
            for history_index, value in enumerate(
                history
            ):
                add(
                    category="working_history",
                    field_name=(
                        f"{owner_name}.ts.{field_name}"
                    ),
                    history_index=history_index,
                    value=value,
                )

    return records


def summarise_records(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarise one implementation at one month."""

    categories = (
        "static",
        "permanent_initial",
        "working_history",
    )

    summary: dict[
        str,
        Any,
    ] = {
        "implementation": records[
            0
        ]["implementation"],
        "month": records[
            0
        ]["month"],
        "array_count": len(
            records
        ),
        "total_bytes": sum(
            int(
                record["bytes"]
            )
            for record in records
        ),
    }

    for category in categories:
        category_records = [
            record
            for record in records
            if record["category"]
            == category
        ]

        summary[
            f"{category}_arrays"
        ] = len(
            category_records
        )

        summary[
            f"{category}_bytes"
        ] = sum(
            int(
                record["bytes"]
            )
            for record in category_records
        )

    return summary


def calculate_saving_percent(
    control_bytes: int,
    candidate_bytes: int,
) -> float:
    """Calculate a byte reduction relative to a control."""

    if control_bytes == 0:
        return 0.0

    return float(
        100.0
        * (
            control_bytes
            - candidate_bytes
        )
        / control_bytes
    )


def final_comparison_rows(
    final_summaries: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create final comparison rows with both relevant controls."""

    rolling = final_summaries[
        "rolling_history"
    ]

    compact = final_summaries[
        "compact_integer"
    ]

    rows: list[
        dict[str, Any]
    ] = []

    for implementation_name in IMPLEMENTATION_NAMES:
        summary = final_summaries[
            implementation_name
        ]

        rows.append(
            {
                **summary,
                "saving_vs_rolling_percent": (
                    calculate_saving_percent(
                        control_bytes=int(
                            rolling[
                                "total_bytes"
                            ]
                        ),
                        candidate_bytes=int(
                            summary[
                                "total_bytes"
                            ]
                        ),
                    )
                ),
                "saving_vs_compact_integer_percent": (
                    calculate_saving_percent(
                        control_bytes=int(
                            compact[
                                "total_bytes"
                            ]
                        ),
                        candidate_bytes=int(
                            summary[
                                "total_bytes"
                            ]
                        ),
                    )
                ),
            }
        )

    return rows


def field_comparison_rows(
    final_records: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Compare final retained bytes field by field."""

    indexed: dict[
        str,
        dict[tuple[str, str], dict[str, Any]],
    ] = {}

    for implementation_name, records in final_records.items():
        by_field: dict[
            tuple[str, str],
            dict[str, Any],
        ] = {}

        for record in records:
            key = (
                str(
                    record["category"]
                ),
                str(
                    record["field_name"]
                ),
            )

            aggregate = by_field.setdefault(
                key,
                {
                    "category": key[
                        0
                    ],
                    "field_name": key[
                        1
                    ],
                    "arrays": 0,
                    "bytes": 0,
                    "dtypes": set(),
                },
            )

            aggregate[
                "arrays"
            ] += 1

            aggregate[
                "bytes"
            ] += int(
                record["bytes"]
            )

            aggregate[
                "dtypes"
            ].add(
                str(
                    record["dtype"]
                )
            )

        indexed[
            implementation_name
        ] = by_field

    all_keys = sorted(
        set().union(
            *(
                set(
                    fields
                )
                for fields in indexed.values()
            )
        )
    )

    rows: list[
        dict[str, Any]
    ] = []

    for category, field_name in all_keys:
        row: dict[
            str,
            Any,
        ] = {
            "category": category,
            "field_name": field_name,
        }

        for implementation_name in IMPLEMENTATION_NAMES:
            aggregate = indexed[
                implementation_name
            ][
                (
                    category,
                    field_name,
                )
            ]

            row[
                f"{implementation_name}_arrays"
            ] = aggregate[
                "arrays"
            ]

            row[
                f"{implementation_name}_bytes"
            ] = aggregate[
                "bytes"
            ]

            row[
                f"{implementation_name}_dtypes"
            ] = ",".join(
                sorted(
                    aggregate[
                        "dtypes"
                    ]
                )
            )

        row[
            "compact_saving_vs_rolling_percent"
        ] = calculate_saving_percent(
            control_bytes=int(
                row[
                    "rolling_history_bytes"
                ]
            ),
            candidate_bytes=int(
                row[
                    "compact_integer_bytes"
                ]
            ),
        )

        row[
            "mixed_saving_vs_rolling_percent"
        ] = calculate_saving_percent(
            control_bytes=int(
                row[
                    "rolling_history_bytes"
                ]
            ),
            candidate_bytes=int(
                row[
                    "mixed_precision_bytes"
                ]
            ),
        )

        row[
            "mixed_saving_vs_compact_percent"
        ] = calculate_saving_percent(
            control_bytes=int(
                row[
                    "compact_integer_bytes"
                ]
            ),
            candidate_bytes=int(
                row[
                    "mixed_precision_bytes"
                ]
            ),
        )

        rows.append(
            row
        )

    return rows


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


def format_mib(
    byte_count: int,
) -> str:
    """Format a byte count in mebibytes."""

    return (
        f"{byte_count / (1024 ** 2):.4f}"
    )


def write_report(
    path: Path,
    config: SimulationConfig,
    final_rows: list[dict[str, Any]],
    field_rows: list[dict[str, Any]],
) -> None:
    """Write a concise Markdown retained-memory report."""

    by_name = {
        str(
            row["implementation"]
        ): row
        for row in final_rows
    }

    rolling = by_name[
        "rolling_history"
    ]

    compact = by_name[
        "compact_integer"
    ]

    mixed = by_name[
        "mixed_precision"
    ]

    largest_mixed_savings = sorted(
        field_rows,
        key=lambda row: int(
            row[
                "rolling_history_bytes"
            ]
        )
        - int(
            row[
                "mixed_precision_bytes"
            ]
        ),
        reverse=True,
    )

    lines = [
        "# Experiment 4 Retained-Memory Comparison",
        "",
        "## Configuration",
        "",
        f"- Households: {config.n_households:,}",
        f"- Individuals: {config.n_individuals:,}",
        f"- Firms: {config.n_firms:,}",
        f"- Industries: {config.n_industries}",
        f"- Months: {config.n_months}",
        f"- Random seed: {config.random_seed}",
        "",
        "## Final Representation-Managed NumPy Payload",
        "",
        "| Implementation | Static MiB | Permanent initial MiB | "
        "Working history MiB | Total MiB | Saving vs rolling |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in final_rows:
        lines.append(
            "| "
            f"`{row['implementation']}` | "
            f"{format_mib(int(row['static_bytes']))} | "
            f"{format_mib(int(row['permanent_initial_bytes']))} | "
            f"{format_mib(int(row['working_history_bytes']))} | "
            f"{format_mib(int(row['total_bytes']))} | "
            f"{float(row['saving_vs_rolling_percent']):.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Main Comparisons",
            "",
            (
                "- Compact integer representation reduced the final "
                f"retained payload by "
                f"{float(compact['saving_vs_rolling_percent']):.2f}% "
                "relative to rolling history."
            ),
            (
                "- Mixed precision reduced the final retained payload by "
                f"{float(mixed['saving_vs_rolling_percent']):.2f}% "
                "relative to rolling history."
            ),
            (
                "- Mixed precision provided an additional reduction of "
                f"{float(mixed['saving_vs_compact_integer_percent']):.2f}% "
                "relative to compact integers alone."
            ),
            "",
            "## Largest Field-Level Reductions",
            "",
            "| Category | Field | Rolling bytes | Mixed bytes | "
            "Absolute saving | Saving |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )

    for row in largest_mixed_savings[
        :12
    ]:
        rolling_bytes = int(
            row[
                "rolling_history_bytes"
            ]
        )

        mixed_bytes = int(
            row[
                "mixed_precision_bytes"
            ]
        )

        lines.append(
            "| "
            f"{row['category']} | "
            f"`{row['field_name']}` | "
            f"{rolling_bytes:,} | "
            f"{mixed_bytes:,} | "
            f"{rolling_bytes - mixed_bytes:,} | "
            f"{float(row['mixed_saving_vs_rolling_percent']):.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Measurement Boundary",
            "",
            "The totals count unique NumPy array payloads explicitly retained "
            "by static agent state, permanent initial values, and bounded "
            "working histories. The same array object is counted only once. "
            "Python dictionary/list overhead, allocator overhead, temporary "
            "arrays created during calculations, process peak memory, and "
            "shared unchanged input infrastructure are not included.",
            "",
            "These retained-payload figures should therefore be interpreted "
            "together with the separate process-level peak-memory and runtime "
            "benchmarks.",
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
    """Run the retained-memory comparison and write artifacts."""

    config = standard_config()

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    monthly_summaries: list[
        dict[str, Any]
    ] = []

    final_records: dict[
        str,
        list[dict[str, Any]],
    ] = {}

    final_summaries: dict[
        str,
        dict[str, Any],
    ] = {}

    for implementation_name in IMPLEMENTATION_NAMES:
        print(
            f"Running {implementation_name}..."
        )

        model = create_implementation_model(
            implementation_name=implementation_name,
            config=config,
        )

        initial_records = collect_retained_arrays(
            model=model,
            implementation=implementation_name,
            month=0,
        )

        monthly_summaries.append(
            summarise_records(
                initial_records
            )
        )

        for month in range(
            1,
            config.n_months + 1,
        ):
            model.step()

            records = collect_retained_arrays(
                model=model,
                implementation=implementation_name,
                month=month,
            )

            monthly_summaries.append(
                summarise_records(
                    records
                )
            )

        final_records[
            implementation_name
        ] = records

        final_summaries[
            implementation_name
        ] = summarise_records(
            records
        )

    final_rows = final_comparison_rows(
        final_summaries
    )

    field_rows = field_comparison_rows(
        final_records
    )

    monthly_path = (
        OUTPUT_ROOT
        / "retained_memory_monthly.csv"
    )

    final_path = (
        OUTPUT_ROOT
        / "retained_memory_final.csv"
    )

    field_path = (
        OUTPUT_ROOT
        / "retained_memory_fields.csv"
    )

    json_path = (
        OUTPUT_ROOT
        / "retained_memory_summary.json"
    )

    report_path = (
        OUTPUT_ROOT
        / "retained_memory_report.md"
    )

    write_csv(
        path=monthly_path,
        rows=monthly_summaries,
    )

    write_csv(
        path=final_path,
        rows=final_rows,
    )

    write_csv(
        path=field_path,
        rows=field_rows,
    )

    json_summary = {
        "configuration": asdict(
            config
        ),
        "measurement_scope": (
            "Unique representation-managed NumPy array payloads"
        ),
        "final_results": final_rows,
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
        final_rows=final_rows,
        field_rows=field_rows,
    )

    print(
        f"Wrote: {monthly_path}"
    )
    print(
        f"Wrote: {final_path}"
    )
    print(
        f"Wrote: {field_path}"
    )
    print(
        f"Wrote: {json_path}"
    )
    print(
        f"Wrote: {report_path}"
    )


if __name__ == "__main__":
    main()
