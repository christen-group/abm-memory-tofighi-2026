from __future__ import annotations

import csv
import json
from dataclasses import dataclass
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
    / "dtype_audit"
)

MONTHS = 240

CONFIG = SimulationConfig(
    n_households=2_000,
    n_individuals=4_000,
    n_firms=500,
    n_industries=10,
    n_months=MONTHS,
    consumption_window=3,
    wage_markup_window=6,
    reservation_wage_window=6,
    unemployment_benefit=1_200.0,
    random_seed=42,
)

FLOAT32_INFO = np.finfo(np.float32)


@dataclass
class FieldStatistics:
    """Accumulate value-range and cast-error statistics for one array."""

    category: str
    field_name: str
    source_dtype: str
    dtype_kind: str
    shape: tuple[int, ...]
    elements_per_snapshot: int
    bytes_per_snapshot: int
    snapshots_observed: int = 0
    values_observed: int = 0
    observed_min: float | int | None = None
    observed_max: float | int | None = None
    minimum_nonzero_absolute: float | None = None
    maximum_absolute: float = 0.0
    nonfinite_count: int = 0
    zero_count: int = 0
    integer_like: bool = True
    float32_max_absolute_error: float = 0.0
    float32_max_relative_error: float = 0.0
    float32_underflow_count: int = 0

    @classmethod
    def from_array(
        cls,
        category: str,
        field_name: str,
        array: np.ndarray,
    ) -> FieldStatistics:
        """Create empty statistics using one array as the schema."""

        contiguous = np.ascontiguousarray(array)

        return cls(
            category=category,
            field_name=field_name,
            source_dtype=contiguous.dtype.str,
            dtype_kind=contiguous.dtype.kind,
            shape=tuple(int(value) for value in contiguous.shape),
            elements_per_snapshot=int(contiguous.size),
            bytes_per_snapshot=int(contiguous.nbytes),
        )

    def update(
        self,
        array: np.ndarray,
    ) -> None:
        """Update the statistics with one observed array."""

        contiguous = np.ascontiguousarray(array)

        if contiguous.dtype.str != self.source_dtype:
            raise RuntimeError(
                f"Field '{self.field_name}' changed dtype from "
                f"{self.source_dtype} to {contiguous.dtype.str}."
            )

        if tuple(contiguous.shape) != self.shape:
            raise RuntimeError(
                f"Field '{self.field_name}' changed shape from "
                f"{self.shape} to {tuple(contiguous.shape)}."
            )

        self.snapshots_observed += 1
        self.values_observed += int(contiguous.size)

        if contiguous.size == 0:
            return

        kind = contiguous.dtype.kind

        if kind in {"b", "i", "u"}:
            self._update_integer_or_boolean(contiguous)
            return

        if kind == "f":
            self._update_float(contiguous)
            return

        raise TypeError(
            f"Unsupported dtype for field '{self.field_name}': "
            f"{contiguous.dtype}."
        )

    def _update_integer_or_boolean(
        self,
        array: np.ndarray,
    ) -> None:
        """Update exact statistics for integer and boolean arrays."""

        current_min = int(array.min())
        current_max = int(array.max())

        self.observed_min = (
            current_min
            if self.observed_min is None
            else min(int(self.observed_min), current_min)
        )

        self.observed_max = (
            current_max
            if self.observed_max is None
            else max(int(self.observed_max), current_max)
        )

        absolute = np.abs(
            array.astype(np.float64, copy=False)
        )

        self.maximum_absolute = max(
            self.maximum_absolute,
            float(absolute.max(initial=0.0)),
        )

        nonzero = absolute[absolute > 0.0]

        if nonzero.size > 0:
            current_minimum_nonzero = float(nonzero.min())

            self.minimum_nonzero_absolute = (
                current_minimum_nonzero
                if self.minimum_nonzero_absolute is None
                else min(
                    self.minimum_nonzero_absolute,
                    current_minimum_nonzero,
                )
            )

        self.zero_count += int(
            np.count_nonzero(array == 0)
        )

    def _update_float(
        self,
        array: np.ndarray,
    ) -> None:
        """Update range and float32 round-trip error statistics."""

        finite_mask = np.isfinite(array)
        finite_values = array[finite_mask]

        self.nonfinite_count += int(
            array.size - finite_values.size
        )

        if finite_values.size == 0:
            return

        current_min = float(finite_values.min())
        current_max = float(finite_values.max())

        self.observed_min = (
            current_min
            if self.observed_min is None
            else min(float(self.observed_min), current_min)
        )

        self.observed_max = (
            current_max
            if self.observed_max is None
            else max(float(self.observed_max), current_max)
        )

        absolute = np.abs(
            finite_values.astype(np.float64, copy=False)
        )

        self.maximum_absolute = max(
            self.maximum_absolute,
            float(absolute.max(initial=0.0)),
        )

        nonzero = absolute[absolute > 0.0]

        if nonzero.size > 0:
            current_minimum_nonzero = float(nonzero.min())

            self.minimum_nonzero_absolute = (
                current_minimum_nonzero
                if self.minimum_nonzero_absolute is None
                else min(
                    self.minimum_nonzero_absolute,
                    current_minimum_nonzero,
                )
            )

        self.zero_count += int(
            np.count_nonzero(finite_values == 0.0)
        )

        self.integer_like = (
            self.integer_like
            and bool(
                np.all(
                    finite_values
                    == np.rint(finite_values)
                )
            )
        )

        cast_values = (
            finite_values
            .astype(np.float32)
            .astype(np.float64)
        )

        original_values = finite_values.astype(
            np.float64,
            copy=False,
        )

        absolute_error = np.abs(
            original_values - cast_values
        )

        self.float32_max_absolute_error = max(
            self.float32_max_absolute_error,
            float(
                absolute_error.max(initial=0.0)
            ),
        )

        nonzero_original_mask = (
            original_values != 0.0
        )

        if np.any(nonzero_original_mask):
            relative_error = (
                absolute_error[
                    nonzero_original_mask
                ]
                / np.abs(
                    original_values[
                        nonzero_original_mask
                    ]
                )
            )

            self.float32_max_relative_error = max(
                self.float32_max_relative_error,
                float(
                    relative_error.max(initial=0.0)
                ),
            )

        self.float32_underflow_count += int(
            np.count_nonzero(
                (original_values != 0.0)
                & (cast_values == 0.0)
            )
        )

    def candidate_dtype(self) -> str:
        """Return the narrowest plausible representation from the audit."""

        if self.dtype_kind == "b":
            return "bool"

        if self.dtype_kind in {"i", "u"}:
            if (
                self.observed_min is None
                or self.observed_max is None
            ):
                return self.source_dtype

            return smallest_integer_dtype(
                minimum=int(self.observed_min),
                maximum=int(self.observed_max),
                preserve_signed=(
                    self.dtype_kind == "i"
                ),
            )

        if self.dtype_kind == "f":
            if self.maximum_absolute > FLOAT32_INFO.max:
                return "float64"

            if self.float32_underflow_count > 0:
                return "float64"

            return "float32_candidate"

        return self.source_dtype

    def candidate_itemsize(self) -> int:
        """Return bytes per value for the proposed representation."""

        candidate = self.candidate_dtype()

        if candidate == "float32_candidate":
            return np.dtype(np.float32).itemsize

        return np.dtype(candidate).itemsize

    def candidate_bytes_per_snapshot(self) -> int:
        """Return estimated bytes per snapshot after compaction."""

        return (
            self.elements_per_snapshot
            * self.candidate_itemsize()
        )

    def estimated_saving_bytes_per_snapshot(self) -> int:
        """Return the estimated per-snapshot byte reduction."""

        return (
            self.bytes_per_snapshot
            - self.candidate_bytes_per_snapshot()
        )

    def to_row(self) -> dict[str, Any]:
        """Convert the field statistics to a CSV-compatible row."""

        candidate_bytes = (
            self.candidate_bytes_per_snapshot()
        )

        return {
            "category": self.category,
            "field_name": self.field_name,
            "source_dtype": self.source_dtype,
            "dtype_kind": self.dtype_kind,
            "shape": repr(self.shape),
            "elements_per_snapshot": self.elements_per_snapshot,
            "bytes_per_snapshot": self.bytes_per_snapshot,
            "snapshots_observed": self.snapshots_observed,
            "values_observed": self.values_observed,
            "observed_min": self.observed_min,
            "observed_max": self.observed_max,
            "minimum_nonzero_absolute": (
                self.minimum_nonzero_absolute
            ),
            "maximum_absolute": self.maximum_absolute,
            "nonfinite_count": self.nonfinite_count,
            "zero_count": self.zero_count,
            "integer_like": self.integer_like,
            "float32_max_absolute_error": (
                self.float32_max_absolute_error
            ),
            "float32_max_relative_error": (
                self.float32_max_relative_error
            ),
            "float32_underflow_count": (
                self.float32_underflow_count
            ),
            "candidate_dtype": self.candidate_dtype(),
            "candidate_bytes_per_snapshot": candidate_bytes,
            "estimated_saving_bytes_per_snapshot": (
                self.estimated_saving_bytes_per_snapshot()
            ),
            "estimated_saving_percent": (
                (
                    self.bytes_per_snapshot
                    - candidate_bytes
                )
                / self.bytes_per_snapshot
                * 100.0
                if self.bytes_per_snapshot > 0
                else 0.0
            ),
        }


def smallest_integer_dtype(
    minimum: int,
    maximum: int,
    preserve_signed: bool,
) -> str:
    """Choose the smallest NumPy integer dtype covering the observed range."""

    if preserve_signed or minimum < 0:
        candidates = (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
        )
    else:
        candidates = (
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        )

    for candidate in candidates:
        limits = np.iinfo(candidate)

        if (
            minimum >= int(limits.min)
            and maximum <= int(limits.max)
        ):
            return np.dtype(candidate).name

    raise OverflowError(
        "Observed integer range cannot be represented "
        "by a standard 64-bit integer dtype."
    )


def update_statistics(
    statistics: dict[str, FieldStatistics],
    category: str,
    snapshot: dict[str, np.ndarray],
) -> None:
    """Update every field in one dynamic or static snapshot."""

    expected_prefix = f"{category}:"

    existing_fields = {
        key.removeprefix(expected_prefix)
        for key in statistics
        if key.startswith(expected_prefix)
    }

    snapshot_fields = set(snapshot)

    if existing_fields and existing_fields != snapshot_fields:
        raise RuntimeError(
            f"The {category} snapshot schema changed. "
            f"Expected {sorted(existing_fields)}, "
            f"received {sorted(snapshot_fields)}."
        )

    for field_name, array in snapshot.items():
        key = f"{category}:{field_name}"

        if key not in statistics:
            statistics[key] = FieldStatistics.from_array(
                category=category,
                field_name=field_name,
                array=array,
            )

        statistics[key].update(array)


def write_csv(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Write the detailed audit table."""

    if not rows:
        raise ValueError(
            "Cannot write an empty dtype audit."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def create_summary(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create aggregate byte and candidate counts."""

    categories: dict[str, dict[str, Any]] = {}

    for category in ("static", "dynamic"):
        category_rows = [
            row
            for row in rows
            if row["category"] == category
        ]

        source_bytes = sum(
            int(row["bytes_per_snapshot"])
            for row in category_rows
        )

        candidate_bytes = sum(
            int(
                row[
                    "candidate_bytes_per_snapshot"
                ]
            )
            for row in category_rows
        )

        categories[category] = {
            "field_count": len(category_rows),
            "source_bytes_per_snapshot": source_bytes,
            "candidate_bytes_per_snapshot": candidate_bytes,
            "estimated_saving_bytes_per_snapshot": (
                source_bytes - candidate_bytes
            ),
            "estimated_saving_percent": (
                (
                    source_bytes
                    - candidate_bytes
                )
                / source_bytes
                * 100.0
                if source_bytes > 0
                else 0.0
            ),
        }

    candidate_counts: dict[str, int] = {}

    for row in rows:
        candidate = str(
            row["candidate_dtype"]
        )

        candidate_counts[candidate] = (
            candidate_counts.get(
                candidate,
                0,
            )
            + 1
        )

    risky_float_fields = [
        {
            "category": row["category"],
            "field_name": row["field_name"],
            "maximum_absolute": row["maximum_absolute"],
            "minimum_nonzero_absolute": (
                row["minimum_nonzero_absolute"]
            ),
            "float32_max_absolute_error": (
                row[
                    "float32_max_absolute_error"
                ]
            ),
            "float32_max_relative_error": (
                row[
                    "float32_max_relative_error"
                ]
            ),
            "float32_underflow_count": (
                row["float32_underflow_count"]
            ),
        }
        for row in rows
        if (
            row["dtype_kind"] == "f"
            and row["candidate_dtype"]
            == "float32_candidate"
        )
    ]

    risky_float_fields.sort(
        key=lambda item: (
            float(
                item[
                    "float32_max_relative_error"
                ]
            ),
            float(
                item[
                    "float32_max_absolute_error"
                ]
            ),
        ),
        reverse=True,
    )

    return {
        "configuration": {
            "households": CONFIG.n_households,
            "individuals": CONFIG.n_individuals,
            "firms": CONFIG.n_firms,
            "industries": CONFIG.n_industries,
            "months": CONFIG.n_months,
            "consumption_window": (
                CONFIG.consumption_window
            ),
            "wage_markup_window": (
                CONFIG.wage_markup_window
            ),
            "reservation_wage_window": (
                CONFIG.reservation_wage_window
            ),
            "random_seed": CONFIG.random_seed,
        },
        "dynamic_snapshots_observed": (
            CONFIG.n_months + 1
        ),
        "categories": categories,
        "candidate_field_counts": candidate_counts,
        "float32_candidate_count": len(
            risky_float_fields
        ),
        "float32_candidates_by_cast_error": (
            risky_float_fields
        ),
    }


def create_markdown_report(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    """Create a concise human-readable audit report."""

    static_summary = summary[
        "categories"
    ]["static"]

    dynamic_summary = summary[
        "categories"
    ]["dynamic"]

    integer_rows = [
        row
        for row in rows
        if row["dtype_kind"] in {"i", "u"}
    ]

    float_rows = [
        row
        for row in rows
        if row["dtype_kind"] == "f"
    ]

    compact_integer_rows = [
        row
        for row in integer_rows
        if (
            int(
                row[
                    "candidate_bytes_per_snapshot"
                ]
            )
            < int(row["bytes_per_snapshot"])
        )
    ]

    float32_rows = [
        row
        for row in float_rows
        if row["candidate_dtype"]
        == "float32_candidate"
    ]

    largest_savings = sorted(
        rows,
        key=lambda row: int(
            row[
                "estimated_saving_bytes_per_snapshot"
            ]
        ),
        reverse=True,
    )[:15]

    highest_float_errors = sorted(
        float32_rows,
        key=lambda row: (
            float(
                row[
                    "float32_max_relative_error"
                ]
            ),
            float(
                row[
                    "float32_max_absolute_error"
                ]
            ),
        ),
        reverse=True,
    )[:15]

    lines = [
        "# Experiment 4 Dtype and Value-Range Audit",
        "",
        "## Configuration",
        "",
        (
            f"- Households: {CONFIG.n_households:,}"
        ),
        (
            f"- Individuals: {CONFIG.n_individuals:,}"
        ),
        f"- Firms: {CONFIG.n_firms:,}",
        f"- Industries: {CONFIG.n_industries}",
        f"- Months: {CONFIG.n_months}",
        (
            "- Dynamic states observed: "
            f"{CONFIG.n_months + 1}"
        ),
        f"- Random seed: {CONFIG.random_seed}",
        "",
        "## Aggregate Representation",
        "",
        (
            "| Category | Fields | Source bytes per snapshot | "
            "Candidate bytes per snapshot | Estimated saving |"
        ),
        "|---|---:|---:|---:|---:|",
        (
            f"| Static | {static_summary['field_count']} | "
            f"{static_summary['source_bytes_per_snapshot']:,} | "
            f"{static_summary['candidate_bytes_per_snapshot']:,} | "
            f"{static_summary['estimated_saving_percent']:.2f}% |"
        ),
        (
            f"| Dynamic | {dynamic_summary['field_count']} | "
            f"{dynamic_summary['source_bytes_per_snapshot']:,} | "
            f"{dynamic_summary['candidate_bytes_per_snapshot']:,} | "
            f"{dynamic_summary['estimated_saving_percent']:.2f}% |"
        ),
        "",
        "The candidate representation is a theoretical upper-bound audit. "
        "Integer recommendations are based on observed ranges while preserving "
        "the signedness of signed source fields. Float fields are marked only "
        "as float32 candidates; they still require trajectory-level numerical "
        "validation before conversion.",
        "",
        "## Candidate Counts",
        "",
        f"- Integer fields audited: {len(integer_rows)}",
        (
            "- Integer fields with a narrower observed-range candidate: "
            f"{len(compact_integer_rows)}"
        ),
        f"- Float fields audited: {len(float_rows)}",
        (
            "- Float32 range-compatible candidate fields: "
            f"{len(float32_rows)}"
        ),
        "",
        "## Largest Estimated Per-Snapshot Savings",
        "",
        (
            "| Category | Field | Source dtype | Candidate | "
            "Source bytes | Candidate bytes | Saving |"
        ),
        "|---|---|---|---|---:|---:|---:|",
    ]

    for row in largest_savings:
        lines.append(
            f"| {row['category']} | `{row['field_name']}` | "
            f"`{row['source_dtype']}` | `{row['candidate_dtype']}` | "
            f"{int(row['bytes_per_snapshot']):,} | "
            f"{int(row['candidate_bytes_per_snapshot']):,} | "
            f"{float(row['estimated_saving_percent']):.2f}% |"
        )

    lines.extend(
        [
            "",
            "## Highest Observed Float32 Cast Errors",
            "",
            (
                "| Category | Field | Max absolute error | "
                "Max relative error | Underflowed values |"
            ),
            "|---|---|---:|---:|---:|",
        ]
    )

    for row in highest_float_errors:
        lines.append(
            f"| {row['category']} | `{row['field_name']}` | "
            f"{float(row['float32_max_absolute_error']):.6g} | "
            f"{float(row['float32_max_relative_error']):.6g} | "
            f"{int(row['float32_underflow_count']):,} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This audit does not itself approve any dtype conversion. "
            "Observed integer ranges may omit future sentinel values or larger "
            "production-scale identifiers. Float32 cast error at isolated "
            "states also does not capture error propagation through repeated "
            "simulation steps. The next stage must therefore define explicit "
            "field selections and compare complete trajectories against the "
            "rolling-history float64 control.",
            "",
        ]
    )

    return "\n".join(lines)


def main() -> None:
    """Audit all registered static and dynamic model arrays."""

    implementation = get_implementation(
        "rolling_history"
    )

    model = create_model(
        config=CONFIG,
        household_class=(
            implementation.household_class
        ),
        firm_class=(
            implementation.firm_class
        ),
        individual_class=(
            implementation.individual_class
        ),
    )

    statistics: dict[
        str,
        FieldStatistics,
    ] = {}

    static_snapshot = capture_static_state(
        model
    )

    update_statistics(
        statistics=statistics,
        category="static",
        snapshot=static_snapshot,
    )

    update_statistics(
        statistics=statistics,
        category="dynamic",
        snapshot=capture_dynamic_state(model),
    )

    for _ in range(CONFIG.n_months):
        model.step()

        update_statistics(
            statistics=statistics,
            category="dynamic",
            snapshot=capture_dynamic_state(model),
        )

    rows = [
        statistics[key].to_row()
        for key in sorted(statistics)
    ]

    summary = create_summary(
        rows
    )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    audit_csv_path = (
        OUTPUT_ROOT
        / "field_dtype_audit.csv"
    )

    summary_json_path = (
        OUTPUT_ROOT
        / "dtype_audit_summary.json"
    )

    report_path = (
        OUTPUT_ROOT
        / "dtype_audit_report.md"
    )

    write_csv(
        rows=rows,
        output_path=audit_csv_path,
    )

    summary_json_path.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    report_path.write_text(
        create_markdown_report(
            rows=rows,
            summary=summary,
        ),
        encoding="utf-8",
    )

    print(
        "Experiment 4 dtype audit complete."
    )

    print(
        "Detailed field audit:",
        audit_csv_path.resolve(),
    )

    print(
        "Summary:",
        summary_json_path.resolve(),
    )

    print(
        "Report:",
        report_path.resolve(),
    )


if __name__ == "__main__":
    main()
