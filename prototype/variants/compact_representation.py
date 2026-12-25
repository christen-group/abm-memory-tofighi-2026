from __future__ import annotations

from typing import Any

import numpy as np

from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs
from prototype.variants.rolling_history import (
    RollingHistoryFirms,
    RollingHistoryHouseholds,
    RollingHistoryIndividuals,
    RollingTimeSeries,
)


def cast_integer_array(
    value: Any,
    dtype: np.dtype[Any] | type[np.integer[Any]],
    field_name: str,
) -> np.ndarray:
    """Cast an integer array after validating the target range.

    The validation prevents silent overflow if a future model
    configuration exceeds the selected compact representation.
    """

    array = np.asarray(value)

    if array.dtype.kind not in {"i", "u", "b"}:
        raise TypeError(
            f"Field '{field_name}' must contain integer or Boolean "
            f"values, but has dtype {array.dtype}."
        )

    target_dtype = np.dtype(dtype)

    if target_dtype.kind not in {"i", "u"}:
        raise TypeError(
            f"Target dtype for '{field_name}' must be an integer "
            f"dtype, but received {target_dtype}."
        )

    limits = np.iinfo(target_dtype)

    if array.size > 0:
        observed_minimum = int(array.min())
        observed_maximum = int(array.max())

        if (
            observed_minimum < int(limits.min)
            or observed_maximum > int(limits.max)
        ):
            raise OverflowError(
                f"Field '{field_name}' has observed range "
                f"[{observed_minimum}, {observed_maximum}], which "
                f"cannot be represented by {target_dtype}."
            )

    return np.ascontiguousarray(
        array,
        dtype=target_dtype,
    )


def cast_float_array(
    value: Any,
    dtype: np.dtype[Any] | type[np.floating[Any]],
    field_name: str,
) -> np.ndarray:
    """Cast a floating-point array without silent range loss.

    Selected mixed-precision fields are checked for non-finite input,
    overflow, and conversion of non-zero values to zero.
    """

    array = np.asarray(value)

    if array.dtype.kind != "f":
        raise TypeError(
            f"Field '{field_name}' must contain floating-point "
            f"values, but has dtype {array.dtype}."
        )

    target_dtype = np.dtype(dtype)

    if target_dtype.kind != "f":
        raise TypeError(
            f"Target dtype for '{field_name}' must be a floating-point "
            f"dtype, but received {target_dtype}."
        )

    if array.size > 0:
        finite_mask = np.isfinite(array)

        if not np.all(finite_mask):
            nonfinite_count = int(
                array.size - np.count_nonzero(finite_mask)
            )

            raise ValueError(
                f"Field '{field_name}' contains {nonfinite_count} "
                "non-finite value(s) and cannot be compacted safely."
            )

        target_limits = np.finfo(target_dtype)
        maximum_absolute_value = float(
            np.max(np.abs(array), initial=0.0)
        )

        if maximum_absolute_value > float(target_limits.max):
            raise OverflowError(
                f"Field '{field_name}' has maximum absolute value "
                f"{maximum_absolute_value}, which cannot be represented "
                f"by {target_dtype}."
            )

    with np.errstate(
        over="ignore",
        under="ignore",
        invalid="ignore",
    ):
        converted = np.ascontiguousarray(
            array,
            dtype=target_dtype,
        )

    if array.size > 0:
        underflow_mask = (
            (array != 0.0)
            & (converted == 0.0)
        )

        underflow_count = int(
            np.count_nonzero(underflow_mask)
        )

        if underflow_count > 0:
            raise FloatingPointError(
                f"Field '{field_name}' would underflow "
                f"{underflow_count} non-zero value(s) to zero "
                f"when converted to {target_dtype}."
            )

    return converted


class MixedPrecisionRollingTimeSeries(
    RollingTimeSeries
):
    """Bounded history with field-specific stored floating precision."""

    def __init__(
        self,
        retention_limits: dict[str, int],
        float32_fields: set[str] | frozenset[str],
        **initial_values: Any,
    ) -> None:
        requested_fields = frozenset(
            float32_fields
        )

        unknown_fields = (
            requested_fields - set(initial_values)
        )

        if unknown_fields:
            raise ValueError(
                "Float32 fields must belong to the time series. "
                f"Unknown fields: {sorted(unknown_fields)}."
            )

        self.float32_fields = requested_fields

        converted_initial_values = {
            name: self._convert_value(
                name=name,
                value=value,
            )
            for name, value in initial_values.items()
        }

        super().__init__(
            retention_limits=retention_limits,
            **converted_initial_values,
        )

    @classmethod
    def from_rolling(
        cls,
        source: RollingTimeSeries,
        float32_fields: set[str] | frozenset[str],
    ) -> MixedPrecisionRollingTimeSeries:
        """Convert an existing rolling time series and preserve metadata."""

        initial_values = {
            name: source.initial(name)
            for name in source.data
        }

        converted = cls(
            retention_limits=source.retention_limits,
            float32_fields=float32_fields,
            **initial_values,
        )

        converted.data = {
            name: [
                converted._convert_value(
                    name=name,
                    value=value,
                )
                for value in source.historic(name)
            ]
            for name in source.data
        }

        converted.total_lengths = dict(
            source.total_lengths
        )

        return converted

    def _convert_value(
        self,
        name: str,
        value: Any,
    ) -> Any:
        """Apply the stored dtype policy for one field."""

        if name not in self.float32_fields:
            return value

        return cast_float_array(
            value=value,
            dtype=np.float32,
            field_name=f"time_series.{name}",
        )

    def append(
        self,
        name: str,
        value: Any,
    ) -> None:
        """Append a value after applying its stored dtype policy."""

        super().append(
            name=name,
            value=self._convert_value(
                name=name,
                value=value,
            ),
        )

    def override_current(
        self,
        name: str,
        value: Any,
    ) -> None:
        """Replace the current value using its stored dtype policy."""

        super().override_current(
            name=name,
            value=self._convert_value(
                name=name,
                value=value,
            ),
        )


class CompactIntegerFirms(
    RollingHistoryFirms
):
    """Rolling-history firms using compact integer metadata."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
        )

        self.capital_input_delays = (
            cast_integer_array(
                value=self.capital_input_delays,
                dtype=np.int8,
                field_name=(
                    "firms.capital_input_delays"
                ),
            )
        )

        self.states["firm_ids"] = (
            cast_integer_array(
                value=self.states["firm_ids"],
                dtype=np.int32,
                field_name=(
                    "firms.states.firm_ids"
                ),
            )
        )


class CompactIntegerHouseholds(
    RollingHistoryHouseholds
):
    """Rolling-history households using compact integer IDs."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
        initial_income: np.ndarray,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
            initial_income=initial_income,
        )

        self.states["household_ids"] = (
            cast_integer_array(
                value=self.states["household_ids"],
                dtype=np.int32,
                field_name=(
                    "households.states.household_ids"
                ),
            )
        )


class CompactIntegerIndividuals(
    RollingHistoryIndividuals
):
    """Rolling-history individuals using compact relationship IDs."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
        )

        self.states["individual_ids"] = (
            cast_integer_array(
                value=self.states["individual_ids"],
                dtype=np.int32,
                field_name=(
                    "individuals.states.individual_ids"
                ),
            )
        )

        self.states[
            "corresponding_firm_ids"
        ] = cast_integer_array(
            value=self.states[
                "corresponding_firm_ids"
            ],
            dtype=np.int32,
            field_name=(
                "individuals.states."
                "corresponding_firm_ids"
            ),
        )

        self.states[
            "corresponding_household_ids"
        ] = cast_integer_array(
            value=self.states[
                "corresponding_household_ids"
            ],
            dtype=np.int32,
            field_name=(
                "individuals.states."
                "corresponding_household_ids"
            ),
        )


class MixedPrecisionFirms(
    CompactIntegerFirms
):
    """Compact firms with selected histories stored as float32."""

    FLOAT32_FIELDS = frozenset(
        {
            "capital_stock",
            "used_capital",
            "capital_purchases",
            "desired_labour_inputs",
            "labour_inputs",
            "wage_markup",
        }
    )

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
        )

        self.ts = (
            MixedPrecisionRollingTimeSeries.from_rolling(
                source=self.ts,
                float32_fields=self.FLOAT32_FIELDS,
            )
        )


class MixedPrecisionHouseholds(
    CompactIntegerHouseholds
):
    """Compact households with selected state stored as float32."""

    FLOAT32_FIELDS = frozenset(
        {
            "income",
            "consumption",
            "target_consumption",
        }
    )

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
        initial_income: np.ndarray,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
            initial_income=initial_income,
        )

        self.states["saving_rates"] = (
            cast_float_array(
                value=self.states[
                    "saving_rates"
                ],
                dtype=np.float32,
                field_name=(
                    "households.states.saving_rates"
                ),
            )
        )

        self.states[
            "consumption_weights"
        ] = cast_float_array(
            value=self.states[
                "consumption_weights"
            ],
            dtype=np.float32,
            field_name=(
                "households.states."
                "consumption_weights"
            ),
        )

        self.ts = (
            MixedPrecisionRollingTimeSeries.from_rolling(
                source=self.ts,
                float32_fields=self.FLOAT32_FIELDS,
            )
        )


class MixedPrecisionIndividuals(
    CompactIntegerIndividuals
):
    """Compact individuals with wage histories stored as float32."""

    FLOAT32_FIELDS = frozenset(
        {
            "employee_income",
            "reservation_wage",
        }
    )

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
        )

        self.ts = (
            MixedPrecisionRollingTimeSeries.from_rolling(
                source=self.ts,
                float32_fields=self.FLOAT32_FIELDS,
            )
        )
