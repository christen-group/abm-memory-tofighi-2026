from __future__ import annotations

from typing import Any

import numpy as np

from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs
from prototype.variants.rolling_history import (
    RollingHistoryFirms,
    RollingHistoryHouseholds,
    RollingHistoryIndividuals,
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

    if array.dtype.kind not in {
        "i",
        "u",
        "b",
    }:
        raise TypeError(
            f"Field '{field_name}' must contain "
            f"integer or Boolean values, but has "
            f"dtype {array.dtype}."
        )

    target_dtype = np.dtype(
        dtype
    )

    limits = np.iinfo(
        target_dtype
    )

    if array.size > 0:
        observed_minimum = int(
            array.min()
        )

        observed_maximum = int(
            array.max()
        )

        if (
            observed_minimum
            < int(limits.min)
            or observed_maximum
            > int(limits.max)
        ):
            raise OverflowError(
                f"Field '{field_name}' has observed "
                f"range [{observed_minimum}, "
                f"{observed_maximum}], which cannot "
                f"be represented by {target_dtype}."
            )

    return np.ascontiguousarray(
        array,
        dtype=target_dtype,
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

        # Capital delays represent only small month offsets.
        self.capital_input_delays = (
            cast_integer_array(
                value=(
                    self.capital_input_delays
                ),
                dtype=np.int8,
                field_name=(
                    "firms.capital_input_delays"
                ),
            )
        )

        # IDs use int32 rather than the audit's observed
        # int16 minimum so that the representation remains
        # suitable for substantially larger simulations.
        self.states["firm_ids"] = (
            cast_integer_array(
                value=self.states[
                    "firm_ids"
                ],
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
                value=self.states[
                    "household_ids"
                ],
                dtype=np.int32,
                field_name=(
                    "households.states."
                    "household_ids"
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
                value=self.states[
                    "individual_ids"
                ],
                dtype=np.int32,
                field_name=(
                    "individuals.states."
                    "individual_ids"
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

        # activity_status is already int8 in the baseline
        # implementation and therefore needs no conversion.
