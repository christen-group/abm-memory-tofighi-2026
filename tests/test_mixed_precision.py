from __future__ import annotations

import numpy as np
import pytest

from prototype.benchmarking.benchmark import create_model
from prototype.benchmarking.implementations import get_implementation
from prototype.config import SimulationConfig
from prototype.variants.compact_representation import (
    cast_float_array,
)


def create_test_config(
    months: int = 24,
) -> SimulationConfig:
    """Create a deterministic mixed-precision test case."""

    return SimulationConfig(
        n_households=40,
        n_individuals=80,
        n_firms=20,
        n_industries=4,
        n_months=months,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        unemployment_benefit=1_200.0,
        random_seed=42,
    )


def create_mixed_precision_model(
    config: SimulationConfig,
):
    """Create the registered mixed-precision implementation."""

    implementation = get_implementation(
        "mixed_precision"
    )

    return create_model(
        config=config,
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


def assert_selected_dtypes(
    model,
) -> None:
    """Verify the complete field-specific dtype policy."""

    assert (
        model.firms.capital_input_delays.dtype
        == np.dtype(np.int8)
    )
    assert (
        model.firms.states["firm_ids"].dtype
        == np.dtype(np.int32)
    )
    assert (
        model.households.states[
            "household_ids"
        ].dtype
        == np.dtype(np.int32)
    )
    assert (
        model.individuals.states[
            "individual_ids"
        ].dtype
        == np.dtype(np.int32)
    )
    assert (
        model.individuals.states[
            "corresponding_firm_ids"
        ].dtype
        == np.dtype(np.int32)
    )
    assert (
        model.individuals.states[
            "corresponding_household_ids"
        ].dtype
        == np.dtype(np.int32)
    )
    assert (
        model.individuals.states[
            "activity_status"
        ].dtype
        == np.dtype(np.int8)
    )

    assert (
        model.firms.ts.current(
            "capital_stock"
        ).dtype
        == np.dtype(np.float32)
    )
    assert (
        model.firms.ts.current(
            "used_capital"
        ).dtype
        == np.dtype(np.float32)
    )
    assert (
        model.firms.ts.current(
            "capital_purchases"
        ).dtype
        == np.dtype(np.float32)
    )
    assert (
        model.firms.ts.current(
            "wage_markup"
        ).dtype
        == np.dtype(np.float32)
    )

    # These two fields exceeded the finite float32 range
    # during the audit and must remain float64.
    assert (
        model.firms.ts.current(
            "desired_labour_inputs"
        ).dtype
        == np.dtype(np.float64)
    )
    assert (
        model.firms.ts.current(
            "labour_inputs"
        ).dtype
        == np.dtype(np.float64)
    )

    assert (
        model.households.states[
            "saving_rates"
        ].dtype
        == np.dtype(np.float32)
    )
    assert (
        model.households.states[
            "consumption_weights"
        ].dtype
        == np.dtype(np.float32)
    )
    assert (
        model.households.ts.current(
            "income"
        ).dtype
        == np.dtype(np.float32)
    )
    assert (
        model.households.ts.current(
            "consumption"
        ).dtype
        == np.dtype(np.float32)
    )
    assert (
        model.households.ts.current(
            "target_consumption"
        ).dtype
        == np.dtype(np.float32)
    )

    assert (
        model.individuals.ts.current(
            "employee_income"
        ).dtype
        == np.dtype(np.float32)
    )
    assert (
        model.individuals.ts.current(
            "reservation_wage"
        ).dtype
        == np.dtype(np.float32)
    )


def test_mixed_precision_uses_expected_initial_dtypes() -> None:
    """The selected dtype policy must be present after construction."""

    model = create_mixed_precision_model(
        create_test_config()
    )

    assert_selected_dtypes(model)


def test_mixed_precision_preserves_dtypes_after_updates() -> None:
    """Newly appended values must not silently revert to float64."""

    config = create_test_config(
        months=12
    )

    model = create_mixed_precision_model(
        config
    )

    for _ in range(config.n_months):
        model.step()
        assert_selected_dtypes(model)


def test_mixed_precision_state_remains_finite() -> None:
    """The selected representation must not introduce NaN or infinity."""

    config = create_test_config(
        months=24
    )

    model = create_mixed_precision_model(
        config
    )

    for _ in range(config.n_months):
        model.step()

        dynamic_arrays = (
            list(model.firms.ts.current(name) for name in model.firms.ts.data)
            + list(
                model.households.ts.current(name)
                for name in model.households.ts.data
            )
            + list(
                model.individuals.ts.current(name)
                for name in model.individuals.ts.data
            )
        )

        for array in dynamic_arrays:
            assert np.all(np.isfinite(array))


def test_cast_float_array_rejects_non_float_values() -> None:
    """The helper must reject arrays with a non-floating dtype."""

    with pytest.raises(
        TypeError,
        match="floating-point",
    ):
        cast_float_array(
            value=np.array(
                [1, 2],
                dtype=np.int64,
            ),
            dtype=np.float32,
            field_name="test.integer_values",
        )


def test_cast_float_array_rejects_nonfinite_values() -> None:
    """NaN and infinity must not enter a compact floating field."""

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        cast_float_array(
            value=np.array(
                [1.0, np.inf],
                dtype=np.float64,
            ),
            dtype=np.float32,
            field_name="test.nonfinite_values",
        )


def test_cast_float_array_rejects_overflow() -> None:
    """Values outside the float32 range must fail explicitly."""

    with pytest.raises(
        OverflowError,
        match="cannot be represented",
    ):
        cast_float_array(
            value=np.array(
                [1.0e39],
                dtype=np.float64,
            ),
            dtype=np.float32,
            field_name="test.overflow_values",
        )


def test_cast_float_array_rejects_underflow_to_zero() -> None:
    """Non-zero values may not silently become zero during conversion."""

    with pytest.raises(
        FloatingPointError,
        match="underflow",
    ):
        cast_float_array(
            value=np.array(
                [1.0e-50],
                dtype=np.float64,
            ),
            dtype=np.float32,
            field_name="test.underflow_values",
        )
