from __future__ import annotations

import numpy as np
import pytest

from prototype.archival.snapshot import (
    capture_dynamic_state,
    capture_static_state,
)
from prototype.benchmarking.benchmark import (
    create_model,
)
from prototype.benchmarking.implementations import (
    get_implementation,
)
from prototype.config import SimulationConfig
from prototype.variants.compact_representation import (
    cast_integer_array,
)


def create_test_config(
    months: int = 24,
) -> SimulationConfig:
    """Create a deterministic compact-representation test case."""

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


def create_implementation_model(
    implementation_name: str,
    config: SimulationConfig,
):
    """Create one registered prototype implementation."""

    implementation = get_implementation(
        implementation_name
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


def assert_snapshot_values_equal(
    expected: dict[str, np.ndarray],
    actual: dict[str, np.ndarray],
) -> None:
    """Compare snapshot values while allowing intentional dtype changes."""

    assert set(actual) == set(expected)

    for field_name in expected:
        np.testing.assert_array_equal(
            actual[field_name],
            expected[field_name],
            err_msg=(
                f"Snapshot field '{field_name}' differs."
            ),
        )


def test_compact_integer_uses_expected_dtypes() -> None:
    """The variant must apply the explicit scalable dtype policy."""

    config = create_test_config()

    model = create_implementation_model(
        implementation_name="compact_integer",
        config=config,
    )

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

    # This field was already compact in the baseline.
    assert (
        model.individuals.states[
            "activity_status"
        ].dtype
        == np.dtype(np.int8)
    )


def test_compact_integer_preserves_static_values() -> None:
    """Compaction may change dtypes but not metadata values."""

    config = create_test_config()

    rolling_model = create_implementation_model(
        implementation_name="rolling_history",
        config=config,
    )

    compact_model = create_implementation_model(
        implementation_name="compact_integer",
        config=config,
    )

    assert_snapshot_values_equal(
        expected=capture_static_state(
            rolling_model
        ),
        actual=capture_static_state(
            compact_model
        ),
    )


def test_compact_integer_matches_complete_trajectory_exactly() -> None:
    """Integer compaction must not change any simulated dynamic value."""

    config = create_test_config(
        months=24
    )

    rolling_model = create_implementation_model(
        implementation_name="rolling_history",
        config=config,
    )

    compact_model = create_implementation_model(
        implementation_name="compact_integer",
        config=config,
    )

    assert rolling_model.month == 0
    assert compact_model.month == 0

    assert_snapshot_values_equal(
        expected=capture_dynamic_state(
            rolling_model
        ),
        actual=capture_dynamic_state(
            compact_model
        ),
    )

    for expected_month in range(
        1,
        config.n_months + 1,
    ):
        rolling_model.step()
        compact_model.step()

        assert (
            rolling_model.month
            == expected_month
        )

        assert (
            compact_model.month
            == expected_month
        )

        assert_snapshot_values_equal(
            expected=capture_dynamic_state(
                rolling_model
            ),
            actual=capture_dynamic_state(
                compact_model
            ),
        )


def test_cast_integer_array_rejects_non_integer_values() -> None:
    """The compaction helper must reject floating-point arrays."""

    with pytest.raises(
        TypeError,
        match="integer or Boolean",
    ):
        cast_integer_array(
            value=np.array(
                [1.0, 2.0],
                dtype=np.float64,
            ),
            dtype=np.int32,
            field_name="test.float_values",
        )


def test_cast_integer_array_rejects_overflow() -> None:
    """The compaction helper must prevent silent integer overflow."""

    with pytest.raises(
        OverflowError,
        match="cannot be represented",
    ):
        cast_integer_array(
            value=np.array(
                [0, 128],
                dtype=np.int64,
            ),
            dtype=np.int8,
            field_name="test.out_of_range",
        )