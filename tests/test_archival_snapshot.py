import numpy as np
import pytest

from prototype.archival.snapshot import (
    SnapshotLayout,
    capture_dynamic_state,
    capture_static_state,
)
from prototype.benchmarking.implementations import (
    get_implementation,
)
from prototype.config import SimulationConfig
from prototype.model import MiniModel


def create_test_model() -> MiniModel:
    """Create a small deterministic rolling-history model."""

    config = SimulationConfig(
        n_households=40,
        n_individuals=80,
        n_firms=20,
        n_industries=4,
        n_months=12,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        unemployment_benefit=1_200.0,
        random_seed=42,
    )

    implementation = get_implementation(
        "rolling_history"
    )

    return MiniModel(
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


def assert_snapshots_exact(
    expected: dict[str, np.ndarray],
    actual: dict[str, np.ndarray],
) -> None:
    """Require exact array, dtype, shape, and byte equality."""

    assert actual.keys() == expected.keys()

    for field_name in expected:
        expected_array = expected[field_name]
        actual_array = actual[field_name]

        assert (
            actual_array.dtype
            == expected_array.dtype
        )

        assert (
            actual_array.shape
            == expected_array.shape
        )

        np.testing.assert_array_equal(
            actual_array,
            expected_array,
            err_msg=(
                "Reconstructed values differ for "
                f"'{field_name}'."
            ),
        )

        assert (
            actual_array.tobytes(order="C")
            == expected_array.tobytes(order="C")
        )


def test_dynamic_snapshot_round_trip_is_exact() -> None:
    """Monthly model state must survive binary encoding exactly."""

    model = create_test_model()

    initial_snapshot = capture_dynamic_state(
        model
    )

    layout = SnapshotLayout.from_snapshot(
        initial_snapshot
    )

    assert layout.field_names == tuple(
        sorted(initial_snapshot)
    )

    assert layout.total_nbytes == sum(
        array.nbytes
        for array in initial_snapshot.values()
    )

    initial_payload = layout.encode(
        initial_snapshot
    )

    assert len(initial_payload) == (
        layout.total_nbytes
    )

    reconstructed_initial = layout.decode(
        initial_payload
    )

    assert_snapshots_exact(
        expected=initial_snapshot,
        actual=reconstructed_initial,
    )

    # The same fixed layout must also encode later months.
    model.step()

    later_snapshot = capture_dynamic_state(
        model
    )

    later_payload = layout.encode(
        later_snapshot
    )

    reconstructed_later = layout.decode(
        later_payload
    )

    assert_snapshots_exact(
        expected=later_snapshot,
        actual=reconstructed_later,
    )


def test_captured_snapshot_is_independent_of_model() -> None:
    """Later model updates must not modify an earlier snapshot."""

    model = create_test_model()

    captured_snapshot = capture_dynamic_state(
        model
    )

    preserved_snapshot = {
        field_name: array.copy()
        for field_name, array
        in captured_snapshot.items()
    }

    model.step()
    model.step()

    assert_snapshots_exact(
        expected=preserved_snapshot,
        actual=captured_snapshot,
    )

    # Captured arrays must not share memory with current state.
    current_snapshot = capture_dynamic_state(
        model
    )

    for field_name in captured_snapshot:
        assert not np.shares_memory(
            captured_snapshot[field_name],
            current_snapshot[field_name],
        )


def test_static_state_is_captured_separately() -> None:
    """Fixed model arrays should be stored once, not every month."""

    model = create_test_model()

    static_before = capture_static_state(
        model
    )

    expected_fields = {
        "firms.states.firm_ids",
        "firms.capital_input_delays",
        "individuals.states.individual_ids",
        "individuals.states.activity_status",
        (
            "individuals.states."
            "corresponding_firm_ids"
        ),
        (
            "individuals.states."
            "corresponding_household_ids"
        ),
        "households.states.household_ids",
        "households.states.saving_rates",
        (
            "households.states."
            "consumption_weights"
        ),
    }

    assert expected_fields.issubset(
        static_before
    )

    assert static_before

    for array in static_before.values():
        assert isinstance(
            array,
            np.ndarray,
        )

        assert array.flags.c_contiguous

    model.step()
    model.step()

    static_after = capture_static_state(
        model
    )

    assert_snapshots_exact(
        expected=static_before,
        actual=static_after,
    )

    dynamic_fields = set(
        capture_dynamic_state(model)
    )

    assert dynamic_fields.isdisjoint(
        static_before
    )


def test_snapshot_layout_rejects_invalid_input() -> None:
    """Layout validation must detect incompatible archive data."""

    model = create_test_model()

    snapshot = capture_dynamic_state(
        model
    )

    layout = SnapshotLayout.from_snapshot(
        snapshot
    )

    first_field_name = layout.field_names[0]

    missing_field_snapshot = dict(snapshot)
    del missing_field_snapshot[
        first_field_name
    ]

    with pytest.raises(
        ValueError,
        match="fields do not match",
    ):
        layout.encode(
            missing_field_snapshot
        )

    wrong_shape_snapshot = dict(snapshot)
    wrong_shape_snapshot[
        first_field_name
    ] = snapshot[
        first_field_name
    ].reshape(-1)

    if (
        wrong_shape_snapshot[
            first_field_name
        ].shape
        == snapshot[
            first_field_name
        ].shape
    ):
        wrong_shape_snapshot[
            first_field_name
        ] = snapshot[
            first_field_name
        ][np.newaxis, ...]

    with pytest.raises(
        ValueError,
        match="has shape",
    ):
        layout.encode(
            wrong_shape_snapshot
        )

    wrong_dtype_snapshot = dict(snapshot)
    wrong_dtype_snapshot[
        first_field_name
    ] = snapshot[
        first_field_name
    ].astype(
        np.float32
        if snapshot[
            first_field_name
        ].dtype != np.float32
        else np.float64
    )

    with pytest.raises(
        ValueError,
        match="has dtype",
    ):
        layout.encode(
            wrong_dtype_snapshot
        )

    valid_payload = layout.encode(
        snapshot
    )

    with pytest.raises(
        ValueError,
        match="bytes were expected",
    ):
        layout.decode(
            valid_payload[:-1]
        )