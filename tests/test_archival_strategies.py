from collections.abc import Callable

import numpy as np
import pytest

from prototype.archival.archives import (
    CheckpointedDeltaArchive,
    CompressedSnapshotArchive,
    DeltaArchive,
    HistoricalArchive,
    RawSnapshotArchive,
)
from prototype.archival.snapshot import (
    capture_dynamic_state,
    capture_static_state,
)
from prototype.benchmarking.implementations import (
    get_implementation,
)
from prototype.config import SimulationConfig
from prototype.model import MiniModel
from prototype.simulation import Simulation


def create_test_model() -> MiniModel:
    """Create a small deterministic rolling-history model."""

    config = SimulationConfig(
        n_households=40,
        n_individuals=80,
        n_firms=20,
        n_industries=4,
        n_months=6,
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
    """Require exact values, shapes, dtypes, and bytes."""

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
        )

        assert (
            actual_array.tobytes(order="C")
            == expected_array.tobytes(order="C")
        )


ARCHIVE_FACTORIES: tuple[
    Callable[[], HistoricalArchive],
    ...,
] = (
    RawSnapshotArchive,
    CompressedSnapshotArchive,
    DeltaArchive,
    lambda: CheckpointedDeltaArchive(
        checkpoint_interval=3
    ),
)


@pytest.mark.parametrize(
    "archive_factory",
    ARCHIVE_FACTORIES,
)
def test_archive_reconstructs_complete_trajectory(
    archive_factory: Callable[
        [],
        HistoricalArchive,
    ],
) -> None:
    """Every strategy must preserve every monthly state exactly."""

    model = create_test_model()
    archive = archive_factory()

    expected_dynamic: dict[
        int,
        dict[str, np.ndarray],
    ] = {}

    expected_static = capture_static_state(
        model
    )

    archive.record(model)

    expected_dynamic[0] = (
        capture_dynamic_state(model)
    )

    def record_month(
        completed_model: MiniModel,
    ) -> None:
        archive.record(
            completed_model
        )

        expected_dynamic[
            completed_model.month
        ] = capture_dynamic_state(
            completed_model
        )

    simulation = Simulation(model)

    simulation.run(
        on_month_end=record_month
    )

    assert archive.months == tuple(
        range(
            model.config.n_months + 1
        )
    )

    assert archive.raw_dynamic_bytes > 0
    assert archive.dynamic_payload_bytes > 0
    assert archive.static_payload_bytes > 0
    assert archive.total_payload_bytes > 0

    assert_snapshots_exact(
        expected=expected_static,
        actual=archive.reconstruct_static(),
    )

    for month, expected_snapshot in (
        expected_dynamic.items()
    ):
        reconstructed = archive.reconstruct(
            month
        )

        assert_snapshots_exact(
            expected=expected_snapshot,
            actual=reconstructed,
        )


def test_delta_archive_record_patterns() -> None:
    """Delta and checkpoint strategies must use expected records."""

    model = create_test_model()

    delta_archive = DeltaArchive()

    checkpoint_archive = (
        CheckpointedDeltaArchive(
            checkpoint_interval=3
        )
    )

    delta_archive.record(model)
    checkpoint_archive.record(model)

    for _ in range(
        model.config.n_months
    ):
        model.step()

        delta_archive.record(model)
        checkpoint_archive.record(model)

    assert delta_archive.record_kinds == (
        "snapshot",
        "delta",
        "delta",
        "delta",
        "delta",
        "delta",
        "delta",
    )

    assert checkpoint_archive.record_kinds == (
        "snapshot",
        "delta",
        "delta",
        "snapshot",
        "delta",
        "delta",
        "snapshot",
    )


def test_archive_rejects_nonconsecutive_months() -> None:
    """Archive recording must begin at zero and remain consecutive."""

    model = create_test_model()
    archive = RawSnapshotArchive()

    model.step()

    with pytest.raises(
        ValueError,
        match="Expected month 0",
    ):
        archive.record(model)