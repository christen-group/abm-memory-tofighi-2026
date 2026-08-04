from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from prototype.archival.file_archive import (
    CHECKPOINTED_DELTA,
    COMPRESSED_SNAPSHOT,
    DELTA,
    RAW_SNAPSHOT,
    IncrementalFileArchive,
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
    """Require exact shape, dtype, value, and byte equality."""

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


ARCHIVE_STRATEGIES = (
    RAW_SNAPSHOT,
    COMPRESSED_SNAPSHOT,
    DELTA,
    CHECKPOINTED_DELTA,
)


@pytest.mark.parametrize(
    "strategy",
    ARCHIVE_STRATEGIES,
)
def test_incremental_archive_persists_exact_trajectory(
    tmp_path: Path,
    strategy: str,
) -> None:
    """Every strategy must survive closing and reopening exactly."""

    model = create_test_model()

    archive_directory = (
        tmp_path / strategy
    )

    archive = IncrementalFileArchive(
        directory=archive_directory,
        strategy=strategy,
        checkpoint_interval=3,
    )

    expected_static = capture_static_state(
        model
    )

    expected_dynamic: dict[
        int,
        dict[str, np.ndarray],
    ] = {}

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

    Simulation(model).run(
        on_month_end=record_month
    )

    assert archive.months == tuple(
        range(
            model.config.n_months + 1
        )
    )

    assert (
        archive.buffered_dynamic_bytes
        <= archive.dynamic_layout.total_nbytes
    )

    assert (
        len(
            list(
                (
                    archive_directory
                    / "entries"
                ).glob("*.bin")
            )
        )
        == model.config.n_months + 1
    )

    assert (
        archive_directory
        / "manifest.json"
    ).exists()

    assert (
        archive_directory
        / "static.bin"
    ).exists()

    assert_snapshots_exact(
        expected=expected_static,
        actual=archive.reconstruct_static(),
    )

    reopened = (
        IncrementalFileArchive.open(
            archive_directory
        )
    )

    assert reopened.months == archive.months
    assert (
        reopened.record_kinds
        == archive.record_kinds
    )

    assert (
        reopened.buffered_dynamic_bytes
        == 0
    )

    assert_snapshots_exact(
        expected=expected_static,
        actual=reopened.reconstruct_static(),
    )

    for month, expected_snapshot in (
        expected_dynamic.items()
    ):
        assert_snapshots_exact(
            expected=expected_snapshot,
            actual=reopened.reconstruct(
                month
            ),
        )


def test_file_archive_rejects_existing_directory(
    tmp_path: Path,
) -> None:
    """Existing archive data must not be overwritten accidentally."""

    archive_directory = (
        tmp_path / "existing"
    )

    archive_directory.mkdir(
        parents=True
    )

    (
        archive_directory / "important.txt"
    ).write_text(
        "keep",
        encoding="utf-8",
    )

    with pytest.raises(
        FileExistsError,
        match="already contains data",
    ):
        IncrementalFileArchive(
            directory=archive_directory,
            strategy=RAW_SNAPSHOT,
        )


def test_reopened_archive_is_read_only(
    tmp_path: Path,
) -> None:
    """An existing persisted archive cannot accept new records."""

    model = create_test_model()

    archive_directory = (
        tmp_path / "archive"
    )

    archive = IncrementalFileArchive(
        directory=archive_directory,
        strategy=RAW_SNAPSHOT,
    )

    archive.record(model)

    reopened = (
        IncrementalFileArchive.open(
            archive_directory
        )
    )

    model.step()

    with pytest.raises(
        RuntimeError,
        match="read-only",
    ):
        reopened.record(model)


def test_checkpointed_file_archive_pattern(
    tmp_path: Path,
) -> None:
    """Checkpoint records must occur at the configured interval."""

    model = create_test_model()

    archive = IncrementalFileArchive(
        directory=(
            tmp_path / "checkpoints"
        ),
        strategy=CHECKPOINTED_DELTA,
        checkpoint_interval=3,
    )

    archive.record(model)

    for _ in range(
        model.config.n_months
    ):
        model.step()
        archive.record(model)

    assert archive.record_kinds == (
        "snapshot",
        "delta",
        "delta",
        "snapshot",
        "delta",
        "delta",
        "snapshot",
    )
@pytest.mark.parametrize(
    "strategy",
    ARCHIVE_STRATEGIES,
)
def test_incremental_archive_reconstructs_sequentially(
    tmp_path: Path,
    strategy: str,
) -> None:
    """Sequential decoding must reproduce the full trajectory exactly."""

    model = create_test_model()

    archive_directory = (
        tmp_path
        / f"sequential_{strategy}"
    )

    archive = IncrementalFileArchive(
        directory=archive_directory,
        strategy=strategy,
        checkpoint_interval=3,
    )

    expected_dynamic: dict[
        int,
        dict[str, np.ndarray],
    ] = {}

    archive.record(model)

    expected_dynamic[0] = (
        capture_dynamic_state(model)
    )

    for _ in range(
        model.config.n_months
    ):
        model.step()
        archive.record(model)

        expected_dynamic[
            model.month
        ] = capture_dynamic_state(
            model
        )

    reopened = (
        IncrementalFileArchive.open(
            archive_directory
        )
    )

    reconstructed_months = []

    for month, reconstructed in (
        reopened.iter_reconstructed()
    ):
        reconstructed_months.append(
            month
        )

        assert_snapshots_exact(
            expected=expected_dynamic[month],
            actual=reconstructed,
        )

    assert reconstructed_months == list(
        range(
            model.config.n_months + 1
        )
    )