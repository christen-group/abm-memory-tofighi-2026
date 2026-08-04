import numpy as np

from prototype.benchmarking.data_movement import (
    estimate_capital_history_movement,
)
from prototype.config import SimulationConfig


def test_baseline_materialisation_formula() -> None:
    """Baseline cube size must follow the expected duration formula."""

    config = SimulationConfig(
        n_households=10,
        n_individuals=20,
        n_firms=4,
        n_industries=3,
        n_months=5,
        random_seed=42,
    )

    estimate = (
        estimate_capital_history_movement(
            config
        )
    )

    bytes_per_value = np.dtype(
        np.float64
    ).itemsize

    expected_baseline_bytes = (
        config.n_firms
        * config.n_industries
        * bytes_per_value
        * sum(
            range(
                1,
                config.n_months + 1,
            )
        )
    )

    assert (
        estimate.baseline_materialised_bytes_total
        == expected_baseline_bytes
    )

    assert (
        estimate.avoided_materialisation_bytes_total
        >= 0
    )

    assert (
        estimate.baseline_materialised_bytes_total
        >= estimate.selective_required_bytes_total
    )