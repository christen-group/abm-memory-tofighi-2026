import numpy as np

from prototype.benchmarking.benchmark import (
    assert_outputs_equal,
    capture_outputs,
)
from prototype.config import SimulationConfig
from prototype.model import MiniModel
from prototype.variants.selective_history import (
    SelectiveHistoryFirms,
)


def experiment_test_config() -> SimulationConfig:
    """Create a configuration long enough to exercise all delays."""

    return SimulationConfig(
        n_households=40,
        n_individuals=80,
        n_firms=10,
        n_industries=5,
        n_months=12,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        unemployment_benefit=1_200.0,
        random_seed=42,
    )


def test_selective_history_matches_baseline_each_month() -> None:
    """Capital stock must remain identical throughout the simulation."""

    config = experiment_test_config()

    baseline_model = MiniModel(config)

    selective_model = MiniModel(
        config,
        firm_class=SelectiveHistoryFirms,
    )

    for expected_month in range(
        1,
        config.n_months + 1,
    ):
        baseline_model.step()
        selective_model.step()

        assert baseline_model.month == expected_month
        assert selective_model.month == expected_month

        np.testing.assert_allclose(
            baseline_model.firms.ts.current(
                "capital_stock"
            ),
            selective_model.firms.ts.current(
                "capital_stock"
            ),
        )


def test_selective_history_complete_outputs_match() -> None:
    """The implementation change must not alter economic outputs."""

    config = experiment_test_config()

    baseline_model = MiniModel(config)

    selective_model = MiniModel(
        config,
        firm_class=SelectiveHistoryFirms,
    )

    for _ in range(config.n_months):
        baseline_model.step()
        selective_model.step()

    assert_outputs_equal(
        capture_outputs(baseline_model),
        capture_outputs(selective_model),
    )