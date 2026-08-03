import numpy as np

from prototype.agents.firms import Firms
from prototype.config import SimulationConfig
from prototype.model import MiniModel


def small_test_config() -> SimulationConfig:
    """Create a small configuration for fast correctness tests."""

    return SimulationConfig(
        n_households=20,
        n_individuals=40,
        n_firms=5,
        n_industries=3,
        n_months=5,
        consumption_window=3,
        wage_markup_window=3,
        reservation_wage_window=3,
        unemployment_benefit=1_200.0,
        random_seed=42,
    )


def test_initial_state_is_consistent() -> None:
    """Check dimensions, IDs, and the initial economic connection."""

    config = small_test_config()
    model = MiniModel(config)

    assert model.month == 0

    assert model.households.ts.current(
        "consumption"
    ).shape == (
        config.n_households,
        config.n_industries,
    )

    assert model.firms.ts.current(
        "capital_stock"
    ).shape == (
        config.n_firms,
        config.n_industries,
    )

    assert model.individuals.ts.current(
        "employee_income"
    ).shape == (
        config.n_individuals,
    )

    np.testing.assert_array_equal(
        model.households.states["household_ids"],
        np.arange(config.n_households),
    )

    np.testing.assert_array_equal(
        model.firms.states["firm_ids"],
        np.arange(config.n_firms),
    )

    np.testing.assert_array_equal(
        model.individuals.states["individual_ids"],
        np.arange(config.n_individuals),
    )

    # Household income must equal the aggregation of
    # individual wages and unemployment benefits.
    np.testing.assert_allclose(
        model.households.ts.current("income"),
        model.individuals.aggregate_household_income(),
    )


def test_model_is_reproducible() -> None:
    """Two models with the same configuration must remain identical."""

    config = small_test_config()

    first_model = MiniModel(config)
    second_model = MiniModel(config)

    for _ in range(5):
        first_model.step()
        second_model.step()

    assert first_model.month == second_model.month == 5

    np.testing.assert_allclose(
        first_model.households.ts.current(
            "consumption"
        ),
        second_model.households.ts.current(
            "consumption"
        ),
    )

    np.testing.assert_allclose(
        first_model.firms.ts.current(
            "capital_stock"
        ),
        second_model.firms.ts.current(
            "capital_stock"
        ),
    )

    np.testing.assert_allclose(
        first_model.firms.ts.current(
            "wage_markup"
        ),
        second_model.firms.ts.current(
            "wage_markup"
        ),
    )

    np.testing.assert_allclose(
        first_model.individuals.ts.current(
            "employee_income"
        ),
        second_model.individuals.ts.current(
            "employee_income"
        ),
    )

    np.testing.assert_allclose(
        first_model.individuals.ts.current(
            "reservation_wage"
        ),
        second_model.individuals.ts.current(
            "reservation_wage"
        ),
    )


def test_baseline_histories_grow_each_month() -> None:
    """The baseline must deliberately retain complete histories."""

    config = small_test_config()
    model = MiniModel(config)

    for _ in range(3):
        model.step()

    # One initial value plus three simulated months.
    expected_length = 4

    assert model.households.ts.length(
        "consumption"
    ) == expected_length

    assert model.firms.ts.length(
        "capital_purchases"
    ) == expected_length

    assert model.firms.ts.length(
        "capital_stock"
    ) == expected_length

    assert model.individuals.ts.length(
        "employee_income"
    ) == expected_length

    assert model.individuals.ts.length(
        "reservation_wage"
    ) == expected_length


def test_agent_implementation_can_be_replaced() -> None:
    """An experiment must be able to replace one baseline class."""

    class TestFirms(Firms):
        pass

    model = MiniModel(
        small_test_config(),
        firm_class=TestFirms,
    )

    assert isinstance(model.firms, TestFirms)

    model.step()

    assert model.month == 1