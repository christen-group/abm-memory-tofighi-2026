import numpy as np

from prototype.benchmarking.implementations import (
    get_implementation,
)
from prototype.config import SimulationConfig
from prototype.model import MiniModel
from prototype.variants.rolling_history import (
    RollingTimeSeries,
)


MODEL_FIELDS = {
    "households": (
        "income",
        "consumption",
        "target_consumption",
    ),
    "firms": (
        "capital_stock",
        "used_capital",
        "capital_purchases",
        "desired_labour_inputs",
        "labour_inputs",
        "wage_markup",
    ),
    "individuals": (
        "employee_income",
        "reservation_wage",
    ),
}


def create_rolling_model(
    config: SimulationConfig,
) -> MiniModel:
    """Create a model using all rolling-history agent classes."""

    implementation = get_implementation(
        "rolling_history"
    )

    return MiniModel(
        config=config,
        household_class=implementation.household_class,
        firm_class=implementation.firm_class,
        individual_class=implementation.individual_class,
    )


def assert_current_states_equal(
    baseline: MiniModel,
    rolling: MiniModel,
) -> None:
    """Compare every current economic time-series value."""

    for population_name, fields in MODEL_FIELDS.items():
        baseline_population = getattr(
            baseline,
            population_name,
        )

        rolling_population = getattr(
            rolling,
            population_name,
        )

        for field in fields:
            np.testing.assert_allclose(
                rolling_population.ts.current(field),
                baseline_population.ts.current(field),
                rtol=1e-12,
                atol=1e-12,
                err_msg=(
                    f"Current value differs for "
                    f"{population_name}.{field}"
                ),
            )


def assert_retained_histories_match_baseline_tail(
    baseline: MiniModel,
    rolling: MiniModel,
) -> None:
    """Compare each retained rolling window with the baseline tail."""

    for population_name, fields in MODEL_FIELDS.items():
        baseline_population = getattr(
            baseline,
            population_name,
        )

        rolling_population = getattr(
            rolling,
            population_name,
        )

        for field in fields:
            baseline_history = (
                baseline_population.ts.historic(field)
            )

            rolling_history = (
                rolling_population.ts.historic(field)
            )

            retained_length = len(rolling_history)

            baseline_tail = baseline_history[
                -retained_length:
            ]

            assert len(baseline_tail) == len(
                rolling_history
            )

            for baseline_value, rolling_value in zip(
                baseline_tail,
                rolling_history,
            ):
                np.testing.assert_allclose(
                    rolling_value,
                    baseline_value,
                    rtol=1e-12,
                    atol=1e-12,
                    err_msg=(
                        f"Retained history differs for "
                        f"{population_name}.{field}"
                    ),
                )


def assert_retention_limits_respected(
    rolling: MiniModel,
) -> None:
    """Check that no rolling field exceeds its configured limit."""

    for population_name, fields in MODEL_FIELDS.items():
        population = getattr(
            rolling,
            population_name,
        )

        for field in fields:
            retained_length = (
                population.ts.retained_length(field)
            )

            retention_limit = (
                population.ts.retention_limits[field]
            )

            assert retained_length <= retention_limit


def test_rolling_time_series_preserves_initial_value() -> None:
    """Rolling storage must retain initial and absolute length semantics."""

    initial_value = np.array(
        [1.0, 2.0],
        dtype=float,
    )

    series = RollingTimeSeries(
        retention_limits={
            "value": 2,
        },
        value=initial_value,
    )

    series.append(
        "value",
        np.array([3.0, 4.0]),
    )

    series.append(
        "value",
        np.array([5.0, 6.0]),
    )

    series.append(
        "value",
        np.array([7.0, 8.0]),
    )

    assert series.length("value") == 4
    assert series.retained_length("value") == 2

    np.testing.assert_allclose(
        series.initial("value"),
        initial_value,
    )

    np.testing.assert_allclose(
        series.previous("value"),
        np.array([5.0, 6.0]),
    )

    np.testing.assert_allclose(
        series.current("value"),
        np.array([7.0, 8.0]),
    )

    series.override_current(
        "value",
        np.array([9.0, 10.0]),
    )

    assert series.length("value") == 4
    assert series.retained_length("value") == 2

    np.testing.assert_allclose(
        series.current("value"),
        np.array([9.0, 10.0]),
    )

    series.reset()

    assert series.length("value") == 1
    assert series.retained_length("value") == 1

    np.testing.assert_allclose(
        series.current("value"),
        initial_value,
    )


def test_rolling_history_matches_baseline_month_by_month() -> None:
    """Rolling histories must preserve the complete model trajectory."""

    config = SimulationConfig(
        n_households=40,
        n_individuals=80,
        n_firms=20,
        n_industries=4,
        n_months=36,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        unemployment_benefit=1_200.0,
        random_seed=42,
    )

    baseline = MiniModel(
        config=config,
    )

    rolling = create_rolling_model(
        config=config,
    )

    assert_current_states_equal(
        baseline=baseline,
        rolling=rolling,
    )

    for expected_month in range(
        1,
        config.n_months + 1,
    ):
        baseline.step()
        rolling.step()

        assert baseline.month == expected_month
        assert rolling.month == expected_month

        assert_current_states_equal(
            baseline=baseline,
            rolling=rolling,
        )

        assert_retained_histories_match_baseline_tail(
            baseline=baseline,
            rolling=rolling,
        )

        assert_retention_limits_respected(
            rolling=rolling,
        )

    expected_absolute_length = (
        config.n_months + 1
    )

    for population_name, fields in MODEL_FIELDS.items():
        baseline_population = getattr(
            baseline,
            population_name,
        )

        rolling_population = getattr(
            rolling,
            population_name,
        )

        for field in fields:
            assert (
                baseline_population.ts.length(field)
                == expected_absolute_length
            )

            assert (
                rolling_population.ts.length(field)
                == expected_absolute_length
            )

            np.testing.assert_allclose(
                rolling_population.ts.initial(field),
                baseline_population.ts.initial(field),
                rtol=1e-12,
                atol=1e-12,
            )

            expected_retained_length = min(
                expected_absolute_length,
                rolling_population.ts.retention_limits[
                    field
                ],
            )

            assert (
                rolling_population.ts.retained_length(
                    field
                )
                == expected_retained_length
            )
