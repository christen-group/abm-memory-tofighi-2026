import numpy as np

from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs
from prototype.timeseries import BaselineTimeSeries


class Households:
    """A country-level container representing all simulated households."""

    def __init__(
            self,
            config: SimulationConfig,
            inputs: DeterministicInputs,
            initial_income: np.ndarray,
    ) -> None:
        self.config = config

        expected_shape = (
            config.n_households,
        )

        if initial_income.shape != expected_shape:
            raise ValueError(
                "Initial household income has shape "
                f"{initial_income.shape}, "
                f"but expected {expected_shape}."
            )

        # Stable identity of each household.
        household_ids = np.arange(
            config.n_households,
            dtype=np.int64,
        )

        # Household characteristics remain deterministic.
        saving_rates = inputs.household_saving_rates()

        consumption_weights = (
            inputs.household_consumption_weights()
        )

        initial_income = np.maximum(
            0.0,
            initial_income,
        ).copy()

        initial_consumption_totals = (
                initial_income
                * (1.0 - saving_rates)
        )

        initial_consumption = np.outer(
            initial_consumption_totals,
            consumption_weights,
        )

        self.states = {
            "household_ids": household_ids,
            "saving_rates": saving_rates,
            "consumption_weights": consumption_weights,
        }

        self.ts = BaselineTimeSeries(
            income=initial_income,
            consumption=initial_consumption,
            target_consumption=initial_consumption.copy(),
        )

    def compute_target_consumption(self) -> np.ndarray:
        """Calculate target consumption for every household and industry."""

        current_income = self.ts.current("income")
        saving_rates = self.states["saving_rates"]
        consumption_weights = self.states[
            "consumption_weights"
        ]

        # Baseline behaviour: reconstruct the complete
        # consumption history.
        complete_history = np.array(
            self.ts.historic("consumption")
        )

        # Only the most recent months are actually used.
        recent_history = complete_history[
            -self.config.consumption_window:
        ]

        # Sum over industries, then average over recent months.
        recent_average_consumption = (
            recent_history.sum(axis=2).mean(axis=0)
        )

        income_based_consumption = (
            current_income * (1.0 - saving_rates)
        )

        # Combine current income with recent consumption behaviour.
        target_totals = (
            0.7 * income_based_consumption
            + 0.3 * recent_average_consumption
        )

        return np.outer(
            target_totals,
            consumption_weights,
        )

    def step(
            self,
            household_income: np.ndarray,
    ) -> None:
        """Advance the household population by one month."""

        expected_shape = (
            self.config.n_households,
        )

        if household_income.shape != expected_shape:
            raise ValueError(
                "Household income has shape "
                f"{household_income.shape}, "
                f"but expected {expected_shape}."
            )

        new_income = np.maximum(
            0.0,
            household_income,
        ).copy()

        self.ts.append(
            "income",
            new_income,
        )

        target_consumption = (
            self.compute_target_consumption()
        )

        # Keep target and realised consumption separate.
        realised_consumption = (
            target_consumption.copy()
        )

        self.ts.append(
            "target_consumption",
            target_consumption,
        )

        self.ts.append(
            "consumption",
            realised_consumption,
        )