import numpy as np

from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs
from prototype.timeseries import BaselineTimeSeries


class Firms:
    """A country-level container representing all simulated firms."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        self.config = config
        self.inputs = inputs

        # Stable identity of each firm.
        firm_ids = np.arange(
            config.n_firms,
            dtype=np.int64,
        )

        # Deterministic initial firm data.
        initial_capital_stock = (
            inputs.firm_initial_capital_stock()
        )

        initial_used_capital = (
            inputs.firm_initial_used_capital()
        )

        initial_capital_purchases = (
            inputs.firm_initial_capital_purchases()
        )

        self.capital_input_delays = (
            inputs.firm_capital_input_delays()
        )

        initial_desired_labour = (
            inputs.firm_initial_desired_labour()
        )

        initial_realised_labour = (
            initial_desired_labour
            * inputs.firm_initial_labour_fill_rate()
        )

        initial_wage_markup = np.zeros(
            config.n_firms,
            dtype=float,
        )

        self.wage_markup_scale = 0.05

        # Demand relative to its initial level in the preceding month.
        self.previous_demand_factor = 1.0

        self.states = {
            "firm_ids": firm_ids,
        }

        self.ts = BaselineTimeSeries(
            capital_stock=initial_capital_stock,
            used_capital=initial_used_capital,
            capital_purchases=initial_capital_purchases,
            desired_labour_inputs=initial_desired_labour,
            labour_inputs=initial_realised_labour,
            wage_markup=initial_wage_markup,
        )

    def compute_capital_stock(self) -> np.ndarray:
        """Calculate capital stock using delayed purchases."""

        # Deliberately inefficient baseline behaviour:
        # reconstruct the complete purchase-history cube.
        complete_purchase_history = np.array(
            self.ts.historic("capital_purchases")[1:]
        )

        delayed_purchases = np.zeros(
            (
                self.config.n_firms,
                self.config.n_industries,
            ),
            dtype=float,
        )

        for industry in range(
            self.config.n_industries
        ):
            delay = int(
                self.capital_input_delays[industry]
            )

            if (
                delay
                < complete_purchase_history.shape[0]
            ):
                delayed_purchases[:, industry] = (
                    complete_purchase_history[
                        -delay - 1,
                        :,
                        industry,
                    ]
                )

        return np.maximum(
            0.0,
            self.ts.current("capital_stock")
            - self.ts.current("used_capital")
            + delayed_purchases,
        )

    def compute_wage_markup(self) -> np.ndarray:
        """Calculate wage markup from recent hiring shortfalls."""

        desired_history = self.ts.historic(
            "desired_labour_inputs"
        )

        realised_history = self.ts.historic(
            "labour_inputs"
        )

        relative_failures = np.zeros_like(
            desired_history[0],
            dtype=float,
        )

        periods_to_use = min(
            len(desired_history),
            self.config.wage_markup_window,
        )

        for period in range(
            1,
            periods_to_use + 1,
        ):
            desired = desired_history[-period]
            realised = realised_history[-period]

            relative_failure = np.divide(
                desired - realised,
                desired,
                out=np.zeros_like(desired),
                where=desired != 0.0,
            )

            relative_failures += np.maximum(
                0.0,
                relative_failure,
            )

        return (
            self.wage_markup_scale
            / self.config.wage_markup_window
            * relative_failures
        )

    def step(
        self,
        demand_factor: float,
        month: int,
    ) -> None:
        """Advance all firms by one month."""

        current_capital_stock = self.ts.current(
            "capital_stock"
        )

        new_used_capital = (
            current_capital_stock
            * self.inputs.firm_used_capital_rate(
                month
            )
        )

        new_capital_purchases = (
            self.inputs.firm_capital_purchases(
                month
            )
            * demand_factor
        )

        self.ts.append(
            "used_capital",
            new_used_capital,
        )

        self.ts.append(
            "capital_purchases",
            new_capital_purchases,
        )

        new_capital_stock = (
            self.compute_capital_stock()
        )

        self.ts.append(
            "capital_stock",
            new_capital_stock,
        )

        current_desired_labour = self.ts.current(
            "desired_labour_inputs"
        )

        # demand_factor is relative to the initial level of demand, so
        # labour demand follows its change since the preceding month.
        demand_change = (
            demand_factor
            / self.previous_demand_factor
        )
        self.previous_demand_factor = demand_factor

        new_desired_labour = (
            current_desired_labour
            * demand_change
            * self.inputs.firm_desired_labour_change(
                month
            )
        )

        labour_fill_rate = (
            self.inputs.firm_labour_fill_rate(
                month
            )
        )

        new_realised_labour = (
            new_desired_labour
            * labour_fill_rate
        )

        self.ts.append(
            "desired_labour_inputs",
            new_desired_labour,
        )

        self.ts.append(
            "labour_inputs",
            new_realised_labour,
        )

        new_wage_markup = (
            self.compute_wage_markup()
        )

        self.ts.append(
            "wage_markup",
            new_wage_markup,
        )