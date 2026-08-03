import numpy as np

from prototype.agents.firms import Firms
from prototype.agents.households import Households
from prototype.agents.individuals import Individuals
from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs


class MiniModel:
    """Simplified economic ABM used for memory-layout experiments."""

    def __init__(
        self,
        config: SimulationConfig,
        household_class: type[Households] = Households,
        firm_class: type[Firms] = Firms,
        individual_class: type[Individuals] = Individuals,
    ) -> None:
        self.config = config

        # Keep track of the selected implementations.
        self.household_class = household_class
        self.firm_class = firm_class
        self.individual_class = individual_class

        self.inputs = DeterministicInputs(config)

        self.firms = firm_class(
            config=config,
            inputs=self.inputs,
        )

        self.individuals = individual_class(
            config=config,
            inputs=self.inputs,
        )

        initial_household_income = (
            self.individuals.aggregate_household_income()
        )

        self.households = household_class(
            config=config,
            inputs=self.inputs,
            initial_income=initial_household_income,
        )

        self.month = 0

        self.initial_total_consumption = (
            self.households.ts.current(
                "consumption"
            ).sum()
        )


    def step(self) -> None:
        """Advance the miniature economy by one month."""

        next_month = self.month + 1

        # Firms respond to household demand from the
        # preceding simulation state.
        current_total_consumption = (
            self.households.ts.current(
                "consumption"
            ).sum()
        )

        demand_factor = (
            current_total_consumption
            / self.initial_total_consumption
        )

        demand_factor = float(
            np.clip(
                demand_factor,
                0.5,
                1.5,
            )
        )

        self.firms.step(
            demand_factor=demand_factor,
            month=next_month,
        )

        # Firm wage decisions affect individual income.
        self.individuals.step(
            firm_wage_markup=self.firms.ts.current(
                "wage_markup"
            ),
            month=next_month,
        )

        # Individual wages and benefits are aggregated
        # into household income.
        household_income = (
            self.individuals.aggregate_household_income()
        )

        # Household income determines consumption for
        # the next simulation state.
        self.households.step(
            household_income=household_income,
        )

        self.month = next_month