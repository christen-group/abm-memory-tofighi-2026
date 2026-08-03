from enum import IntEnum

import numpy as np

from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs
from prototype.timeseries import BaselineTimeSeries


class ActivityStatus(IntEnum):
    """Possible labour-market states of an individual."""

    UNEMPLOYED = 0
    EMPLOYED = 1
    INACTIVE = 2


class Individuals:
    """A country-level container representing all individuals."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        self.config = config
        self.inputs = inputs

        # Stable identity of every individual.
        individual_ids = np.arange(
            config.n_individuals,
            dtype=np.int64,
        )

        # Deterministic initial individual data.
        activity_status = (
            inputs.individual_activity_status()
        )

        corresponding_firm_ids = (
            inputs.individual_firm_assignments()
        )

        corresponding_household_ids = (
            inputs.individual_household_assignments()
        )

        initial_employee_income = (
            inputs.individual_initial_income()
        )

        # Only employed individuals currently receive wages.
        employed_mask = (
            activity_status
            == ActivityStatus.EMPLOYED
        )

        initial_employee_income = np.where(
            employed_mask,
            initial_employee_income,
            0.0,
        )

        self.states = {
            "individual_ids": individual_ids,
            "activity_status": activity_status,
            "corresponding_firm_ids": (
                corresponding_firm_ids
            ),
            "corresponding_household_ids": (
                corresponding_household_ids
            ),
        }

        self.ts = BaselineTimeSeries(
            employee_income=initial_employee_income,
            reservation_wage=(
                initial_employee_income.copy()
            ),
        )

        # Calculate meaningful initial reservation wages.
        initial_reservation_wage = (
            self.compute_reservation_wages()
        )

        self.ts.data["reservation_wage"][0] = (
            initial_reservation_wage
        )

    def compute_reservation_wages(
        self,
    ) -> np.ndarray:
        """Calculate reservation wages by activity status."""

        activity_status = self.states[
            "activity_status"
        ]

        employed_mask = (
            activity_status
            == ActivityStatus.EMPLOYED
        )

        unemployed_mask = (
            activity_status
            == ActivityStatus.UNEMPLOYED
        )

        current_employee_income = self.ts.current(
            "employee_income"
        )

        reservation_wages = np.zeros(
            self.config.n_individuals,
            dtype=float,
        )

        # Employed individuals use their current wage.
        reservation_wages[employed_mask] = (
            current_employee_income[employed_mask]
        )

        # Baseline behaviour:
        # retain the complete wage history, then convert
        # the required recent window into a NumPy array.
        historic_wages = self.ts.historic(
            "employee_income"
        )

        recent_wages = np.array(
            historic_wages[
                -self.config.reservation_wage_window:
            ]
        )

        if np.any(unemployed_mask):
            average_recent_wages = (
                recent_wages[
                    :,
                    unemployed_mask,
                ].mean(axis=0)
            )

            reservation_wages[unemployed_mask] = (
                np.maximum(
                    average_recent_wages,
                    self.config.unemployment_benefit,
                )
            )

        # Inactive individuals retain a reservation wage of zero.
        return reservation_wages

    def aggregate_household_income(self) -> np.ndarray:
        """Aggregate individual income contributions by household."""

        activity_status = self.states[
            "activity_status"
        ]

        corresponding_household_ids = self.states[
            "corresponding_household_ids"
        ]

        current_employee_income = self.ts.current(
            "employee_income"
        )

        employed_mask = (
                activity_status
                == ActivityStatus.EMPLOYED
        )

        unemployed_mask = (
                activity_status
                == ActivityStatus.UNEMPLOYED
        )

        # Income contribution of every individual.
        income_contributions = np.zeros(
            self.config.n_individuals,
            dtype=float,
        )

        income_contributions[employed_mask] = (
            current_employee_income[employed_mask]
        )

        # Unemployed individuals contribute their benefit
        # to household income.
        income_contributions[unemployed_mask] = (
            self.config.unemployment_benefit
        )

        # np.bincount performs a many-to-one aggregation:
        # several individuals can contribute to one household.
        household_income = np.bincount(
            corresponding_household_ids,
            weights=income_contributions,
            minlength=self.config.n_households,
        )

        return household_income


    def step(
        self,
        firm_wage_markup: np.ndarray,
        month: int,
    ) -> None:
        """Advance all individuals by one month."""

        activity_status = self.states[
            "activity_status"
        ]

        corresponding_firm_ids = self.states[
            "corresponding_firm_ids"
        ]

        employed_mask = (
            activity_status
            == ActivityStatus.EMPLOYED
        )

        current_employee_income = self.ts.current(
            "employee_income"
        )

        # Each person receives the wage markup of
        # their corresponding firm.
        assigned_firm_markup = firm_wage_markup[
            corresponding_firm_ids
        ]

        personal_wage_change = (
            self.inputs.individual_wage_change(
                month
            )
        )

        total_wage_change = (
            personal_wage_change
            + assigned_firm_markup
        )

        new_employee_income = (
            current_employee_income
            * (1.0 + total_wage_change)
        )

        # Non-employed individuals receive no employee income.
        new_employee_income = np.where(
            employed_mask,
            new_employee_income,
            0.0,
        )

        self.ts.append(
            "employee_income",
            new_employee_income,
        )

        new_reservation_wage = (
            self.compute_reservation_wages()
        )

        self.ts.append(
            "reservation_wage",
            new_reservation_wage,
        )