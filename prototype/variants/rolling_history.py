from __future__ import annotations

from typing import Any

import numpy as np

from prototype.agents.households import Households
from prototype.agents.individuals import Individuals
from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs
from prototype.timeseries import BaselineTimeSeries
from prototype.variants.selective_history import (
    SelectiveHistoryFirms,
)


class RollingTimeSeries:
    """Store only the recent history required by model calculations.

    Initial values are preserved separately, while active histories are
    bounded by field-specific retention limits.

    The total number of values ever added to each series is tracked
    independently from the number currently retained in memory.
    """

    def __init__(
        self,
        retention_limits: dict[str, int],
        **initial_values: Any,
    ) -> None:
        initial_fields = set(initial_values)
        retention_fields = set(retention_limits)

        if initial_fields != retention_fields:
            missing_limits = initial_fields - retention_fields
            unknown_limits = retention_fields - initial_fields

            raise ValueError(
                "Retention limits must match the time-series fields. "
                f"Missing limits: {sorted(missing_limits)}. "
                f"Unknown limits: {sorted(unknown_limits)}."
            )

        self.retention_limits: dict[str, int] = {}
        self.initial_values: dict[str, Any] = {}
        self.data: dict[str, list[Any]] = {}
        self.total_lengths: dict[str, int] = {}

        for name, value in initial_values.items():
            limit = int(retention_limits[name])

            if limit < 1:
                raise ValueError(
                    f"Retention limit for '{name}' must be at least 1."
                )

            self.retention_limits[name] = limit
            self.initial_values[name] = value
            self.data[name] = [value]
            self.total_lengths[name] = 1

    @classmethod
    def from_baseline(
        cls,
        baseline: BaselineTimeSeries,
        retention_limits: dict[str, int],
    ) -> RollingTimeSeries:
        """Create bounded storage from an existing baseline time series."""

        initial_values = {
            name: baseline.initial(name)
            for name in baseline.data
        }

        rolling = cls(
            retention_limits=retention_limits,
            **initial_values,
        )

        for name in baseline.data:
            for value in baseline.historic(name)[1:]:
                rolling.append(name, value)

        return rolling

    def append(
        self,
        name: str,
        value: Any,
    ) -> None:
        """Append a value and discard history beyond its limit."""

        history = self.data[name]
        history.append(value)

        self.total_lengths[name] += 1

        limit = self.retention_limits[name]
        excess_values = len(history) - limit

        if excess_values > 0:
            del history[:excess_values]

    def initial(
        self,
        name: str,
    ) -> Any:
        """Return the permanent original value."""

        return self.initial_values[name]

    def current(
        self,
        name: str,
    ) -> Any:
        """Return the most recently stored value."""

        return self.data[name][-1]

    def previous(
        self,
        name: str,
    ) -> Any:
        """Return the previous retained value.

        If only one value is retained, return the current value.
        """

        if len(self.data[name]) == 1:
            return self.data[name][-1]

        return self.data[name][-2]

    def override_current(
        self,
        name: str,
        value: Any,
    ) -> None:
        """Replace the current value without adding a timestep."""

        self.data[name][-1] = value

    def historic(
        self,
        name: str,
    ) -> list[Any]:
        """Return the currently retained computational history."""

        return self.data[name]

    def length(
        self,
        name: str,
    ) -> int:
        """Return the absolute number of values ever stored."""

        return self.total_lengths[name]

    def retained_length(
        self,
        name: str,
    ) -> int:
        """Return the number of values currently retained in memory."""

        return len(self.data[name])

    def reset(self) -> None:
        """Reset every field to its permanent initial value."""

        for name, initial_value in self.initial_values.items():
            self.data[name] = [initial_value]
            self.total_lengths[name] = 1


class RollingHistoryFirms(SelectiveHistoryFirms):
    """Firms using selective access and bounded working histories."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
        )

        maximum_capital_delay = int(
            np.max(self.capital_input_delays)
        )

        self.ts = RollingTimeSeries.from_baseline(
            baseline=self.ts,
            retention_limits={
                "capital_stock": 2,
                "used_capital": 2,
                "capital_purchases": max(
                    2,
                    maximum_capital_delay + 1,
                ),
                "desired_labour_inputs": max(
                    2,
                    config.wage_markup_window,
                ),
                "labour_inputs": max(
                    2,
                    config.wage_markup_window,
                ),
                "wage_markup": 2,
            },
        )

    def compute_capital_stock(self) -> np.ndarray:
        """Calculate capital stock from bounded purchase history."""

        purchase_history = self.ts.historic(
            "capital_purchases"
        )

        simulated_periods = (
            self.ts.length("capital_purchases") - 1
        )

        available_periods = min(
            simulated_periods,
            len(purchase_history),
        )

        delayed_purchases = np.zeros_like(
            self.ts.current("capital_stock")
        )

        for industry in range(
            self.config.n_industries
        ):
            delay = int(
                self.capital_input_delays[industry]
            )

            if delay < available_periods:
                required_period = purchase_history[
                    -delay - 1
                ]

                delayed_purchases[:, industry] = (
                    required_period[:, industry]
                )

        return np.maximum(
            0.0,
            self.ts.current("capital_stock")
            - self.ts.current("used_capital")
            + delayed_purchases,
        )


class RollingHistoryHouseholds(Households):
    """Households retaining only their required recent histories."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
        initial_income: np.ndarray,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
            initial_income=initial_income,
        )

        self.ts = RollingTimeSeries.from_baseline(
            baseline=self.ts,
            retention_limits={
                "income": 2,
                "consumption": max(
                    2,
                    config.consumption_window,
                ),
                "target_consumption": 2,
            },
        )


class RollingHistoryIndividuals(Individuals):
    """Individuals retaining only their required recent histories."""

    def __init__(
        self,
        config: SimulationConfig,
        inputs: DeterministicInputs,
    ) -> None:
        super().__init__(
            config=config,
            inputs=inputs,
        )

        self.ts = RollingTimeSeries.from_baseline(
            baseline=self.ts,
            retention_limits={
                "employee_income": max(
                    2,
                    config.reservation_wage_window,
                ),
                "reservation_wage": 2,
            },
        )