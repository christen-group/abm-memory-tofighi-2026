from enum import IntEnum

import numpy as np

from prototype.config import SimulationConfig


class InputStream(IntEnum):
    """Independent deterministic random streams."""

    HOUSEHOLD_SAVING_RATES = 2
    HOUSEHOLD_CONSUMPTION_WEIGHTS = 3

    FIRM_INITIAL_CAPITAL_STOCK = 10
    FIRM_INITIAL_USED_CAPITAL = 11
    FIRM_INITIAL_CAPITAL_PURCHASES = 12
    FIRM_CAPITAL_INPUT_DELAYS = 13
    FIRM_INITIAL_DESIRED_LABOUR = 14
    FIRM_INITIAL_LABOUR_FILL_RATE = 15
    FIRM_USED_CAPITAL_RATE = 16
    FIRM_CAPITAL_PURCHASES = 17
    FIRM_DESIRED_LABOUR_CHANGE = 18
    FIRM_LABOUR_FILL_RATE = 19

    INDIVIDUAL_ACTIVITY_STATUS = 30
    INDIVIDUAL_FIRM_ASSIGNMENT = 31
    INDIVIDUAL_INITIAL_INCOME = 32
    INDIVIDUAL_WAGE_CHANGE = 33
    INDIVIDUAL_HOUSEHOLD_ASSIGNMENT = 34


class DeterministicInputs:
    """Generate reproducible initial values and monthly shocks.

    Each input category has its own independent random stream. Monthly
    inputs also depend on the simulation month. Therefore, changing the
    implementation of one calculation does not change unrelated inputs.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.base_seed = config.random_seed

    def _generator(
        self,
        stream: InputStream,
        month: int = 0,
    ) -> np.random.Generator:
        """Create the generator for one input category and month."""

        seed_sequence = np.random.SeedSequence(
            [
                self.base_seed,
                int(stream),
                month,
            ]
        )

        return np.random.default_rng(seed_sequence)

    # ------------------------------------------------------------------
    # Household inputs
    # ------------------------------------------------------------------


    def household_saving_rates(self) -> np.ndarray:
        generator = self._generator(
            InputStream.HOUSEHOLD_SAVING_RATES
        )

        return generator.uniform(
            low=0.05,
            high=0.25,
            size=self.config.n_households,
        )

    def household_consumption_weights(self) -> np.ndarray:
        generator = self._generator(
            InputStream.HOUSEHOLD_CONSUMPTION_WEIGHTS
        )

        weights = generator.uniform(
            low=0.5,
            high=1.5,
            size=self.config.n_industries,
        )

        return weights / weights.sum()


    # ------------------------------------------------------------------
    # Firm inputs
    # ------------------------------------------------------------------

    def firm_initial_capital_stock(self) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_INITIAL_CAPITAL_STOCK
        )

        return generator.uniform(
            low=50.0,
            high=200.0,
            size=(
                self.config.n_firms,
                self.config.n_industries,
            ),
        )

    def firm_initial_used_capital(self) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_INITIAL_USED_CAPITAL
        )

        return generator.uniform(
            low=1.0,
            high=5.0,
            size=(
                self.config.n_firms,
                self.config.n_industries,
            ),
        )

    def firm_initial_capital_purchases(self) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_INITIAL_CAPITAL_PURCHASES
        )

        return generator.uniform(
            low=1.0,
            high=8.0,
            size=(
                self.config.n_firms,
                self.config.n_industries,
            ),
        )

    def firm_capital_input_delays(self) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_CAPITAL_INPUT_DELAYS
        )

        return generator.integers(
            low=0,
            high=4,
            size=self.config.n_industries,
        )

    def firm_initial_desired_labour(self) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_INITIAL_DESIRED_LABOUR
        )

        return generator.uniform(
            low=20.0,
            high=100.0,
            size=self.config.n_firms,
        )

    def firm_initial_labour_fill_rate(self) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_INITIAL_LABOUR_FILL_RATE
        )

        return generator.uniform(
            low=0.80,
            high=1.0,
            size=self.config.n_firms,
        )

    def firm_used_capital_rate(
        self,
        month: int,
    ) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_USED_CAPITAL_RATE,
            month,
        )

        return generator.uniform(
            low=0.01,
            high=0.04,
            size=(
                self.config.n_firms,
                self.config.n_industries,
            ),
        )

    def firm_capital_purchases(
        self,
        month: int,
    ) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_CAPITAL_PURCHASES,
            month,
        )

        return generator.uniform(
            low=1.0,
            high=8.0,
            size=(
                self.config.n_firms,
                self.config.n_industries,
            ),
        )

    def firm_desired_labour_change(
        self,
        month: int,
    ) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_DESIRED_LABOUR_CHANGE,
            month,
        )

        return generator.uniform(
            low=0.98,
            high=1.02,
            size=self.config.n_firms,
        )

    def firm_labour_fill_rate(
        self,
        month: int,
    ) -> np.ndarray:
        generator = self._generator(
            InputStream.FIRM_LABOUR_FILL_RATE,
            month,
        )

        return generator.uniform(
            low=0.75,
            high=1.0,
            size=self.config.n_firms,
        )

    # ------------------------------------------------------------------
    # Individual inputs
    # ------------------------------------------------------------------

    def individual_activity_status(self) -> np.ndarray:
        generator = self._generator(
            InputStream.INDIVIDUAL_ACTIVITY_STATUS
        )

        return generator.choice(
            [0, 1, 2],
            size=self.config.n_individuals,
            p=[0.08, 0.88, 0.04],
        ).astype(np.int8)

    def individual_firm_assignments(self) -> np.ndarray:
        generator = self._generator(
            InputStream.INDIVIDUAL_FIRM_ASSIGNMENT
        )

        return generator.integers(
            low=0,
            high=self.config.n_firms,
            size=self.config.n_individuals,
        )

    def individual_initial_income(self) -> np.ndarray:
        generator = self._generator(
            InputStream.INDIVIDUAL_INITIAL_INCOME
        )

        return generator.uniform(
            low=3_000.0,
            high=9_000.0,
            size=self.config.n_individuals,
        )

    def individual_wage_change(
        self,
        month: int,
    ) -> np.ndarray:
        generator = self._generator(
            InputStream.INDIVIDUAL_WAGE_CHANGE,
            month,
        )

        return generator.normal(
            loc=0.001,
            scale=0.002,
            size=self.config.n_individuals,
        )

    def individual_household_assignments(
            self,
    ) -> np.ndarray:
        """Assign every individual to a household reproducibly."""

        generator = self._generator(
            InputStream.INDIVIDUAL_HOUSEHOLD_ASSIGNMENT
        )

        # Distribute individuals approximately evenly across households.
        household_assignments = (
                np.arange(
                    self.config.n_individuals,
                    dtype=np.int64,
                )
                % self.config.n_households
        )

        # Randomise row order while preserving the balanced distribution.
        generator.shuffle(household_assignments)

        return household_assignments