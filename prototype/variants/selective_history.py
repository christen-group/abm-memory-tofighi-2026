import numpy as np

from prototype.agents.firms import Firms


class SelectiveHistoryFirms(Firms):
    """Firm implementation using selective historical access."""

    def compute_capital_stock(self) -> np.ndarray:
        """Calculate capital stock without rebuilding the history cube."""

        purchase_history = self.ts.historic(
            "capital_purchases"
        )

        # The first entry is the initial value. The baseline
        # excludes it from the available delayed periods.
        available_periods = len(purchase_history) - 1

        # This allocation is intentionally retained.
        # Experiment 1 changes only historical access.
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