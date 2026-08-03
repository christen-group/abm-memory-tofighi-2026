from collections.abc import Callable
from typing import Optional

from prototype.model import MiniModel


class Simulation:
    """Run the miniature economic model over multiple months."""

    def __init__(self, model: MiniModel) -> None:
        self.model = model

    def run(
        self,
        on_month_end: Optional[
            Callable[[MiniModel], None]
        ] = None,
    ) -> None:
        """Execute all configured simulation months.

        Args:
            on_month_end: Optional function called after every month.
                This allows benchmark tools to record measurements
                without changing the economic model.
        """

        for _ in range(self.model.config.n_months):
            self.model.step()

            if on_month_end is not None:
                on_month_end(self.model)