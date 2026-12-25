import numpy as np

from prototype.config import SimulationConfig
from prototype.model import MiniModel


def test_desired_labour_follows_demand_level_without_accumulating() -> None:
    """Desired labour is initial labour times demand level times monthly changes."""
    model = MiniModel(SimulationConfig())
    initial = model.firms.ts.initial("desired_labour_inputs")
    initial_consumption = model.households.ts.initial("consumption").sum()
    changes = np.ones_like(initial)

    for month in range(1, 241):
        demand_level = np.clip(
            model.households.ts.current("consumption").sum()
            / initial_consumption,
            0.5,
            1.5,
        )
        model.step()
        changes *= model.inputs.firm_desired_labour_change(month)
        np.testing.assert_allclose(
            model.firms.ts.current("desired_labour_inputs"),
            initial * demand_level * changes,
            rtol=1e-12,
        )
