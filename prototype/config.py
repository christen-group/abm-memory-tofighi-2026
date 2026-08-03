from dataclasses import dataclass


@dataclass(frozen=True)
class SimulationConfig:
    """Settings that control one prototype simulation."""

    n_households: int = 1_000
    n_individuals: int = 2_000
    n_firms: int = 200
    n_industries: int = 5
    n_months: int = 24

    consumption_window: int = 3
    wage_markup_window: int = 6
    reservation_wage_window: int = 6

    unemployment_benefit: float = 1_200.0
    random_seed: int = 42