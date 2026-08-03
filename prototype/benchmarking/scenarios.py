from prototype.config import SimulationConfig


SCENARIOS: dict[str, SimulationConfig] = {
    "small_reference": SimulationConfig(
        n_households=1_000,
        n_individuals=2_000,
        n_firms=200,
        n_industries=5,
        n_months=24,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        random_seed=42,
    ),
    "more_agents": SimulationConfig(
        n_households=5_000,
        n_individuals=10_000,
        n_firms=1_000,
        n_industries=10,
        n_months=24,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        random_seed=42,
    ),
    "long_history": SimulationConfig(
        n_households=2_000,
        n_individuals=4_000,
        n_firms=500,
        n_industries=10,
        n_months=120,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        random_seed=42,
    ),
    "more_industries": SimulationConfig(
        n_households=2_000,
        n_individuals=4_000,
        n_firms=500,
        n_industries=30,
        n_months=24,
        consumption_window=3,
        wage_markup_window=6,
        reservation_wage_window=6,
        random_seed=42,
    ),
}