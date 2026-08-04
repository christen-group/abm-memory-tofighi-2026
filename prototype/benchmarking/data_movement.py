from dataclasses import dataclass

import numpy as np

from prototype.config import SimulationConfig
from prototype.inputs import DeterministicInputs


BYTES_PER_MEBIBYTE = 1024**2


@dataclass(frozen=True)
class CapitalHistoryMovementEstimate:
    """Logical data movement for the firm capital-history kernel."""

    months: int
    firms: int
    industries: int
    bytes_per_value: int

    retained_purchase_history_bytes: int

    baseline_materialised_bytes_total: int
    selective_required_bytes_total: int
    avoided_materialisation_bytes_total: int

    baseline_materialised_mib_total: float
    selective_required_mib_total: float
    avoided_materialisation_mib_total: float

    materialisation_amplification: float

    final_month_baseline_materialised_bytes: int
    final_month_selective_required_bytes: int


def estimate_capital_history_movement(
    config: SimulationConfig,
) -> CapitalHistoryMovementEstimate:
    """Estimate logical historical bytes handled by both versions.

    The estimate covers only the historical source data involved in
    compute_capital_stock(). It excludes arrays that both versions create,
    such as the delayed-purchases output buffer.
    """

    inputs = DeterministicInputs(config)

    capital_input_delays = (
        inputs.firm_capital_input_delays()
    )

    bytes_per_value = np.dtype(
        np.float64
    ).itemsize

    values_per_month = (
        config.n_firms
        * config.n_industries
    )

    baseline_materialised_bytes_total = 0
    selective_required_bytes_total = 0

    final_month_baseline_bytes = 0
    final_month_selective_bytes = 0

    for month in range(
        1,
        config.n_months + 1,
    ):
        # At simulation month t, the baseline constructs a cube
        # containing t monthly purchase matrices.
        baseline_month_bytes = (
            month
            * values_per_month
            * bytes_per_value
        )

        # Selective access reads one firm column for each industry
        # whose delayed period is already available.
        available_industries = int(
            np.count_nonzero(
                capital_input_delays < month
            )
        )

        selective_month_bytes = (
            config.n_firms
            * available_industries
            * bytes_per_value
        )

        baseline_materialised_bytes_total += (
            baseline_month_bytes
        )

        selective_required_bytes_total += (
            selective_month_bytes
        )

        final_month_baseline_bytes = (
            baseline_month_bytes
        )

        final_month_selective_bytes = (
            selective_month_bytes
        )

    avoided_bytes = (
        baseline_materialised_bytes_total
        - selective_required_bytes_total
    )

    if selective_required_bytes_total > 0:
        amplification = (
            baseline_materialised_bytes_total
            / selective_required_bytes_total
        )
    else:
        amplification = float("inf")

    # One initial purchase matrix plus one matrix per month.
    retained_purchase_history_bytes = (
        (config.n_months + 1)
        * values_per_month
        * bytes_per_value
    )

    return CapitalHistoryMovementEstimate(
        months=config.n_months,
        firms=config.n_firms,
        industries=config.n_industries,
        bytes_per_value=bytes_per_value,
        retained_purchase_history_bytes=(
            retained_purchase_history_bytes
        ),
        baseline_materialised_bytes_total=(
            baseline_materialised_bytes_total
        ),
        selective_required_bytes_total=(
            selective_required_bytes_total
        ),
        avoided_materialisation_bytes_total=(
            avoided_bytes
        ),
        baseline_materialised_mib_total=(
            baseline_materialised_bytes_total
            / BYTES_PER_MEBIBYTE
        ),
        selective_required_mib_total=(
            selective_required_bytes_total
            / BYTES_PER_MEBIBYTE
        ),
        avoided_materialisation_mib_total=(
            avoided_bytes
            / BYTES_PER_MEBIBYTE
        ),
        materialisation_amplification=(
            amplification
        ),
        final_month_baseline_materialised_bytes=(
            final_month_baseline_bytes
        ),
        final_month_selective_required_bytes=(
            final_month_selective_bytes
        ),
    )