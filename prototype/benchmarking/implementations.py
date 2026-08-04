from dataclasses import dataclass

from prototype.agents.firms import Firms
from prototype.agents.households import Households
from prototype.agents.individuals import Individuals
from prototype.variants.selective_history import (
    SelectiveHistoryFirms,
)

from prototype.variants.rolling_history import (
    RollingHistoryFirms,
    RollingHistoryHouseholds,
    RollingHistoryIndividuals,
)


@dataclass(frozen=True)
class ImplementationSpec:
    """Agent classes belonging to one model implementation."""

    name: str
    household_class: type[Households]
    firm_class: type[Firms]
    individual_class: type[Individuals]


IMPLEMENTATIONS: dict[str, ImplementationSpec] = {
    "baseline": ImplementationSpec(
        name="baseline",
        household_class=Households,
        firm_class=Firms,
        individual_class=Individuals,
    ),
    "selective_history": ImplementationSpec(
        name="selective_history",
        household_class=Households,
        firm_class=SelectiveHistoryFirms,
        individual_class=Individuals,
    ),
    "rolling_history": ImplementationSpec(
        name="rolling_history",
        household_class=RollingHistoryHouseholds,
        firm_class=RollingHistoryFirms,
        individual_class=RollingHistoryIndividuals,
    ),
}


def get_implementation(
    name: str,
) -> ImplementationSpec:
    """Return one registered implementation."""

    try:
        return IMPLEMENTATIONS[name]
    except KeyError as error:
        available = ", ".join(
            sorted(IMPLEMENTATIONS)
        )

        raise ValueError(
            f"Unknown implementation '{name}'. "
            f"Available implementations: {available}"
        ) from error