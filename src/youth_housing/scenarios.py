from dataclasses import dataclass
from numbers import Integral
import math


@dataclass(frozen=True)
class HousingScenario:
    name: str
    size_class: int
    area_m2: float
    occupants: int
    extras_per_person: float = 0.

    def __post_init__(self):
        if (self.size_class not in (1, 2, 3, 4)
                or isinstance(self.occupants, bool) or not isinstance(self.occupants, Integral)
                or self.occupants < 1 or not math.isfinite(self.area_m2) or self.area_m2 <= 0
                or not math.isfinite(self.extras_per_person) or self.extras_per_person < 0):
            raise ValueError("Invalid housing scenario")


def monthly_cost(rent_m2, h):
    if not math.isfinite(rent_m2) or rent_m2 <= 0:
        raise ValueError("Invalid unit rent")
    return rent_m2 * h.area_m2 / h.occupants + h.extras_per_person


def required_income(cost, tau, residual_budget=None, savings=0):
    if not math.isfinite(cost) or cost < 0 or not math.isfinite(tau) or not 0 < tau <= 1:
        raise ValueError("Invalid cost or expenditure share")
    if not math.isfinite(savings) or savings < 0:
        raise ValueError("Invalid savings buffer")
    if residual_budget is None:
        if savings:
            raise ValueError("Savings require a residual budget")
        return cost / tau
    if not math.isfinite(residual_budget) or residual_budget < 0:
        raise ValueError("Invalid residual budget")
    return max(cost / tau, cost + residual_budget + savings)


def floor_area(rent_m2, income, tau, occupants=1, extras=0):
    h = HousingScenario("frontier", 1, 1, occupants, extras)
    monthly_cost(rent_m2, h)
    required_income(0, tau)
    if not math.isfinite(income) or income <= 0:
        raise ValueError("Invalid income")
    return occupants * max(0, tau * income - extras) / rent_m2, tau * income <= extras
