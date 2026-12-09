import numpy as np
import pytest
from youth_housing.scenarios import HousingScenario, monthly_cost, required_income, floor_area
from youth_housing.tax import gross_to_net_2025


def test_cost_income_tax_and_residual():
    assert monthly_cost(300,HousingScenario("A",1,30,1))==9000
    assert monthly_cost(300,HousingScenario("S",3,75,2,2000))==13250
    assert required_income(9000,.3)==30000
    assert gross_to_net_2025(40000)==pytest.approx(31930)
    for budget in [10000,15000,20000]:
        assert required_income(9000,.4,budget)>=required_income(9000,.4)
    assert floor_area(300,30000,.4)==(40,False)
    assert floor_area(300,30000,.4,2,13000)==(0,True)


@pytest.mark.parametrize("args",[("A",1,-1,1),("A",1,30,1.5),("A",1,30,True),("A",1,np.nan,1),("A",1,30,1,np.inf)])
def test_invalid_scenario(args):
    with pytest.raises(ValueError): HousingScenario(*args)


@pytest.mark.parametrize("gross",[20000,140000,np.nan,-1])
def test_tax_domain(gross):
    with pytest.raises(ValueError): gross_to_net_2025(gross)


@pytest.mark.parametrize("cost,tau",[(-1,.4),(9000,0),(9000,1.1),(np.nan,.4)])
def test_invalid_requirement(cost,tau):
    with pytest.raises(ValueError): required_income(cost,tau)
