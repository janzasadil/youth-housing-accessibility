"""Year-specific continuous standard-profile benchmark on audited affine segments.

This is not a payroll engine: actual withholding has rounding and individual exceptions.
"""
import numpy as np
import pandas as pd


def parameters():
    minimum={2019:13350,2020:14600,2021:15200,2022:16200,2023:17300,2024:18900,2025:20800}
    upper={2019:130796,2020:139340,2021:141764,2022:155644,2023:161296,2024:131901,2025:139671}
    records=[]
    for year in range(2019,2026):
        parts=[(1,6,1.34),(7,12,1.338)] if year==2019 else [(1,12,1.338 if year==2020 else 1.)]
        for start,end,base in parts:
            social=.065 if year<=2023 else .071
            credit=2070 if year<=2020 else 2320 if year==2021 else 2570
            records.append(dict(year=year,month_start=start,month_end=end,employee_social=social,employee_health=.045,
                tax_base_multiplier=base,tax_rate=.15,monthly_credit=credit,
                slope=1-social-.045-.15*base,domain_min=max(minimum[year],credit/(.15*base)),domain_max=upper[year],
                higher_tax_rule="7% solidarity above 4 average wages" if year<2021 else "23% marginal; 4 average wages" if year<2024 else "23% marginal; 3 average wages",
                employee_social_cap_annual=12*(upper[year] if year<=2023 else 175868 if year==2024 else 186228),
                health_maximum="none",health_minimum=minimum[year],rounding="continuous profile, before tax/insurance withholding rounding",
                legislative_locators="586/1992: sections 6,16,35ba,38h; 589/1992: section 7; 592/1992: sections 2,3",
                evidence_ids={2019:"tax_2019_transition:PDF pp29-30;social_2019:rates from 1 July;tax_2021:2020 credit;health_history",
                    2020:"tax_2019_transition:continuing 1.338 rule;tax_2021:2020 credit and 2021 reform;health_history",
                    2021:"tax_2021;fa_2021_verified:15/23% tax and 2320 credit;social_2019:continuing employee rate;health_history",
                    2022:"tax_2022;payroll_fa_2022:155644 threshold;social_2019:continuing employee rate;health_history",
                    2023:"payroll_fa_2023:161296 threshold and credit;social_2019:continuing employee rate;health_history",
                    2024:"payroll_fa_2024:131901 threshold and credit;social_2024:7.1% rate;health_history",
                    2025:"tax_2025_verified:139671 threshold and credit;social_2024:continuing 7.1% rate;health_history"}[year],
                profile="ordinary non-pensioner employee; basic taxpayer credit only; no children/other credits; constant monthly gross for 12 months; domestic insurance",
                annualization="2019: six months under each effective tax-base rule" if year==2019 else "same rule for 12 months",
                verification="official-guidance parameters; authenticated statutory-version audit incomplete; profile and quantile compatibility conditional"))
    return pd.DataFrame(records)


def model_net(gross,year):
    rules=parameters();g=rules[rules.year==year]
    if g.empty:raise ValueError("Unsupported payroll year")
    x=np.asarray(gross,dtype=float)
    if not np.isfinite(x).all() or np.any(x<g.domain_min.max()) or np.any(x>g.domain_max.min()):
        raise ValueError("Outside audited year-specific affine payroll domain")
    out=sum((row.month_end-row.month_start+1)*(row.slope*x+row.monthly_credit)/12 for row in g.itertuples())
    return float(out) if out.ndim==0 else out


def enrich_earnings(frame):
    result=frame.copy()
    result["payroll_profile"]="annualized_constant_monthly_gross_standard_profile"
    result["rounding_assumption"]="gross +/-0.5 CZK maintained conservative integer-publication assumption; XLSX precision retained"
    result["source_quantile_compatibility_verified"]=False
    result["net_mean"]=np.nan
    for p in [10,25,50,75,90]:
        points=[];lower=[];upper=[];valid=[]
        for row in frame.itertuples():
            gross=getattr(row,f"gross_p{p}")
            try:
                value,lo,hi=[model_net(v,row.year) for v in [gross,gross-.5,gross+.5]];supported=True
            except ValueError:value=lo=hi=np.nan;supported=False
            points.append(value);lower.append(lo);upper.append(hi);valid.append(supported)
        result[f"net_p{p}"]=points;result[f"net_p{p}_lo"]=lower;result[f"net_p{p}_hi"]=upper
        result[f"net_p{p}_supported"]=valid
    return result
