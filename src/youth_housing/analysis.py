import json
from itertools import product
import numpy as np
import pandas as pd
from .accessibility import access_bounds, access_interp, sharing_gain_bounds
from .scenarios import HousingScenario, monthly_cost, required_income, floor_area
from .tax import gross_to_net_2025, rounded_comparison_2025


def evaluate(thresholds, p, q, eps):
    x = np.asarray(thresholds, dtype=float)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("Invalid required earnings")
    lower_cdf = np.max(np.where(q[None, :] + eps < x[:, None], p[None, :], 0), axis=1)
    upper_cdf = np.min(np.where(q[None, :] - eps >= x[:, None], p[None, :], 1), axis=1)
    interp = 1 - np.interp(x, q, p)
    interp[(x < q[0]) | (x > q[-1])] = np.nan
    if (np.diff(q) <= 0).any():
        interp[:] = np.nan
    return 1-upper_cdf, 1-lower_cdf, interp


def save_table(root, name, frame):
    frame.to_csv(root / f"results/tables/{name}.csv", index=False)
    (root / f"results/tables/{name}.tex").write_text(frame.to_latex(index=False, float_format=lambda x: f"{x:,.1f}", escape=True), encoding="utf-8")


def analyze(root, cfg):
    rents = pd.read_parquet(root / "data/processed/rents.parquet")
    common = pd.read_parquet(root / "data/processed/common_support_rents.parquet")
    cities = pd.read_parquet(root / "data/processed/city_rents.parquet")
    knots = pd.read_parquet(root / "data/processed/earnings_quantiles.parquet")
    groups = pd.read_parquet(root / "data/processed/earnings_groups.parquet")
    scenarios = {sid: HousingScenario(**s) for sid, s in cfg["scenarios"].items()}
    eps = cfg["rounding_eps_czk"]
    grid = cfg["thresholds"]
    taus = np.round(np.arange(grid["start"], grid["stop"]+grid["step"]/2, grid["step"]), 8)
    quantiles = {gid: (g.p.to_numpy(), g.net_benchmark_czk.to_numpy()) for gid, g in knots.groupby("earnings_group", sort=False)}
    frames = []
    for level, locations in [("source", common), ("cities", cities)]:
        for gid, (p, q) in quantiles.items():
            if level == "source" and gid != cfg["primary_group"]:
                continue
            for sid, h in scenarios.items():
                r = locations[locations.size_class == h.size_class].copy()
                costs = r.rent_m2.to_numpy()*h.area_m2/h.occupants + h.extras_per_person
                f = r.loc[r.index.repeat(len(taus))].reset_index(drop=True)
                f["scenario_id"] = sid
                f["earnings_group"] = gid
                f["tau"] = np.tile(taus, len(r))
                f["area_m2"], f["occupants"] = h.area_m2, h.occupants
                f["housing_cost"] = np.repeat(costs, len(taus))
                f["base_rent_per_person"] = f.housing_cost - h.extras_per_person
                f["extras_per_person"] = h.extras_per_person
                f["required_net"] = f.housing_cost/f.tau
                f["access_lo"], f["access_hi"], f["access_interp"] = evaluate(f.required_net.to_numpy(), p, q, eps)
                f["interp_supported"] = f.access_interp.notna()
                f["cost_spec_id"], f["criterion_id"] = "baseline", "rent_share"
                frames.append(f)
    all_results = pd.concat(frames, ignore_index=True)
    all_results.to_parquet(root / "data/processed/accessibility.parquet", index=False)
    city = all_results[(all_results.geo_level == "city_summary") & (all_results.earnings_group == cfg["primary_group"])].copy()
    city.to_csv(root / "results/plot_data/fig02.csv", index=False)
    knots.rename(columns={"net_benchmark_czk": "net_czk"}).to_csv(root / "results/plot_data/fig01_earnings.csv", index=False)
    city[(city.scenario_id == "A") & city.tau.isin([.3,.4])].to_csv(root / "results/plot_data/fig01_requirements.csv", index=False)
    p, q = quantiles[cfg["primary_group"]]
    paired = []
    for (cid, tau), g in city[city.tau.isin([.3,.4])].groupby(["geo_id", "tau"]):
        a = g[g.scenario_id == "A"].iloc[0]
        s = g[g.scenario_id == "S"].iloc[0]
        lo, hi = sharing_gain_bounds(a.required_net, s.required_net, p, q, eps)
        paired.append(dict(city_id=cid, city=a.geo_name, tau=tau, common_geo_n=int(a.common_geo_n),
                           cost_a=a.housing_cost, cost_s=s.housing_cost, required_a=a.required_net, required_s=s.required_net,
                           delta_required=a.required_net-s.required_net, delta_cost=a.housing_cost-s.housing_cost,
                           access_a_lo=a.access_lo, access_a_hi=a.access_hi, access_s_lo=s.access_lo, access_s_hi=s.access_hi,
                           access_a_interp=a.access_interp, access_s_interp=s.access_interp,
                           delta_access_lo=lo, delta_access_hi=hi, delta_access_interp=s.access_interp-a.access_interp))
    paired = pd.DataFrame(paired).sort_values(["tau","required_a"], ascending=[True,False])
    paired.to_csv(root / "results/plot_data/fig03.csv", index=False)
    save_table(root, "table03_city_results", paired)
    geo = all_results[(all_results.earnings_group == cfg["primary_group"]) & (all_results.tau == .4)].copy()
    geo["has_geometry"] = False
    geo.to_csv(root / "results/plot_data/fig04.csv", index=False)
    # Quantiles of unit-level requirements are spatial dispersion, not model uncertainty.
    spatial = []
    for cname in cfg["cities"]:
        for sid in ["A","S"]:
            h = scenarios[sid]
            g = common[(common.municipality_name == cname) & (common.size_class == h.size_class)]
            req = g.rent_m2*h.area_m2/h.occupants/.4
            spatial.append(dict(city=cname, scenario_id=sid, required_q25=req.quantile(.25), required_median=req.median(),
                                required_q75=req.quantile(.75), common_geo_n=len(g)))
    pd.DataFrame(spatial).to_csv(root / "results/plot_data/fig04_city_iqr.csv", index=False)
    frontier = []
    for cname in cfg["focus_cities"]:
        r = cities[(cities.geo_name == cname) & (cities.size_class == 1)].iloc[0].rent_m2
        for y in np.arange(20000,60001,500):
            m, impossible = floor_area(r,y,.4)
            frontier.append(dict(city=cname, city_id="city-name:"+cname, size_class=1,n=1,net_income=y,tau=.4,u=0,
                                 rent_m2=r,frontier_m2=m,within_documented_range=None,no_positive_area=impossible))
    pd.DataFrame(frontier).to_csv(root / "results/plot_data/fig05_frontier.csv", index=False)
    city[(city.tau == .4) & city.geo_name.isin(cfg["focus_cities"])].to_csv(root / "results/plot_data/fig05_categories.csv", index=False)
    sensitivity = []
    for cname in cfg["focus_cities"]:
        for sid in ["A","S"]:
            base = scenarios[sid]
            unit = cities[(cities.geo_name == cname) & (cities.size_class == base.size_class)].iloc[0].rent_m2
            areas = cfg["sensitivity"]["alone_areas" if sid == "A" else "shared_areas"]
            occupants = [1] if sid == "A" else cfg["sensitivity"]["shared_occupants"]
            for area, n, extras in product(areas,occupants,cfg["sensitivity"]["extras"]):
                h = HousingScenario(base.name,base.size_class,area,n,extras)
                cost = monthly_cost(unit,h)
                for budget, savings in [(None,0)] + list(product(cfg["sensitivity"]["residual_budgets"],cfg["sensitivity"]["savings"])):
                    x = required_income(cost,.4,budget,savings)
                    for tolerance in [0.,eps]:
                        lo,hi = access_bounds(x,p,q,tolerance)
                        sensitivity.append(dict(earnings_group=cfg["primary_group"],locality=cname,arrangement=sid,area=area,occupancy=n,
                                                rent_type="existing_reference",rent_m2=unit,extras_per_person=extras,tau=.4,
                                                residual_budget=budget,savings=savings,housing_cost=cost,required_net=x,
                                                rounding_eps_czk=tolerance,access_lo=lo,access_hi=hi,
                                                access_interp=access_interp(x,p,q),access_log_interp=access_interp(x,p,q,"log"),
                                                interp_supported=np.isfinite(access_interp(x,p,q)),
                                                is_baseline=area==base.area_m2 and n==base.occupants and extras==0 and budget is None))
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(root / "results/tables/table04_sensitivity.csv", index=False)
    sensitivity.to_csv(root / "results/plot_data/fig06.csv", index=False)
    counts = []
    def coverage(source, unit, original, eligible, retained, note):
        counts.append(dict(source=source,reference_period="2025",unit=unit,source_observations=original,eligible_observations=eligible,
                           missing_excluded_observations=original-retained,retained_observations=retained,notes=note))
    coverage("MF","source locality",len(rents)//4,len(common)//4,len(common)//4,"Mixed municipality/cadastral; classes 1/2/3 common support")
    coverage("MF","locality x class",len(rents),int(rents.rent_m2.notna().sum()),len(common),"All four classes retained in canonical rents")
    for level in ["municipality","cadastral"]:
        n = len(rents[rents.geo_level == level])//4
        coverage("MF",level,n,n,len(common[common.geo_level == level])//4,"Source geography; no population weighting")
    cityn = int(cities[cities.size_class == 1].common_geo_n.sum())
    coverage("MF","capital constituent cadastral unit",cityn,cityn,cityn,"13 capitals; exact source name grouping")
    coverage("ISPV","selected earnings group",len(groups),len(groups),len(groups),"Adjusted employee counts are separate from row counts")
    coverage("Geometries","source locality",len(rents)//4,0,0,"SKIP: F4 ranked city fallback")
    coverage("Historical","matched locality-year",0,0,0,"SKIP: no historical claims")
    coverage_df = pd.DataFrame(counts)
    save_table(root,"table01_data_coverage",coverage_df)
    benchmark_rows = []
    for gid,g in knots.groupby("earnings_group",sort=False):
        row = groups[groups.earnings_group == gid].iloc[0].to_dict()
        for _,k in g.iterrows():
            row[f"gross_p{int(k.p*100)}"] = k.gross_czk
            row[f"net_p{int(k.p*100)}"] = k.net_benchmark_czk
        benchmark_rows.append(row)
    save_table(root,"table02_benchmarks",pd.DataFrame(benchmark_rows))
    save_table(root,"table02_scenarios",pd.DataFrame([dict(scenario_id=sid,**spec) for sid,spec in cfg["scenarios"].items()]))
    excluded = rents[rents.rent_m2.isna()].copy()
    excluded["reason"] = "missing unit rent"
    excluded.to_csv(root / "audit/excluded_rent_rows.csv",index=False)
    gross = np.unique(np.r_[knots.gross_czk.to_numpy(),[24871,40000,65069]])
    continuous = gross_to_net_2025(gross)
    rounded = rounded_comparison_2025(gross)
    pd.DataFrame(dict(gross=gross,continuous_net=continuous,rounded_comparison_net=rounded,
                      difference=continuous-rounded)).to_csv(root / "audit/tax_rounding.csv",index=False)
    def clean_json(frame):
        return json.loads(frame.to_json(orient="records",force_ascii=False))
    summary = dict(snapshot=cfg["snapshot"],rent_reference_period=cfg["rent_reference_period"],primary_group=cfg["primary_group"],
                   source_localities=len(rents)//4,source_class_rows=len(rents),common_localities=len(common)//4,
                   municipalities=len(rents[rents.geo_level=="municipality"] )//4,cadastral_units=len(rents[rents.geo_level=="cadastral"] )//4,
                   city_constituents=cityn,earnings=clean_json(knots),city_anchors=clean_json(paired),
                   national_result_rows=len(all_results),sensitivity_rows=len(sensitivity),
                   rounding_max_abs_czk=float(np.max(np.abs(continuous-rounded))),
                   skipped=["historical series","geographical polygons (F4 fallback used)","alternative earnings bands","parametric distribution","upfront costs"])
    (root / "results/summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    validate_results(root,all_results,paired,sensitivity)
    inventory = f"""# Actual data inventory\n\nMF November v02 workbook: 2 sheets, 7,630 data rows and 43 columns in the rental sheet.\n\n- {len(rents):,} locality × class records; {len(rents)//4:,} source localities.\n- {summary['municipalities']:,} municipality units and {summary['cadastral_units']:,} cadastral territories.\n- {len(common)//4:,} common-support units for classes 1,2,3; {len(excluded)} missing rent-class rows.\n- 13 city summaries from {cityn} constituent cadastral territories; each class uses the same within-city set.\n- Four unique 2025 earnings groups and {len(knots)} quantile rows.\n- {len(all_results):,} baseline accessibility rows; {len(sensitivity):,} selected-city sensitivity rows.\n\nExact headers, typed values, first 20 and last three rows are recorded in `workbook_schema.txt`. Source-field mapping is `config/source_mappings.yaml`. No source aggregate was added to a capital's cadastral components. All national summaries retain mixed geography and are never population shares.\n"""
    (root / "audit/data_inventory.md").write_text(inventory,encoding="utf-8")
    from .sharing import add_controlled_sharing
    add_controlled_sharing(root,cfg,all_results,common,cities,knots)
    print(f"Analyzed {len(all_results):,} baseline records and {len(sensitivity):,} sensitivity records; invariants PASS")


def validate_results(root, results, paired, sensitivity):
    keys=["snapshot","geo_level","geo_id","scenario_id","earnings_group","tau","cost_spec_id","criterion_id"]
    if results.duplicated(keys).any():
        raise ValueError("Duplicate analytical key")
    for frame in [results,sensitivity]:
        if not ((frame.access_lo >= 0) & (frame.access_hi <= 1) & (frame.access_lo <= frame.access_hi)).all():
            raise ValueError("Invalid bounds")
        for col in [c for c in ["access_interp","access_log_interp"] if c in frame]:
            valid = frame[col].notna()
            if not ((frame.loc[valid,col] >= frame.loc[valid,"access_lo"]-1e-12) &
                    (frame.loc[valid,col] <= frame.loc[valid,"access_hi"]+1e-12)).all():
                raise ValueError("Interpolation outside identification bounds")
    for col in ["access_lo","access_hi","access_interp"]:
        diffs = results.groupby(["geo_level","geo_id","scenario_id","earnings_group"],sort=False)[col].diff()
        if (diffs.dropna() < -1e-12).any():
            raise ValueError("Accessibility not monotone in tau")
    if not ((paired.delta_access_lo >= -1) & (paired.delta_access_hi <= 1) & (paired.delta_access_lo <= paired.delta_access_hi)).all():
        raise ValueError("Invalid sharing gain")
    valid = paired.delta_access_interp.notna()
    if not ((paired.loc[valid,"delta_access_interp"] >= paired.loc[valid,"delta_access_lo"]-1e-12) &
            (paired.loc[valid,"delta_access_interp"] <= paired.loc[valid,"delta_access_hi"]+1e-12)).all():
        raise ValueError("Sharing interpolation outside paired bounds")
