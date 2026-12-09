"""Controlled sharing comparisons, retaining the original A/S75/C baseline."""
import json
import hashlib
import numpy as np
import pandas as pd
import yaml
from .scenarios import HousingScenario


def decomposition(r1, r3):
    r1, r3 = np.broadcast_arrays(np.asarray(r1, dtype=float), np.asarray(r3, dtype=float))
    if not np.isfinite(r1).all() or not np.isfinite(r3).all() or np.any(r1 <= 0) or np.any(r3 <= 0):
        raise ValueError("Reference unit rents must be finite and positive")
    a, s60, s75 = 30*r1, 30*r3, 37.5*r3
    return dict(rent_m2_class1=r1, rent_m2_class3=r3, unit_price_discount=1-r3/r1,
                rent_a=a, rent_s60=s60, rent_s75=s75,
                savings_s60=a-s60, savings_s75=a-s75,
                relative_savings_s60=(a-s60)/a, relative_savings_s75=(a-s75)/a,
                unit_price_component=30*(r3-r1), additional_area_component=7.5*r3,
                net_s75_cost_difference=s75-a, break_even_area_m2=60*r1/r3,
                s75_break_even_discount=np.full(r1.shape, .2),
                s60_break_even_discount=np.full(r1.shape, 0.),
                unit_advantage_offset_fraction=np.divide(7.5*r3, 30*(r1-r3), out=np.full(r1.shape,np.nan), where=r1>r3))


def minimum_discount(area, occupants=2, alone_area=30):
    if not np.isfinite(area) or area <= 0 or occupants <= 0 or alone_area <= 0:
        raise ValueError("Invalid area or occupancy")
    # Strictly cheaper requires a discount strictly greater than this boundary.
    return 1-occupants*alone_area/area


def paired_bounds_vector(x_alone, x_shared, p, q, eps):
    """Paired conservative CDF envelopes, not a claim of sharp bounds."""
    a, s = np.broadcast_arrays(np.asarray(x_alone), np.asarray(x_shared))
    low, high = np.minimum(a,s), np.maximum(a,s)
    def envelopes(x):
        left=np.max(np.where(q[None,:]+eps<x[:,None],p[None,:],0),axis=1)
        right=np.min(np.where(q[None,:]-eps>=x[:,None],p[None,:],1),axis=1)
        return left,right
    lh, uh = envelopes(high)
    ll, ul = envelopes(low)
    lo, hi = np.maximum(0,lh-ul), np.minimum(1,uh-ll)
    equal=a==s
    lo[equal], hi[equal]=0.,0.
    reversed_cost=s>a
    return np.where(reversed_cost,-hi,lo), np.where(reversed_cost,-lo,hi)


def add_controlled_sharing(root, cfg, baseline, common, cities, knots):
    from .analysis import evaluate, save_table, validate_results
    extension=yaml.safe_load((root/"config/controlled_sharing.yaml").read_text(encoding="utf-8"))
    h=HousingScenario(**extension["S60"])
    expected={"A":(1,30,1,0),"S":(3,75,2,0)}
    for sid,design in expected.items():
        spec=cfg["scenarios"][sid]
        if tuple(spec[k] for k in ["size_class","area_m2","occupants","extras_per_person"]) != design:
            raise ValueError("Fixed sharing decomposition requires the preserved A/S75 design")
    if (h.size_class,h.area_m2,h.occupants,h.extras_per_person)!=(3,60,2,0):
        raise ValueError("Controlled S60 design must remain class 3, 60 m², two occupants, no extras")
    baseline_path=root/"data/processed/accessibility.parquet"
    baseline_digest=hashlib.sha256(baseline_path.read_bytes()).hexdigest()
    (root/"audit/baseline_preservation.json").write_text(json.dumps({"baseline_parquet_sha256":baseline_digest,"baseline_rows":len(baseline)},indent=2),encoding="utf-8")
    if h.area_m2/h.occupants != cfg["scenarios"]["A"]["area_m2"]:
        raise ValueError("S60 must preserve the baseline area per person")
    tables=[]
    for locations in [common,cities]:
        one=locations[locations.size_class==1].copy()
        three=locations[locations.size_class==3][["geo_level","geo_id","rent_m2"]]
        merged=one.merge(three,on=["geo_level","geo_id"],validate="one_to_one",suffixes=("_1","_3"))
        fields=[c for c in ["snapshot","geo_level","geo_id","geo_name","municipality_name","common_geo_n","source_id"] if c in merged]
        d=merged[fields].copy()
        for col, values in decomposition(merged.rent_m2_1.to_numpy(),merged.rent_m2_3.to_numpy()).items():d[col]=values
        tables.append(d)
    costs=pd.concat(tables,ignore_index=True)
    costs.to_parquet(root/"data/processed/sharing_decomposition.parquet",index=False)
    costs.to_csv(root/"results/tables/table05_sharing_all_units.csv",index=False)
    city_costs=costs[costs.geo_level=="city_summary"].copy()
    order=city_costs.sort_values("rent_a",ascending=False).geo_id.tolist()
    city_costs=city_costs.set_index("geo_id").loc[order].reset_index()
    save_table(root,"table05_sharing_decomposition",city_costs)
    city_costs.to_csv(root/"results/plot_data/fig03_discounts_costs.csv",index=False)

    s60=baseline[baseline.scenario_id=="S"].copy()
    s60["scenario_id"],s60["area_m2"],s60["cost_spec_id"]="S60",h.area_m2,"controlled_equal_area"
    s60["base_rent_per_person"]=s60.rent_m2*h.area_m2/h.occupants
    s60["housing_cost"]=s60.base_rent_per_person+h.extras_per_person
    s60["required_net"]=s60.housing_cost/s60.tau
    for gid,g in knots.groupby("earnings_group",sort=False):
        mask=s60.earnings_group==gid
        lo,hi,point=evaluate(s60.loc[mask,"required_net"].to_numpy(),g.p.to_numpy(),g.net_benchmark_czk.to_numpy(),cfg["rounding_eps_czk"])
        s60.loc[mask,"access_lo"],s60.loc[mask,"access_hi"],s60.loc[mask,"access_interp"]=lo,hi,point
    s60["interp_supported"]=s60.access_interp.notna()
    combined=pd.concat([baseline,s60],ignore_index=True)
    # Original rows and their schema remain unchanged; S is displayed as S75 only.
    validate_results(root,combined,pd.read_csv(root/"results/plot_data/fig03.csv"),pd.read_csv(root/"results/tables/table04_sensitivity.csv"))
    combined.to_parquet(root/"data/processed/accessibility.parquet",index=False)
    a=baseline[baseline.scenario_id=="A"]
    keys=["snapshot","geo_level","geo_id","earnings_group","tau"]
    keep=keys+["housing_cost","required_net","access_lo","access_hi","access_interp"]
    pairs=combined[combined.scenario_id.isin(["S","S60"])].merge(a[keep],on=keys,validate="many_to_one",suffixes=("","_a"))
    pairs["arrangement"]=pairs.scenario_id.replace({"S":"S75"})
    for gid,g in knots.groupby("earnings_group",sort=False):
        mask=pairs.earnings_group==gid
        lo,hi=paired_bounds_vector(pairs.loc[mask,"required_net_a"].to_numpy(),pairs.loc[mask,"required_net"].to_numpy(),g.p.to_numpy(),g.net_benchmark_czk.to_numpy(),cfg["rounding_eps_czk"])
        pairs.loc[mask,"gain_lo"],pairs.loc[mask,"gain_hi"]=lo,hi
    pairs["gain_interp"]=pairs.access_interp-pairs.access_interp_a
    pairs["monthly_savings"]=pairs.housing_cost_a-pairs.housing_cost
    pairs["relative_savings"]=pairs.monthly_savings/pairs.housing_cost_a
    pairs["minimum_unit_price_discount"]=1-pairs.occupants*cfg["scenarios"]["A"]["area_m2"]/pairs.area_m2
    pairs=pairs.merge(costs[["geo_level","geo_id","rent_m2_class1","rent_m2_class3","unit_price_discount","break_even_area_m2"]],on=["geo_level","geo_id"],validate="many_to_one")
    pairs.to_parquet(root/"data/processed/sharing_accessibility.parquet",index=False)
    pairs.to_csv(root/"results/tables/table06_sharing_accessibility_all_units.csv",index=False)
    city_pairs=pairs[(pairs.geo_level=="city_summary")&(pairs.earnings_group==cfg["primary_group"])].copy()
    city_pairs.to_csv(root/"results/plot_data/fig03_sharing_gains.csv",index=False)
    city_pairs[city_pairs.tau.isin([.3,.4])].to_csv(root/"results/tables/table06_city_sharing_accessibility.csv",index=False)
    summary_path=root/"results/summary.json"
    summary=json.loads(summary_path.read_text(encoding="utf-8"))
    summary["baseline_result_rows"]=len(baseline)
    summary["national_result_rows"]=len(combined)
    summary["controlled_sharing_rows"]=len(s60)
    summary["sharing_comparison_rows"]=len(pairs)
    summary["sharing_costs"]=json.loads(city_costs.to_json(orient="records",force_ascii=False))
    summary["sharing_anchors"]=json.loads(city_pairs[city_pairs.tau.isin([.3,.4])].to_json(orient="records",force_ascii=False))
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    inventory=root/"audit/data_inventory.md"
    inventory.write_text(inventory.read_text(encoding="utf-8")+f"\n## Controlled sharing revision\n\nOriginal baseline: {len(baseline):,} rows, preserved unchanged. Added S60: {len(s60):,} rows; canonical total: {len(combined):,}. Paired S60/S75 comparisons: {len(pairs):,}; rent-side decomposition: {len(costs):,} source units and city summaries. Original S identifier means S75; S60 has cost_spec_id=controlled_equal_area.\n",encoding="utf-8")
    print(f"Added S60: {len(s60):,} canonical rows; {len(pairs):,} paired comparisons")
