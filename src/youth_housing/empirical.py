"""Final, scope-limited empirical exports; never invokes manuscript rendering."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from decimal import Decimal

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from PIL import Image

from .accessibility import access_bounds, access_interp, sharing_gain_bounds
from .figures import exact_curve, MM, COLORS, MARKERS

GRID = [-500, -250, -100, 0, 100, 250, 500]
SID_COST = {"A": "rent_a", "S60": "rent_s60", "S75": "rent_s75"}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def records(df):
    # Python's JSON encoder retains binary64 precision; missing support is null.
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_cost(cost, tau, p, q, eps):
    x = float(cost / tau)
    lo, hi = access_bounds(x, p, q, eps)
    point = access_interp(x, p, q)
    return dict(housing_cost=float(cost), required_net=x, access_lo=lo, access_hi=hi,
                access_interp=point, interp_supported=bool(np.isfinite(point)))


def savings_summary(costs):
    s = costs.savings_s75
    ratio = costs.unit_advantage_offset_fraction
    return dict(city_count=len(costs), s60_min=float(costs.savings_s60.min()),
                s60_max=float(costs.savings_s60.max()), s75_min=float(s.min()), s75_max=float(s.max()),
                s75_expenditure_increases=int((s < 0).sum()), s75_expenditure_decreases=int((s > 0).sum()),
                s75_equal_expenditure=int((s == 0).sum()), maximum_s75_expenditure_increase=float(max(0, -s.min())),
                s75_absolute_difference_thresholds=[dict(threshold_czk=n, count=int((s.abs() <= n).sum()),
                    proportion=float((s.abs() <= n).mean())) for n in [100, 200, 300, 500, 1000]],
                absorbed_fraction=dict(zip(["min", "p25", "median", "p75", "max"],
                    [float(v) for v in ratio.quantile([0, .25, .5, .75, 1])])),
                absorbed_fraction_valid_count=int(ratio.notna().sum()),
                absorbed_fraction_undefined_cities=costs.loc[ratio.isna(), "geo_name"].tolist())


def perturbations(costs, p, q, eps):
    rows = []
    for c in costs.itertuples():
        for sid in ["S60", "S75"]:
            for mode in ["common", "A_only", "shared_only"]:
                for delta in GRID:
                    ca = c.rent_a + (delta if mode != "shared_only" else 0)
                    cs = getattr(c, SID_COST[sid]) + (delta if mode != "A_only" else 0)
                    a, s = evaluate_cost(ca, .4, p, q, eps), evaluate_cost(cs, .4, p, q, eps)
                    lo, hi = sharing_gain_bounds(a["required_net"], s["required_net"], p, q, eps)
                    rows.append(dict(city=c.geo_name, arrangement=sid, mode=mode, delta_czk=delta, tau=.4,
                        **{"a_" + k: v for k, v in a.items()}, **{"shared_" + k: v for k, v in s.items()},
                        gain_lo=lo, gain_hi=hi, gain_interp=s["access_interp"] - a["access_interp"]))
    return pd.DataFrame(rows)


def distances(costs, p, q, eps):
    rows = []
    for c in costs.itertuples():
        for sid, col in SID_COST.items():
            cost = getattr(c, col)
            x = cost / .4
            nearest = int(np.argmin(abs(q - x)))
            below = np.flatnonzero(q <= x)
            above = np.flatnonzero(q >= x)
            adjacent = set(([int(below[-1])] if len(below) else []) + ([int(above[0])] if len(above) else []))
            for i, (prob, knot) in enumerate(zip(p, q)):
                rows.append(dict(city=c.geo_name, arrangement=sid, tau=.4, housing_cost=cost,
                    required_net=x, p=prob, net_quantile=knot, net_distance=knot-x,
                    equivalent_cost_distance=.4*knot-cost, nearest=(i == nearest), adjacent=(i in adjacent),
                    lower_tolerance_cost_distance=.4*(knot-eps)-cost,
                    upper_tolerance_cost_distance=.4*(knot+eps)-cost))
    return pd.DataFrame(rows)


def spatial_comparison(common, costs):
    rows = []
    for c in costs.itertuples():
        sample = common[common.municipality_name == c.geo_name]
        wide = sample.pivot(index=["geo_level", "geo_id"], columns="size_class", values="rent_m2")
        if not (wide.index.get_level_values("geo_level") == "cadastral").all():
            raise ValueError("Capital support must consist of cadastral territories")
        d = 1 - wide[3] / wide[1]
        within = float(d.median())
        rows.append(dict(city=c.geo_name, cadastral_count=len(d), ratio_of_spatial_medians_discount=c.unit_price_discount,
            median_within_cadastral_discount=within, difference_pp=100*(within-c.unit_price_discount),
            cadastral_discount_above_20_count=int((d > .2).sum()),
            cadastral_discount_above_20_share=float((d > .2).mean())))
    return pd.DataFrame(rows)


def brno_transitions(costs, p, q, eps):
    c = costs[costs.geo_name == "Brno"].iloc[0]
    rows = []
    for mode in ["common", "A_only", "shared_only"]:
        candidates = set()
        for base, changes in [(c.rent_a, mode != "shared_only"), (c.rent_s60, mode != "A_only")]:
            if changes:
                for knot in q:
                    for sign in [-1,1]:
                        candidates.add(Decimal('.4')*(Decimal(str(knot))+sign*Decimal(str(eps)))-Decimal(str(base)))
        for delta in sorted(candidates):
            if not -500 <= delta <= 500:
                continue
            values = []
            for offset in [Decimal('-0.0000001'), Decimal(0), Decimal('0.0000001')]:
                v = delta + offset
                a = Decimal(str(c.rent_a)) + (v if mode != "shared_only" else 0)
                s = Decimal(str(c.rent_s60)) + (v if mode != "A_only" else 0)
                # Decimal cost comparisons resolve equality without division/cancellation noise.
                la = max([0.] + [float(prob) for prob,knot in zip(p,q)
                    if Decimal('.4')*(Decimal(str(knot))+Decimal(str(eps))) < a])
                us = min([1.] + [float(prob) for prob,knot in zip(p,q)
                    if Decimal('.4')*(Decimal(str(knot))-Decimal(str(eps))) >= s])
                values.append(max(0.,la-us))
            if values[0] != values[2]:
                rows.append(dict(city="Brno", arrangement="S60", mode=mode, delta_czk=float(delta),
                    gain_lo_below=values[0], gain_lo_at=values[1], gain_lo_above=values[2]))
    return pd.DataFrame(rows)


def formatted_table(folder, stem, raw, columns, rows, caption, label, note):
    raw.to_csv(folder / (stem + ".csv"), index=False, float_format="%.17g")
    text = "\n".join([
        r"\begin{table}[htbp]", r"\centering", r"\begin{threeparttable}",
        r"\caption{" + caption + "}", r"\label{" + label + "}", r"\small",
        r"\sisetup{mode=text,group-separator={,},group-minimum-digits=4}",
        r"\setlength{\tabcolsep}{8pt}", r"\begin{tabular}{@{}" + columns + "@{}}",
        r"\toprule", *rows, r"\bottomrule", r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]", r"\footnotesize", r"\item \textit{Notes:} " + note,
        r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}", ""])
    (folder / (stem + ".tex")).write_text(text, encoding="utf-8")


def presentation_tables(folder, earnings, costs, selected, focus_cities):
    labels = {"wage_20_29":"Wage 20--29 (primary)","salary_20_29":"Salary 20--29",
              "wage_30_39":"Wage 30--39","wage_all":"Wage all ages"}
    e = earnings[["earnings_group","p","gross_czk","net_benchmark_czk"]].copy()
    rows = [r"Earnings group & {P10} & {P25} & {P50} & {P75} & {P90} \\", r"\midrule"]
    for group, label in labels.items():
        values = earnings[earnings.earnings_group == group].sort_values("p").net_benchmark_czk
        rows.append(label + " & " + " & ".join(f"{v:.0f}" for v in values) + r" \\")
    formatted_table(folder,"table01_earnings",e,"l*{5}{S[table-format=5.0]}",rows,
        "Modelled monthly net earnings by quantile (CZK).","tab:earnings",
        r"National ISPV full-year 2025 earnings \cite{ispv}, transformed with the fixed payroll profile. Net earnings are rounded to whole CZK. The primary group is wage-sector employees aged 20--29.")

    cols = ["geo_name","unit_price_discount","savings_s60","savings_s75","additional_area_component","unit_advantage_offset_fraction","break_even_area_m2"]
    cd = costs[cols].rename(columns={"geo_name":"city"}).copy()
    rows = [r"City & {\shortstack{Unit-price\\discount (\%)}} & {\shortstack{S60 saving\\(CZK)}} & {\shortstack{S75 saving\\(CZK)}} & {\shortstack{Savings\\absorbed (\%)}} & {\shortstack{Break-even\\area (m$^2$)}} \\",r"\midrule"]
    for c in cd.itertuples():
        ratio = f"{100*c.unit_advantage_offset_fraction:.1f}" if pd.notna(c.unit_advantage_offset_fraction) else r"{--}"
        rows.append(f"{c.city} & {100*c.unit_price_discount:.1f} & {c.savings_s60:.0f} & {c.savings_s75:.0f} & {ratio} & {c.break_even_area_m2:.1f}" + r" \\")
    formatted_table(folder,"table02_sharing",cd,
        "lS[table-format=2.1]S[table-format=4.0]S[table-format=-3.0]S[table-format=3.1]S[table-format=2.1]",rows,
        "Sharing economics across the 13 regional capitals.","tab:sharing",
        r"Reference rents: \cite{mf_2025}. Positive savings reduce monthly expenditure per person relative to A. Savings absorbed is additional S75 area cost divided by S60 savings; -- denotes a nonpositive denominator (none here). Break-even is total shared area for two payers at the class-3 price.")

    specs = ["A","A + 3500 CZK extras","A 40 m2","S60","S75"]
    spec_labels = ["A: baseline",r"A: +\num{3500} CZK extras",r"A: 40 m$^2$","S60: baseline","S75: baseline"]
    rows = ["Housing specification & " + " & ".join("{"+city+"}" for city in focus_cities) + r" \\",
            r"\midrule", r"\multicolumn{4}{l}{\textit{Panel A. Required monthly net earnings (CZK)}} \\",r"\addlinespace[3pt]"]
    for spec,label in zip(specs,spec_labels):
        values = [selected[(selected.city==city)&(selected.specification==spec)].iloc[0].required_net for city in focus_cities]
        rows.append(label + " & " + " & ".join(f"{v:.1f}" for v in values) + r" \\")
    rows += [r"\addlinespace[6pt]",r"\multicolumn{4}{l}{\textit{Panel B. Financial accessibility bounds (\%)}} \\",r"\addlinespace[3pt]"]
    for spec,label in zip(specs,spec_labels):
        values = [selected[(selected.city==city)&(selected.specification==spec)].iloc[0] for city in focus_cities]
        cells = [r"\multicolumn{1}{c}{[\num{"+f"{100*v.access_lo:.0f}"+r"}, \num{"+f"{100*v.access_hi:.0f}"+r"}]}" for v in values]
        rows.append(label + " & " + " & ".join(cells) + r" \\")
    formatted_table(folder,"table03_sensitivities",selected,"l*{3}{S[table-format=5.1]}",rows,
        r"Selected housing-cost sensitivities at the 40\% criterion.","tab:sensitivities",
        r"Sources: \cite{mf_2025,ispv}. Primary earnings benchmark; 1 CZK tolerance. Extras are monthly per person. Area sensitivity holds category unit prices fixed. Panel A is rounded to 0.1 CZK; Panel B reports identification bounds, not confidence intervals.")


def gain_axis_limits(pairs):
    endpoints = pairs[["gain_lo","gain_hi"]].to_numpy(dtype=float).ravel()*100
    finite = endpoints[np.isfinite(endpoints)]
    low, high = min(0.,finite.min()), max(0.,finite.max())
    pad = max(2., .06*(high-low))
    return low-pad, high+pad


def export_figure(root, fig, stem, plot_data):
    folder = root / "results/main/figures"
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in fig.findobj():
        if isinstance(artist, plt.Text) and artist.get_visible() and artist.get_text():
            box = artist.get_window_extent(renderer)
            if box.width and box.height:
                assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= fig.bbox.width+1 and box.y1 <= fig.bbox.height+1, (stem, artist.get_text())
    for ext in ["pdf", "png"]:
        fig.savefig(folder / f"{stem}.{ext}", dpi=300,
                    metadata={"CreationDate": None, "ModDate": None} if ext == "pdf" else None)
    with Image.open(folder / f"{stem}.png") as im:
        im.convert("L").save(root / f"audit/empirical/{stem}_grayscale.png")
    plot_data.to_csv(root / f"results/plot_data/final/{stem}.csv", index=False, float_format="%.17g")
    plt.close(fig)


def figures(root, cfg, costs, geography, anchors, p, q, eps):
    with plt.rc_context(fname=root / "config/publication.mplstyle"):
        fig, ax = plt.subplots(figsize=(170*MM, 112*MM))
        fig.subplots_adjust(left=.245, right=.98, bottom=.15, top=.88)
        for i, row in enumerate(geography.itertuples()):
            ax.plot([row.required_q25, row.required_q75], [i, i], color=COLORS["A"], lw=2.8, alpha=.55)
            ax.plot(row.required_median, i, "o", color=COLORS["A"], ms=4)
        ax.set(yticks=range(13), yticklabels=geography.city, xlabel="Required monthly net earnings (CZK)")
        ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        low, high = ax.get_xlim()
        ax.set_xticks([x for x in [10000,15000,20000,25000,30000,35000] if low <= x <= high])
        for prob, knot in zip(p[:3], q[:3]):
            if low <= knot <= high:
                ax.axvline(knot, color=".4", ls="--", lw=.6)
                ax.text(knot, 1.035, f"P{prob*100:g}", ha="center", transform=ax.get_xaxis_transform())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:,.0f}"))
        export_figure(root, fig, "figure01_geography", geography)

        fig, axes = plt.subplots(1, 3, figsize=(170*MM, 92*MM), sharex=True, sharey=True)
        fig.subplots_adjust(left=.095, right=.985, bottom=.30, top=.78, wspace=.12)
        curves = []
        for ax, city in zip(axes, cfg["focus_cities"]):
            cost = costs.set_index("geo_name").loc[city, "rent_a"]
            g = exact_curve(cost, p, q, eps); g["city"] = city; curves.append(g)
            ax.fill_between(g.tau*100, g.access_lo*100, g.access_hi*100, step="post", color=COLORS["A"], alpha=.16)
            for col in ["access_lo", "access_hi"]:
                ax.step(g.tau*100, g[col]*100, where="post", color=COLORS["A"], lw=.9)
            ax.plot(g.tau*100, g.access_interp*100, color=".15", ls=":", lw=1.2)
            for t in [30, 40]:
                ax.axvline(t, color=".55", ls="--", lw=.6)
                ax.text(t, 1.035, f"{t}%", transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5)
            ax.set(xlim=(20,60), ylim=(0,100), xticks=[20,30,40,50,60], yticks=[0,25,50,75,100])
            ax.set_title(city, pad=23)
        axes[0].set_ylabel("Financial accessibility (%)")
        fig.supxlabel("Maximum rent share (%)", y=.17, fontsize=8.5)
        fig.legend(handles=[Patch(facecolor=".6", alpha=.25, label="Identification bounds"),
                   Line2D([], [], color=".15", ls=":", label="Interpolated estimate")],
                   loc="lower center", bbox_to_anchor=(.5,.015), ncol=2)
        export_figure(root, fig, "figure02_accessibility", pd.concat(curves, ignore_index=True))

        fig, axes = plt.subplots(1, 2, figsize=(170*MM, 126*MM), sharey=True)
        fig.subplots_adjust(left=.245, right=.98, bottom=.25, top=.88, wspace=.16)
        order = costs.geo_name.tolist()
        pairs = anchors[(anchors.tau == .4) & anchors.arrangement.isin(["S60", "S75"])].copy()
        for i, row in enumerate(costs.itertuples()):
            axes[0].plot([row.savings_s60, row.savings_s75], [i,i], color=".65", lw=1.1)
            for sid, col, offset in [("S60","savings_s60",-.14),("S75","savings_s75",.14)]:
                axes[0].plot(getattr(row,col), i, MARKERS[sid], color=COLORS[sid], ms=4)
                g = pairs[(pairs.city == row.geo_name) & (pairs.arrangement == sid)].iloc[0]
                axes[1].plot([g.gain_lo*100,g.gain_hi*100], [i+offset]*2, color=COLORS[sid], lw=1.2,
                             marker="|", ms=6, ls="-" if sid == "S60" else "--")
                if pd.notna(g.gain_interp):
                    axes[1].plot(g.gain_interp*100, i+offset, MARKERS[sid], ms=3.5, color=COLORS[sid])
        axes[0].set(yticks=range(13), yticklabels=order, xlabel="Monthly savings (CZK)", xlim=(-550,3100), xticks=[0,1000,2000,3000])
        axes[0].invert_yaxis()
        limits = gain_axis_limits(pairs)
        axes[1].set(xlabel="Accessibility gain (pp)", xlim=limits)
        axes[1].set_xticks(np.arange(np.ceil(limits[0]/10)*10,np.floor(limits[1]/10)*10+1,10))
        assert (pairs.gain_lo*100 > limits[0]).all() and (pairs.gain_hi*100 < limits[1]).all()
        for ax, title in zip(axes, ["A  Savings", "B  Paired gains at 40%"]):
            ax.set_title(title, loc="left", pad=10, fontsize=8.5)
            ax.axvline(0, color=".2", lw=.9); ax.grid(axis="y", visible=False)
        fig.legend(handles=[Line2D([],[],color=COLORS[s],marker=MARKERS[s],ls="none",label=s) for s in ["S60","S75"]],
                   ncol=2, loc="lower center", bbox_to_anchor=(.58,.025))
        fig.text(.59,.105,"Panel B markers: interpolated gains\n(only when both thresholds are supported)",
                 ha="center",va="center",fontsize=7)
        export_figure(root, fig, "figure03_sharing", pairs.merge(costs, left_on="city", right_on="geo_name", validate="many_to_one"))


def build(root):
    base = root / "results"
    for name in ["main/figures", "main/tables", "supplementary/tables", "plot_data/final"]:
        (base/name).mkdir(parents=True, exist_ok=True)
    audit = root / "audit/empirical"; audit.mkdir(parents=True, exist_ok=True)
    preserved = audit / "preserved_files.json"
    if not preserved.exists():
        paths = [p for folder in ["report", "results/figures", "results/tables", "results/plot_data", "data/processed"]
                 for p in (root/folder).rglob("*") if p.is_file() and "final" not in p.parts]
        paths += [root/"output/pdf/research_note.pdf", root/"results/summary.json"]
        write_json(preserved, {p.relative_to(root).as_posix():sha(p) for p in sorted(paths)})
    cfg = yaml.safe_load((root/"config/study.yaml").read_text(encoding="utf-8"))
    eps = cfg["rounding_eps_czk"]
    earnings = pd.read_parquet(root/"data/processed/earnings_quantiles.parquet")
    primary = earnings[earnings.earnings_group == cfg["primary_group"]].sort_values("p")
    p, q = primary.p.to_numpy(), primary.net_benchmark_czk.to_numpy()
    costs = pd.read_csv(root/"results/tables/table05_sharing_decomposition.csv",float_precision="round_trip").sort_values("rent_a", ascending=False).reset_index(drop=True)
    common = pd.read_parquet(root/"data/processed/common_support_rents.parquet")
    geography = []
    for city in costs.geo_name:
        values = common[(common.municipality_name == city) & (common.size_class == 1)].rent_m2 * 30 / .4
        a,b,c = values.quantile([.25,.5,.75])
        geography.append(dict(city=city, required_q25=a, required_median=b, required_q75=c, common_geo_n=len(values)))
    geography = pd.DataFrame(geography)
    anchors = []
    for c in costs.itertuples():
        for tau in [.3,.4]:
            a = evaluate_cost(c.rent_a,tau,p,q,eps)
            for sid,col in SID_COST.items():
                v = evaluate_cost(getattr(c,col),tau,p,q,eps)
                lo,hi = sharing_gain_bounds(a["required_net"],v["required_net"],p,q,eps)
                anchors.append(dict(city=c.geo_name,arrangement=sid,tau=tau,**v,gain_lo=lo,gain_hi=hi,
                                    gain_interp=v["access_interp"]-a["access_interp"]))
    anchors = pd.DataFrame(anchors)
    pert = perturbations(costs,p,q,eps)
    dist = distances(costs,p,q,eps)
    spatial = spatial_comparison(common,costs)
    transitions = brno_transitions(costs,p,q,eps)
    selected = []
    for city in cfg["focus_cities"]:
        row = costs[costs.geo_name == city].iloc[0]
        for spec,cost in [("A",row.rent_a),("A + 3500 CZK extras",row.rent_a+3500),
                          ("A 40 m2",row.rent_a*40/30),("S60",row.rent_s60),("S75",row.rent_s75)]:
            selected.append(dict(city=city,specification=spec,tau=.4,**evaluate_cost(cost,.4,p,q,eps)))
    selected = pd.DataFrame(selected)
    diagnostics = dict(city_anchors=anchors,cost_perturbations=pert,threshold_quantile_distances=dist,
        spatial_discount_comparison=spatial,brno_s60_lower_bound_transitions=transitions)
    for name,df in diagnostics.items():
        df.to_csv(base/f"supplementary/tables/{name}.csv",index=False,float_format="%.17g")
    table_dir = base/"main/tables"
    presentation_tables(table_dir,earnings,costs,selected,cfg["focus_cities"])
    summary = savings_summary(costs)
    payload = dict(schema_version="1.0.0", empirical_release="final-2026-12-04", primary_group=cfg["primary_group"],
        monetary_unit="CZK per person per month", probability_unit="fraction", rounding_eps_czk=eps,
        earnings_quantiles=records(earnings),sharing_economics=records(costs),sharing_summary=summary,
        selected_cost_sensitivities=records(selected),geographical_requirements=records(geography),
        **{k:records(v) for k,v in diagnostics.items()})
    write_json(base/"numerical_results.json",payload)
    figures(root,cfg,costs,geography,anchors,p,q,eps)
    write_summary(root,summary,transitions,spatial,dist,pert,cfg)
    check_preserved(root)
    print("Built exactly three primary figures and three formatted tables; preserved all previous outputs.")


def check_preserved(root):
    old = json.loads((root/"audit/empirical/preserved_files.json").read_text(encoding="utf-8"))
    changed = [name for name,value in old.items() if not (root/name).exists() or sha(root/name) != value]
    if changed:
        raise RuntimeError("Preserved files changed: " + ", ".join(changed))
    return len(old)


def write_summary(root,s,transitions,spatial,dist,pert,cfg):
    lines = ["# Verified numerical results", "", "All amounts are monthly CZK per person. JSON and CSV retain computational precision. This is a numerical reference for manuscript preparation.", "",
        "## Sharing economics", "", f"Across {s['city_count']} capitals, S60 savings range from {s['s60_min']:,.2f} to {s['s60_max']:,.2f} CZK. S75 reduces expenditure in {s['s75_expenditure_decreases']} cities and increases it in {s['s75_expenditure_increases']}; signed savings range from {s['s75_min']:,.2f} to {s['s75_max']:,.2f} CZK. The maximum increase is {s['maximum_s75_expenditure_increase']:,.2f} CZK.", "",
        "Absolute S75 differences no greater than:", ""]
    lines += [f"- {r['threshold_czk']:,} CZK: {r['count']}/13 cities ({r['proportion']:.2%})." for r in s['s75_absolute_difference_thresholds']]
    lines += ["", "Fraction of S60 savings absorbed by additional S75 area: " + "; ".join(f"{k} {v:.2%}" for k,v in s['absorbed_fraction'].items()) + ". All 13 denominators are positive.", "",
        "## Threshold proximity and perturbations", "", "Signed distances are quantile minus required earnings; positive values mean costs can rise before that quantile is reached. The equivalent monthly cost distance multiplies by 0.4. The complete file reports every primary quantile and identifies nearest and adjacent knots.", ""]
    nearest = dist[dist.nearest & dist.city.isin(cfg['focus_cities'])]
    lines += [f"- {r.city} {r.arrangement}: nearest P{100*r.p:g}; net distance {r.net_distance:+,.3f} CZK; cost distance {r.equivalent_cost_distance:+,.3f} CZK." for r in nearest.itertuples()]
    lines += ["", "Brno S60 lower-bound transitions within the requested +/-500 CZK perturbation range (including the 1 CZK earnings tolerance):", ""]
    lines += [f"- {r.mode}: delta {r.delta_czk:+.6f} CZK; lower bound immediately below {100*r.gain_lo_below:.1f} pp, at {100*r.gain_lo_at:.1f} pp, immediately above {100*r.gain_lo_above:.1f} pp." for r in transitions.itertuples()]
    lines += ["", "Exact boundary equality is resolved with decimal cost-space comparisons to avoid binary division/cancellation noise; the strict/inclusive inequalities are defined in methods.md. Perturbations are deterministic cost changes, not confidence intervals, rent uncertainty estimates or future-cost probabilities. Complete exports cover both sharing arrangements, all 13 cities, seven deltas, and common/A-only/shared-only changes.", "", "Selected-city gain bounds (pp) across the complete requested grid:", ""]
    for (city,sid,mode),g in pert[pert.city.isin(cfg['focus_cities'])].groupby(['city','arrangement','mode'],sort=False):
        lines.append(f"- {city} {sid}, {mode}: " + "; ".join(f"{r.delta_czk:+g}: [{100*r.gain_lo:g}, {100*r.gain_hi:g}]" for r in g.itertuples()) + ".")
    lines += ["", "## Spatial aggregation", "", "Unweighted, common-support cadastral comparisons; difference is median within-cadastral discount minus the ratio-of-spatial-medians discount, in percentage points. The primary city estimand is retained.", ""]
    lines += [f"- {r.city}: spatial-median ratio {100*r.ratio_of_spatial_medians_discount:.3f}%; median cadastral discount {100*r.median_within_cadastral_discount:.3f}%; difference {r.difference_pp:+.3f} pp; {r.cadastral_discount_above_20_count}/{r.cadastral_count} territories exceed 20%." for r in spatial.itertuples()]
    lines += ["", "## Output map and constraints", "", "F1-F3: results/main/figures; T1-T3: results/main/tables. Plot rows: results/plot_data/final. Other diagnostics: results/supplementary/tables (CSV only). Complete numerical interface: results/numerical_results.json. Exact definitions and figure captions: results/main/methods.md.", "", "Accessibility concerns a national employee earnings benchmark, not local youth populations, observed tenancies or housing availability. Interpolation is conditional and unsupported outside the five quantiles; null denotes unsupported estimates. Spatial IQRs are descriptive; identification intervals are not confidence intervals. Small signed S75 differences should be interpreted by their monetary magnitude. No new supplementary figures or manuscript edits were made.", ""]
    (root/"results/result_summary.md").write_text("\n".join(lines),encoding="utf-8")


def frozen_files(root):
    paths = [p for folder in ["results/main","results/supplementary/tables","results/plot_data/final","audit/empirical"]
             for p in (root/folder).rglob("*") if p.is_file()]
    paths += [root/p for p in ["results/numerical_results.json","results/result_summary.md","src/youth_housing/empirical.py","tests/test_empirical.py","table_style.md"]]
    return sorted(paths)


def freeze(root):
    target = root/"release/empirical-final-corrected/manifest.json"
    if target.exists():
        raise RuntimeError("Empirical release is frozen; refusing to overwrite the manifest")
    check_preserved(root)
    checks = json.loads((root/"audit/empirical/checks.json").read_text(encoding="utf-8"))
    if checks["full_test_suite_exit_code"] != 0 or not checks["offline_rerun_identical"]:
        raise RuntimeError("The complete test suite and deterministic offline rerun must pass before freezing")
    prior = json.loads((root/"release/v1.0.1/manifest.json").read_text(encoding="utf-8"))["sha256"]
    for name,value in prior.items():
        if sha(root/name) != value:
            raise RuntimeError("Preserved release changed: " + name)
    files = frozen_files(root)
    target.parent.mkdir(parents=True,exist_ok=True)
    write_json(target,dict(status="frozen",date="2026-12-04",empirical_release="final-2026-12-04-corrected",
                           prior_release_sha256=prior,
                           sha256={p.relative_to(root).as_posix():sha(p) for p in files}))
    with zipfile.ZipFile(root/"output/final_empirical_outputs.zip","w",zipfile.ZIP_DEFLATED) as z:
        for path in files + [target]:
            info = zipfile.ZipInfo(path.relative_to(root).as_posix(),(2026,12,4,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info,path.read_bytes())
    print(f"Frozen {len(files)} empirical output, source, test and audit files")


def verify(root):
    manifest = json.loads((root/"release/empirical-final-corrected/manifest.json").read_text(encoding="utf-8"))
    for name,value in manifest["sha256"].items():
        assert sha(root/name) == value, name
    for name,value in manifest["prior_release_sha256"].items():
        assert sha(root/name) == value, name
    count = check_preserved(root)
    print(f"Verified {len(manifest['sha256'])} frozen empirical files and {count} preserved files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.verify:
        verify(root)
    elif args.freeze:
        freeze(root)
    else:
        build(root)


if __name__ == "__main__":
    main()
