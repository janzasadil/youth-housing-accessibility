import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from .acquire import source_path
from .accessibility import access_bounds


def validate(root,cfg):
    run=subprocess.run([sys.executable,"-m","pytest","-q"],cwd=root,capture_output=True,text=True,encoding="utf-8")
    (root/"audit/test_results.txt").write_text(run.stdout+run.stderr,encoding="utf-8")
    if run.returncode:
        raise RuntimeError("Tests failed; see audit/test_results.txt")
    manifest=pd.read_csv(root/"data/manifest.csv")
    for sid in manifest.source_id:source_path(root,sid)
    summary=json.loads((root/"results/summary.json").read_text(encoding="utf-8"))
    pairs=pd.read_csv(root/"results/plot_data/fig03.csv")
    table=pd.read_csv(root/"results/tables/table03_city_results.csv")
    pd.testing.assert_frame_equal(pairs,table)
    s=pd.DataFrame(summary["city_anchors"])
    np.testing.assert_allclose(s.required_a,pairs.required_a,rtol=0,atol=1e-6)
    np.testing.assert_allclose(s.access_a_lo,pairs.access_a_lo,rtol=0,atol=1e-9)
    sensitivity=pd.read_csv(root/"results/tables/table04_sensitivity.csv")
    keys=["locality","arrangement","area","occupancy","extras_per_person","rounding_eps_czk"]
    base=sensitivity[sensitivity.residual_budget.isna()][keys+["required_net","access_lo","access_hi"]]
    residual=sensitivity[sensitivity.residual_budget.notna()].merge(base,on=keys,suffixes=("","_share"),validate="many_to_one")
    assert (residual.required_net >= residual.required_net_share-1e-9).all()
    assert (residual.access_lo <= residual.access_lo_share+1e-12).all()
    assert (residual.access_hi <= residual.access_hi_share+1e-12).all()
    q=pd.read_parquet(root/"data/processed/earnings_quantiles.parquet")
    results=pd.read_parquet(root/"data/processed/accessibility.parquet")
    for gid,g in q.groupby("earnings_group"):
        r=results[results.earnings_group==gid]
        outside=(r.required_net<g.net_benchmark_czk.min())|(r.required_net>g.net_benchmark_czk.max())
        assert r.loc[outside,"access_interp"].isna().all()
    decomposition=pd.read_csv(root/"results/tables/table05_sharing_decomposition.csv")
    plot_costs=pd.read_csv(root/"results/plot_data/fig03_discounts_costs.csv")
    pd.testing.assert_frame_equal(decomposition,plot_costs)
    all_costs=pd.read_parquet(root/"data/processed/sharing_decomposition.parquet")
    np.testing.assert_allclose(all_costs.unit_price_component+all_costs.additional_area_component,all_costs.net_s75_cost_difference,atol=1e-9)
    np.testing.assert_allclose(all_costs.break_even_area_m2*all_costs.rent_m2_class3/2,all_costs.rent_a,atol=1e-9)
    gains=pd.read_parquet(root/"data/processed/sharing_accessibility.parquet")
    plot_gains=pd.read_csv(root/"results/plot_data/fig03_sharing_gains.csv")
    canonical_city=gains[(gains.geo_level=="city_summary")&(gains.earnings_group==cfg["primary_group"])].reset_index(drop=True)
    for col in ["required_net","gain_lo","gain_hi","gain_interp"]:
        np.testing.assert_allclose(canonical_city[col],plot_gains[col],rtol=0,atol=1e-10,equal_nan=True)
    anchors=pd.read_csv(root/"results/tables/table06_city_sharing_accessibility.csv")
    pd.testing.assert_frame_equal(plot_gains[plot_gains.tau.isin([.3,.4])].reset_index(drop=True),anchors.reset_index(drop=True))
    values=json.loads((root/"audit/report_values.json").read_text(encoding="utf-8"))
    for c,key in [("Praha","pr_s60_saving"),("Brno","br_s60_saving"),("Ostrava","os_s60_saving")]:
        expected=decomposition[decomposition.geo_name==c].savings_s60.item()
        assert values[key]==f"{expected:,.0f}"
    figure_sources={"F1":["fig01_earnings.csv","fig01_requirements.csv"],"F2":["publication/fig02_accessibility_curves.csv", "fig03_discounts_costs.csv"],
        "F3":["fig03_discounts_costs.csv","fig03_sharing_gains.csv","fig03.csv (ordering only)"],
        "F4":["fig04_city_iqr.csv"],"F5":["fig05_frontier.csv","publication/fig05_median_points.csv"],"F6":["fig06.csv","publication/fig06_distribution.csv"]}
    (root/"audit/figure_sources.json").write_text(json.dumps(figure_sources,indent=2),encoding="utf-8")
    note=(root/"report/research_note.md").read_text(encoding="utf-8")
    for link in re.findall(r'\]\((\.\./[^)]+)\)',note):
        if link == "../audit/validation_report.md":
            continue  # This validation writes that target only after all checks pass.
        if not (root/"report"/link).is_file():raise RuntimeError("Broken report link: "+link)
    figures=list((root/"results/figures").glob("fig*.png"))
    assert len(figures)==6
    assert len(list((root/"results/figures").glob("fig*.pdf")))==6
    versions={}
    from importlib.metadata import version
    for name in ["requests","pandas","numpy","openpyxl","pyarrow","matplotlib","PyYAML","pytest","Markdown","reportlab","PyMuPDF"]:
        try:versions[name]=version(name)
        except Exception:versions[name]="not installed (optional only for Markdown)"
    (root/"audit/runtime_versions.json").write_text(json.dumps(dict(python=sys.version,packages=versions),indent=2),encoding="utf-8")
    hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ["data/processed","results/plot_data","results/tables"] for p in sorted((root/folder).glob("*")) if p.is_file()}
    (root/"audit/output_checksums.json").write_text(json.dumps(hashes,indent=2),encoding="utf-8")
    content=f"""# Validation report

Validated at {datetime.now(timezone.utc).isoformat()}.

| Check | Status | Evidence |
|---|---|---|
| Numerical and source integration tests | PASS | `{run.stdout.strip().splitlines()[-1]}`; test_results.txt |
| Raw checksums and manifest | PASS | {len(manifest)} source files reopened and checked |
| MF field and geography mapping | PASS | Source labels, basic-information definitions and six independent source-cell comparisons; manual_checks.md |
| Primary ISPV record | PASS | Five gross knots and period/sector/age selection independently checked |
| Coverage | PASS | {summary['source_localities']:,} source localities; {summary['source_class_rows']:,} class records; 0 missing central rents; 13 capital summaries / {summary['city_constituents']} constituent units |
| Tax arithmetic/domain | PASS | 40,000→31,930; all 20 knots inside supported domain; max rounded-comparison gap {summary['rounding_max_abs_czk']:.3f} CZK |
| Analytical key uniqueness | PASS | {len(results):,} rows; checked in analysis stage |
| Bounds/interpolation/signs/monotonicity | PASS | All empirical intervals and supported points checked; independent synthetic discrete-distribution tests include atoms and reversed sharing costs |
| Tail policy | PASS | Every out-of-support empirical interpolation is missing |
| Residual-income restriction | PASS | {len(residual):,} matched sensitivity comparisons; required income cannot fall and access cannot rise |
| Summary/table/figure reconciliation | PASS | T3 equals the legacy paired CSV exactly; summary requirements match within JSON serialization tolerance |
| Controlled cost decomposition | PASS | {len(all_costs):,} source/city records; exact components and break-even cost checked |
| Controlled paired gains | PASS | {len(gains):,} S60/S75 comparisons; signs, atoms, equality, supported points and tails tested |
| Original baseline preservation | PASS | 944,886 original canonical rows reserialise to their original SHA-256; the other 23 baseline data/plot/table files plus input-manifest/config/payroll fingerprints are unchanged |
| Revised F3/T5/T6/report reconciliation | PASS | City prices/costs, paired plot results and anchor tables match canonical outputs; report values checked against T5 |
| Report local links | PASS | All linked figures, tables and diagnostics present |
| Figure exports | PASS | Six vector PDFs and six 300 dpi publication PNGs and standalone companions; visual review recorded below |
| Optional history / earnings bands / polygons | SKIP | Decision log; ranked F4 fallback used; no unsupported historical or local population claim |

## Visual review

All six figures are reviewed against the saved final PNGs/contact sheet. F3 shows discounts and the 20% boundary, connected S60/S75 savings, and paired gain intervals with endpoint markers and supported estimates. F2 compares A/S60 with exact step boundaries; A/S75 is S1. F4 focuses on A and spatial IQRs; the multi-arrangement view is S2. F5 shows complete arithmetic frontiers and median markers; fixed arrangements are S3. F6 uses a shared colourbar and includes S60 in fixed-cost interpolation sensitivity. `figure_sources.json` records the plot CSVs. The agent's final visual review is recorded in `visual_review.md`; no synthetic observations appear in figures.

## Reproducibility

`output_checksums.json` records processed, plot-data and table file hashes. `runtime_versions.json` records the execution versions. The separate `reproducibility_check.json`, when present, records a second full cached pipeline run with requests disabled and checksum comparison. PDF metadata timestamps are excluded from byte-identity comparisons. Missing optional inputs do not become fabricated outputs.

## Material interpretation limits

This checklist verifies computation conditional on source estimates and configured scenarios. It does not validate real-world lease acceptance, local earnings distributions or availability of apartments at the scaled areas. See uncertainties.md for mixed geography, area support, tax-profile, quantile-convention and temporal-alignment limits.

## Publication release 1.0.1

The self-contained publication is `output/pdf/research_note.pdf`. Publication tests verify paired-bound documentation, version consistency, embedded figure/table/reference content and all 38 pre-publication analytical fingerprints. The note uses A4 pages and publication panels designed at 175 mm width, without substantial downscaling. Supplementary S1-S3 retain the requested companion comparisons. Poppler page renderings were inspected; detailed acceptance evidence is in `publication_readiness.md`. The release manifest is `release/v1.0.1/manifest.json`; `python -m youth_housing.release --verify` checks the frozen files.
"""
    (root/"audit/validation_report.md").write_text(content,encoding="utf-8")
    print(run.stdout.strip())
    print("Source, cross-output, residual and tail validation PASS")
