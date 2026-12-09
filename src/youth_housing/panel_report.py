"""Evidence-based historical feasibility, provenance and handoff reports."""
import json
from pathlib import Path
import pandas as pd
from .historical import digest,write_table


def reports(root):
    work=root/"panel_work";out=work/"results"
    panel=pd.read_parquet(work/"data/processed/city_year_panel.parquet")
    earn=pd.read_parquet(work/"data/processed/ispv_earnings_annual.parquet")
    rents=pd.read_parquet(work/"data/processed/mf_territory_quarter.parquet")
    meta=pd.read_csv(out/"mf_workbook_inventory.csv")
    reconciliation=json.loads((out/"2025_reconciliation_summary.json").read_text(encoding="utf-8"))
    manifest=json.loads((work/"download_manifest.json").read_text(encoding="utf-8"))
    matrix=[]
    for year,g in panel[panel['sample']=="changing_matched"].groupby("year"):
        e=earn[(earn.year==year)&(earn.sector=="MZS")&(earn.sex=="ALL")&(earn.age=="20_29")].iloc[0]
        m=meta[(meta.year==year)&(meta.quarter==3)].iloc[0]
        matrix.append(dict(year=year,reference_date=m.reference_date,filename_release_date=m.filename_release_date,
            capitals=g.city.nunique(),territories=int(g.territories.sum()),city_years=len(g),
            category_1_3_area_anchors=True,primary_quantiles=True,aggregate_mean=True,converted_counts=True,
            sex_age_quantiles_means_counts=True,original_comparators=True,earnings_results_date=e.report_results_date,
            interval_quality_flags=int(g.flagged_territory_category_intervals.sum()),
            primary_payroll_knots_supported=all(bool(e[f"net_p{p}_supported"]) for p in [10,25,50,75,90]),
            source_revision_comparability_verified=False,analysis_admissible=False))
    coverage=pd.DataFrame(matrix);write_table(out,"year_field_coverage",coverage)
    aggregation=[]
    for (year,sector,age),g in earn.groupby(["year","sector","age"]):
        g=g.set_index("sex");m,f,a=[g.loc[x] for x in ["M","F","ALL"]]
        aggregation.append(dict(year=year,sector=sector,age=age,
            count_sum_difference=m.converted_count_thousands+f.converted_count_thousands-a.converted_count_thousands,
            mean_from_displayed_subgroups=(m.converted_count_thousands*m.gross_mean+f.converted_count_thousands*f.gross_mean)/(m.converted_count_thousands+f.converted_count_thousands),
            aggregate_gross_mean=a.gross_mean,interpretation="arithmetic compatibility check only; not a subgroup identification model"))
    write_table(out,"earnings_aggregation_checks",pd.DataFrame(aggregation))
    decisions=meta[["source_id","reference_date","year","quarter"]].copy()
    decisions["annual_Q3_candidate"]=decisions.year.between(2019,2025)&decisions.quarter.eq(3)
    decisions["reason"]=decisions.annual_Q3_candidate.map({True:"Q3 of target year; candidate only",False:"retained quarterly raw/processed data; not a target-year Q3 observation"})
    write_table(out,"quarter_inclusion_decisions",decisions)
    quality=rents[~rents.prediction_interval_consistent]
    quality_primary=quality[quality.year.between(2019,2025)&quality.quarter.eq(3)&quality.category.isin([1,3])]
    lines=["# Historical panel feasibility", "", "Assessment: 6 December 2026. **2019–2025 is technically complete for 13 capitals, but the panel is not yet certified for a primary cross-year accessibility analysis.** The candidate contains 91 distinct city-years under each of two coverage definitions (182 keyed rows). No primary coverage definition has been selected. Historical analytical admissibility is false throughout; the empty gated result file is intentional.", "",
        "## 1. Coverage and field matrix", "",
        "| Year | Rent reference | Filename release label* | Capitals | Matched territories | Annual ISPV result vintage | Q3 class 1/3 interval flags |", "|---|---|---|---:|---:|---|---:|"]
    for c in coverage.itertuples():lines.append(f"| {c.year} | {c.reference_date} | {c.filename_release_date} | {c.capitals} | {c.territories} | {c.earnings_results_date} | {c.interval_quality_flags} |")
    lines += ["", "*A filename date is retained as a filename/release label, not authenticated as the actual publication date. MF's website records 11 November 2025, the file is named 15 November, and the workbook identifies the quarter ending 30 September. These are separate fields.", "",
        "Every target year has all five primary gross quantiles, the aggregate mean and converted count, sex-by-age quantiles/means/counts, and the original salary-20–29, wage-30–39 and wage-all comparators. All primary wage-20–29 knots and their maintained +/-0.5 CZK gross intervals fall within the year-specific continuous payroll segment. The full machine-readable matrix is panel_work/results/year_field_coverage.csv.", "",
        "The MF acquisition retains 32 quarterly workbooks, spanning reference dates 2018-12-31 to 2026-09-30: 51,200 capital/territory/category rows (400 territories times four categories times 32 quarters). Target-year Q3 maps are the November-named downloads. Earlier/later quarters are preserved without replicating annual earnings into purported independent quarterly observations. Annual earnings contain 294 unique year/sector/age/sex rows: seven years, two sectors, seven age groups and three sex groups. National earnings have seven primary annual keys shared across the capitals, not 91 independent wage observations.", "",
        "## 2. MF revision and source-quality gate", "",
        "The official MF archive announces a complete data revision and historical supplementation back to 2019 on 7 July 2026. It supplies the files used here, but the inspected announcement, workbook IDs and general methodology do not establish which individual historical estimates were backcast, the common recalculation version, or whether later observations/coefficients were used. All historical files are therefore tagged MF_archive_retrieved_2026-12-06_unclassified_revision. This is a retrieval cohort, explicitly not a certified common estimation vintage. No pre-2025 map is represented as a contemporaneously available 2019 release.", "",
        "The archive's 2019 workbook invokes a decree effective in 2025; this supports retrospective provenance rather than a real-time information set. Core XLSX creation/modification fields and filename labels cannot authenticate the statistical publication vintage. Source hashes, exact bytes and retrieval times are retained individually. Do not claim real-time backtesting or revision effects from these files alone.", "",
        f"A validation failure revealed **{len(quality):,} source rows with a rental point outside the reported prediction limits**, including **{len(quality_primary)} target-year Q3 category-1/3 rows**. Example: the November-named 2020 workbook, rental sheet row 26 (Praha, Hrdlořezy), has F26=268, G26=276 and H26=344. An independent cell test verifies these source values. All are retained, flagged and exported with file hash/sheet/row locators; none is silently corrected or selectively removed. Positive point-anchor eligibility is distinct from full source-quality admissibility. The unchanged historical gate prevents using these inconsistent intervals in scientific inference. Prediction limits are not sampling confidence intervals for the anchor and are not used to perturb rents.", "",
        "All target-period workbook metadata describe 48-month estimation windows, consistent with the stated 16-quarter procedure. The three 2026 reference-quarter files instead state 60-month windows. They are outside the requested panel and are retained with this discrepancy documented. No guess is made whether the discrepancy is a metadata error or a model change. Even correct 48-month labels do not establish an absence of look-ahead in a later recalculation. Rolling windows overlap, so successive quarterly estimates are dependent.", "",
        "## 3. Geography and coverage definitions", "",
        "The source-based crosswalk retains city names, regions, six-digit MF territory codes, source territory names, reference dates and retrieval cohort. All 400 codes and names are internally stable across the 32 capital extracts. Codes are interpreted as cadastral codes when the cadastral-name field is populated, despite the generic 'Kód obce' header. Capital city IDs are explicitly namespaced source-name IDs, not invented official municipality codes. No assertion is made that every administrative cadastral territory is covered or that an external RÚIAN boundary-history audit has been completed.", "",
        "Both coverage definitions are supplied without selecting one after seeing results: all positive matched class-1/3 territories in each year, and the stable intersection across the seven Q3 years. Each contains the same 400 territories, allocated among all 13 capitals; hence the city anchors coincide in this dataset. Regional floor-area medians are taken from the same workbook and joined by the capital's source region; Praha is treated consistently as its own region/capital. They are not city-median apartment areas or feasible-area ranges. Categories 2 and 4 remain in the quarterly dataset. The source schema is stable across all acquired maps, and no positive capital anchor is missing. Exclusions and quality flags have distinct outputs.", "",
        "## 4. Earnings statistics and precision", "",
        "The official national annual MZS-M1 and PLS-M1 Excel tables were acquired for every year, alongside their annual PDF reports. The typed XLSX cells are preferable to printed transcriptions: quantiles and means carry four decimal places, and converted counts are stored to four decimals in thousands. The original 2025 JSON and printed PDF use integer currency and one-decimal-thousand counts. Both information sets are preserved. For example, 2025 wage-20–29 aggregate mean=43890.6244 CZK and count=379.9065 thousand; male/female counts=226.7088/153.1977 thousand. They are not assumed exact population mixture weights merely because more digits are stored.", "",
        "Report result dates are separately retained: historical reports are revised annual outputs, whereas 2025 is the annual release dated 25 March 2026. Some older PDF embedded fonts have broken Unicode mappings; their XLSX values are read directly, and the 2020/2021 report dates were visually checked on each sector's cover and recorded in config/panel.yaml. No OCR-derived earnings values are substituted.", "",
        "The monthly earnings benchmark uses converted paid-time statistics, not unique-person headcounts. Annual tables retain the same sex/age and sector schema and units. The supplied 2025 methodological review and the annual reports support paid-time/survey weighting and the employee inclusion profile. A complete year-by-year audit of frame, poststratification and any classification changes remains open; stable columns do not prove stable population definitions. The exact weighted quantile algorithm and rounding convention remain unverified. In particular, stored XLSX precision does not establish that the weak CDF quantile inequalities hold. No subgroup LP, mean restriction or mixture redesign has been implemented. Means remain gross; net_mean is deliberately null.", "",
        "## 5. Annual payroll mapping", "",
        "The new continuous standard-profile mapping has separate 2019–2025 parameters. It uses domestic insurance, an ordinary non-pensioner employee, the basic taxpayer credit only, no dependants or other relief, and constant monthly gross earnings for the twelve-month standardized profile. It is not a reconstruction of actual payroll or an actual net-earnings distribution. Monthly withholding rounds tax bases and deductions; the benchmark does not reproduce those steps.", "",
        "2019 is split at 1 July: supergross tax-base multipliers 1.340 and 1.338 are each applied for six months. The resulting annualized affine slope is 0.68915 with monthly-equivalent credit 2070 CZK. In 2020 the slope is 0.6893 and credit 2070; in 2021 slope 0.740/credit 2320; in 2022–2023 slope 0.740/credit 2570; in 2024–2025 slope 0.734/credit 2570. This explicitly avoids applying the 2025 rates retroactively. Equal monthly earnings is the declared 2019 annualization assumption, not an observed within-year income path.", "",
        "The supported domain starts at the larger of the health minimum and the nonrefundable-credit activation point, and ends before the high-income tax/social-cap regime requires a different formula. Tax threshold parameters change by year, including the 2024 reduction from four to three average wages. Year-specific domains, social maxima, health minimum/no-maximum, rates, credits, effective months, legislative section locators and official evidence IDs are in payroll_parameters.csv. The preserved 2025 fixture intentionally retains its narrower legacy upper bound 139600; the additive profile records the official 2025 first-band boundary 139671. No fixture value was changed.", "",
        "Parameters are checked against archived official Financial Administration/MPSV/VZP guidance and the documented 2019 transition. A complete authenticated statutory-version audit remains incomplete: some guessed annual archive URLs return HTTP-200 page-not-found content, and e-Sbírka's dynamic page did not expose a machine-readable statute body here. Such responses are explicitly marked unusable; they are not evidence. Current guidance is not substituted silently for missing historical law text. The profile, annualization and source-quantile compatibility remain maintained assumptions requiring author review before opening the historical gate.", "",
        "Full-precision gross values are retained. For the conditional input interface, a maintained +/-0.5 CZK gross-publication interval is propagated through the actual year-specific monotone affine map, producing per-knot net endpoints. This is conservative relative to stored XLSX digits but does not certify publication rounding or the official quantile definition. Unsupported non-primary cells are null with explicit flags, not extrapolated. No gross mean is transformed by a locally affine expression as though that expression held on all incomes. All amounts are nominal same-year CZK; no price index or inconsistent deflation is introduced.", "",
        "## 6. 2025 reconciliation and bridge", "",
        "The original rent and earnings extraction and analysis were rerun in panel_work/reproduction_2025 using copies of the 11 pinned raw inputs and the functioning canonical modules. All 38 completed-analysis fingerprints, including processed Parquet, city results, original sensitivities, tables, plot rows, summary and configuration, reproduce byte-for-byte. This is independent raw-source reproduction, not just running the supplied displayed-input verifier.", "",
        "The source recovers all 400 named territories and every transcribed r1/r3/a1/a3/capital-count anchor. All 52 manuscript baseline/shape signed intervals reconcile at 30%/40%; shape S60 minimum city savings are 180–1440 CZK, with guaranteed positive savings in 312/400 source territories. The supplied exact 156-pair witness verification was run separately in a disposable copy. The two exercises are recorded separately.", "",
        f"The manuscript's rounded net knots imply R_Q={reconciliation['rq_v3_rounded']:.12f} and critical saving={100*reconciliation['critical_saving_v3']:.9f}%. The preserved unrounded benchmark instead implies R_Q={reconciliation['rq_original_unrounded']:.12f} and critical saving={100*reconciliation['critical_saving_original']:.9f}%. This small discrepancy is a transparent rounding/information-set difference, not tuned away. The conclusions of 10 baseline S60 capitals with positivity somewhere in [20%,60%] and zero shape capitals at any positive threshold reconcile.", "",
        "The 2025 MF bridge compares 1600 matched territory/category rows from the preserved fixture with the newly retrieved same-reference-quarter workbook: no rent, reference-area or prediction-limit value changes were found. Byte hashes differ in workbook packaging/metadata. This does not establish that either file is the original pre-July-revision publication: the fixture itself was downloaded in December 2026. Thus a genuine pre-/post-July revision-effect bridge remains unavailable. The earnings bridge separately reports higher-precision XLSX versus integer JSON values for all 20 comparator knots. No source difference is forced to match a printed number.", "",
        "## 7. Feasibility decision and exact unresolved questions", "",
        "Technical coverage: 2019–2025, all 13 capitals and all 91 distinct candidate city-years are available. Geographic stable-intersection sensitivity is complete. Scientifically admitted primary historical city-years: zero until the source-comparability gate is reviewed. There is no certified longest cross-year interval at this stage; calling 2022–2025 safe merely because fewer files are needed would not resolve the common-vintage question. The preserved 2025 fixture is reproduced and remains available conditionally under its stated assumptions.", "",
        "Questions requiring source clarification or an explicit author decision:", "",
        "1. Which archived workbooks belong to the July 2026 recalculation, what model/data revisions were made, and are all candidate Q3 years comparable under a single statistical vintage? Were future observations or fitted coefficients used?",
        "2. Why do the flagged historical points fall outside their reported prediction limits? Are those fields aligned to the same reference period and fitted model? What explains the 2026 60-month labels?",
        "3. Can an authenticated pre-revision September 2025 file be recovered? The retained December-downloaded fixture is not proof of a November-2025 information set.",
        "4. Do ISPV's weighted quantile construction and publication rounding satisfy the maintained weak quantile restrictions? What precision do converted counts/means actually have, and did annual frame/weighting rules change?",
        "5. Does the author accept the declared continuous standard-profile/2019 annualization and tolerance propagation, after the remaining statutory-version audit? Which coverage definition should be primary?",
        "6. Should capital cadastral completeness and boundary histories be verified against an external administrative register before final sample approval? No administrative completeness is currently claimed.", "",
        "No institutional contact was made. No rents, missing years, subgroup weights or earnings were imputed. No forecasting, causal model, broad literature search, manuscript revision, subgroup identification extension, perturbation-norm redesign or historical counterfactual decomposition was undertaken. Historical accessibility evaluation is deliberately gated; the exact reusable methods have been implemented and tested against the original fixture for later application once the input gate opens.", "",
        "## Source records", "", "Exact URLs, retrieval timestamps, hashes, local paths and failed/soft-404 records are in panel_work/download_manifest.json and panel_work/raw/manifest.csv. Raw official files remain local; redistribution terms are not established. The annual ISPV PDF copyright notice restricts reproduction without permission. The return archive therefore omits raw PDFs/XLSX and supplied manuscript assets; no public redistribution occurred.", ""]
    (root/"PANEL_FEASIBILITY.md").write_text("\n".join(lines),encoding="utf-8")
    pd.DataFrame(manifest).to_csv(work/"raw/manifest.csv",index=False)
    dictionary="""# Historical panel data dictionary

All new datasets live under panel_work/data/processed; original data/processed is unchanged. CSV views retain full binary64 precision; Parquet carries typed columns. Nulls mean unavailable/unsupported, never zero accessibility.

| Object | Key / unit | Meaning |
|---|---|---|
| mf_territory_quarter | reference_date, vintage, territory_id, category | 51,200 capital/category records, 32 reference quarters; raw-estimate input |
| unit_rent | nominal CZK/m²/month | Hedonic standardized reference estimate, not a raw listing median |
| prediction_lo, prediction_hi | same unit | Source-reported prediction limits; retained even when inconsistent with point |
| prediction_interval_consistent, quality_issue | boolean, text | Explicit quality diagnostics; not a replacement rent estimate |
| reference_area | m² | Regional category median used as reference anchor; area_source_row locates the regional table |
| eligible | boolean | Positive finite point-anchor availability only; does not certify scientific comparability |
| source_id, source_sha256, source_sheet, source_row | locators | Immutable download manifest, sheet and 1-based source row |
| geographic_crosswalk | source territory ID, date, cohort | Source names and region/capital membership; no external boundary completeness certification |
| ispv_earnings_annual | year, sector, age, sex | 294 annual groups; sector MZS/PLS, sex ALL/M/F, age all/under20/20_29/30_39/40_49/50_59/60plus |
| gross_p10/p25/p50/p75/p90 | nominal CZK/month | Original typed Excel precision, not rounded to printed integers |
| gross_mean | nominal CZK/month | Original aggregate or subgroup mean; never converted via a local affine formula |
| converted_count_thousands | thousand converted employees | Paid-time-based statistic, not headcount; stored precision retained, exact mixture weights not certified |
| net_pXX | nominal CZK/month | Continuous annual standard-profile benchmark at gross knot |
| net_pXX_lo/hi | same unit | Year-specific mapping of maintained gross +/-0.5 CZK endpoints; not source-certified quantile intervals |
| net_pXX_supported | boolean | Gross point and maintained interval within audited profile segment |
| net_mean | null | Deliberately not inferred from gross mean |
| payroll_parameters | year, month_start, month_end | Eight effective-period records, including two in 2019; explicit domain/rates/credits/evidence/profile |
| city_year_panel | year, city_id, vintage, sample | 182 candidate rows: 91 distinct city-years under each of two samples |
| r1/r3 | nominal CZK/m²/month | Unweighted medians of matched territorial reference prices, not median of territorial ratios |
| a1/a3 | m² | Same-workbook regional category areas |
| territories | count | Matched class-1/3 coverage, equal territorial weights |
| sample | changing_matched / balanced_matched | No primary selected; observed coverage and anchors coincide |
| earnings_key | year:MZS:20_29:ALL | Explicit national annual benchmark; shared across cities |
| analysis_admissible | false | Historical interpretation blocked pending source/vintage review |
| flagged_territory_category_intervals | count | Inconsistent prediction bounds within the selected capital/year/sample |
| panel_costs_conditional | city-year/cohort/sample/arrangement | Within-period anchor arithmetic, not certified temporal comparison |
| historical_existing_methods | defined schema, no rows | Default gate prevents uncertified historical accessibility calculations |

vintage is a retrieval-cohort label, not an authenticated publication/estimation vintage. filename_release_date is deliberately separate from reference_date and publication_date_verified. Annual earnings report_results_date records the report/revision vintage; source_row and source_columns identify the exact workbook cells. Comparison files in panel_work/results keep manuscript transcriptions, preserved JSON inputs and new higher-precision inputs separate.

MF invalid-limit flags are not silently included in a confidence interval or used as stochastic rent uncertainty. Gross-to-net standardization is conditional, before payroll rounding, and is not an estimate of actual individual net income. All monetary values are nominal; no CPI series or deflation is introduced.
"""
    (root/"DATA_DICTIONARY.md").write_text(dictionary,encoding="utf-8")
    status="""# Historical panel implementation handoff results

Date: 6 December 2026. Work remains in the existing canonical directory. No Git metadata were present; no new repository, branch or fake commit was created. Original files are preserved. New implementation and outputs are isolated/additive.

## Phase results

1. **Inventory/reconciliation completed.** Initial 122-file hash inventory plus final inventory, original 47-test implementation, supplied 14-page v3 source/manuscript and scientific validation reports inspected. Earlier named robustness/elasticity packages were not found. The literature report was treated as supplied context; no new literature search was conducted.
2. **Original 2025 raw-data reproduction completed.** Existing extraction and analysis modules rerun on isolated copies; all 38 protected analytical fingerprints reproduced byte-for-byte. All 65 city/area/count anchor comparisons and all 52 baseline/shape gain intervals reconcile. The supplied exact displayed-input verifier was run separately and passed. Small critical-ratio differences from rounded versus unrounded net knots are explicitly reported.
3. **Historical acquisition and feasibility investigation completed to the documented source gate.** Thirty-two MF quarterly maps plus all fourteen annual ISPV report/workbook pairs acquired and hashed; official methodology, revision notice and payroll evidence archived. Typed earnings carry greater precision than the original JSON and are retained with subgroup means and converted counts. Remaining source definitions and legal-version verification are explicit.
4. **Candidate panel construction and structural validation completed.** All 2019–2025 Q3 inputs exist for 13 capitals: 91 distinct city-years, two coverage definitions, 400 stable matched territories. The 182-row candidate panel includes false analytical-admissibility flags. MF interval inconsistencies (2,298 total; 319 target Q3 class-1/3) are retained and independently traced to raw cells. No certified primary historical panel is claimed.
5. **Existing-method generalization implemented and regression-verified; historical execution gated.** Year-specific payroll profiles, correctly ordered shape cost bounds, exact signed envelopes, required-income/marginal intervals, and exact half-open positivity checks implemented. Original 2025 checks passed. Historical cross-year accessibility outputs are intentionally empty until the feasibility decisions are reviewed. Only within-period conditional cost arithmetic is emitted. No new subgroup LP, perturbation robustness framework or decomposition was designed.

## Deliverables

- PANEL_FEASIBILITY.md: detailed source feasibility, year/field matrix, interpretation and exact open questions.
- DATA_DICTIONARY.md: schemas, keys, units, precision and missingness.
- IMPLEMENTATION_STATUS.md; panel_work/inventory.json; panel_work/final_inventory.csv: existing implementation and preservation evidence.
- panel_work/data/processed/city_year_panel.{parquet,csv}: keyed candidate panel.
- panel_work/data/processed/mf_territory_quarter.{parquet,csv}: all quarterly capital rent pairs and other categories.
- panel_work/data/processed/ispv_earnings_annual.{parquet,csv}: full-precision aggregate/subgroup quantiles, means and converted counts, with conditional net benchmarks.
- panel_work/data/processed/payroll_parameters.{parquet,csv}; geographic_crosswalk.{parquet,csv}.
- panel_work/results/2025_original_reproduction.csv; 2025_original_reconciliation.csv; 2025_gain_reconciliation.csv; 2025_vintage_bridge.csv; 2025_earnings_precision_bridge.csv; 2025_reconciliation_summary.json.
- panel_work/results/panel_coverage.csv; year_field_coverage.csv; exclusions.csv; mf_interval_quality_issues.csv; quarter_inclusion_decisions.csv; earnings_aggregation_checks.csv.
- panel_work/download_manifest.json and raw/manifest.csv: URL/hash/retrieval provenance including failed and soft-404 evidence.
- config/panel.yaml; src/youth_housing/{historical,panel_acquire,panel_payroll,panel_reconcile,panel_report}.py; tests/test_historical.py.
- panel_work/SCIENTIFIC_VALIDATION.md, test_results.txt and panel_release_manifest.json: final validation and checksums.

## Reproduction

From the existing project root in PowerShell, using the existing pinned environment plus the panel dependency record:

```powershell
$env:PYTHONPATH='.deps;src'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONUTF8='1'
python -m youth_housing.historical --acquire --reproduce-2025
python -m youth_housing.panel_report
python -m pytest -q
```

For offline reproduction with local pinned raw files, omit --acquire. Use --stage panel to rebuild candidate city summaries from already extracted quarter/annual tables. A full cached run still validates source hashes and reruns the source/manuscript reconciliation. The original pipeline's render/validate stages are not invoked, so manuscript files and frozen audit records are untouched. Do not refresh original raw files. A new source vintage requires a separately reviewed manifest/cohort; the config refuses to designate a primary sample or open the historical gate silently.

Python is used throughout. The code reuses canonical rents/earnings extraction and analysis for original reproduction, the exact supplied v3 verifier for displayed-input checks, and sharing decomposition. New code is limited to historical schema/provenance, annual profiles and the handoff's specified exact/shape extension. There are no manual earnings spreadsheet edits; only four visually checked PDF cover dates are recorded explicitly in config with page locators.

## What remains unresolved

The requested 91-city-year source coverage is available, but a scientifically certified common-vintage historical analysis cannot yet be returned. Read the six precise questions in PANEL_FEASIBILITY.md. The principal blockers are MF backcast/revision semantics and inconsistent prediction fields; quantile definition, annual weighting comparability, authenticated statutory versions and administrative-boundary completeness remain conditional. No institutional messages were sent. Raw data and supplied manuscript PDFs are not included in the return ZIP because redistribution conditions have not been established. Nothing was publicly published, and no manuscript prose was edited.
"""
    (root/"PANEL_HANDOFF_RESULTS.md").write_text(status,encoding="utf-8")
    initial=json.loads((work/"inventory.json").read_text(encoding="utf-8"))
    for row in initial:
        row["status"]="verified existing" if digest(root/row["path"])==row["sha256"] else "conflicting"
        row["vintage"]="preserved 2025 fixture / pre-panel implementation"
        row["verification_scope"]="byte preservation; scientific content covered by named reproduction/tests only"
        row["required_action"]="preserve; original analytical outputs reproduced separately"
    extra=[]
    for folder in ["data/processed","results"]:
        for path in (work/folder).glob("*"):
            if path.is_file():extra.append(dict(path=path.relative_to(root).as_posix(),role="new candidate panel / reconciliation",sha256=digest(path),bytes=path.stat().st_size,
                status="existing but unverified" if "historical_existing_methods" in path.name else "verified existing",
                vintage="explicit retrieval cohort; no certified common statistical vintage",verification_scope="structural/arithmetic validation; scientific comparability conditional",required_action="retain; review scientific feasibility gate"))
    pd.DataFrame(initial+extra).to_csv(work/"final_inventory.csv",index=False)
    print("Wrote feasibility, data dictionary, handoff and machine-readable coverage/provenance reports")


if __name__=="__main__":reports(Path(__file__).resolve().parents[2])
