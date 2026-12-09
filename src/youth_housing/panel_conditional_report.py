"""Concise conditional patterns and a separate source-anomaly investigation."""
import json
from pathlib import Path
import pandas as pd


def report(root,base):
    costs=pd.read_parquet(base/'data/city_year_results.parquet')
    primary=pd.read_parquet(base/'data/primary_accessibility_results.parquet')
    annual=pd.read_parquet(base/'tables/annual_monetary_margin_summary.parquet')
    evidence=json.loads((base/'anomalies/evidence_summary.json').read_text(encoding='utf-8'))
    selection=pd.read_parquet(base/'anomalies/anchor_exclusion_sensitivity.parquet')
    const=costs[costs.rental_specification.eq('constant_unit_rent')]
    shape=costs[costs.rental_specification.eq('shape_fixed_anchors')]
    s60=const[const.arrangement.eq('S60')];s75=const[const.arrangement.eq('S75')]
    sh60=shape[shape.arrangement.eq('S60')]
    lines=['# CONDITIONAL / EXPLORATORY historical results','',
        'These calculations use the author-approved provisional specification. They do not certify the historical inputs or open the strict validation gate. The retrospectively retrieved rents are not a real-time information set. The original 2025 fixture, prior provenance, tests and reports remain unchanged.','',
        '## Most important empirical patterns','',
        f"1. **Constant-price S60 savings are positive in all {len(s60)} city-years.** The cross-city median rises from CZK {s60[s60.year.eq(2019)].nominal_saving_lo.median():,.1f} per person monthly in 2019 to CZK {s60[s60.year.eq(2025)].nominal_saving_lo.median():,.1f} in 2025, with a higher median in 2024. These are nominal amounts and descriptive comparisons, not a real-rent or causal result.",
        f"2. **Larger shared floor area absorbs much of the monetary saving.** S75's median constant-price saving is CZK {s75[s75.year.eq(2019)].nominal_saving_lo.median():,.1f} in 2019 and CZK {s75[s75.year.eq(2025)].nominal_saving_lo.median():,.1f} in 2025; the annual median is negative in 2023. Positive savings occur in 6–9 capitals per year. Signed small values are retained rather than interpreted as large gains.",
        f"3. **Guaranteed savings and guaranteed accessibility gains differ.** Shape-restricted S60 monetary lower bounds are positive in {int((sh60.nominal_saving_lo>0).sum())}/91 city-years. Nevertheless, all 91 shape S60 identification margins are negative (maximum {sh60.identification_margin.max():.6f}), so none guarantees a positive pointwise accessibility lower gain bound at any positive threshold under the maintained quantile restrictions. This is not a claim that the actual gain is zero.",
        f"4. **Constant-price S60 positivity depends on the threshold range.** A positive lower gain bound exists at some positive threshold in {int(s60.positive_lower_some_positive_tau.sum())}/91 city-years, and within 20–60% in {int(s60.positive_lower_tau_20_60.sum())}/91. Annual counts in the maintained range are shown below. This distinction is evaluated analytically, not inferred from grid hits.",
        '5. **S75 does not guarantee a positive accessibility gain at any positive threshold in this conditional panel**, under either specification. Its identification margin is the same under both specifications because A’s minimum and S75’s maximum costs coincide with the constant-price costs in these inputs; other monetary/accessibility endpoints can still differ.',
        '6. **At the selected thresholds the positive lower bounds are sparse.** The complete list is shown below. Shape restrictions do not yield a positive lower bound at either selected threshold. Signed intervals, including negative endpoints, remain in the data.','',
        '## Annual summary','',
        'Unweighted summaries across the same 13 MF-covered capitals. Savings are nominal CZK per person per month. “Shape S60 lower” is the median of city monetary lower endpoints, not a confidence limit.','',
        '| Year | Median S60 constant saving | Median shape S60 lower | Median S75 constant saving | S60 cities with positive lower gain somewhere in 20–60% | Required proportional reduction |',
        '|---|---:|---:|---:|---:|---:|']
    for year in range(2019,2026):
        a=s60[s60.year.eq(year)];b=sh60[sh60.year.eq(year)];c=s75[s75.year.eq(year)]
        lines.append(f"| {year} | {a.nominal_saving_lo.median():,.1f} | {b.nominal_saving_lo.median():,.1f} | {c.nominal_saving_lo.median():,.1f} | {int(a.positive_lower_tau_20_60.sum())}/13 | {100*a.minimum_proportional_cost_reduction.iloc[0]:.3f}% |")
    exceptions=sh60[sh60.nominal_saving_lo.le(0)]
    lines+=['','The exceptions to strictly positive shape S60 monetary savings are '+ '; '.join(f"{v.city} {v.year}: lower endpoint {v.nominal_saving_lo:+.1f} CZK" for v in exceptions.itertuples())+'. Their shape gain intervals may have negative lower endpoints; the zero-lower-bound conclusion from the 2025 fixture is not mechanically imposed on every historical interval.','',
        '### Positive selected-threshold lower gain bounds, constant-price S60','',
        '| Year | Capital | Threshold | Signed gain interval (pp) |','|---|---|---:|---:|']
    positives=primary[primary.arrangement.eq('S60')&primary.rental_specification.eq('constant_unit_rent')&primary.gain_lo.gt(0)]
    for v in positives.sort_values(['year','city','tau']).itertuples():lines.append(f'| {v.year} | {v.city} | {100*v.tau:.0f}% | [{100*v.gain_lo:g}, {100*v.gain_hi:g}] |')
    lines+=['','## Specification and calculations','',
        'Q3 2019–2025; balanced 400-territory, 13-capital MF-covered sample; unweighted category-specific territorial medians; national MZS age 20–29, both sexes; original full-precision annual ISPV XLSX; existing year-specific continuous standard-profile payroll; existing maintained gross tolerance of +/-0.5 CZK propagated through that profile. A=30 m²/one payer, S60=60 m²/two payers, S75=75 m²/two payers, zero additional costs. Both constant-unit-rent and fixed-anchor shape restrictions are retained. The immutable provisional specification is provisional_specification.json, linked to config/panel_conditional.yaml by SHA-256.','',
        'For a positive cost range [C_lower,C_upper], required earnings are [C_lower/tau,C_upper/tau]. The established CDF envelopes and signed gain function are evaluated at exact rational representations of the stored endpoints. The shared monetary saving interval is [A_lower−S_upper,A_upper−S_lower]; the proportional saving interval is [1−S_upper/A_lower,1−S_lower/A_upper]. These are the sharp endpoint combinations under the existing independent category-function restrictions. A compared with itself has exactly zero saving and gain, rather than an interval obtained by treating the same cost as independent.','',
        'With net quantile uncertainty endpoints l_i,u_i, R_Q=min_i u_(i+1)/l_i. The required proportional reduction is 1−1/R_Q. M=log(A_lower/S_upper)−log(R_Q) is reported for S60/S75. Existence at any positive threshold uses the exact strict rational comparison A_lower/S_upper>R_Q. Existence within 20–60% uses the exact half-open intervals [S_upper/l_i,A_lower/u_j), i<j, intersected with the closed maintained range. Endpoints and closure flags are exported as rational strings. The 41-point sensitivity grid is used only for pointwise tabulation and display, never to establish these continuum claims.','',
        'The reported minimum proportional reduction is a strict critical threshold (an infimum): the guaranteed proportional saving must exceed 1−1/R_Q. Equality does not guarantee a positive accessibility lower gain bound.','',
        'Break-even shared area is 60*r1/r3 under constant unit rents. No unique break-even area is asserted for an arbitrary shape-restricted rental function. No new subgroup identification, perturbation norm, historical counterfactual decomposition, forecasting or causal method is introduced.','',
        'The data contain 546 city-year/specification/arrangement rows, 1,092 primary-threshold rows, and 22,386 sensitivity rows. They represent 91 candidate city-years and seven national annual earnings benchmarks; the rows are not independent wage observations. Annual accessibility summaries report medians of city endpoints, not national identification intervals. Mean/count information remains available in the protected earnings dataset; no net mean is inferred from a gross mean.','',
        '## Source anomalies and interpretation constraints','',
        f"The independent XML reader agrees with all {evidence['independent_xml_rows_verified']:,} capital/category point and limit triplets. The {evidence['flagged']:,} flags comprise {evidence['below_lower']} points below the lower limit and {evidence['above_upper']:,} above the upper limit; no lower/upper ordering reversal occurs. The median outside distance is {evidence['median_gap_czk_m2']:.1f} CZK/m², maximum {evidence['maximum_gap_czk_m2']:.1f}. The actual generating cause remains unresolved.",
        'The primary panel retains every point estimate. Excluding a territory-year whenever either primary category is flagged is a diagnostic only. It alters which territories define the city medians and does not create a validated replacement series. In Praha in 2023 only 31 of 112 territories remain, and the category-1 median falls by 12.5 CZK/m². Read ANOMALY_INVESTIGATION.md for field interpretation, hypotheses, geographic composition and selection concerns.','',
        'The updated source and methodological registers distinguish confirmed raw-field facts, maintained assumptions and unresolved issues. MF common-revision/backcast and possible future-information use remain unverified. Annual ISPV quantile algorithms and complete population/weight invariance are not established. Official annual guidance supports the existing payroll parameters and all primary knots lie inside their stated domains; authenticated historical statutory-version and actual-payroll equivalence remain incomplete. The observed patterns are conditional on these inputs and cannot validate them.','',
        '## Reproduction and output map','',
        'From the canonical project root, with the existing environment:','',
        '```powershell',"$env:PYTHONPATH='.deps;src'","$env:PYTHONIOENCODING='utf-8'",'python -m youth_housing.panel_source_audit --acquire-documents','python -m youth_housing.panel_conditional','python -m pytest -q','```','',
        'The documentation acquisition is cached and does not refresh statistical inputs. Subsequent runs are offline. The conditional module validates prior hashes before and after the run. It never sets analysis_admissible=true or writes the strict historical_existing_methods output. All new outputs live below panel_work/conditional; earlier reports and source manifests remain intact.','',
        '- data/conditional_historical_analysis.{parquet,csv}: joined conditional analytical dataset with all metrics and sensitivity thresholds.',
        '- data/city_year_inputs and city_year_results: 91 inputs and 546 cost/margin/result records; primary_accessibility_results: selected thresholds.',
        '- tables/annual_monetary_margin_summary and annual_accessibility_summary: complete annual machine-readable summaries.',
        '- figures/: three preliminary vector PDFs and 300 dpi PNGs, with separate captions and plot_data/.',
        '- anomalies/: all flags, grouped summaries, magnitudes, histories, anchor exclusions and territory-year composition.',
        '- audit/source_verification_register, methodological_decision_register, annual_ispv_methodology_verification, ispv_stored_display_precision and annual_payroll_domain_audit.',
        '- VALIDATION.md, validation_checks.json and delivery_manifest.json: numerical checks, preservation evidence and release hashes.','']
    (base/'CONDITIONAL_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')

    quarter=pd.read_parquet(base/'anomalies/summary_by_quarter.parquet')
    anomalies=['# CONDITIONAL / EXPLORATORY rental prediction-limit investigation','',
        'The flags are reproducible source inconsistencies under the published field labels. A point outside a reported prediction interval does not by itself prove a particular value is wrong: some noncentral prediction constructions can exclude a point estimate. The available documentation does not identify such an alternative construction here. No observations, endpoints or source values have been corrected.','',
        '## Independent field meaning, order and alignment','',
        'A separate ZIP/XML reader resolves the rental sheet through workbook relationships, decodes shared/inline strings and reads each field by explicit cell coordinate. It does not use openpyxl or the existing extraction functions. All 51,200 capital/category records and 153,600 point/limit values match the existing extraction exactly, with matching source hash, worksheet row, territory code, category, city and region. Each of the four category blocks has the expected reference-rent, lower-limit and upper-limit headers. No lower/upper pair is reversed. The selected point/limit cells contain no spreadsheet formulas; this rules out a stale in-workbook formula cache for those cells, but not errors in upstream generation.','',
        'The workbook basic-information sheet describes the point as a hedonic standardized reference-apartment estimate, excluding additional housing charges. The paired fields describe lower/upper limits for that reference-apartment rent. The decree describes prediction limits at 2.5/97.5%; the general MF methodology also uses confidence-interval wording. The interval must not be reinterpreted as a sampling confidence interval for the estimated anchor. Categories, new-build estimates and raw listing medians are separate labelled columns.','',
        f"Confirmed totals: {evidence['flagged']:,} flags, {evidence['below_lower']} below lower, {evidence['above_upper']:,} above upper, {evidence['reversed_limits']} reversed pairs, and {evidence['nonpositive_limits']} records with a nonpositive limit. The largest outside distance is {evidence['maximum_gap_czk_m2']:.1f} CZK/m² ({evidence['maximum_gap_percent_point']:.3f}% relative to its point); the median distance is {evidence['median_gap_czk_m2']:.1f} CZK/m². All magnitudes retain full precision in the CSV/Parquet files.",'',
        '## Time concentration','',
        '| Reference quarter | Flagged / 1,600 capital-category rows | Maximum gap (CZK/m²) |', '|---|---:|---:|']
    for q in quarter[quarter.flagged.gt(0)].itertuples():anomalies.append(f'| {q.year} Q{q.quarter} | {q.flagged} | {q.max_gap_czk_m2:.1f} |')
    anomalies+=['','Complete rate denominators and summaries by territory, category, region, city and quarter-category are supplied, including zero-flag groups. These are descriptive source checks, not tests of a rent-data error model.','',
        '## Candidate explanations and evidential limits','',
        '| Explanation | Evidence | Assessment |','|---|---|---|',
        '| Extractor shifted columns, rows or categories | Independent XML reproduces every point/limit triplet and key; category headers are in the expected positions | Not supported as the explanation for these flags |',
        '| Lower/upper fields reversed | Zero reversed pairs | Does not explain the flags; do not reorder fields |',
        '| Spreadsheet formula caches | No formulas in the selected point/limit cells | Not an in-workbook formula-cache issue; upstream export/construction remains possible |',
        f"| Point is a different published object | Only {evidence['flagged_new_build_inside_limits']} flagged records have the separately labelled new-build point inside the limits; {evidence['flagged_listing_median_inside_limits']} have the listing median inside | Neither alternative explains all 2,298 records; column substitution would change the estimand and is not justified |",
        f"| Some fields were revised/constructed differently | Strong time concentration and {evidence['flagged_unchanged_limits_changed_point']} flagged adjacent-quarter records with changed points but unchanged rounded limits | Compatible with heterogeneous construction or revision, but integer rounding can also leave limits unchanged; no generating-code/version evidence establishes the cause |",
        '| Model specification / back-transformation or noncentral predictive construction | General hedonic/prediction descriptions available; exact historic fitted models, centering and predictive construction not recovered | Remains possible; cannot classify every flag as an erroneous source-data value |',
        '| Sparse-data or source/export error | Three nonpositive-limit records and large localized deviations warrant clarification | Plausible source-quality concerns, not a proven correction rule |','',
        'The retrospective vintage issue is distinct from extraction alignment. A workbook can be read correctly while its fields come from incompletely documented construction or revision procedures. Nothing here identifies an MF revision effect or proves that later data were used.','',
        '## Exclusion diagnostic and geographic selection','',
        'For each target-year Q3, exclude a territory-year if category 1 OR category 3 is flagged, then compute both category medians on the SAME retained set. The original balanced 400-territory primary sample is unchanged. Flags in categories 2/4 alone do not trigger this primary-category diagnostic. No exclusion-based series is presented as validated.','',
        '| Year | Excluded territory-years out of 400 |','|---|---:|']
    for year,g in selection.groupby('year'):anomalies.append(f'| {year} | {int(g.excluded_territories.sum())} |')
    anomalies+=['',f"Across capital/year diagnostics, the largest absolute median change is {selection.r1_change_czk_m2.abs().max():.1f} CZK/m² for category 1 and {selection.r3_change_czk_m2.abs().max():.1f} for category 3. Praha 2023 loses 81/112 territories (retains 31), with r1 changing by -12.5 and r3 by -1.5 CZK/m²; the resulting constant-price S60 saving changes by -330 CZK/month. These are changes induced by the selection rule, not evidence that the filtered anchor is closer to truth.",'',
        'Flagged observations are concentrated by location and date, so deletion is not random geographic thinning. It changes the equal-territory composition and reweights the city estimand toward the surviving areas. It also abandons the fixed balanced set over time. The direction of bias cannot be inferred without the generating mechanism or external validation. territorial_selection_composition records all 2,800 candidate territory-years and the exact excluded IDs; anchor_exclusion_sensitivity records original/retained counts, rents and induced savings differences for every one of the 91 city-years.','',
        'Source-quality questions remain open in the updated verification register. No raw-data redistribution, institutional contact, source correction, winsorisation or replacement of the primary sample occurred.','']
    (base/'ANOMALY_INVESTIGATION.md').write_text('\n'.join(anomalies),encoding='utf-8')
    dictionary='''# CONDITIONAL / EXPLORATORY output dictionary

Every analytical CSV/Parquet contains status=conditional_exploratory, scientifically_validated=false, strict_historical_gate_open=false and real_time_information_set=false. Earlier input analysis_admissible flags remain false. All monetary computation is unrounded; presentation rounding is separate.

- Keys: year, city_id, vintage, sample, arrangement, rental_specification. Pointwise rows also use tau/tau_exact. The combined analytical file has 22,386 rows representing 91 distinct candidate city-years.
- housing_cost_lo/hi: nominal CZK per person per month; degenerate under constant unit rents, interval under the existing shape restrictions.
- nominal_saving_lo/hi: A minus shared cost; positive means lower shared expenditure. For A itself both are zero. Units: nominal CZK/person/month.
- proportional_saving_lo/hi: fractions of the corresponding A expenditure, calculated coherently at endpoint combinations, not divided by an arbitrary midpoint.
- break_even_area_constant_price_m2: total shared area for two payers under constant unit rents only; no shape point identification claimed.
- required_net_lo/hi: cost endpoints divided by tau, CZK/month. access_lo/hi: fractions of the maintained national employee earnings benchmark; signed gain_lo/hi are fractions, not percentage points.
- rq and rq_exact: minimum adjacent upper/lower net-quantile endpoint ratio; exact rational representation retained. minimum_proportional_cost_reduction=1-1/rq is a strict critical threshold (infimum): guaranteed proportional saving must exceed it; equality does not guarantee positive accessibility gain.
- identification_margin: natural-log guaranteed cost ratio minus log(rq), only for sharing arrangements. A margin is null. guaranteed_cost_ratio_exact retains the rational sign-test input.
- positive_lower_some_positive_tau: exact strict ratio comparison; positive_lower_tau_20_60: exact nonempty half-open intersection. positive_tau_20_60_intervals stores rational endpoint/closure records; overlaps are retained as a union representation, not an asserted disjoint partition.
- primary_threshold: tau is 0.30 or 0.40. The remaining 41-point grid is a sensitivity display, not an existence proof. No interpolation or tail extrapolation is added.
- Annual tables use unweighted cross-capital medians/counts of the endpoints; they are not national probability bounds or sampling confidence intervals.
- Anomaly gap_czk_m2=max(lower-point,point-upper,0); gap_pct_point=100*gap/point, a descriptive magnitude. No new rent perturbation norm is introduced.
- Exclusion diagnostic excludes a territory-year when either primary category is flagged and keeps the two categories matched. All exclusions and city medians are diagnostic, not validated replacements.
- source_verification_register distinguishes finding_status; methodological_decision_register distinguishes author-authorized choices from maintained assumptions. A status tag never upgrades source quality.

The original 2025 fixture is protected and separate. The conditional 2025 row uses the full-precision XLSX and propagated gross tolerance, and need not equal every original integer-JSON/one-net-CZK quantity. Source hashes and the frozen provisional spec identify the information set.
'''
    (base/'DATA_DICTIONARY.md').write_text(dictionary,encoding='utf-8')
    print('Wrote conditional patterns, anomaly investigation and output definitions')


if __name__=='__main__':report(Path(__file__).resolve().parents[2],Path(__file__).resolve().parents[2]/'panel_work/conditional')
