# Youth housing accessibility

Python research on rental accessibility and the economics of sharing for young employees in thirteen Czech regional capitals.

This is the lean code/results checkout: core implementation, mathematical tests, configurations, processed inputs, compact numerical outputs and vector figures. Raw download caches, literature PDFs, report collections, delivery ZIPs and frozen archive copies remain outside Git.

## Use

```bash
python -m pip install -e ".[dev,report]"
python -m pytest -q
python -m unittest discover -s panel_work/frontier_feasibility_2026-12-08/tests -v
```

Rebuild the frontier from the included processed inputs:

```bash
python panel_work/frontier_feasibility_2026-12-08/scripts/build.py
python panel_work/frontier_feasibility_2026-12-08/scripts/summarize.py
python panel_work/frontier_feasibility_2026-12-08/scripts/figures.py
```

## Layout

- `src/youth_housing/`: rental arithmetic, payroll, quantile bounds, subgroup LPs, robustness, decomposition and reconstruction.
- `tests/`: mathematical/unit tests; the full archive-preservation suite stays with the local master archive.
- `config/`: maintained specifications and plotting settings.
- `data/processed/`: original 2025 inputs/results; `results/main/`: compact publication tables and vector figures.
- `panel_work/data/processed/`: annual historical inputs; later module folders retain detailed results as Parquet.
- `panel_work/frontier_feasibility_2026-12-08/`: exact savings/area frontiers, complete numerical outputs, required-versus-available savings and F1–F3 PDFs.
- `data/manifest.csv`, `panel_work/download_manifest.json` and frontier `input_provenance/`: source URLs, hashes and input-convention reconciliation.

The original rounded 2025 benchmark, manuscript-displayed knots and full-precision annual XLSX analysis are separate conventions. Historical and annual subgroup results remain conditional/exploratory; their scientific validation gates are closed. Identification bounds are not confidence intervals. Continuous floor-area frontiers are accounting counterfactuals, with no verified market-size supply domain. No earnings means enter the quantile LP restrictions.

No numerical research result was changed for this checkout. `CORE_SOURCE_MANIFEST.json` records hashes of the unchanged files selected from the canonical local project. No redistribution licence is asserted for third-party inputs; original source terms remain applicable.
