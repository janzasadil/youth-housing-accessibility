# Youth housing accessibility in Czechia

**[Read the paper (PDF): Shared Housing and Rental Affordability](Zasadil_2026_Shared_Housing_and_Rental_Affordability.pdf)**

Python research code and results on rental affordability among young employees in 13 Czech regional capitals. The study examines rent savings from sharing and derives bounds on accessibility gains from published earnings quantiles.

## Installation and tests

```bash
python -m pip install -e ".[dev,report]"
python -m pytest -q
python -m unittest discover -s panel_work/frontier_feasibility_2026-12-08/tests -v
```

## Reproducing the savings frontiers

```bash
python panel_work/frontier_feasibility_2026-12-08/scripts/build.py
python panel_work/frontier_feasibility_2026-12-08/scripts/summarize.py
python panel_work/frontier_feasibility_2026-12-08/scripts/figures.py
```

## Repository structure

- `src/youth_housing/`: research implementation
- `tests/`: mathematical and unit tests
- `config/`: research specifications
- `data/processed/`: processed inputs
- `results/main/`: tables and figures
- `panel_work/`: historical analysis and savings frontiers

## Research scope

Identification bounds exclude sampling uncertainty. Historical and annual subgroup results remain exploratory. Floor area frontiers represent hypothetical arrangements without establishing market availability.

Data sources, hashes and numerical conventions are documented in the repository manifests. Third-party data remain subject to their original source terms.
