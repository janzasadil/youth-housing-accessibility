import argparse
from pathlib import Path
import yaml
from .acquire import acquire


def main():
    parser = argparse.ArgumentParser(description="2025 Czech rental-entry benchmark study")
    parser.add_argument("--config", default="config/study.yaml")
    parser.add_argument("--stage", choices=["acquire", "clean", "analyze", "render", "validate", "all"], default="all")
    parser.add_argument("--refresh", action="store_true", help="Retrieve new raw versions; never overwrite existing bytes")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    root = config_path.parent.parent
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mapping = yaml.safe_load((root / "config/source_mappings.yaml").read_text(encoding="utf-8"))
    for folder in ["data/processed", "audit", "results/plot_data", "results/figures", "results/tables", "report"]:
        (root / folder).mkdir(parents=True, exist_ok=True)
    if args.stage in ("acquire", "all"):
        acquire(root, args.refresh)
    if args.stage in ("clean", "all"):
        from .rents import clean_rents, city_summaries
        from .earnings import clean_earnings
        rents = clean_rents(root, cfg, mapping)
        eligible, cities = city_summaries(rents, cfg)
        eligible.to_parquet(root / "data/processed/common_support_rents.parquet", index=False)
        cities.to_parquet(root / "data/processed/city_rents.parquet", index=False)
        clean_earnings(root, cfg, mapping)
        print(f"Cleaned {len(rents):,} rent-class rows; {len(cities)//4} city summaries")
    if args.stage in ("analyze", "all"):
        from .analysis import analyze
        analyze(root, cfg)
    if args.stage in ("render", "all"):
        from .figures import render
        from .report import write_report
        render(root, cfg)
        write_report(root, cfg)
    if args.stage in ("validate", "all"):
        from .validation import validate
        validate(root, cfg)
    print("SKIP optional history, alternative earnings bands and geometry: core cross-section prioritised; F4 uses ranked plots")


if __name__ == "__main__":
    main()
