import json
import numpy as np
import pandas as pd
from .acquire import source_path
from .tax import gross_to_net_2025


def clean_earnings(root, cfg, mapping):
    m = mapping["ispv"]
    records = json.loads(source_path(root, m["source_id"]).read_text(encoding="utf-8-sig"))[m["array"]]
    knots, groups = [], []
    for gid, spec in cfg["earnings_groups"].items():
        matches = [r for r in records if r["kategorie"] == m["category"] and r["obdobi"] == cfg["earnings_period"]
                   and r["sfera"] == spec["sector"] and r["nazevKriteriumKategorie"] == spec["age_group"]]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one ISPV record for {gid}, got {len(matches)}")
        r = matches[0]
        gross = np.array([r[field] for field in m["quantiles"]], dtype=float)
        if not np.isfinite(gross).all() or (gross <= 0).any() or (np.diff(gross) < 0).any():
            raise ValueError("Invalid ISPV earnings knots")
        net = gross_to_net_2025(gross)
        for (field, p), g, n in zip(m["quantiles"].items(), gross, net):
            knots.append(dict(earnings_group=gid, period=r["obdobi"], sector=r["sfera"], age_group=r["nazevKriteriumKategorie"],
                              p=p, gross_czk=g, net_benchmark_czk=n, source_field=field, source_id=m["source_id"]))
        groups.append(dict(earnings_group=gid, label=spec["label"], period=r["obdobi"], sector=r["sfera"],
                           age_group=r["nazevKriteriumKategorie"], adjusted_count_thousands=r["prepocitanyPocet"],
                           gross_mean_czk=r["prumer"], source_id=m["source_id"]))
    knots, groups = pd.DataFrame(knots), pd.DataFrame(groups)
    knots.to_parquet(root / "data/processed/earnings_quantiles.parquet", index=False)
    groups.to_parquet(root / "data/processed/earnings_groups.parquet", index=False)
    return knots, groups
