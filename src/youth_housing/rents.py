import numpy as np
import pandas as pd
import openpyxl
from .acquire import source_path


def clean_rents(root, cfg, mapping):
    m = mapping["mf"]
    wb = openpyxl.load_workbook(source_path(root, m["source_id"]), data_only=True, read_only=True)
    sheet = wb[m["sheet"]]
    if sheet.max_column != m["expected_columns"]:
        raise ValueError("MF schema changed")
    for spec in m["classes"].values():
        if sheet[f'{spec["rent_column"]}1'].value != m["rent_header"]:
            raise ValueError("Unexpected MF rent header")
    records = []
    for i, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), 2):
        region, cadastral, municipality, code = row[:4]
        if not municipality or code is None:
            raise ValueError(f"Missing geographic key at row {i}")
        level = "cadastral" if cadastral is not None else "municipality"
        for k, spec in m["classes"].items():
            idx = openpyxl.utils.column_index_from_string(spec["class_column"]) - 1
            if row[idx] != k:
                raise ValueError(f"Unexpected size class at row {i}")
            vals = {name: row[openpyxl.utils.column_index_from_string(spec[col])-1]
                    for name, col in [("rent_m2", "rent_column"), ("rent_lo", "lo_column"), ("rent_hi", "hi_column")]}
            code_text = code.strip() if isinstance(code, str) else str(int(code))
            records.append(dict(snapshot=cfg["snapshot"], geo_id=code_text, geo_level=level,
                                geo_name=cadastral or municipality, region=region,
                                municipality_id=None if cadastral else code_text,
                                municipality_name=municipality, size_class=k, building_type=m["building_type"],
                                reference_area_m2=np.nan, source_id=m["source_id"], source_row=i, **vals))
    frame = pd.DataFrame(records)
    for col in ["rent_m2", "rent_lo", "rent_hi"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    keys = ["snapshot", "geo_level", "geo_id", "size_class", "building_type"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate MF keys")
    valid = frame.rent_m2.notna()
    if not np.isfinite(frame.loc[valid, "rent_m2"]).all() or (frame.loc[valid, "rent_m2"] <= 0).any():
        raise ValueError("Invalid positive rent")
    # Names are not national keys: distinct municipalities can share a region/name.
    collision = frame.groupby(["region", "municipality_name"]).geo_level.nunique()
    collision[collision > 1].to_csv(root / "audit/geography_name_collisions.csv")
    frame.to_parquet(root / "data/processed/rents.parquet", index=False)
    wb.close()
    return frame


def city_summaries(rents, cfg):
    required = {1, 2, 3}
    good = rents[rents.rent_m2.notna()]
    common = good[good.size_class.isin(required)].groupby(["geo_level", "geo_id"]).size_class.nunique()
    ids = set(common[common == len(required)].index)
    eligible = good[[tuple(x) in ids for x in good[["geo_level", "geo_id"]].itertuples(index=False, name=None)]]
    summaries = []
    for city in cfg["cities"]:
        sample = eligible[eligible.municipality_name == city]
        if sample.empty:
            raise ValueError(f"Missing predefined city: {city}")
        if sample.region.nunique() != 1 or set(sample.geo_level) != {"cadastral"}:
            raise ValueError(f"Ambiguous city grouping: {city}")
        for k, group in sample.groupby("size_class"):
            summaries.append(dict(snapshot=cfg["snapshot"], geo_level="city_summary", geo_id="city-name:"+city,
                                  city_id="city-name:"+city, geo_name=city, municipality_name=city,
                                  municipality_id=None, size_class=k, rent_m2=group.rent_m2.median(),
                                  rent_q25=group.rent_m2.quantile(.25), rent_q75=group.rent_m2.quantile(.75),
                                  common_geo_n=group.geo_id.nunique(), source_id="mf_2025"))
    return eligible, pd.DataFrame(summaries)
