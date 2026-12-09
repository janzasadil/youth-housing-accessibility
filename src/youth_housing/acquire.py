import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import openpyxl

MF_PAGE = "https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/cenova-mapa-infografika"
ISPV_PAGE = "https://data.mpsv.cz/web/data/ispv-charakteristika"
SOURCES = [
    ("mf_2025", "MF", "November 2025 revised reference rents", "https://mf.gov.cz/assets/attachments/2025-11-15_Cenova-mapa_v02.xlsx", "data/raw/mf/2025-11-15_Cenova-mapa_v02.xlsx", "2025-09-30; November release", MF_PAGE),
    ("ispv", "MPSV", "ISPV earnings characteristics", "https://data.mpsv.cz/od/soubory/ispv-charakteristika/ispv-charakteristika.json", "data/raw/ispv/ispv-charakteristika.json", "rok 2025", ISPV_PAGE),
    ("ispv_schema", "MPSV", "ISPV JSON schema", "https://data.mpsv.cz/od/soubory/ispv-charakteristika/ispv-charakteristika.schema.json", "data/raw/ispv/ispv-charakteristika.schema.json", "schema", ISPV_PAGE),
    ("mf_landing", "MF", "Rental workbook download manifest", MF_PAGE, "data/raw/context/mf_landing.html", "retrieval vintage", MF_PAGE),
    ("mf_methodology", "MF", "Rental methodology", "https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/metodika", "data/raw/context/mf_methodology.html", "updated 2026-04-17", MF_PAGE),
    ("mmr_summary", "MMR", "Housing availability report summary", "https://mmr.gov.cz/MMR/media/MMR-MMR/Dashboard%20bydlen%C3%AD/zodb_test/01_shrnuti.html", "data/raw/context/mmr_summary.html", "2024 outcomes; web edition", "https://mmr.gov.cz"),
    ("mmr_financial", "MMR", "Financial availability", "https://mmr.gov.cz/MMR/media/MMR-MMR/Dashboard%20bydlen%C3%AD/zodb_test/03_financni_dostupnost.html", "data/raw/context/mmr_financial.html", "web edition", "https://mmr.gov.cz"),
    ("tax_2025", "Financial Administration", "2025 personal income tax guidance", "https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/dotazy-a-odpovedi/dan-z-prijmu-fyzickych-osob/aktualne-k-dani-z-prijmu-fyzickych-osob-2025", "data/raw/context/tax_2025.html", "2025", "https://financnisprava.gov.cz"),
    ("health", "VZP", "Employer health contribution methodology", "https://www.vzp.cz/platci/informace/povinnosti-platcu-metodika/2-4-platce-pojistneho-zamestnavatel", "data/raw/context/health.html", "retrieval vintage", "https://www.vzp.cz"),
    ("minimum", "VZP", "Historical minimum assessment bases", "https://www.vzp.cz/platci/informace/obzp/minimalni-mzda", "data/raw/context/minimum.html", "2025 row", "https://www.vzp.cz"),
    ("social", "CSSZ", "2025 social contribution instructions", "https://eportal.cssz.gov.cz/cms/documents/e7d0eaf0-3062-a061-80bb-c39b0a11d2d2/PVPOJ_2025.pdf", "data/raw/context/social_2025.pdf", "2025", "https://www.cssz.cz"),
]


def acquire(root, refresh=False):
    manifest_path = root / "data/manifest.csv"
    old = {}
    if manifest_path.exists():
        with manifest_path.open(encoding="utf-8", newline="") as f:
            old = {r["source_id"]: r for r in csv.DictReader(f)}
    initial_path = root / "audit/acquisition_initial.json"
    initial = {r["source_id"]: r for r in json.loads(initial_path.read_text(encoding="utf-8"))} if initial_path.exists() else {}

    def fetch(source):
        sid, provider, title, url, relative, period, landing = source
        previous = old.get(sid, initial.get(sid, {}))
        path = root / previous.get("local_path", relative)
        timestamp = previous.get("retrieved_at_utc", "")
        if path.exists() and not refresh:
            content = path.read_bytes()
            if not timestamp:
                raise ValueError(f"Cached {sid} has no provenance; retrieve explicitly")
        else:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            content = response.content
            timestamp = datetime.now(timezone.utc).isoformat()
        digest = hashlib.sha256(content).hexdigest()
        if not refresh and previous.get("sha256") and previous["sha256"] != digest:
            raise ValueError(f"Checksum mismatch: {sid}")
        if relative.endswith(".xlsx"):
            if not content.startswith(b"PK"):
                raise ValueError("Invalid XLSX magic bytes")
            openpyxl.load_workbook(io.BytesIO(content), read_only=True).close()
        elif relative.endswith(".json"):
            json.loads(content)
        elif relative.endswith(".pdf") and not content.startswith(b"%PDF"):
            raise ValueError("Invalid PDF magic bytes")
        elif relative.endswith(".html") and b"<html" not in content.lower():
            raise ValueError("Invalid HTML source")
        if refresh and path.exists() and path.read_bytes() != content:
            path = path.with_name(path.stem + "_" + digest[:12] + path.suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)
        return dict(source_id=sid, provider=provider, title=title, landing_url=landing,
                    download_url=url, retrieved_at_utc=timestamp, reference_period=period,
                    release_or_revision="v02" if sid == "mf_2025" else "retrieval vintage; see raw file",
                    local_path=path.relative_to(root).as_posix(), sha256=digest, bytes=len(content),
                    licence_or_terms="Public official download; redistribution terms not verified",
                    notes="Raw files excluded from version control; downloads retained locally")

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, SOURCES))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Verified/acquired {len(records)} official sources")


def source_path(root, sid):
    with (root / "data/manifest.csv").open(encoding="utf-8", newline="") as f:
        records = [r for r in csv.DictReader(f) if r["source_id"] == sid]
    if len(records) != 1:
        raise ValueError(f"Missing or duplicate manifest source: {sid}")
    record = records[0]
    path = root / record["local_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Checksum mismatch: {sid}")
    return path
