"""Additive historical source acquisition with immutable, hash-named downloads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

MF_PAGE = "https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/cenova-mapa-infografika"


def acquire(root):
    base = root/"panel_work"
    raw = base/"raw"; raw.mkdir(parents=True,exist_ok=True)
    manifest_path = base/"download_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else []
    by_url = {r["url"]:r for r in previous if r.get("status")=="ok"}

    def fetch(spec):
        sid,url,role = spec
        if url in by_url:
            old = by_url[url]
            if hashlib.sha256((root/old["path"]).read_bytes()).hexdigest()!=old["sha256"]:
                raise ValueError("Cached source hash changed: "+url)
            return old
        try:
            response = requests.get(url,timeout=45)
            response.raise_for_status()
            content = response.content
            suffix = Path(url.split("?")[0]).suffix or ".html"
            if suffix==".html" and "Stránka nenalezena" in response.text:
                raise ValueError("HTTP 200 soft-404 page")
            if suffix==".pdf" and not content.startswith(b"%PDF"):
                raise ValueError("Response is not PDF")
            if suffix==".xlsx" and not content.startswith(b"PK"):
                raise ValueError("Response is not XLSX")
            digest = hashlib.sha256(content).hexdigest()
            path = raw/f"{sid}_{digest[:12]}{suffix}"
            if path.exists() and path.read_bytes()!=content:
                raise ValueError("Immutable raw file differs")
            if not path.exists(): path.write_bytes(content)
            return dict(source_id=sid,url=url,role=role,status="ok",path=path.relative_to(root).as_posix(),
                sha256=digest,bytes=len(content),retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                final_url=response.url,last_modified_header=response.headers.get("Last-Modified"),
                etag=response.headers.get("ETag"),redistribution="unverified; local use only")
        except Exception as exc:
            return dict(source_id=sid,url=url,role=role,status="failed",error=str(exc))

    landing = fetch(("mf_archive",MF_PAGE,"archive and July 2026 revision announcement"))
    if landing["status"]!="ok": raise RuntimeError(landing)
    soup = BeautifulSoup((root/landing["path"]).read_bytes(),"html.parser")
    urls = sorted(set(urljoin(MF_PAGE,a["href"]) for a in soup.find_all("a",href=True) if ".xlsx" in a["href"]))
    specs = [("mf_"+Path(u).stem,u,"MF historical release; vintage unclassified pending workbook audit") for u in urls]
    specs += [(f"ispv_{year}_{sector}",f"https://www.ispv.cz/archiv/CR_{str(year)[2:]}4_{sector}.pdf",f"annual {year} {sector} earnings report")
              for year in range(2019,2026) for sector in ["MZS","PLS"]]
    specs += [(f"ispv_{year}_{sector}_xlsx",f"https://www.ispv.cz/archiv/CR_{str(year)[2:]}4_{sector}.xlsx",f"annual {year} {sector} official machine-readable earnings workbook")
              for year in range(2019,2026) for sector in ["MZS","PLS"]]
    specs += [("ispv_results","https://www.ispv.cz/vysledky.html","earnings archive and methodology"),
              ("mf_methodology","https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/metodika","MF reference anchor methodology"),
              ("mf_faq","https://mf.gov.cz/cs/rozpoctova-politika/podpora-projektoveho-rizeni/cenova-mapa/otazky-a-odpovedi","MF revision and comparability questions"),
              ("decree_456","https://www.e-sbirka.cz/sb/2024/456","primary rent decree"),
              ("ispv_current_json","https://data.mpsv.cz/od/soubory/ispv-charakteristika/ispv-charakteristika.json","current open data; verify period"),
              ("tax_2021","https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/dotazy-a-odpovedi/dan-z-prijmu-ze-zavisle-cinnosti/aktualni-dotazy-a-odpovedi-2020-2021","official tax reform and credits"),
              ("tax_2022","https://financnisprava.gov.cz/cs/dane/dane/dan-z-prijmu/informace-stanoviska-a-sdeleni/2022/zmeny-v-zakone-o-danich-z-prijmu-FO-2022","official 2022 credit"),
              ("social_2024","https://mpsv.gov.cz/socialni-pojisteni-v-roce-2024","official insurance change")]
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = [landing]+list(pool.map(fetch,specs))
    records += [r for r in previous if r["source_id"] not in {x["source_id"] for x in records}]
    manifest_path.write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Sources: {sum(r['status']=='ok' for r in records)} successful, {sum(r['status']!='ok' for r in records)} failed")
    for r in records:
        if r["status"]!="ok": print(r["source_id"],r["error"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    acquire(Path(__file__).resolve().parents[2])
