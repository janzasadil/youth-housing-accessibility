"""One cached official CPI source, used only for descriptive currency conversion."""
from datetime import datetime,timezone
from fractions import Fraction as Q
import json
import re

from bs4 import BeautifulSoup
import pandas as pd
import requests

from .historical import digest,write_table
from .panel_conditional import tagged

URL='https://csu.gov.cz/statistika/inflation_rate'


def cpi(root,base,acquire=False):
    folder=base/'sources';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'csu_cpi_base_indices.html';manifest=folder/'cpi_manifest.json'
    if not path.exists():
        if not acquire:raise FileNotFoundError('Acquire and verify the official CPI source with --acquire-cpi first')
        response=requests.get(URL,timeout=60);response.raise_for_status()
        path.write_bytes(response.content)
        record=dict(source_id='csu_national_all_households_cpi_2025_base',url=URL,resolved_url=response.url,
            retrieved_at_utc=datetime.now(timezone.utc).isoformat(),sha256=digest(path),bytes=path.stat().st_size,
            use='descriptive savings conversion only; excluded from every accessibility/margin input')
        manifest.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    record=json.loads(manifest.read_text(encoding='utf-8'));assert digest(path)==record['sha256']
    soup=BeautifulSoup(path.read_bytes(),'html.parser')
    text=soup.get_text(' ',strip=True)
    assert re.search(r'average of 2025\s*=\s*100',text,re.I)
    candidates=[]
    for table in soup.find_all('table'):
        rows=[]
        for tr in table.find_all('tr'):
            cells=[c.get_text(' ',strip=True).replace('\xa0','') for c in tr.find_all(['td','th'])]
            if len(cells)==14 and cells[0] in [str(y) for y in range(2019,2026)]:rows.append(cells)
        if len(rows)==7:candidates.append(rows)
    if len(candidates)!=1:raise ValueError('Official annual base-index table is not uniquely identified')
    rows=[]
    for cells in candidates[0]:
        year=int(cells[0]);annual=Q(cells[-1].replace(',','.'))
        months=[Q(x.replace(',','.')) for x in cells[1:13]]
        assert abs(annual-sum(months)/12)<=Q(1,10)
        if year==2025:assert annual==100
        rows.append(dict(year=year,cpi_annual_average_2025_100=float(annual),cpi_exact=str(annual),
            factor_to_2025_czk=float(100/annual),factor_exact=str(100/annual),
            source_id=record['source_id'],source_sha256=record['sha256'],source_url=URL,
            published_precision='one decimal CPI index point',period='calendar-year average; national all-households CPI',
            applied_to_accessibility_or_margin=False))
    result=tagged(pd.DataFrame(rows).sort_values('year'))
    write_table(base/'data','cpi_deflators',result)
    return result
