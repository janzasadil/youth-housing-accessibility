"""Repeat the conditional subgroup build and test preserved numerical results."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .historical import digest
from .panel_subgroup import preserve


def snapshot(base):
    paths=[]
    for folder in ['data','tables','figures','plot_data']:
        paths.extend(p for p in (base/folder).rglob('*') if p.is_file())
    paths.extend((base/'audit').glob('*.csv'))
    paths.extend((base/'audit').glob('*.parquet'))
    paths.extend([base/'RESULTS.md',base/'METHODS.md',base/'run_manifest.json',base/'audit/figure_manifest.json'])
    return {p.relative_to(base).as_posix():digest(p) for p in sorted(set(paths))}


def main():
    root=Path(__file__).resolve().parents[2];base=root/'panel_work/subgroup'
    before=snapshot(base);protected=preserve(root,base)
    result=subprocess.run([sys.executable,'-m','youth_housing.panel_subgroup'],cwd=root,capture_output=True,text=True,encoding='utf-8')
    (base/'audit/repeated_build.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError('Repeated build failed; see saved log')
    after=snapshot(base)
    if before!=after:
        changed=[p for p in set(before)|set(after) if before.get(p)!=after.get(p)]
        raise AssertionError('Repeated output hashes differ: '+str(sorted(changed)))
    result=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=root,capture_output=True,text=True,encoding='utf-8')
    text=result.stdout+result.stderr
    (base/'audit/full_test_results.txt').write_text(text,encoding='utf-8')
    if result.returncode:raise RuntimeError('Full test suite failed; see saved log')
    partition=pd.read_parquet(base/'data/threshold_partition.parquet')
    checks=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,
        real_time_information_set=False,protected_files_before=protected,protected_files_after=preserve(root,base),
        repeated_build_byte_identical_files=len(after),sha256=after,full_suite_exit_code=0,
        full_suite_summary=next(s for s in text.splitlines() if ' passed' in s),
        continuum_rows=len(partition),rational_lower_certificates=int(partition.lower_exact.ne('').sum()),
        rational_upper_certificates=int(partition.upper_exact.ne('').sum()),
        unresolved_signs=int(partition.positive_lower_status.eq('unresolved_numerical').sum()),
        compatible_annual_cases=int(pd.read_parquet(base/'audit/compatibility.parquet').compatible.sum()))
    (base/'validation_checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in checks.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
