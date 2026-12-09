"""Two offline historical decomposition builds, preservation and full regression suite."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .historical import digest
from .panel_decomposition import preserve


def snapshot(base):
    paths=[]
    for folder in ['data','tables','diagnostics','figures','plot_data','sources']:
        paths.extend(p for p in (base/folder).rglob('*') if p.is_file())
    paths.extend((base/'audit').glob('*.csv'))
    paths.extend((base/'audit').glob('*.parquet'))
    paths.extend(base/n for n in ['RESULTS.md','METHODS.md','README.md','specification.json','run_manifest.json','audit/figure_manifest.json'])
    return {p.relative_to(base).as_posix():digest(p) for p in sorted(set(paths))}


def main():
    root=Path(__file__).resolve().parents[2];base=root/'panel_work/decomposition'
    protected=preserve(root,base);hashes=[]
    for run in [1,2]:
        result=subprocess.run([sys.executable,'-m','youth_housing.panel_decomposition'],cwd=root,capture_output=True,text=True,encoding='utf-8')
        (base/f'audit/offline_build_{run}.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:raise RuntimeError('Offline decomposition build failed; see saved log')
        hashes.append(snapshot(base));print(f'Offline decomposition build {run} complete',flush=True)
    if hashes[0]!=hashes[1]:
        raise AssertionError('Offline output hashes differ: '+str([p for p in set(hashes[0])|set(hashes[1]) if hashes[0].get(p)!=hashes[1].get(p)]))
    result=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=root,capture_output=True,text=True,encoding='utf-8')
    text=result.stdout+result.stderr
    (base/'audit/full_test_results.txt').write_text(text,encoding='utf-8')
    if result.returncode:raise RuntimeError('Full test suite failed; see saved log')
    d=pd.read_parquet(base/'data/accessibility_decomposition.parquet')
    m=pd.read_parquet(base/'data/margin_decomposition.parquet')
    a=pd.read_parquet(base/'audit/observed_year_reconciliation.parquet')
    checks=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,real_time_information_set=False,
        protected_files_before=protected,protected_files_after=preserve(root,base),offline_builds=2,byte_identical_files=len(hashes[0]),sha256=hashes[0],
        full_suite_exit_code=0,full_suite_summary=next(s for s in text.splitlines() if ' passed' in s),
        counterfactual_evaluations=9048,shapley_rows=len(d),margin_rows=len(m),observed_reconciliations=len(a),
        shapley_residual_max=float(d.reconciliation_residual.abs().max()),margin_residual_max=float(m.reconciliation_residual.abs().max()),
        observed_max_absolute_error=float(a.max_absolute_error.max()),counterfactuals_interpolated=False,
        cpi_in_accessibility_or_margin=False)
    (base/'validation_checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in checks.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
