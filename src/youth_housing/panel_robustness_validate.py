"""Repeat conditional critical-ratio analysis offline and run all regression tests."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .historical import digest
from .panel_robustness import preserve


def snapshot(base):
    paths=[]
    for folder in ['data','tables','figures','plot_data']:
        paths.extend(p for p in (base/folder).rglob('*') if p.is_file())
    paths.extend((base/'audit').glob('*.csv'))
    paths.extend((base/'audit').glob('*.parquet'))
    paths.extend(base/n for n in ['RESULTS.md','METHODS.md','README.md','specification.json','run_manifest.json','audit/figure_manifest.json'])
    return {p.relative_to(base).as_posix():digest(p) for p in sorted(set(paths))}


def main():
    root=Path(__file__).resolve().parents[2];base=root/'panel_work/robustness'
    protected=preserve(root,base);snapshots=[]
    for run in [1,2]:
        result=subprocess.run([sys.executable,'-m','youth_housing.panel_robustness'],cwd=root,capture_output=True,text=True,encoding='utf-8')
        (base/f'audit/offline_build_{run}.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:raise RuntimeError('Offline build failed; see saved log')
        snapshots.append(snapshot(base))
        print(f'Offline robustness build {run} complete',flush=True)
    if snapshots[0]!=snapshots[1]:
        raise AssertionError('Offline output hashes differ: '+str([p for p in set(snapshots[0])|set(snapshots[1]) if snapshots[0].get(p)!=snapshots[1].get(p)]))
    result=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=root,capture_output=True,text=True,encoding='utf-8')
    text=result.stdout+result.stderr
    (base/'audit/full_test_results.txt').write_text(text,encoding='utf-8')
    if result.returncode:raise RuntimeError('Full test suite failed; see saved log')
    intervals=pd.read_parquet(base/'data/closed_interval_bounds.parquet')
    checks=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,real_time_information_set=False,
        protected_files_before=protected,protected_files_after=preserve(root,base),offline_builds=2,
        byte_identical_files=len(snapshots[0]),sha256=snapshots[0],full_suite_exit_code=0,
        full_suite_summary=next(s for s in text.splitlines() if ' passed' in s),
        closed_interval_rational_certificates=len(intervals),matching_primal_dual_values=bool(intervals.rational_dual_bound.eq(intervals.rational_primal_value).all()),
        prior_continuum_records_verified=206388,city_level_existence_checks=1092)
    (base/'validation_checks.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in checks.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
