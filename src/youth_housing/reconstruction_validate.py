"""Repeat complete offline benchmarking and validate preserved scientific artifacts."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .historical import digest
from .reconstruction_experiment import preserve


def snapshot(base):
    paths=[]
    for folder in ['historical','simulation','observational_equivalence','tables','diagnostics','figures','plot_data','fit_cache']:
        paths.extend(p for p in (base/folder).rglob('*') if p.is_file())
    paths.extend(base/n for n in ['models_historical.json','prespecification.json','preservation_check.json','run_manifest.json','README.md','METHODS.md','DECISIONS.md','RESULTS.md'])
    return {p.relative_to(base).as_posix():digest(p) for p in sorted(set(paths))}


def main():
    root=Path(__file__).resolve().parents[2];base=root/'panel_work/reconstruction';protected=preserve(root,base);hashes=[]
    audit=base/'audit';audit.mkdir(exist_ok=True)
    for run in [1,2]:
        result=subprocess.run([sys.executable,'-m','youth_housing.panel_reconstruction'],cwd=root,capture_output=True,text=True,encoding='utf-8')
        (audit/f'offline_build_{run}.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
        if result.returncode:raise RuntimeError('Full benchmark build failed; see saved log')
        hashes.append(snapshot(base));print(f'Offline benchmark build {run} complete',flush=True)
    if hashes[0]!=hashes[1]:
        changed=[p for p in set(hashes[0])|set(hashes[1]) if hashes[0].get(p)!=hashes[1].get(p)]
        raise AssertionError('Reproducibility hash mismatch: '+str(changed))
    result=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=root,capture_output=True,text=True,encoding='utf-8')
    log=result.stdout+result.stderr;(audit/'full_test_results.txt').write_text(log,encoding='utf-8')
    if result.returncode:raise RuntimeError('Full test suite failed; see saved log')
    sim=pd.read_parquet(base/'simulation/primary_results.parquet')
    anomalies=pd.read_parquet(base/'simulation/truth_inclusion_anomalies.parquet')
    checks=dict(status='conditional_exploratory',scientifically_validated=False,strict_historical_gate_open=False,real_time_information_set=False,
        protected_files_before=protected,protected_files_after=preserve(root,base),offline_builds=2,byte_identical_files=len(hashes[0]),sha256=hashes[0],
        full_suite_exit_code=0,full_suite_summary=next(s for s in log.splitlines() if ' passed' in s),historical_rows=335790,
        primary_simulation_rows=len(sim),truth_inclusion_anomalies=len(anomalies),population_not_sampling_experiment=True,
        deterministic_fit_cache_used=True,failed_fits_preserved=True)
    (base/'validation_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps({k:v for k,v in checks.items() if k!='sha256'},indent=2))


if __name__=='__main__':main()
