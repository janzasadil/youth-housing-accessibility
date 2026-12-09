"""Offline reproducibility and preservation checks for the conditional mode."""
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from .historical import digest
from .panel_conditional import protect_prior


def snapshot(base):
    paths = []
    for folder in ['data', 'tables', 'anomalies', 'plot_data', 'figures']:
        paths.extend(p for p in (base / folder).rglob('*') if p.is_file())
    paths.extend((base / 'audit').glob('*.csv'))
    paths.extend((base / 'audit').glob('*.parquet'))
    paths.append(base / 'audit/figure_manifest.json')
    paths.extend(base / n for n in ['CONDITIONAL_RESULTS.md', 'ANOMALY_INVESTIGATION.md',
                                  'DATA_DICTIONARY.md', 'provisional_specification.json'])
    return {p.relative_to(base).as_posix(): digest(p) for p in sorted(set(paths))}


def main():
    root = Path(__file__).resolve().parents[2]
    base = root / 'panel_work/conditional'
    protected = protect_prior(root, base)
    snapshots = []
    for run in [1, 2]:
        result = subprocess.run([sys.executable, '-m', 'youth_housing.panel_conditional'],
                                cwd=root, capture_output=True, text=True, encoding='utf-8')
        (base / f'audit/offline_build_{run}.txt').write_text(
            result.stdout + result.stderr, encoding='utf-8')
        if result.returncode:
            raise RuntimeError(f'Offline build {run} failed; see saved log')
        snapshots.append(snapshot(base))
    if snapshots[0] != snapshots[1]:
        changed = sorted(k for k in set(snapshots[0]) | set(snapshots[1])
                         if snapshots[0].get(k) != snapshots[1].get(k))
        raise AssertionError(f'Offline output hashes differ: {changed}')
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=root,
                            capture_output=True, text=True, encoding='utf-8')
    log = result.stdout + result.stderr
    (base / 'audit/full_test_results.txt').write_text(log, encoding='utf-8')
    if result.returncode:
        raise RuntimeError('Test suite failed; see saved log')
    checks = dict(status='conditional_exploratory', scientifically_validated=False,
                  strict_historical_gate_open=False, real_time_information_set=False,
                  preserved_files_verified=protect_prior(root, base),
                  preserved_files_before=protected, offline_builds=2,
                  byte_identical_outputs=len(snapshots[0]), output_sha256=snapshots[0],
                  full_suite_exit_code=result.returncode,
                  full_suite_summary=next(s for s in log.splitlines() if ' passed' in s),
                  established_method_comparisons=len(pd.read_parquet(
                      base / 'audit/established_method_reconciliation.parquet')),
                  original_strict_result_rows=len(pd.read_parquet(
                      root / 'panel_work/results/historical_existing_methods.parquet')))
    assert checks['original_strict_result_rows'] == 0
    (base / 'validation_checks.json').write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in checks.items() if k != 'output_sha256'}, indent=2))


if __name__ == '__main__':
    main()
