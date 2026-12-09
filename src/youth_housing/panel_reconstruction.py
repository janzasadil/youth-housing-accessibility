"""Controlled reconstruction benchmarking; all earlier scientific gates remain closed."""
import argparse
from pathlib import Path
import json

from .reconstruction_experiment import preserve,prespecify


def run(root,stage):
    base=root/'panel_work/reconstruction';base.mkdir(exist_ok=True)
    preserve(root,base);cfg=prespecify(root,base)
    if stage in ['all','fits']:
        from .reconstruction_historical import historical_fits
        historical_fits(root,base,cfg)
    if stage in ['all','sharp']:
        from .reconstruction_historical import historical_sharp
        historical_sharp(root,base,cfg)
    if stage in ['all','historical']:
        from .reconstruction_historical import historical_comparison
        historical_comparison(root,base,cfg)
    if stage in ['all','simulation']:
        from .reconstruction_simulation import simulate
        simulate(root,base,cfg)
    if stage in ['all','outputs']:
        from .reconstruction_outputs import outputs
        outputs(root,base,cfg)
    (base/'preservation_check.json').write_text(json.dumps(dict(status='conditional_exploratory',preserved_files=preserve(root,base),
        scientifically_validated=False,strict_historical_gate_open=False,real_time_information_set=False),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['all','fits','sharp','historical','simulation','outputs'],default='all')
    run(Path(__file__).resolve().parents[2],parser.parse_args().stage)
