"""Freeze or verify the local presentation release source and publication artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
from . import __version__


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


def release(root,verify=False):
    target=root/f"release/v{__version__}/manifest.json"
    if verify:
        record=json.loads(target.read_text(encoding="utf-8"))
        failures=[name for name,expected in record["sha256"].items()
                  if not (root/name).is_file() or digest(root/name)!=expected]
        if failures:raise RuntimeError("Release differs: "+", ".join(failures))
        print(f"Version {record['version']}: {len(record['sha256'])} frozen files verified")
        return
    if target.exists():raise RuntimeError("Release manifest already exists; refusing to overwrite the frozen release")
    baseline=json.loads((root/"audit/publication_input_checksums.json").read_text(encoding="utf-8"))
    changed=[name for name,expected in baseline.items() if digest(root/name)!=expected]
    if changed:raise RuntimeError("Analytical results changed: "+", ".join(changed))
    files=[]
    for folder in ["src/youth_housing","tests","config","results/figures","results/tables","results/plot_data","data/processed"]:
        files.extend(p for p in (root/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    names=["VERSION","pyproject.toml","README.md","CHANGELOG.md","data/manifest.csv","results/summary.json",
           "report/research_note.template.md","report/research_note.md","report/research_note.html","report/references.bib",
           "output/pdf/research_note.pdf","audit/publication_input_checksums.json","audit/publication_readiness.md",
           "audit/publication_checks.json","audit/uncertainties.md","audit/sharing_methods.md","audit/data_dictionary.md","audit/pdf_layout.json",
           "audit/pre_revision/checksums.json","audit/pre_revision/summary.json","audit/baseline_preservation.json","audit/figure_sources.json","audit/figure_design.json","audit/figure_redesign_review.md",
           f"output/figure_exports_{__version__}.zip"]
    files.extend(root/name for name in names)
    checksums={p.relative_to(root).as_posix():digest(p) for p in sorted(set(files))}
    record=dict(version=__version__,status="frozen",date="2026-12-04",analytical_results_unchanged=True,sha256=checksums)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Frozen version {__version__}: {len(checksums)} files; analytical results unchanged")


def main():
    parser=argparse.ArgumentParser(description="Freeze or verify version 1.0.1")
    parser.add_argument("--verify",action="store_true",help="Verify an existing immutable release manifest")
    args=parser.parse_args()
    release(Path(__file__).resolve().parents[2],args.verify)


if __name__=="__main__":main()
