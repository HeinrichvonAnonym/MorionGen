#!/usr/bin/env python3
"""Fixed action coverage diagnostics; no eligibility or method selection by residual."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root,save_json,sha256,stamp
from motiogen.evalkit.x.clock_audit import marker_match
from motiogen.evalkit.x.reference_clock import apply


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data-root',required=True);parser.add_argument('--version',default='v1');args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_]+',args.version):raise ValueError('Use a plain version identifier')
    disk=data_root(args.data_root);output=disk/'outputs/evalkit_x_20261122';inventory=output/'inventory_han.json'
    rows=json.loads(inventory.read_text())['inventory'];config=ROOT/'config/evalkit_x_20261122/action_pilots.json'
    if config.exists():
        selection=json.loads(config.read_text())
        if selection['inventory_sha256']!=sha256(inventory):raise ValueError('Pilot source inventory changed')
    else:
        cases=[]
        for action in ['static','walk','squat','balletsmalljump','treearms']:
            choices=[r for r in rows if r['action']==action]
            if not choices:raise ValueError('No provided reference for the predeclared action; retain as a construction task: '+action)
            selected=min(choices,key=lambda r:hashlib.sha256(r['segment_id'].encode()).hexdigest())
            cases.append(selected)
        selection=dict(time=stamp(),role='pipeline/source audit only; not a scientific acceptance cohort',
            inventory_sha256=sha256(inventory),selection='minimum SHA256(segment_id) within each predeclared action; no force, residual or prediction score used',cases=cases)
        save_json(config,selection)
    logs=ROOT/'develop_logs/test_runs/20261122_x_v1/action_pilots';logs.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    nimble=disk/'envs/motiogen-addb/bin/python';xpython=disk/'envs/motiogen-x/bin/python';results=[]
    entry=ROOT/'python/scripts/evalkit_x.py'
    def command(python,arguments,log):
        with log.open('w') as handle:
            subprocess.run([str(python),str(entry),'--data-root',str(disk),*map(str,arguments)],env=env,cwd=logs,stdout=handle,stderr=subprocess.STDOUT,check=True)
    for selected in selection['cases']:
        key=selected['segment_id'].replace(':','__');pilot_root=output/('han_action_pilots_'+args.version);base=pilot_root/key;source=base/'source'
        if base.exists():raise FileExistsError('Preserve pilot feedback: choose a new version for another run')
        base.mkdir(parents=True);result=dict(segment_id=selected['segment_id'],original_id=selected['original_id'],action=selected['action'])
        try:
            path=disk/'datasets/addbiomechanics_v1/files'/selected['file'];processing=output/'han_processing_headers'/(path.stem+'.json')
            command(nimble,['export-han','--source',path,'--trial',selected['trial'],'--pass-index',1,'--processing-audit',processing,'--output',source],logs/(key+'_export.log'))
            rawname=selected['source_original_id'].replace(':','_')+'.c3d'
            matches=list((disk/'datasets/groundlink_v1/raw').rglob(rawname))
            if len(matches)!=1:raise ValueError('Source original C3D identity is missing or ambiguous')
            used=source
            try:
                audit=base/'clock_audit.json';marker_match(matches[0],source/'source_markers.npz',audit)
                used=base/'physical_clock';apply(source,used,audit);result['clock']='source_optical_correspondence'
            except ValueError as exc:
                save_json(base/'clock_failure.json',dict(status='unresolved',error=str(exc),no_load_based_alignment=True))
                result['clock']='unresolved; supplied local clock retained for diagnostic only'
            baseline=base/'baseline'
            command(xpython,['gold-baseline','--source',used,'--output',baseline],logs/(key+'_baseline.log'))
            review=ROOT/('develop_logs/notes/20261122_x_action_pilots'+('' if args.version=='v1' else '_'+args.version))/key
            command(xpython,['review-case','--source',used,'--baseline',baseline,'--output',review],logs/(key+'_review.log'))
            result.update(status='diagnostic_not_qualified',baseline=str(baseline/'baseline.json'),review=str(review/'index.html'))
        except Exception as exc:
            result.update(status='pipeline_failure',error=type(exc).__name__+': '+str(exc))
        results.append(result);save_json(pilot_root/'index.json',dict(selection_sha256=sha256(config),results=results,formal_acceptance=False))
        print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
