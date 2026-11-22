#!/usr/bin/env python3
"""Reproduce physical-joint diagnostics on the pre-fixed five source cases."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.x.common import data_root,save_json,sha256,stamp
from motiogen.evalkit.x.joint_review import case as review


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',required=True);p.add_argument('--version',required=True);args=p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_]+',args.version):raise ValueError('Use a plain version identifier')
    disk=data_root(args.data_root);out=disk/'outputs/evalkit_x_20261122';pilot=out/'han_action_pilots_v1/index.json'
    destination=out/('joint_baselines_'+args.version)
    if destination.exists():raise FileExistsError('Use a new diagnostic version')
    destination.mkdir(parents=True);rows=[]
    logs=ROOT/'develop_logs/test_runs/20261122_x_v1'/('joint_'+args.version);logs.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for selected in json.loads(pilot.read_text())['results']:
        action=selected['action'];baseline=Path(selected['baseline']).parent;source=baseline.parent/'physical_clock'
        output=destination/action;row=dict(action=action,segment_id=selected['segment_id'],original_id=selected['original_id'],output=str(output))
        with (logs/(action+'.log')).open('w') as handle:
            completed=subprocess.run([str(disk/'envs/motiogen-x/bin/python'),str(ROOT/'python/scripts/evalkit_x.py'),
                '--data-root',str(disk),'joint-baseline','--source',str(source),'--baseline',str(baseline),'--output',str(output)],
                cwd=logs,env=env,stdout=handle,stderr=subprocess.STDOUT)
        if completed.returncode:row.update(status='pipeline_failure',exit_code=completed.returncode)
        else:
            result=json.loads((output/'joint_baseline.json').read_text())
            figure=review(output,ROOT/'develop_logs/notes'/('20261122_x_joint_'+args.version)/action)
            row.update(status=result['status'],frames=result['frames'],included_joints=result['included_joint_count'],
                finite=result['finite'],elapsed_s=result['elapsed_s'],max_pin_axis_interior_rmse_Nm=max(r['interior_rmse_Nm'] for r in result['pin_axis_id_comparison']),
                result_sha256=sha256(output/'joint_baseline.json'),figure=str(figure),source_review=selected['review'])
        rows.append(row)
        save_json(destination/'index.json',dict(time=stamp(),pilot_manifest_sha256=sha256(pilot),results=rows,formal_acceptance=False,
            no_real_X_prediction_or_parameter_selection=True))
        print(json.dumps(row,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
