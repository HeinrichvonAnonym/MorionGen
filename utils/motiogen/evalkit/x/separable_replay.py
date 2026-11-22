"""Replay every registered time-local prior with its exact frame factorization.

The other seven configurations retain their original receipts. No candidate is
chosen by its measurement error or by which numerical parameterization scores
better. The complete original grid and all prior failures stay traceable.
"""
import json
from pathlib import Path
import time
import numpy as np

from .balance_diagnostic import solve
from .bandwidth import common_pair
from .common import ROOT,save_json,sha256,stamp
from .experiment import load_pilot_contacts
from .registry import grid
from .scoring import score_record
from .wrench import WrenchSeries,required_wrench


def run(pilot,reference,output):
    pilot,reference,output=map(Path,(pilot,reference,output));tick=time.monotonic()
    if output.exists():raise FileExistsError('Preserve prior numerical replay versions')
    previous=json.loads((pilot/'pilot.json').read_text());reg=json.loads((pilot/'registration.json').read_text())
    meta=json.loads(reference.with_suffix('.json').read_text());config_path=ROOT/'config/evalkit_x_20261122/han_method_pilot.json';cfg=json.loads(config_path.read_text())
    if not previous['complete_grid']or len(previous['results'])!=13:raise ValueError('Keep the complete original grid before exact replay')
    if meta['dataset']!='han'or reg['reference_sha256']!=sha256(reference)or meta['arrays_sha256']!=sha256(reference)or reg['config_sha256']!=sha256(config_path):raise ValueError('Fixed Han diagnostic input binding differs')
    output.mkdir(parents=True)
    for name in ['registration.json','given_contacts.npz','given_contacts.json','measured_foot_wrenches.npz','measured_foot_wrenches.json','gold_baseline.json','gold_id','gold_loads','physical_joint_map.npz','physical_joint_map.json','physics_only.npz','physics_only.json','physics_diagnostic.json','physics_failure.json']:
        p=pilot/name
        if p.exists():(output/name).symlink_to(p,target_is_directory=p.is_dir())
    save_json(output/'numerical_replay_registration.json',dict(time=stamp(),original_pilot=str(pilot),original_pilot_sha256=sha256(pilot/'pilot.json'),
        rule='Replay all six non-temporal physical-prior configurations, regardless of previous success or score; preserve legacy and all temporal results',
        same_objective_constraints_weights_tolerances_reference_contact_and_bandwidth=True,
        same_quadrature_objective=True,nonunique_optimum_caveat='Equivalent objective need not select identical contact loads at nonunique optima',
        method_selection_performed=False,external_prediction=False))
    gold=WrenchSeries.load(pilot/'measured_foot_wrenches.npz');contacts=load_pilot_contacts(pilot,gold,cfg)
    with np.load(reference)as d:
        times=d['times'];ff,mm,cc=required_wrench(**{key:d[key]for key in ['times','centers','rotations','masses','inertias_body','gravity']})
    sl=slice(reg['window']['first_frame'],reg['window']['last_frame']+1);times=times[sl];f,m,com=ff[sl],mm[sl],cc[sl]
    with np.load(pilot/'physical_joint_map.npz')as d:mapping=d['map'];offset=d['offset']
    by_id={r['id']:r for r in previous['results']};rows=[]
    contact=np.stack([c.active for c in contacts],axis=1);index=np.minimum(np.rint((gold.times-times[0])*250).astype(int),len(times)-1)
    for entry in grid():
        name=entry['id'];family=entry['family'];start=time.monotonic()
        if family not in ('minimum_contact_wrench','minimum_joint_moment'):
            (output/name).symlink_to(pilot/name,target_is_directory=True)
            row=dict(by_id[name],numerical_origin='original_coupled_result_preserved')
        else:
            dest=output/name;dest.mkdir()
            try:
                p,rf,rm=solve(times,f,m,com,contacts,meta['bw_N'],meta['height_m'],family,entry['weight'],mapping,offset)
                p.save(dest/'prediction.npz');g,q=common_pair(gold,p,cfg['bandwidth_rule'],meta['bw_N'],gold.times)
                loaded=np.stack([g.force[:,c]@np.asarray(d['plane_normal'])>=cfg['bandwidth_rule']['cop_min_normal_force_bw']*meta['bw_N']for c,d in enumerate(g.contacts)],axis=1)
                s=score_record(g,q,dict(window=np.ones(len(g.times),bool),contact=contact[index],loaded=loaded,events=[]),meta['bw_N'],meta['height_m'])
                old_path=pilot/name/'prediction.npz';comparison=None
                if old_path.exists():
                    old=WrenchSeries.load(old_path)
                    comparison=dict(previous_objective=old.metadata['objective_cost'],replay_objective=p.metadata['objective_cost'],
                        difference=p.metadata['objective_cost']-old.metadata['objective_cost'])
                row=dict(entry,status='diagnostic_scored',metrics=s['metrics'],failures=s['failures'],partial_metrics_pass=all(v['status']!='failed'for v in s['metrics']),
                    force_closure_rms_bw=float(np.sqrt(np.mean(np.sum(rf**2,axis=1)))/meta['bw_N']),moment_closure_rms_Nm=float(np.sqrt(np.mean(np.sum(rm**2,axis=1)))),
                    objective_comparison=comparison,numerical_origin='exact_time_separable_same_registered_objective',
                    previous_status=by_id[name]['status'],formal_record_pass=None,elapsed_s=time.monotonic()-start)
                save_json(dest/'diagnostic.json',row)
            except Exception as exc:
                row=dict(entry,status='pipeline_failure',error=type(exc).__name__+': '+str(exc),previous_status=by_id[name]['status'],formal_record_pass=None,elapsed_s=time.monotonic()-start)
                save_json(dest/'failure.json',row)
        rows.append(row)
        result=dict(status='Han_complete_grid_exact_separable_replay_not_formal_acceptance',source_original_id=meta['source_original_id'],results=rows,
            complete_grid=len(rows)==13,candidates_expected=13,window=reg['window'],formal_groups_passed=0,method_selection_performed=False,
            external_prediction=False,previous_failures_preserved=True,elapsed_s=time.monotonic()-tick)
        save_json(output/'pilot.json',result);print(json.dumps({k:row.get(k)for k in ['id','status','numerical_origin','elapsed_s']}),flush=True)
    return result
