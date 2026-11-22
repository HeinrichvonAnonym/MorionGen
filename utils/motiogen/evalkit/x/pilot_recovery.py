"""Resume all registered candidates after an independent physics diagnostic fails."""
import json
from pathlib import Path
import time

import numpy as np

from .balance_diagnostic import solve as physics_solve
from .bandwidth import common_pair
from .common import ROOT,save_json,sha256,identity
from .experiment import legacy,load_pilot_contacts
from .joint_moments import build
from .registry import grid
from .scoring import score_record
from .solver import solve
from .wrench import WrenchSeries,required_wrench,body_demands


def run(prepared,reference,output,active_parameterization=False,prepared_input=False,separable_non_temporal=False):
    if active_parameterization:
        from .solver_active import solve as candidate_solve
    else:candidate_solve=solve
    prepared,reference,output=map(Path,(prepared,reference,output));started=time.monotonic()
    if output.exists():raise FileExistsError('Keep original failure and subsequent feedback versions')
    meta=json.loads(reference.with_suffix('.json').read_text());registration=json.loads((prepared/'registration.json').read_text())
    config_path=ROOT/'config/evalkit_x_20261122/han_method_pilot.json';config=json.loads(config_path.read_text())
    if meta['dataset']!='han' or sha256(reference)!=registration['reference_sha256'] or sha256(config_path)!=registration['config_sha256']:raise ValueError('Bound Han diagnostic reference/configuration required')
    provenance=prepared/('prepared_only.json'if prepared_input else'failure.json')
    if prepared_input:
        preparation=json.loads(provenance.read_text())
        if preparation['reference_sha256']!=sha256(reference)or preparation.get('X_prediction_performed')is not False:raise ValueError('Input preparation is not bound to the fixed reference')
        for name,digest in preparation['prepared_files_sha256'].items():
            if sha256(prepared/name)!=digest:raise ValueError('Prepared diagnostic input changed: '+name)
    output.mkdir(parents=True)
    for name in ['registration.json','given_contacts.npz','given_contacts.json','measured_foot_wrenches.npz','measured_foot_wrenches.json','gold_baseline.json','gold_id','gold_loads']:
        if (prepared/name).exists():(output/name).symlink_to(prepared/name,target_is_directory=(prepared/name).is_dir())
    save_json(output/'recovery_registration.json',dict(identity=identity(),original_prepared=str(prepared),input_provenance_sha256=sha256(provenance),
        original_failure_sha256=sha256(provenance)if not prepared_input else None,
        input_mode='explicit_preparation_without_prior_X_failure'if prepared_input else'prior_diagnostic_failure',
        physics_change='exact separable physics objective with known-zero inactive contacts eliminated; no data/contact/limit/weight/bandwidth changes',
        candidate_objectives_and_constraints_unchanged=True,candidate_parameterization='active_only' if active_parameterization else 'original',
        separable_non_temporal_factorization=separable_non_temporal,
        complete_grid_required=True,method_selection_performed=False))
    gold=WrenchSeries.load(prepared/'measured_foot_wrenches.npz');contacts=load_pilot_contacts(prepared,gold,config)
    with np.load(reference) as d:full={key:d[key] for key in d.files}
    dynamics=['times','centers','rotations','masses','inertias_body','gravity'];ff,mm,cc=required_wrench(**{key:full[key] for key in dynamics})
    bf,bs=body_demands(**{key:full[key] for key in dynamics});window=registration['window'];sl=slice(window['first_frame'],window['last_frame']+1)
    time_keys={'times','centers','rotations','origins','joint_child_points','joint_child_axes_z','resolved_coordinates_rad_m'}
    k={key:value[sl] if key in time_keys else value for key,value in full.items()};times=k['times'];f,m,com=ff[sl],mm[sl],cc[sl];bw,height=meta['bw_N'],meta['height_m']
    joint=build(k,contacts,bw,height,dict(reference_sha256=sha256(reference),full_record_differentiation=True),fixed_body_demands=(bf[sl],bs[sl]));joint.save(output/'physical_joint_map.npz')
    try:
        physics,_,_=physics_solve(times,f,m,com,contacts,bw,height);physics.save(output/'physics_only.npz')
        save_json(output/'physics_diagnostic.json',dict(status='complete',**physics.metadata))
    except Exception as exc:save_json(output/'physics_failure.json',dict(status='diagnostic_failure_retained',error=type(exc).__name__+': '+str(exc)))
    given=np.stack([c.active for c in contacts],axis=1);index=np.minimum(np.rint((gold.times-times[0])*250).astype(int),len(times)-1);rows=[]
    for entry in grid():
        dest=output/entry['id'];dest.mkdir();tick=time.monotonic()
        try:
            if entry['family']=='legacy':p,pf,pm=legacy(times,f,m,com,contacts,bw)
            else:
                numerical_solve=physics_solve if separable_non_temporal and entry['family']in ('minimum_contact_wrench','minimum_joint_moment')else candidate_solve
                p,pf,pm=numerical_solve(times,f,m,com,contacts,bw,height,entry['family'],entry['weight'],joint.mapping if entry['family'].startswith('minimum_joint') else None,joint.offset if entry['family'].startswith('minimum_joint') else None)
            p.save(dest/'prediction.npz');rg,rp=common_pair(gold,p,config['bandwidth_rule'],bw,gold.times)
            loaded=np.stack([rg.force[:,i]@np.asarray(desc['plane_normal'])>=.05*bw for i,desc in enumerate(gold.contacts)],axis=1)
            score=score_record(rg,rp,dict(window=np.ones(len(gold.times),bool),contact=given[index],loaded=loaded,events=[]),bw,height)
            row=dict(entry,status='diagnostic_scored',metrics=score['metrics'],failures=score['failures'],partial_metrics_pass=all(q['status']!='failed' for q in score['metrics']),
                force_closure_rms_bw=float(np.sqrt(np.mean(np.sum(pf**2,axis=1)))/bw),moment_closure_rms_Nm=float(np.sqrt(np.mean(np.sum(pm**2,axis=1)))),formal_record_pass=None,elapsed_s=time.monotonic()-tick)
            save_json(dest/'diagnostic.json',row)
        except Exception as exc:
            row=dict(entry,status='pipeline_failure',error=type(exc).__name__+': '+str(exc),formal_record_pass=None,elapsed_s=time.monotonic()-tick);save_json(dest/'failure.json',row)
        rows.append(row)
        save_json(output/'pilot.json',dict(status='Han_development_diagnostic_recovery_not_formal_acceptance',source_original_id=meta['source_original_id'],results=rows,candidates_expected=13,
            complete_grid=len(rows)==13,window=window,method_selection_performed=False,formal_groups_passed=0,external_prediction=False,elapsed_s=time.monotonic()-started))
        print(json.dumps({k:row[k] for k in ['id','status','elapsed_s']}),flush=True)
    return dict(configurations=len(rows),complete_grid=len(rows)==13,formal_record_pass=None)
