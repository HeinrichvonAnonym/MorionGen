"""Supplied-contact phase diagnostics on the unchanged common force window.

These operational states are not independent certification of optical flight or
absence of other support. Phase summaries do not change eligibility or scoring.
"""
import json
from pathlib import Path
import numpy as np

from .bandwidth import common_bandwidth,on_analysis_clock
from .common import ROOT,save_json,sha256
from .force_compatibility import rms
from .wrench import WrenchSeries,required_wrench


def audit(pilot,reference,output):
    pilot,reference,output=map(Path,(pilot,reference,output))
    if output.exists():raise FileExistsError('Preserve phase attribution versions')
    meta=json.loads(reference.with_suffix('.json').read_text());reg=json.loads((pilot/'registration.json').read_text())
    if meta['dataset']!='han'or meta['arrays_sha256']!=sha256(reference)or reg['reference_sha256']!=sha256(reference):raise ValueError('Fixed Han diagnostic reference required')
    result=json.loads((pilot/'pilot.json').read_text())
    if not result['complete_grid']:raise ValueError('Keep complete original candidate grid')
    gold=WrenchSeries.load(pilot/'measured_foot_wrenches.npz');cfg=json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text());rule=cfg['bandwidth_rule'];bw=meta['bw_N']
    with np.load(pilot/'given_contacts.npz')as d:times=d['times'];given=d['active']
    if given.shape!=(len(times),2):raise ValueError('This phase diagnostic requires explicit left/right foot input states')
    index=np.minimum(np.rint((gold.times-times[0])/np.median(np.diff(times))).astype(int),len(times)-1)
    if index.min()<0:raise ValueError('GT window starts before supplied contacts')
    states=given[index];phase=states[:,0].astype(int)+2*states[:,1].astype(int)
    changes=np.flatnonzero(np.any(given[1:]!=given[:-1],axis=1))+1;transition=np.isin(index,changes)
    with np.load(reference)as d:
        f,_,_=required_wrench(**{k:d[k]for k in ['times','centers','rotations','masses','inertias_body','gravity']})
        sl=slice(reg['window']['first_frame'],reg['window']['last_frame']+1)
    desc=dict(id='demand',body='whole_body',kind='other',support='diagnostic',assignment_evidence='Fixed reference net demand, not a contact')
    demand=WrenchSeries(times,f[sl,None],np.full((len(times),1,3),np.nan),np.full((len(times),1,3),np.nan),np.ones((len(times),1),bool),np.zeros((len(times),1),bool),[desc]).validate()
    target=common_bandwidth(on_analysis_clock(demand,gold.times,rule),rule,bw).force[:,0]
    g=common_bandwidth(on_analysis_clock(gold,gold.times,rule),rule,bw)
    masks={label:phase==i for i,label in enumerate(['no_supplied_foot_contact','left_only','right_only','double'])}
    masks['transition_source_frame_after_state_change']=transition
    if sum(int(m.sum())for name,m in masks.items()if not name.startswith('transition'))!=len(gold.times):raise AssertionError('Phase partition lost scoring samples')
    summaries=[]
    for label,mask in masks.items():
        summaries.append(dict(phase=label,samples=int(mask.sum()),sample_duration_s=float(mask.sum()/rule['analysis_rate_hz']),
            reference_measured_net_force_mismatch_bw=rms(target[mask]-g.force[mask].sum(axis=1))/bw if mask.any()else None,
            loaded_reference_samples=[int((mask&g.cop_valid[:,c]).sum())for c in range(2)]))
    candidates=[]
    for row in result['results']:
        if row['status']!='diagnostic_scored':candidates.append(dict(id=row['id'],status='retained_toolchain_failure'));continue
        p=WrenchSeries.load(pilot/row['id']/'prediction.npz');p=common_bandwidth(on_analysis_clock(p,gold.times,rule),rule,bw,cop_role='prediction');rows=[]
        for label,mask in masks.items():
            if not mask.any():continue
            contacts=[]
            for c in range(2):
                loaded=mask&g.cop_valid[:,c];missing=loaded&~p.cop_valid[:,c]
                contacts.append(dict(id=g.contacts[c]['id'],force_vector_rmse_bw=rms(p.force[mask,c]-g.force[mask,c])/bw,
                    loaded_reference_samples=int(loaded.sum()),prediction_COP_missing_samples=int(missing.sum()),
                    COP_planar_rmse_m=rms((p.cop[loaded,c]-g.cop[loaded,c])[:,[0,2]])if loaded.any()and not missing.any()else None,
                    COP_status='no_reference_loading_in_phase'if not loaded.any()else'missing_prediction_failure'if missing.any()else'computed'))
            rows.append(dict(phase=label,contacts=contacts,reference_force_residual_common_bw=rms(target[mask]-p.force[mask].sum(axis=1))/bw))
        candidates.append(dict(id=row['id'],status='diagnostic_scored',phases=rows))
    output.mkdir(parents=True);np.savez_compressed(output/'phase_masks_and_forces.npz',times=gold.times,phase=phase,given_contact=states,transition_source_frame=transition,reference_loaded=g.cop_valid,
        required_force_common_N=target,measured_contact_force_common_N=g.force)
    report=dict(role='given_contact_phase_attribution_not_formal_acceptance',source_original_id=meta['source_original_id'],reference_sha256=sha256(reference),
        pilot_registration_sha256=sha256(pilot/'registration.json'),common_rule=rule,phases=summaries,candidates=candidates,
        transition_definition='Overlapping tag: the single optical sample interval following a supplied-state change; no temporal padding or formal event qualification',
        source_contact_or_flight_qualification=False,prediction_missingness_cannot_shrink_reference_mask=True,
        formal_groups_passed=0,no_method_selection=True)
    save_json(output/'phase_audit.json',report);return report
