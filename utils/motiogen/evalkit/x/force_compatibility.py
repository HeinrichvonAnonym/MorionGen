"""A necessary force-accuracy/closure bound from the triangle inequality.

This is attribution under the fixed reference and measured loads, not a new
acceptance rule or an assertion that the reference/measured loads are exact.
"""
import json
from pathlib import Path
import numpy as np

from .bandwidth import common_bandwidth,on_analysis_clock
from .common import ROOT,save_json,sha256
from .wrench import WrenchSeries,required_wrench


def rms(x):return float(np.sqrt(np.mean(np.sum(np.asarray(x)**2,axis=-1))))


def bound(required_force,measured_contacts,bw,per_contact_limits):
    required_force=np.asarray(required_force,float);measured_contacts=np.asarray(measured_contacts,float);limits=np.asarray(per_contact_limits,float)
    if measured_contacts.ndim!=3 or required_force.shape!=(len(measured_contacts),3) or measured_contacts.shape[2]!=3 or limits.shape!=(measured_contacts.shape[1],):
        raise ValueError('One fixed complete vector-force window and every scored contact required')
    if bw<=0 or np.any(limits<0) or not np.isfinite(required_force).all() or not np.isfinite(measured_contacts).all():raise ValueError('Missing measurements cannot be replaced or removed')
    mismatch=rms(required_force-measured_contacts.sum(axis=1))/bw
    return dict(reference_measured_net_force_mismatch_bw=mismatch,sum_per_contact_accuracy_limits_bw=float(limits.sum()),
        minimum_reference_force_residual_bw_if_all_contact_force_limits_pass=max(0.,mismatch-float(limits.sum())),
        minimum_largest_contact_force_error_bw_if_reference_residual_zero=mismatch/len(limits),
        identity='||F_R-sum F_measured||_RMS <= ||F_R-sum F_predicted||_RMS + sum_c ||F_predicted_c-F_measured_c||_RMS',
        interpretation='Necessary condition only, on the identical full force window/operator; no COP, moment or cone feasibility assertion')


def measured_audit(reference,measured,baseline_receipt,output):
    """Same common force bound for a measured-only baseline, without any X run."""
    reference,measured,baseline_receipt,output=map(Path,(reference,measured,baseline_receipt,output))
    if output.exists():raise FileExistsError('Preserve measured-reference attribution versions')
    meta=json.loads(reference.with_suffix('.json').read_text());baseline=json.loads(baseline_receipt.read_text());gold=WrenchSeries.load(measured)
    if meta['dataset']!='han'or meta['arrays_sha256']!=sha256(reference)or baseline['reference_sha256']!=sha256(reference)or gold.metadata['source_sha256']!=meta['source_sha256']:raise ValueError('Bound fixed Han reference and source-associated measured baseline required')
    if not gold.force_valid.all():raise ValueError('No source gaps may be filled or removed')
    rule=json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text())['bandwidth_rule']
    with np.load(reference)as d:
        times=d['times'];f,_,_=required_wrench(**{k:d[k]for k in ['times','centers','rotations','masses','inertias_body','gravity']})
    w=baseline['window'];sl=slice(w['first_frame'],w['last_frame']+1);n=len(times[sl])
    desc=dict(id='reference_demand',kind='other',body='whole_body',support='diagnostic_only',assignment_evidence='Fixed reference Newton Euler sum, not a contact')
    demand=WrenchSeries(times[sl],f[sl,None],np.full((n,1,3),np.nan),np.full((n,1,3),np.nan),np.ones((n,1),bool),np.zeros((n,1),bool),[desc]).validate()
    g=common_bandwidth(on_analysis_clock(gold,gold.times,rule),rule,meta['bw_N']);target=common_bandwidth(on_analysis_clock(demand,gold.times,rule),rule,meta['bw_N'])
    from .common import protocol
    result=bound(target.force[:,0],g.force,meta['bw_N'],[protocol()['acceptance']['foot_force_vector_rmse_bw']]*len(gold.contacts))
    result.update(role='R_plus_measured_common_force_attribution_no_X_prediction',reference_sha256=sha256(reference),measured_sha256=sha256(measured),
        baseline_receipt_sha256=sha256(baseline_receipt),window=w,common_bandwidth_rule=rule,no_X_solve=True,no_reference_or_load_fitting=True,formal_acceptance=False,
        caveat='Reference and source associations remain diagnostic; nonzero residual is permitted and this necessary condition is not an accuracy impossibility proof.')
    output.mkdir(parents=True);save_json(output/'force_compatibility.json',result);return result


def audit(pilot,reference,output):
    pilot,reference,output=map(Path,(pilot,reference,output))
    if output.exists():raise FileExistsError('Preserve attribution versions')
    meta=json.loads(reference.with_suffix('.json').read_text());registration=json.loads((pilot/'registration.json').read_text())
    if meta['arrays_sha256']!=sha256(reference) or registration['reference_sha256']!=sha256(reference):raise ValueError('Fixed reference binding mismatch')
    if meta['dataset']!='han':raise ValueError('Development attribution is restricted to Han')
    gold=WrenchSeries.load(pilot/'measured_foot_wrenches.npz');cfg=json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text());rule=cfg['bandwidth_rule']
    if not gold.force_valid.all():raise ValueError('Full measured force window required')
    with np.load(reference) as d:
        f,_,_=required_wrench(**{key:d[key] for key in ['times','centers','rotations','masses','inertias_body','gravity']});times=d['times']
    w=registration['window'];sl=slice(w['first_frame'],w['last_frame']+1);n=len(times[sl]);desc=dict(id='reference_demand',kind='other',body='whole_body',support='diagnostic_only',assignment_evidence='Newton Euler sum; not an applied contact')
    demand=WrenchSeries(times[sl],f[sl,None],np.full((n,1,3),np.nan),np.full((n,1,3),np.nan),np.ones((n,1),bool),np.zeros((n,1),bool),[desc]).validate()
    g=common_bandwidth(on_analysis_clock(gold,gold.times,rule),rule,meta['bw_N'])
    d=common_bandwidth(on_analysis_clock(demand,gold.times,rule),rule,meta['bw_N']);target=d.force[:,0]
    from .common import protocol
    limit=protocol()['acceptance']['foot_force_vector_rmse_bw'];result=bound(target,g.force,meta['bw_N'],[limit]*len(g.contacts));rows=[]
    for row in json.loads((pilot/'pilot.json').read_text())['results']:
        if row['status']!='diagnostic_scored':rows.append(dict(id=row['id'],status='retained_solver_failure'));continue
        p=WrenchSeries.load(pilot/row['id']/'prediction.npz');p=common_bandwidth(on_analysis_clock(p,gold.times,rule),rule,meta['bw_N'],cop_role='prediction')
        errors=[rms(p.force[:,c]-g.force[:,c])/meta['bw_N'] for c in range(len(g.contacts))];residual=rms(target-p.force.sum(axis=1))/meta['bw_N']
        if residual+sum(errors)+1e-10<result['reference_measured_net_force_mismatch_bw']:raise AssertionError('Triangle bound implementation failed')
        rows.append(dict(id=row['id'],reference_force_residual_common_bw=residual,per_contact_force_rmse_bw=errors,triangle_inequality_verified=True))
    result.update(role='fixed_reference_force_compatibility_diagnostic_not_acceptance',reference_sha256=sha256(reference),pilot_registration_sha256=sha256(pilot/'registration.json'),
        source_original_id=meta['source_original_id'],common_bandwidth_rule=rule,full_window_samples=len(g.times),candidates=rows,
        no_residual_target_added=True,no_GT_reference_model_or_clock_fit=True,formal_acceptance=False,
        caveat='The plan permits nonzero model/reference residuals. This bound does not prove force accuracy is impossible or that measured load bias is absent.')
    output.mkdir(parents=True);save_json(output/'force_compatibility.json',result);return result
