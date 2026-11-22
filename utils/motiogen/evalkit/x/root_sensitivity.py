"""Optical-only translation sensitivity to individual pelvis-cluster markers.

Rotation is held fixed. Leave-one-marker shifts are diagnostics, not uncertainty
bounds: coherent soft-tissue motion and rotational sensitivity are unobserved.
No forces, force errors or alternative smoothing cutoffs enter this audit.
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .bandwidth import common_bandwidth, on_analysis_clock
from .common import ROOT, save_json, sha256
from .derivatives import differentiate
from .wrench import WrenchSeries


def leave_one_translation(residuals):
    residuals=np.asarray(residuals,float)
    if residuals.ndim!=3 or residuals.shape[-1]!=3:raise ValueError('Frame/marker/xyz residuals required')
    valid=np.isfinite(residuals).all(axis=2);count=valid.sum(axis=1)
    if np.any(count<4):raise ValueError('At least four observed pelvis markers per frame needed for leave-one-out audit')
    total=np.where(valid[:,:,None],residuals,0).sum(axis=1)
    original=total/count[:,None]
    shifts=(total[:,None]-np.where(valid[:,:,None],residuals,0))/(count[:,None,None]-valid[:,:,None])-original[:,None]
    shifts[~valid]=np.nan
    return shifts


def audit(reference, raw_full_body_fk, output):
    reference,raw_full_body_fk,output=map(Path,(reference,raw_full_body_fk,output))
    if output.exists():raise FileExistsError('Preserve optical sensitivity versions')
    meta=json.loads(reference.with_suffix('.json').read_text());ik=Path(meta['reference_ik'])
    source=json.loads((ik/'reference.json').read_text());calibration=Path(source['calibration'])
    cal=json.loads((calibration/'calibration.json').read_text())
    with np.load(ik/'optical_reference_audit.npz')as d:times=d['times'];names=d['names'].tolist();observed=d['observed']
    with np.load(raw_full_body_fk)as d:
        if not np.array_equal(times,d['times']):raise ValueError('Original source clocks must match')
        b=d['body_names'].tolist().index('pelvis');r=d['rotations'][:,b];p=d['origins'][:,b]
    ids=[i for i,n in enumerate(names)if n.startswith('pelvis_')]
    if any(cal['marker_bodies'][names[i]]!='pelvis'for i in ids):raise ValueError('Only rigid-pelvis markers belong in this audit')
    local=np.array([cal['marker_locations_body_m'][names[i]]for i in ids])
    residual=observed[:,ids]-(np.einsum('tij,mj->tmi',r,local)+p[:,None])
    if np.nanmax(np.abs(np.nanmean(residual,axis=1)))>1e-7:raise ValueError('Full-marker optical pelvis translation was not the equal-weight rigid-cluster fit')
    shifts=leave_one_translation(residual)
    # This audit refuses missing variants instead of changing sample masks or
    # interpolating across missing optical evidence.
    if not np.isfinite(shifts).all():raise ValueError('Missing pelvis markers need separately registered sensitivity masks')
    config_path=ROOT/'config/evalkit_x_20261122/reference_processing.json';config=json.loads(config_path.read_text())
    rate=1/np.median(np.diff(times));sos=butter(config['order'],config['cutoff_hz'],fs=rate,output='sos')
    filtered=sosfiltfilt(sos,shifts,axis=0,padtype='odd')
    perturbation=meta['model_mass_kg']*differentiate(filtered,times,2)
    rule_path=ROOT/'config/evalkit_x_20261122/han_method_pilot.json';rule=json.loads(rule_path.read_text())['bandwidth_rule']
    analysis_times=times[0]+np.arange(int(round((times[-1]-times[0])*rule['analysis_rate_hz']))+1)/rule['analysis_rate_hz']
    descriptions=[dict(id=names[i],kind='other',body='whole_body',support='sensitivity_only',assignment_evidence='Conditional root translation shift, not an applied contact')for i in ids]
    series=WrenchSeries(times,perturbation,np.full_like(perturbation,np.nan),np.full_like(perturbation,np.nan),np.ones(perturbation.shape[:2],bool),np.zeros(perturbation.shape[:2],bool),descriptions).validate()
    common=common_bandwidth(on_analysis_clock(series,analysis_times,rule),rule,meta['bw_N'])
    rows=[dict(marker=names[i],translation_shift_rms_m=float(np.sqrt(np.mean(np.sum(shifts[:,j]**2,axis=1)))),
               processed_demand_perturbation_rms_bw=float(np.sqrt(np.mean(np.sum(perturbation[:,j]**2,axis=1)))/meta['bw_N']),
               common20Hz_demand_perturbation_rms_bw=float(np.sqrt(np.mean(np.sum(common.force[:,j]**2,axis=1)))/meta['bw_N']))for j,i in enumerate(ids)]
    output.mkdir(parents=True);np.savez_compressed(output/'root_translation_sensitivity.npz',times=times,marker_names=np.array([names[i]for i in ids]),
        residual_m=residual,translation_shift_m=shifts,filtered_translation_shift_m=filtered,demand_perturbation_N=perturbation,
        common_times=analysis_times,common_demand_perturbation_N=common.force)
    result=dict(role='optical_only_conditional_root_translation_sensitivity',source_original_id=meta['source_original_id'],
        reference_sha256=sha256(reference),raw_fk_sha256=sha256(raw_full_body_fk),processing_config_sha256=sha256(config_path),
        common_rule=rule,frames=len(times),markers=len(ids),marker_results=rows,no_force_or_prediction_read=True,
        no_smoothing_or_reference_rule_changed=True,formal_reference_qualification=False,
        limitation='Leave-one-marker conditional translation sensitivity only; not a confidence interval, complete error bound or proof of source accuracy. Coherent soft-tissue motion, rotation error and inertial uncertainty remain unobserved.')
    save_json(output/'root_sensitivity.json',result);return result
