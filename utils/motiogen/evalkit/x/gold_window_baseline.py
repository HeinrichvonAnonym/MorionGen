"""Measured per-foot ID on a source-audited timing interval, without X prediction."""
import json
from pathlib import Path
import numpy as np

from .common import ROOT,save_json,sha256
from .wrench import WrenchSeries,required_wrench
from .opensim_io import export_loads,inverse_dynamics


def run(reference,measurement_audit,native_path,output):
    import opensim as osim
    osim.Logger.removeFileSink();reference,measurement_audit,native_path,output=map(Path,(reference,measurement_audit,native_path,output))
    if output.exists():raise FileExistsError('Preserve source/ID baseline diagnostics')
    output.mkdir(parents=True);meta=json.loads(reference.with_suffix('.json').read_text());audit=json.loads(measurement_audit.read_text());native=WrenchSeries.load(native_path)
    if meta['arrays_sha256']!=sha256(reference)or meta['source_sha256']!=audit['source_sha256']or meta['source_sha256']!=native.metadata['source_sha256']:raise ValueError('Reference, optical association audit and native sensors must share source identity')
    config=json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text());windows=[w for w in audit['candidate_windows']if w['observed_duration_s']>=config['timing_window_min_s']]
    hints=audit['publisher_hints']['feet']
    if not windows or any(hints.get(side)is None or len(hints[side])!=1 for side in ['foot_l','foot_r']):
        result=dict(status='source_association_timing_baseline_unresolved',candidate_windows=audit['candidate_windows'],hints=hints,formal_original_qualification=False,record_retained=True);save_json(output/'baseline.json',result);return result
    window=windows[0];sensors=[hints[side][0]-1 for side in ['foot_l','foot_r']];sl=slice(window['first_frame'],window['last_frame']+1)
    with np.load(reference)as d:k={key:d[key]for key in d.files}
    with np.load(measurement_audit.parent/'geometry_evidence.npz')as d:
        if not np.array_equal(d['times'],k['times']):raise ValueError('Original physical source clocks differ')
        contained=d['projection_contained'][sl];active=d['active_sensor_interval'][sl]
    if len(set(sensors))!=2 or not all(contained[:,i,s].all()for i,s in enumerate(sensors))or any(active[:,s].any()for s in range(active.shape[1])if s not in sensors):raise ValueError('Source timing interval does not establish exclusive plate associations')
    times=k['times'][sl];selected=(native.times>=times[0]-1e-9)&(native.times<=times[-1]+1e-9);descriptions=[]
    for side,sensor in zip(['l','r'],sensors):descriptions.append(dict(id='foot_'+side,body='calcn_'+side,kind='foot',support='source_plate_'+str(sensor+1),plane_normal=[0.,1.,0.],plane_point_m=[0.,0.,0.],assignment_evidence='Publisher single-board annotation plus complete distinct optical foot projection and no other active board throughout this timing interval'))
    gold=WrenchSeries(native.times[selected],native.force[selected][:,sensors],native.moment[selected][:,sensors],native.reference[selected][:,sensors],native.force_valid[selected][:,sensors],native.moment_valid[selected][:,sensors],descriptions,dict(source_sha256=meta['source_sha256'],role='measured single-board association timing diagnostic; not formal record GT qualification',no_zeroing=True)).validate();gold.save(output/'measured_foot_wrenches.npz')
    rate=native.metadata['native_analog_rate_hz'];indices=np.rint((times-gold.times[0])*rate).astype(int)
    if not np.allclose(gold.times[indices],times,rtol=0,atol=1e-8):raise ValueError('No implicit measurement/reference shift permitted')
    ff,mm,com=required_wrench(**{key:k[key]for key in ['times','centers','rotations','masses','inertias_body','gravity']});f,m,c=ff[sl],mm[sl],com[sl];gf=gold.force[indices].sum(axis=1);gm=(gold.moment[indices]+np.cross(gold.reference[indices]-c[:,None],gold.force[indices])).sum(axis=1)
    if sha256(reference.parent/'kinematics.mot')!=meta['motion_sha256']:raise ValueError('Fixed coordinate reference changed')
    _,xml=export_loads(gold,output/'gold_loads');ti,labels,values=inverse_dynamics(meta['model'],reference.parent/'kinematics.mot',xml,output/'gold_id',[times[0],times[-1]])
    if not np.isfinite(values).all():raise ValueError('Measured-load ID returned invalid channels')
    result=dict(status='R_plus_measured_per_foot_ID_timing_diagnostic',source_original_id=meta['source_original_id'],reference_sha256=sha256(reference),measurement_audit_sha256=sha256(measurement_audit),native_sha256=sha256(native_path),
        window=window,window_selection='chronologically first interval satisfying the pre-existing source-only timing rule, never force residual or X error',source_plate_assignment_1based={side:s+1 for side,s in zip(['foot_l','foot_r'],sensors)},
        force_closure_rms_bw=float(np.sqrt(np.mean(np.sum((f-gf)**2,axis=1)))/meta['bw_N']),moment_closure_rms_Nm=float(np.sqrt(np.mean(np.sum((m-gm)**2,axis=1)))),
        id_finite=True,id_frames=len(ti),id_channels=len(labels),full_record_differentiation_before_slice=True,source_waveforms_not_zeroed=True,original_model_force_components_removed_by_ID_bridge=True,
        formal_record_qualification=False,complete_events_scored=False,X_prediction_performed=False,visual_signoff='pending')
    save_json(output/'baseline.json',result);return result
