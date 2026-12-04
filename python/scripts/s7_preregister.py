"""Freeze S7 scope before exporting observations or fitting any route."""
import json
import platform
import shutil
import subprocess
from pathlib import Path
import numpy as np
import scipy
import opensim
from motiogen.evalkit.alignment.core._io import asset, read, write_new, verify_asset
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS
from motiogen.evalkit.alignment.task_domain_sources import SelectiveJSON

ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs')
OUT = BASE/'20261129_s7_k2_core_8baseline_ablation'
CFG = ROOT/'config/evalkit_osim_alignment_v1'
METHODS = ['ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol']


def development_windows():
    reader = SelectiveJSON(ROOT/'config/k_degradation_20261117/windows.json')
    rows = []
    for span in reader.elements(reader.fields()['records']):
        fields = reader.fields(span)
        if reader.value(fields['partition'], 'partition') != 'development':
            reader.blocked_spans.append(span); reader.non_development_skipped += 1
            continue
        reader.decoded_development += 1
        rows.append(reader.value(span))
    return rows, reader.audit()


def register():
    if shutil.disk_usage(BASE).free < 50*1024**3:
        raise RuntimeError('At least 50 GiB free required')
    if subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip() != 'a0a8aba961cec51845bff9bbdf2fd9886d824edf':
        raise RuntimeError('Unexpected reviewed baseline')
    OUT.mkdir(exist_ok=True)
    old = read(asset(BASE/'20261128_s6_v3_3_blackout_break_refresh/registration.json'))
    windows, scan = development_windows()
    panel = []; actors = []
    for actor in DEV_ACTORS:
        a = next(r for r in old['actors'] if r['actor_id'] == actor)
        assert a['partition'] == 'development'
        valid = {r['motion_id']: (i,r) for i,r in enumerate(a['motions']) if r['role']=='validation'}
        if actor == 'andy/5319': assert 'S2T2' not in valid
        oldroot = BASE/'20261128_s6_16dev_actor_projection'/actor.replace('/','__')
        latest = BASE/'20261128_s6_v3_3_blackout_break_refresh'/actor.replace('/','__')
        chosen = []
        for w in sorted(windows,key=lambda x:x['window_key']):
            lo,hi = w['source_window_s']
            if w['source']['member'] in valid and abs(hi-lo-5) < 1e-4:
                chosen.append((w['source']['member'],[lo,hi],w['window_key']))
                if len(chosen)==2: break
        for motion in sorted(valid):
            if len(chosen)==2: break
            if motion in [c[0] for c in chosen]: continue
            i,row = valid[motion]
            meta = read(asset(oldroot/f'source/record_{i:03d}.json'))
            assert meta['motion_id']==motion and meta['role']=='validation'
            verify_asset(meta['arrays'])
            # Only the explicitly admitted validation motion clock is inspected.
            with np.load(meta['arrays']['path'],allow_pickle=False) as z: t=z['time']
            if t[-1]-t[0] < 5: continue
            lo=float((t[0]+t[-1]-5)/2)
            chosen.append((motion,[lo,lo+5],None))
        if len(chosen)!=2: raise RuntimeError('Two independent five-second windows unavailable: '+actor)
        auditref=read(asset(latest/'selected_audit.json')); audit=read(auditref)
        freeze=read(asset(latest/'selected_freeze_v3_3.json'))
        actors.append(dict(actor_id=actor,partition='development',freeze=freeze,
            cache_receipt=asset(latest/'frozen_actor_receipt_v3_3.json'),
            foot_proxy=asset(latest/'foot_proxy_definition.json'),
            source_mapping=a['source_mapping'],source_model=a['model'],source_certificate=a['certificate'],
            validation_motions=sorted(valid),calibration_motion_ids=[r['motion_id'] for r in a['motions'] if r['role']=='calibration']))
        for motion,bounds,k4key in chosen:
            i,row=valid[motion];src=read(asset(oldroot/f'source/record_{i:03d}.json')); k=read(audit['records'][i])
            assert src['motion_id']==k['motion_id']==motion and src['role']==k['role']=='validation'
            routes={}
            if k4key:
                for method in METHODS:
                    folder=BASE/f'evalkit_k4_frozen_20261121/routes/development/{k4key}_{method}/d_only'
                    selref=asset(folder/'selection.json'); selection=read(selref); inputs=[]
                    for original,digest in selection['source']['input_hashes'].items():
                        candidate=Path(original)
                        if not candidate.exists():
                            suffix=original.split('/runtime_inputs/',1)[1]
                            candidate=BASE/'degradation_20261117/source_v4/inputs'/suffix
                        ref=dict(path=str(candidate),sha256=digest); verify_asset(ref)
                        inputs.append(dict(original_path=original,**ref))
                    routes[method]=dict(selection=selref,inputs=inputs,fit=asset(folder/'fit/fit.npz'),
                        head=asset(folder/'fit/head_neck.npz'),model=asset(folder/'fit/model.osim'),
                        head_model=asset(folder/'fit/head_neck_model.json'))
            panel.append(dict(window_id=f'w{len(panel):03d}',actor_id=actor,motion_id=motion,role='validation',
                bounds_s=bounds,k4_window_key=k4key,source=src['arrays'],reference_k=k['states'],
                k4_routes=routes,selection='exact historical five-second validation overlap first; then lexicographic validation motion midpoint'))
    assert len(panel)==32 and len(actors)==16
    protocol=dict(schema='s7-fixed-actor-preregistration-v1',baseline='a0a8aba961cec51845bff9bbdf2fd9886d824edf',
        output_root=str(OUT),actors=list(DEV_ACTORS),methods=METHODS,windows=32,routes=256,workers=4,
        contract=asset(CFG/'a_to_k_skeleton_contract_v3_3.json'),registry=asset(CFG/'k_actor_registry_v3_3.json'),
        continuity_protocol=asset(CFG/'s6_projection_v3_3.json'),causal_protocol=asset(CFG/'causal_temporal_pilot_v1.json'),
        bindings=asset(CFG/'baseline_public_bindings_v1.json'),degradations=asset(ROOT/'config/gold_k_20261115/degradations.json'),
        model_contract=old['model_contract'],base_model=old['base_model'],group='g1_locked_causal',
        fps={m:20 if m in ('ardy','motionlcm','omnicontrol') else 30 for m in METHODS},
        evaluation_clock='native A timestamps inside the common closed support; interpolation only within source-continuous valid endpoints; no extrapolation/filtering',
        solver_clock='D native timestamps; one current frame per sequence; no future D in initialization or selection',
        model_policy='B one uncalibrated registered base geometry; C exact v3 frozen geometry/readout; no per-window model changes',
        head_policy='independent frozen attachment; position-only head rotation remains unobservable; no axial rotation fabrication',
        template_head=dict(thorax_to_neck_m=[0,.55,0],neck_to_head_m=[0,.10,0],source='fixed engineering template, no actor measurements'),
        conversion_gates=dict(codec_position_max_m=1e-10,codec_rotation_max_deg=1e-8,missing_channel_fabrications=0,all_routes_accounted=True,
            representation_loss='reported without a tuned acceptance cutoff; missing and unobservable denominators explicit'),
        native_fk_tolerance_m=1e-10,standing=dict(knee_max_deg=15,hip_abs_max_deg=15,reference='fixed R_K actor states, offline only'),
        residual_ID=dict(samples_per_route=21,additional_largest_scaled_acceleration=10,segments_only=True,forces_disabled=True,gravity_retained=True,
            force_eligibility_granted=False),
        comparison='A on exact-hash historical overlap only; A has historical different solver/domain/budget, not a matched solver control. B/C share all solver settings.',
        stage_gates=['S7-1 synthetic tests plus all 256 conversion receipts before any experimental fit','S7-2 complete paired B/C failures and audits retained','S7-3 explicit entry and sealed-safe regression'],
        A_qualified=False,k2_0_allowed=False,inertia_verified=False,force_eligible=False)
    pref=write_new(CFG/'s7_k2_fixed_actor_v1.json',protocol)
    panelpath=CFG/'s7_development_panel_v1.json'
    with panelpath.open('x') as h:json.dump(dict(protocol=pref,actors=actors,windows=panel),h,separators=(',',':'))
    panelref=asset(panelpath)
    write_new(OUT/'preregistration.json',dict(protocol=pref,panel=panelref,structural_scan=scan,
        free_GiB=shutil.disk_usage(BASE).free/1024**3,geometry_calibrations=0,fit_routes_started=0,
        historical_overlap_windows=sum(w['k4_window_key'] is not None for w in panel),
        environment=dict(python=platform.python_version(),opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__)))
    print(json.dumps(dict(windows=32,routes=256,historical_overlap_windows=sum(w['k4_window_key'] is not None for w in panel))))


if __name__=='__main__':register()
