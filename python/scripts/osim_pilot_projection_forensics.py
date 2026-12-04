"""Read-only b003877 diagnostics; all runtime writes stay on the external disk.

No calibration, registry publication, model serialization, multi-start, or new
actor is available from this entry point. Frozen input hashes are checked on
each use. Run with scripts/run_k2_handoff.sh and one of the explicit phases.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'utils'))
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read, verify_asset
from motiogen.evalkit.alignment.artifacts import asset
from motiogen.evalkit.alignment.core.actor_projection import Projector, IDS, PARENTS, feature_masks
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.core.pilot_access import PilotAccess, install_heldout_read_seal
from motiogen.evalkit.alignment.core import certification
from motiogen.evalkit.alignment.projection_sources import ProjectionSource

BASELINE = 'b003877d7a8cc170410eedf9d9f65ec21876f12c'
OLD = REPO / 'develop_logs/test_runs/20261128_dev_actor_projection_pilot'
OUT = Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_projection_forensics')
ACTORS = ('bvh/AirplaneRiveting/S01', 'andy/2274')


def save(path, value):
    path = Path(path).resolve()
    if not path.is_relative_to(OUT):
        raise PermissionError('external_output_only')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    return asset(path)


def array(ref):
    verify_asset(ref)
    with np.load(ref['path'], allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def dist(v):
    v = np.asarray(v); v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0, rms=None, p50=None, p95=None, p99=None, max=None, mean=None)
    return dict(n=len(v), rms=float(np.sqrt(np.mean(v*v))),
                **dict(zip(('p50', 'p95', 'p99'), map(float, np.percentile(v, [50, 95, 99])))),
                max=float(np.max(v)), mean=float(np.mean(v)))


def signed(v):
    return dict(absolute=dist(abs(v)), signed_mean=float(np.nanmean(v)) if np.isfinite(v).any() else None)


def context(actor):
    if actor not in ACTORS:
        raise PermissionError('two_pilot_actors_only')
    d = OLD / actor.replace('/', '__')
    freeze = json.loads((d / 'selected_freeze.json').read_text())
    evaluation = read(json.loads((d / 'selected_evaluation.json').read_text()))
    reg = read(asset(OUT / 'source_registration.json'))
    p = Projector(freeze, reg)
    return d, reg, p, evaluation


def records(actor, with_source=True):
    _, reg, p, ev = context(actor)
    manifest = read(asset(OUT / actor.replace('/', '__') / 'source_cache.json')) if with_source else None
    for i, ref in enumerate(ev['records']):
        meta = read(ref); z = array(meta['states'])
        s = None
        if with_source:
            item = manifest['records'][i]
            assert item['motion_id'] == meta['motion_id']
            s = array(item['cache'])
            assert np.array_equal(s['time'], z['time'])
            assert np.array_equal(s['position_valid'], z['source_position_valid'])
            assert np.array_equal(s['rotation_valid'], z['source_rotation_valid'])
        yield i, meta, z, s


def prepare():
    assert subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip() == BASELINE
    raw = (OLD / 'registration.json').read_bytes()
    (OUT / 'source_registration.json').write_bytes(raw)
    import opensim, scipy
    environment = dict(python=sys.executable, python_version=sys.version, opensim=opensim.GetVersionAndDate(),
                       numpy=np.__version__, scipy=scipy.__version__,
                       threads={k: os.environ[k] for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    assert environment == json.loads((OLD / 'environment.json').read_text())
    protected = [REPO / 'config/evalkit_osim_alignment_v1' / n for n in
                 ('a_to_k_skeleton_contract_v1.json', 'k_actor_registry_v1.json', 'dashboard_closure_v1.json', 'active_architecture_v1.json')]
    protected += [REPO / 'utils/motiogen/evalkit/alignment' / n for n in ('dashboard.html', 'dashboard_closure.py')]
    protected += list((REPO / 'plans').rglob('*'))
    protected = [asset(p) for p in protected if p.is_file()]
    for actor in ACTORS:
        d = OLD / actor.replace('/', '__')
        freeze = read(json.loads((d / 'selected_freeze.json').read_text()))
        protected += freeze['immutable_assets']
    save(OUT / 'registration.json', dict(baseline=BASELINE, actors=list(ACTORS), environment=environment,
        input_registration=asset(OUT / 'source_registration.json'), protected=protected,
        bounds_tolerance_native_units=1e-8, near_boundary_diagnostic_deg=0.1,
        small_flexion_deg=[0, 15], standing_hip_abs_max_deg=15,
        sampling='100 largest max(left,right) ankle position error among unresolved + 100 among converged; all 200540 frames; stable motion/frame tie break',
        solver_control='same initialization and objective; fresh single candidate with 24 versus 120 iterations; no multi-start; no other setting changed',
        rotation_offset='equal calibration-motion weight; one SO(3) chordal mean of K_world.T @ A_world per body, right multiplied onto K readout; propagate both parent and child corrections for relative errors',
        role_split='reuse original two calibration motions per actor; no validation used to estimate offsets',
        frozen_model_updates=0, heldout_file_reads=0, other_dev_runs=0,
        feature_policy='report frozen signed-chart values with position eligibility separately from rotation-free geometric bend magnitudes; no independent axial orientation inferred',
        sole_policy='same frozen tracking proxy; constant foot-frame readout only, unchanged foot origin; dynamic remainder not attributed causally to subtalar or toes'))


def cache_sources(actor):
    d, reg, p, ev = context(actor)
    out = OUT / actor.replace('/', '__'); out.mkdir(exist_ok=True)
    access = PilotAccess(asset(OUT / 'source_registration.json'), actor, out / 'source_access.jsonl')
    access.enable_evaluation(json.loads((d / 'selected_freeze.json').read_text()))
    source = ProjectionSource(access); rows = []
    for i, ref in enumerate(ev['records']):
        meta = read(ref); target = array(meta['states'])
        path = out / ('source_' + str(i).zfill(2) + '.npz')
        print(json.dumps(dict(event='source_native_read', actor=actor, motion=meta['motion_id'])), flush=True)
        r = source.load(meta['motion_id'])
        assert np.array_equal(r['time'], target['time'])
        assert np.array_equal(r['position_valid'], target['source_position_valid'])
        assert np.array_equal(r['rotation_valid'], target['source_rotation_valid'])
        if path.exists():
            raise FileExistsError(path)
        np.savez_compressed(path, **{k:r[k] for k in ('frames', 'time', 'position_valid', 'rotation_valid', 'direction_valid')})
        rows.append(dict(motion_id=meta['motion_id'], role=meta['role'], cache=asset(path),
                         target_record=ref, source_feature_reexpression_max_deg=r['feature_reexpression_max']))
    access.verify_inputs()
    for ref in p.freeze['immutable_assets']:
        verify_asset(ref)
    save(out / 'source_cache.json', dict(actor=actor, records=rows, model_updates=0, original_source_inputs=list(access.data_refs.values())))


def scope_masks(roles):
    return {'all':np.ones(len(roles), bool), 'calibration':roles == 'calibration', 'validation':roles == 'validation'}


def bounds():
    actor = ACTORS[1]; _, _, p, ev = context(actor)
    qs=[]; roles=[]; errors=[]; statuses=[]; lookup=[]
    for i, m, z, _ in records(actor, False):
        qs.append(z['q']); roles += [m['role']] * len(z['q'])
        errors.append(np.column_stack([z[k] for k in ('pelvis_root_position_mm', 'left_ankle_position_mm', 'right_ankle_position_mm')]))
        statuses.append(z['solver_status'])
        lookup += [dict(record=i, motion=m['motion_id'], frame=j, time=float(t), role=m['role']) for j,t in enumerate(z['time'])]
    q=np.concatenate(qs); e=np.concatenate(errors); status=np.concatenate(statuses); roles=np.array(roles)
    names=p.fk.free; columns=[p.fk.index[n] for n in names]; x=q[:,columns]
    low=abs(x-p.fk.lo)<=1e-8; high=abs(x-p.fk.hi)<=1e-8; hit=low|high
    scopes={}
    for key, mask in scope_masks(roles).items():
        rows={}
        for j,n in enumerate(names):
            groups={label:{b:dist(e[mask & h,k]) for k,b in enumerate(('pelvis','left_ankle','right_ankle'))}
                    for label,h in [('hit',hit[:,j]),('not_hit',~hit[:,j])]}
            rows[n]=dict(range_native=p.domain['coordinates'][n]['range'], frames=int(mask.sum()),
                         lower=int((mask&low[:,j]).sum()), upper=int((mask&high[:,j]).sum()),
                         hit_fraction=float(hit[mask,j].mean()), errors_mm=groups)
        scopes[key]=dict(frames=int(mask.sum()), unresolved=int(((status==0)&mask).sum()), coordinates=rows,
                        any_boundary_fraction=float(hit[mask].any(1).mean()))
    score=np.nanmax(e[:,1:],axis=1); selection=[]
    for label, mask in [('unresolved',status==0), ('converged',status==1)]:
        candidates=np.flatnonzero(mask & np.isfinite(score))
        chosen=candidates[np.argsort(-score[candidates],kind='stable')[:100]]
        assert len(chosen)==100
        selection += [dict(lookup[k], group=label, global_frame=int(k), max_ankle_error_mm=float(score[k])) for k in chosen]
    save(OUT/'bounds.json', dict(scopes=scopes, tolerance_native=1e-8, frame_count=len(q), independent_free_coordinates=len(names)))
    save(OUT/'budget_selection.json', dict(rule=read(asset(OUT/'registration.json'))['sampling'], selected=selection))
    np.savez_compressed(OUT/'andy_bounds.npz', q=q, low=low, high=high, errors_mm=e, status=status, roles=roles, names=names)
    print(json.dumps({k:{n:round(v['hit_fraction'],4) for n,v in s['coordinates'].items() if v['hit_fraction']>0} for k,s in scopes.items()}), flush=True)


def values(T, mapping):
    view=type('Names', (), {'names':CANONICAL_BODIES})()
    return certification.evaluate(view, T, mapping)


def bend(a,b,c):
    u=b-a;v=c-b
    angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(u,v),axis=-1),np.sum(u*v,axis=-1)))
    angle[(np.linalg.norm(u,axis=-1)<1e-10)|(np.linalg.norm(v,axis=-1)<1e-10)]=np.nan
    return angle


def difference(a,b):
    return (a-b+180)%360-180


def andy():
    _, reg, p, ev=context(ACTORS[1]); mapping=p.mapping['public_features']
    provenance=read(p.freeze['provenance']); scales={v['parameter'].split('/')[1]:v['value'] for v in provenance['parameters'] if v['parameter'].startswith('scale/')}
    roles=[]; store={}; audit_rows=[]; static={}; original_counts={}
    def add(name,value):store.setdefault(name,[]).append(value)
    for i,m,z,s in records(ACTORS[1]):
        A=s['frames']; K=z['target_transforms']; ap=A[...,:3,3]; kp=K[...,:3,3]
        x=z['q'][:,[p.fk.index[n] for n in p.fk.free]]; rs,ps=p.fk.forward(x)
        av=values(A,mapping);kv=values(K,mapping);mask=feature_masks(dict(s,features=av),mapping,av)
        roles += [m['role']]*len(A)
        for side,label in [('l','L'),('r','R')]:
            h,j,f=[IDS[label+t] for t in ('Thigh','Shank','Foot')]
            qk=x[:,p.fk.fi['knee_angle_'+side]]
            jk=next(jj for jj in p.fk.joints if jj['name']=='walker_knee_'+side)
            tr=np.zeros((len(x),3))
            for is_rot,axis,coord,coeff in jk['axes']:
                if not is_rot:tr += np.polyval(coeff,x[:,p.fk.fi[coord]])[:,None]*axis
            # This is an algebraic displacement audit at frozen q, not a new
            # model or a fit. A hypothetical uniform parent-scale factor only
            # bounds the omitted translation-function term's direct size.
            omitted=(scales['femur_'+side]-1)*(rs['femur_'+side]@jk['rp']@tr[...,None])[...,0]
            u=kp[:,j]-kp[:,h];v=ap[:,j]-ap[:,h]
            lu=np.linalg.norm(u,axis=1);lv=np.linalg.norm(v,axis=1)
            terms={
                'root':kp[:,0]-ap[:,0],
                'hip_anchor_pose':(kp[:,h]-kp[:,0])-(ap[:,h]-ap[:,0]),
                'leg_direction':lv[:,None]*(u/lu[:,None]-v/lv[:,None]),
                'leg_length':(lu-lv)[:,None]*(u/lu[:,None]),
            }
            error=kp[:,j]-ap[:,j]
            closure=float(np.max(abs(sum(terms.values())-error)))
            assert closure<1e-12
            valid=s['position_valid'][:,h]&s['position_valid'][:,j]
            en=np.linalg.norm(error,axis=1);unit=np.divide(error,en[:,None],out=np.zeros_like(error),where=en[:,None]>1e-12)
            add(side+'/shank_error_mm',np.where(valid,en*1000,np.nan))
            add(side+'/leg_length_error_mm',np.where(valid,(lu-lv)*1000,np.nan))
            add(side+'/omitted_translation_scale_mm',np.linalg.norm(omitted,axis=1)*1000)
            add(side+'/same_q_after_translation_scale_mm',np.where(valid,np.linalg.norm(error+omitted,axis=1)*1000,np.nan))
            add(side+'/small_flexion',qk<=np.deg2rad(15))
            add(side+'/standing', (qk<=np.deg2rad(15))&(abs(x[:,p.fk.fi['hip_flexion_'+side]])<=np.deg2rad(15)))
            add(side+'/source_small_bend',bend(ap[:,h],ap[:,j],ap[:,f])<=15)
            for name,t in terms.items():
                add(side+'/'+name+'_norm_mm',np.where(valid,np.linalg.norm(t,axis=1)*1000,np.nan))
                add(side+'/'+name+'_projection_mm',np.where(valid,np.sum(t*unit,axis=1)*1000,np.nan))
            # Hip anchor itself is evaluated in its own pelvis local chart,
            # avoiding contamination by the separately fitted root pose.
            anchor=next(v['value_m'] for v in provenance['parameters'] if v['parameter']=='joint_parent_anchor/hip_'+side)
            local=np.einsum('nji,nj->ni',A[:,0,:3,:3],ap[:,h]-ap[:,0])
            add(side+'/source_vs_calibrated_hip_anchor_mm',np.linalg.norm(local-anchor,axis=1)*1000)
            audit_rows.append(dict(motion=m['motion_id'],side=side,vector_closure_max_m=closure))
            static[side]=dict(femur_scale=scales['femur_'+side],tibia_scale=scales['tibia_'+side],
                knee_parent_offset_m=jk['tp'].tolist(),knee_child_offset_m=jk['tc'].tolist(),
                translation_functions=[dict(axis=axis.tolist(),coordinate=coord,polynomial_descending=coeff.tolist()) for rot,axis,coord,coeff in jk['axes'] if not rot])
        # Step 1b's fixed declared chart remains a convention. Removing the
        # blanket rotation mask exposes its values, NOT independent axial DOF.
        for key,spec in mapping['features'].items():
            if spec['kind'] not in ('signed_hinge','foot_pitch'):continue
            if 'centres' in spec:
                ids=[IDS[b] for b in spec['centres']]
                eligible=s['position_valid'][:,ids].all(1)
                ga=bend(*(ap[:,j] for j in ids));gk=bend(*(kp[:,j] for j in ids))
                add(key+'/rotation_free_bend_error_deg',np.where(eligible,gk-ga,np.nan))
            else:
                # The ankle's two lines are knee->ankle and heel->toe. The
                # latter uses frozen reconstructed marker points, gated by
                # original reliable heel/toe residual availability.
                source_row=reg['actors'][1]['motions'][i]
                az=array(read(source_row['record'])['states'])
                marker_names=az['marker_names'].tolist();side=key[-1].upper()
                reliable=np.isfinite(az['marker_residual_m'][:,[marker_names.index(side+'HEE'),marker_names.index(side+'TOE')]]).all(1)
                j,f=IDS[spec['proximal']],IDS[spec['distal']]
                eligible=s['position_valid'][:,j]&s['position_valid'][:,f]&reliable
                def pitch(T):
                    up=T[:,j,:3,3]-T[:,f,:3,3];up/=np.linalg.norm(up,axis=1)[:,None]
                    forward=T[:,f,:3,:3]@np.asarray(spec['direction'])
                    return np.degrees(np.arcsin(np.clip(np.sum(up*forward,axis=1),-1,1)))
                add(key+'/rotation_free_pitch_error_deg',np.where(eligible,pitch(K)-pitch(A),np.nan))
            delta=difference(kv[key][:,0],av[key][:,0])
            eligible &= np.isfinite(delta)
            add(key+'/frozen_signed_chart_error_deg',np.where(eligible,delta,np.nan))
            add(key+'/frozen_signed_chart_A_deg',np.where(eligible,av[key][:,0],np.nan))
            original_counts[key]=original_counts.get(key,0)+int(mask[key].sum())
            # Gauge sensitivity: rotate only the underobserved proximal chart
            # about its declared long axis, leaving every joint position fixed.
            # This exposes why point eligibility cannot certify this chart.
            changed=A.copy();idx=IDS[spec['proximal']];B=np.array(spec['basis'])
            changed[:,idx,:3,:3]=A[:,idx,:3,:3]@B@Rotation.from_euler('Y',90,degrees=True).as_matrix()@B.T
            vv=values(changed,mapping)[key][:,0]
            add(key+'/chart_twist_gauge_90deg_change',np.where(eligible,difference(vv,av[key][:,0]),np.nan))
        print(json.dumps(dict(event='andy_diagnostics',motion=m['motion_id'])),flush=True)
    data={k:np.concatenate(v) for k,v in store.items()};roles=np.array(roles);scopes={}
    for role,rm in scope_masks(roles).items():
        geometry={}
        for side in ['l','r']:
            groups={}
            for group,gm in [('all',np.ones(len(roles),bool)),('small_flexion',data[side+'/small_flexion']),('standing',data[side+'/standing']),('source_small_bend',data[side+'/source_small_bend'])]:
                use=rm&gm
                groups[group]={k.removeprefix(side+'/'):signed(v[use]) if k.endswith('projection_mm') or k.endswith('length_error_mm') else dist(v[use]) for k,v in data.items() if k.startswith(side+'/') and k.endswith('_mm')}
                groups[group]['frames']=int(use.sum())
            geometry[side]=groups
        features={k:signed(v[rm]) for k,v in data.items() if not k.startswith(('l/','r/'))}
        scopes[role]=dict(geometry=geometry,features=features)
    np.savez_compressed(OUT/'andy_decomposition.npz',roles=roles,**data)
    save(OUT/'andy_diagnostics.json',dict(scopes=scopes,static=static,closure_audit=audit_rows,strict_mask_counts=original_counts,
        signed_chart_is_independent_axial_truth=False,geometric_bend_is_unsigned=True,
        point_eligibility_does_not_identify_signed_sagittal_plane=True,
        ankle_rotation_free_pitch='asin(dot(knee-minus-ankle unit, frozen heel-to-toe unit)); original reliable heel and toe required',
        polynomial_scaling_counterfactual='same q, hypothetical uniform femur scale times knee translation polynomial only; no model or state updated'))


def mean_rotation(matrices,weights):
    M=np.einsum('n,nij->ij',weights,matrices)
    u,_,v=np.linalg.svd(M); D=np.eye(3);D[-1,-1]=np.linalg.det(u@v)
    return u@D@v


def relative(R):
    return np.stack([R[:,IDS[parent]].transpose(0,2,1)@R[:,i] if i else R[:,i] for i,parent in enumerate(PARENTS)],axis=1)


def angles(R):
    shape=R.shape[:-2]
    return np.degrees(Rotation.from_matrix(R.reshape(-1,3,3)).magnitude()).reshape(shape)


def bvh():
    d,reg,p,ev=context(ACTORS[0]);cal=[];cal_rel=[];weights=[];cal_motions=[]
    for i,m,z,s in records(ACTORS[0]):
        if m['role']!='calibration':continue
        A=s['frames'][...,:3,:3];K=z['target_transforms'][...,:3,:3]
        cal.append(K.transpose(0,1,3,2)@A)
        cal_rel.append(relative(K).transpose(0,1,3,2)@relative(A))
        weights.append(np.full(len(A),1/len(A)/2));cal_motions.append(m['motion_id'])
    assert len(cal_motions)==2
    D=np.concatenate(cal);DR=np.concatenate(cal_rel);w=np.concatenate(weights)
    C=np.stack([mean_rotation(D[:,j],w) for j in range(15)])
    CR=np.stack([mean_rotation(DR[:,j],w) for j in range(15)])
    offsets={name:dict(local_right_offset=C[i].tolist(),angle_deg=float(angles(C[i])),
                       independent_relative_offset=CR[i].tolist(),relative_angle_deg=float(angles(CR[i]))) for i,name in enumerate(CANONICAL_BODIES)}
    save(OUT/'bvh_calibration_offsets.json',dict(calibration_motions=cal_motions,weighting='each motion 1/2; equal frames within motion',
        method='proper-SO3 chordal least squares; diagnostic readout only, no target update',offsets=offsets))
    geometry=read(json.loads((d/'selected_geometry.json').read_text()));definition=read(geometry['definition'])
    store={};roles=[]
    def add(k,v):store.setdefault(k,[]).append(v)
    for i,m,z,s in records(ACTORS[0]):
        A=s['frames'];K=z['target_transforms'];Ac=relative(A[...,:3,:3]);Kr=relative(K[...,:3,:3])
        corrected=K.copy();corrected[...,:3,:3]=K[...,:3,:3]@C
        raw=angles(Ac.transpose(0,1,3,2)@Kr)
        coherent=angles(Ac.transpose(0,1,3,2)@relative(corrected[...,:3,:3]))
        local=angles(Ac.transpose(0,1,3,2)@Kr@CR)
        add('relative_raw_deg',raw);add('relative_coherent_local_corrected_deg',coherent)
        add('relative_independent_offset_corrected_deg',local)
        roles += [m['role']]*len(A)
        for body,point in definition['points'].items():
            j=IDS[body];v=np.array(point['local_canonical_m']);pa=A[:,j,:3,3]+A[:,j,:3,:3]@v
            for label,T in [('raw',K),('constant_corrected',corrected)]:
                e=(T[:,j,:3,3]+T[:,j,:3,:3]@v-pa)*1000
                add(body+'/'+label+'_position_mm',np.linalg.norm(e,axis=1))
                add(body+'/'+label+'_horizontal_mm',np.linalg.norm(e[:,[0,2]],axis=1))
                add(body+'/'+label+'_height_mm',abs(e[:,1]))
            origin=(K[:,j,:3,3]-A[:,j,:3,3])*1000
            constant=(K[:,j,:3,:3]@v-corrected[:,j,:3,:3]@v)*1000
            dynamic=(corrected[:,j,:3,:3]@v-A[:,j,:3,:3]@v)*1000
            original=(K[:,j,:3,3]+K[:,j,:3,:3]@v-pa)*1000
            assert np.max(abs(origin+constant+dynamic-original))<1e-9
            for label,vec in [('origin',origin),('constant_frame_term',constant),('remaining_rotation_term',dynamic)]:
                add(body+'/'+label+'_horizontal_mm',np.linalg.norm(vec[:,[0,2]],axis=1))
        av=values(A,p.mapping['public_features']);kv=values(K,p.mapping['public_features']);cv=values(corrected,p.mapping['public_features'])
        for key in ('wrist_l','wrist_r'):
            add(key+'/raw_deg',difference(kv[key],av[key]));add(key+'/corrected_deg',difference(cv[key],av[key]))
    data={k:np.concatenate(v) for k,v in store.items()};roles=np.array(roles);scopes={}
    for role,use in scope_masks(roles).items():
        tables={}
        for k,v in data.items():
            if k.startswith('relative_'):tables[k]={b:dist(v[use,j]) for j,b in enumerate(CANONICAL_BODIES)}
            elif k.startswith('wrist_'):tables[k]=[signed(v[use,j]) for j in range(v.shape[1])]
            else:tables[k]=dist(v[use])
        scopes[role]=tables
    np.savez_compressed(OUT/'bvh_offsets_and_proxy.npz',roles=roles,**data)
    save(OUT/'bvh_diagnostics.json',dict(scopes=scopes,offsets=asset(OUT/'bvh_calibration_offsets.json'),
        relative_primary='coherent per-body local offsets applied to both parent and child',
        independent_relative_offset='secondary best constant per relative channel; not used for world sole proxy',
        zero_motion_model_parameter_updates=True,toe_articulation_in_proxy=False,
        dynamic_remainder_is_irreducible_physical_limit=False))


def budget():
    _,reg,p,ev=context(ACTORS[1]);chosen=read(asset(OUT/'budget_selection.json'))['selected']
    pool={}; saved={};entries=[]
    for i,m,z,s in records(ACTORS[1]):
        selected=[v for v in chosen if v['record']==i]
        if not selected:continue
        ix=np.array([v['frame'] for v in selected]);entries+=selected
        for k,v in s.items():pool.setdefault(k,[]).append(v[ix])
        for k in ('q','solver_status','projected_gradient'):saved.setdefault(k,[]).append(z[k][ix])
    r={k:np.concatenate(v) for k,v in pool.items()};old={k:np.concatenate(v) for k,v in saved.items()}
    assert len(r['time'])==200
    x24,T24,s24,i24,g24=p.solve(r)
    q24=p.fk.full_coordinates(x24)
    reproduction=float(np.max(abs(q24-old['q'])))
    assert reproduction<1e-9, reproduction
    assert np.array_equal(s24,old['solver_status'])
    p.reg=copy.deepcopy(reg);p.reg['solver']['maximum_iterations']=120
    x120,T120,s120,i120,g120=p.solve(r)
    q120,native_p,native_r=p.verify_native(x120)
    e24=p.residual(x24,r);e120=p.residual(x120,r)
    costs24=np.sum(e24*e24,axis=1);costs120=np.sum(e120*e120,axis=1)
    assert np.all(costs120<=costs24+1e-12)
    groups=np.array([v['group'] for v in entries]);roles=np.array([v['role'] for v in entries])
    scopes={}
    for group,mask in [('all',np.ones(200,bool)),('unresolved',groups=='unresolved'),('converged',groups=='converged')]:
        item=dict(frames=int(mask.sum()),calibration_frames=int((mask&(roles=='calibration')).sum()),
                  validation_frames=int((mask&(roles=='validation')).sum()),converged_24=int((mask&(s24==1)).sum()),
                  converged_120=int((mask&(s120==1)).sum()),objective_24=dist(costs24[mask]),objective_120=dist(costs120[mask]),
                  objective_paired_reduction=dist((costs24-costs120)[mask]),geometry={})
        for name,j in [('pelvis',0),('left_ankle',13),('right_ankle',14)]:
            ok=mask&r['position_valid'][:,j]
            a=(T24[:,j,:3,3]-r['frames'][:,j,:3,3])*1000;b=(T120[:,j,:3,3]-r['frames'][:,j,:3,3])*1000
            item['geometry'][name]=dict(position_24_mm=dist(np.linalg.norm(a[ok],axis=1)),position_120_mm=dist(np.linalg.norm(b[ok],axis=1)),
                paired_position_reduction_mm=signed((np.linalg.norm(a,axis=1)-np.linalg.norm(b,axis=1))[ok]),
                height_24_mm=dist(abs(a[ok,1])),height_120_mm=dist(abs(b[ok,1])))
        scopes[group]=item
    np.savez_compressed(OUT/'budget_200_frames.npz',q24=q24,q120=q120,target24=T24,target120=T120,status24=s24,status120=s120,
                        iterations24=i24,iterations120=i120,gradient24=g24,gradient120=g120,objective24=costs24,objective120=costs120)
    save(OUT/'budget_result.json',dict(scopes=scopes,ordered_selection=entries,baseline_q_reproduction_max=reproduction,
        native_fk_position_max_m=native_p,native_fk_matrix_max=native_r,single_candidate=True,initialization_unchanged=True,
        only_setting_changed={'maximum_iterations':[24,120]},full_population_convergence_not_estimated=True,
        models_unchanged=True,locks_and_domains_passed=True))


def geometry_model():
    """Static XML/function audit and frozen-pose vector bookkeeping, no fit."""
    _,reg,p,ev=context(ACTORS[1]);verify_asset(reg['base_model'])
    base=ET.parse(reg['base_model']['path']).getroot();target=ET.parse(p.freeze['model']['path']).getroot()
    provenance=read(p.freeze['provenance']);curves={};identities={}
    for side in ['l','r']:
        name='walker_knee_'+side
        bj=base.find('.//CustomJoint[@name="'+name+'"]');tj=target.find('.//CustomJoint[@name="'+name+'"]')
        def normalized(node):return (node.tag,tuple(sorted(node.attrib.items())),(node.text or '').strip(),tuple(normalized(c) for c in node))
        identities[side]=dict(spatial_transform_unchanged=normalized(bj.find('SpatialTransform'))==normalized(tj.find('SpatialTransform')),
            translation_function_types=[next(c for c in ax if c.tag not in ('axis','coordinates')).tag for ax in tj.find('SpatialTransform') if ax.get('name').startswith('translation')])
        assert identities[side]['spatial_transform_unchanged']
        # A static, one-joint geometric curve, not pose candidates or re-fitting.
        q=np.linspace(p.fk.lo[p.fk.fi['knee_angle_'+side]],p.fk.hi[p.fk.fi['knee_angle_'+side]],1401)
        x=np.tile([p.fk.defaults[p.fk.index[n]] for n in p.fk.free],(len(q),1));x[:,p.fk.fi['knee_angle_'+side]]=q
        rs,ps=p.fk.forward(x)
        thigh=np.linalg.norm(ps['tibia_'+side]-ps['femur_'+side],axis=1)
        shank=np.linalg.norm(ps['talus_'+side]-ps['tibia_'+side],axis=1)
        reach=np.linalg.norm(ps['talus_'+side]-ps['femur_'+side],axis=1)
        geom=bend(ps['femur_'+side],ps['tibia_'+side],ps['talus_'+side])
        length=next(v['length_m'] for v in provenance['parameters'] if v['parameter']=='scale/femur_'+side)
        curves[side]=dict(knee_q_deg=np.degrees(q).tolist(),hip_to_ankle_m=reach.tolist(),hip_to_knee_m=thigh.tolist(),
            knee_to_ankle_m=shank.tolist(),geometric_bend_deg=geom.tolist(),source_thigh_length_m=length,
            neutral_thigh_length_error_mm=float((thigh[0]-length)*1000),sampled_min_reach_m=float(reach.min()),
            sampled_argmin_q_deg=float(np.degrees(q[reach.argmin()])),monotone_decreasing_on_grid=bool(np.all(np.diff(reach)<0)))
    store={};roles=[];closure=0.;foot_anchor=0.
    def add(k,v):store.setdefault(k,[]).append(v)
    for i,m,z,s in records(ACTORS[1]):
        A=s['frames'];K=z['target_transforms'];ap=A[...,:3,3];kp=K[...,:3,3]
        x=z['q'][:,[p.fk.index[n] for n in p.fk.free]];rs,ps=p.fk.forward(x)
        roles += [m['role']]*len(A)
        for side,label in [('l','L'),('r','R')]:
            h,j,f=[IDS[label+t] for t in ('Thigh','Shank','Foot')]
            foot_anchor=max(foot_anchor,float(np.max(abs(kp[:,f]-ps['talus_'+side]))))
            valid=s['position_valid'][:,[h,j,f]].all(1)
            uk=kp[:,f]-kp[:,j];ua=ap[:,f]-ap[:,j]
            lk=np.linalg.norm(uk,axis=1);la=np.linalg.norm(ua,axis=1)
            e=kp[:,f]-ap[:,f];en=np.linalg.norm(e,axis=1);eh=np.divide(e,en[:,None],out=np.zeros_like(e),where=en[:,None]>1e-12)
            terms={'shank_origin':kp[:,j]-ap[:,j], 'tibia_direction':la[:,None]*(uk/lk[:,None]-ua/la[:,None]), 'tibia_length':(lk-la)[:,None]*uk/lk[:,None]}
            closure=max(closure,float(np.max(abs(sum(terms.values())-e))))
            for name,v in terms.items():
                add(side+'/'+name+'_norm_mm',np.where(valid,np.linalg.norm(v,axis=1)*1000,np.nan))
                add(side+'/'+name+'_error_projection_mm',np.where(valid,np.sum(v*eh,axis=1)*1000,np.nan))
            reachA=np.linalg.norm(ap[:,f]-ap[:,h],axis=1)
            reachK=np.linalg.norm(kp[:,f]-kp[:,h],axis=1)
            add(side+'/source_bend_deg',np.where(valid,bend(ap[:,h],ap[:,j],ap[:,f]),np.nan))
            add(side+'/target_bend_deg',np.where(valid,bend(kp[:,h],kp[:,j],kp[:,f]),np.nan))
            add(side+'/source_reach_mm',np.where(valid,reachA*1000,np.nan))
            add(side+'/reach_gap_below_sampled_min_mm',np.where(valid,np.maximum(curves[side]['sampled_min_reach_m']-reachA,0)*1000,np.nan))
            add(side+'/actual_reach_difference_mm',np.where(valid,(reachK-reachA)*1000,np.nan))
            add(side+'/ankle_error_mm',np.where(valid,en*1000,np.nan))
            add(side+'/hip_error_mm',np.where(valid,np.linalg.norm(kp[:,h]-ap[:,h],axis=1)*1000,np.nan))
            add(side+'/knee_upper',abs(x[:,p.fk.fi['knee_angle_'+side]]-p.fk.hi[p.fk.fi['knee_angle_'+side]])<=1e-8)
            add(side+'/q_knee_deg',np.degrees(x[:,p.fk.fi['knee_angle_'+side]]))
            add(side+'/objective_foot_orientation_deg',np.where(s['rotation_valid'][:,f],angles(A[:,f,:3,:3].transpose(0,2,1)@K[:,f,:3,:3]),np.nan))
            add(side+'/shank_direction_error_deg',np.degrees(np.arccos(np.clip(np.sum((uk/lk[:,None])*(ua/la[:,None]),axis=1),-1,1))))
            # Trace the actual residual vector in the source pelvis reference;
            # this is diagnostic bookkeeping, not a new target convention.
            local=np.einsum('nji,nj->ni',A[:,0,:3,:3],kp[:,j]-ap[:,j])*1000
            for axis,k in enumerate(('anterior','superior','right')):add(side+'/shank_error_'+k+'_mm',np.where(valid,local[:,axis],np.nan))
    assert foot_anchor<1e-12 and closure<1e-12
    data={k:np.concatenate(v) for k,v in store.items()};roles=np.array(roles);scopes={}
    for role,rm in scope_masks(roles).items():
        result={}
        for side in ['l','r']:
            rows={}
            for name,group in [('all',np.ones(len(roles),bool)),('knee_upper',data[side+'/knee_upper']),('not_upper',~data[side+'/knee_upper']),
                               ('high_ankle_80mm',data[side+'/ankle_error_mm']>=80),('small_flexion',data[side+'/q_knee_deg']<=15)]:
                use=rm&group
                row={k.removeprefix(side+'/'):signed(v[use]) for k,v in data.items() if k.startswith(side+'/') and not k.endswith('/knee_upper')}
                row.update(frames=int(use.sum()),upper_boundary_fraction=float(data[side+'/knee_upper'][use].mean()) if use.any() else None,
                           reach_shorter_than_sampled_envelope=int((data[side+'/reach_gap_below_sampled_min_mm'][use]>0).sum()))
                rows[name]=row
            result[side]=rows
        scopes[role]=result
    np.savez_compressed(OUT/'andy_reach_and_ankle_decomposition.npz',roles=roles,**data)
    save(OUT/'geometry_model.json',dict(function_identity=identities,curves=curves,scopes=scopes,
        target_foot_origin_vs_talus_max_m=foot_anchor,ankle_vector_closure_max_m=closure,
        geometric_curve_not_pose_optimization=True,grid_spacing_deg=0.1,global_minimum_mathematically_certified=False,
        knee_angles_are_not_identical_to_geometric_long_axis_bend=True))


def ankle_axis():
    """Read-only single-axis invariant, using point directions and foot frames.

    With subtalar locked, the shank direction expressed in the foot frame
    traverses a circle as the one ankle coordinate varies. The circle's axial
    projection is constant. Its latitude mismatch is a necessary incompatibility
    for holding BOTH the A foot orientation and A shank direction exactly; it
    is not a lower bound on the multi-objective fitted endpoint error.
    """
    _,reg,p,ev=context(ACTORS[1]);circles={};store={};roles=[]
    def add(k,v):store.setdefault(k,[]).append(v)
    for side,label in [('l','L'),('r','R')]:
        joint=next(j for j in p.fk.joints if j['name']=='ankle_'+side)
        moving=[a for a in joint['axes'] if a[2]=='ankle_angle_'+side and len(a[3])>1]
        assert len(moving)==1 and moving[0][0] and len(moving[0][3])==2
        # Three separated values determine the plane; an entire 401-value
        # curve verifies it without any action-specific state optimization.
        x=np.tile([p.fk.defaults[p.fk.index[n]] for n in p.fk.free],(401,1))
        x[:,p.fk.fi['ankle_angle_'+side]]=np.linspace(p.fk.lo[p.fk.fi['ankle_angle_'+side]],p.fk.hi[p.fk.fi['ankle_angle_'+side]],401)
        R,P=p.fk.canonical(x,p.segments);names=list(p.segments);j=names.index(label+'Shank');f=names.index(label+'Foot')
        up=P[:,j]-P[:,f];length=np.linalg.norm(up,axis=1);up/=length[:,None]
        w=np.einsum('nji,nj->ni',R[:,f],up)
        axis=np.cross(w[200]-w[0],w[400]-w[0]);axis/=np.linalg.norm(axis)
        if axis[2]<0:axis=-axis
        c=float(w[0]@axis);plane_error=float(np.max(abs(w@axis-c)))
        assert plane_error<1e-12
        circles[side]=dict(foot_local_axis=axis.tolist(),constant_projection=c,latitude_deg=float(np.degrees(np.arcsin(c))),
            curve_plane_max=plane_error,shank_length_m=float(length[0]),one_active_rotation_function=True,subtalar_locked=True)
    for i,m,z,s in records(ACTORS[1]):
        A=s['frames'];K=z['target_transforms'];roles += [m['role']]*len(A)
        for side,label in [('l','L'),('r','R')]:
            j,f=IDS[label+'Shank'],IDS[label+'Foot'];h=IDS[label+'Thigh'];axis=np.array(circles[side]['foot_local_axis']);c=circles[side]['constant_projection']
            valid=s['position_valid'][:,j]&s['position_valid'][:,f]&s['rotation_valid'][:,f]
            def local_direction(T):
                u=T[:,j,:3,3]-T[:,f,:3,3];u/=np.linalg.norm(u,axis=1)[:,None]
                return np.einsum('nji,nj->ni',T[:,f,:3,:3],u)
            wa=local_direction(A);wk=local_direction(K)
            lat=np.arcsin(np.clip(wa@axis,-1,1));gap=lat-np.arcsin(c)
            add(side+'/source_circle_latitude_gap_deg',np.where(valid,np.degrees(gap),np.nan))
            add(side+'/fixed_foot_direction_chord_mm',np.where(valid,2*np.sin(abs(gap)/2)*circles[side]['shank_length_m']*1000,np.nan))
            add(side+'/target_invariant_error',wk@axis-c)
            add(side+'/standing', (z['q'][:,p.fk.index['knee_angle_'+side]]<=np.deg2rad(15)) & (abs(z['q'][:,p.fk.index['hip_flexion_'+side]])<=np.deg2rad(15)))
            add(side+'/source_small_bend',bend(A[:,h,:3,3],A[:,j,:3,3],A[:,f,:3,3])<=15)
    data={k:np.concatenate(v) for k,v in store.items()};roles=np.array(roles);scopes={}
    for role,rm in scope_masks(roles).items():
        scopes[role]={}
        for side in ['l','r']:
            scopes[role][side]={}
            for group,gm in [('all',np.ones(len(roles),bool)),('standing',data[side+'/standing']),('source_small_bend',data[side+'/source_small_bend'])]:
                scopes[role][side][group]={k.removeprefix(side+'/'):signed(v[rm&gm]) for k,v in data.items() if k.startswith(side+'/') and k.endswith(('deg','mm','error'))}
    np.savez_compressed(OUT/'andy_ankle_axis_invariant.npz',roles=roles,**data)
    save(OUT/'ankle_axis_invariant.json',dict(circles=circles,scopes=scopes,
        formula='latitude gap = asin(axis dot R_foot_A.T unit(knee_A-ankle_A)) - asin(target constant projection)',
        interpretation='conditional incompatibility when both frozen A foot orientation and shank direction are held; mapping conventions included; no attribution to anatomical pathology or globally irreducible endpoint error',
        no_pose_solves=True,no_model_changes=True))


def finalize():
    registration=read(asset(OUT/'registration.json'))
    refs=list(registration['protected'])+[registration['input_registration']]
    for actor in ACTORS:
        d,reg,p,ev=context(actor)
        refs.extend(p.freeze['immutable_assets'])
        row=next(a for a in reg['actors'] if a['actor_id']==actor)
        refs.extend(row[k] for k in ('model','actor_receipt','source_mapping','public_features'))
        cache=read(asset(OUT/actor.replace('/','__')/'source_cache.json'))
        refs.extend(cache['original_source_inputs'])
        for ref in ev['records']:
            refs += [ref, read(ref)['states']]
        for entry in cache['records']:refs.append(entry['cache'])
        # Repeat member-only hash verification, never read the entire archive
        # as a dataset nor touch another actor's member.
        access=PilotAccess(asset(OUT/'source_registration.json'),actor,OUT/(actor.replace('/','__')+'_final_access.jsonl'))
        access.enable_evaluation(json.loads((d/'selected_freeze.json').read_text()))
        if actor.startswith('bvh/'):
            for motion in access.rows:access.bvh(motion,row['archive'])
    refs={ref['path']:ref for ref in refs}
    for ref in refs.values():verify_asset(ref)
    tests=(OUT/'pytest.log').read_text();assert '12 passed' in tests and 'failed' not in tests
    required=['bounds','andy_diagnostics','bvh_diagnostics','budget_result','geometry_model','ankle_axis_invariant']
    data={k:read(asset(OUT/(k+'.json'))) for k in required}
    assert data['bounds']['frame_count']==200540
    assert len(data['budget_result']['ordered_selection'])==200
    assert all(v==0 for v in data['andy_diagnostics']['strict_mask_counts'].values())
    paths=subprocess.check_output(['git','-C',str(REPO),'diff','--name-only',BASELINE],text=True).splitlines()
    assert not paths, 'Only new files are authorized, tracked baseline changed: '+str(paths)
    forbidden=[n for n in sys.modules if 'frozen_historical' in n]
    assert not forbidden,forbidden
    save(OUT/'preservation.json',dict(baseline=BASELINE,verified_hash_count=len(refs),assets=list(refs.values()),
         frozen_models_registry_contract_dashboard_plans_unchanged=True,tracked_baseline_changes=paths,
         heldout_files_opened=0,other_dev_actors_run=0,no_original_3350_inventory_read=True,
         no_environment_install_or_change=True,forbidden_runtime_modules=forbidden,
         scope='Only explicitly allowed two-pilot inputs and frozen control files verified; no claim of a fresh whole-reference-tree hash audit'))
    lines=['# 全量只读诊断表', '', '基线 '+BASELINE+'；数值来自冻结轨迹，所有对照不改模型/注册表。', '', '## Andy 坐标触边（1e-8 原生单位）', '',
           '|划分|坐标|下限帧|上限帧|比例|触边左/右踝 P95 mm|未触边左/右踝 P95 mm|','|---|---|---:|---:|---:|---|---|']
    def num(v):return '—' if v is None else f'{v:.4f}'
    for role in ('calibration','validation'):
        for name,v in data['bounds']['scopes'][role]['coordinates'].items():
            groups=[' / '.join(num(v['errors_mm'][g][b]['p95']) for b in ('left_ankle','right_ankle')) for g in ('hit','not_hit')]
            lines.append(f'|{role}|{name}|{v["lower"]}|{v["upper"]}|{100*v["hit_fraction"]:.4f}%|{groups[0]}|{groups[1]}|')
    lines += ['', '## Andy 长轴和冻结带符号约定', '', '带符号约定表不授予独立轴向旋转；bend 为无符号三点夹角，pitch 为无近端旋转的线夹角。', '',
              '|划分|读出|n|signed mean °|RMS °|P50 °|P95 °|P99 °|Max °|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for role in ('calibration','validation'):
        for k,v in data['andy_diagnostics']['scopes'][role]['features'].items():
            if 'error_deg' not in k:continue
            d=v['absolute'];lines.append('|'+ '|'.join([role,k,str(d['n']),num(v['signed_mean'])]+[num(d[j]) for j in ('rms','p50','p95','p99','max')])+'|')
    lines += ['', '## BVH 相对旋转', '', '每个体段单一局部偏移，仅两条标定动作等权估计；主表同时传播父段/子段修正。', '',
              '|划分|体段|原 RMS/P50/P95 °|修正后 RMS/P50/P95 °|','|---|---|---|---|']
    for role in ('calibration','validation'):
        v=data['bvh_diagnostics']['scopes'][role]
        for body in CANONICAL_BODIES:
            ds=[v[k][body] for k in ('relative_raw_deg','relative_coherent_local_corrected_deg')]
            lines.append('|'+ '|'.join([role,body]+[' / '.join(num(d[k]) for k in ('rms','p50','p95')) for d in ds])+'|')
    lines += ['', '## BVH 足底代理', '', '|划分|侧|分量|原 RMS/P50/P95 mm|修正后 RMS/P50/P95 mm|','|---|---|---|---|---|']
    for role in ('calibration','validation'):
        v=data['bvh_diagnostics']['scopes'][role]
        for side in ('L','R'):
            for component in ('position','horizontal','height'):
                ds=[v[f'{side}Foot/{label}_{component}_mm'] for label in ('raw','constant_corrected')]
                lines.append('|'+ '|'.join([role,side,component]+[' / '.join(num(d[k]) for k in ('rms','p50','p95')) for d in ds])+'|')
    lines += ['', '其余逐组向量分解、29 自由坐标的骨盆分组分布、几何曲线、200 帧明细与输入哈希见同目录各 JSON/NPZ；缺失值不填零。', '']
    (OUT/'diagnostic_tables.md').write_text('\n'.join(lines))
    summary=dict(schema='pilot-projection-forensics-summary-v1',baseline=BASELINE,external_root=str(OUT),
        actors=list(ACTORS),frames={'andy':200540,'bvh':29429},calibration_only_constant_offset_fit=True,
        pose_refit_frames=200,multistart=False,model_or_registry_updates=0,heldout_file_reads=0,
        pytest_passed=12,read_only_preservation=asset(OUT/'preservation.json'),tables=asset(OUT/'diagnostic_tables.md'),
        evidence={k:asset(OUT/(k+'.json')) for k in required},
        findings={
            'andy_ankle_tail':'All validation ankle errors >=80 mm occur with the same-side knee at its 140 degree upper bound; source geometric bends about 157 degrees.',
            'scaling':'Inherited knee translations are PolynomialFunction, unchanged. Hypothetical missing uniform scale has <0.32 mm direct displacement; standing shank error is dominated by lateral direction mismatch, not length/hip-anchor bias.',
            'budget':'100/100 selected unresolved frames converge by 120 iterations; maximum ankle-position change <0.012 mm; not an estimate of population convergence.',
            'masks':'Blanket proximal SO3 gate suppresses point-derived channels. Frozen signed charts and rotation-free geometric channels are separately reported; positions alone cannot certify the old signed sagittal chart.',
            'bvh':'Calibration-only constant local chart offsets reduce, but do not eliminate, independent validation rotation and sole-proxy errors.',
            'physical_limit':'Fixed-ROM deep-flexion incompatibility is supported. Remaining residuals are not a proven irreducible musculoskeletal-family limit; foot chart and coupled axes remain confounded.'},
        next_priority=['define per-feature observability and local chart semantics','validate calf/foot axis coupling and readout conventions before v2 calibration','make knee translation scaling explicit with a neutral-length regression','use 120 single-candidate iterations for convergence bookkeeping, not as geometric fix'],
        expand_remaining_14_dev=False,start_8_baseline_fits=False)
    summary['implementation']=asset(Path(__file__))
    ref=save(OUT/'compact_summary.json',summary)
    assert Path(ref['path']).stat().st_size<500000
    files=[asset(path)|{'bytes':path.stat().st_size} for path in sorted(OUT.rglob('*')) if path.is_file() and 'pytest_tmp' not in str(path) and not path.name.endswith('.log')]
    save(OUT/'artifact_index.json',dict(files=files,large_artifacts_external_only=True,models_serialized=0))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','cache','bounds','andy','bvh','budget','geometry_model','ankle_axis','finalize'])
    parser.add_argument('--actor',choices=ACTORS);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # An absent mount must not silently turn this into a system-disk run.
    assert OUT.stat().st_dev != REPO.stat().st_dev
    os.chdir(OUT)
    contract=json.loads((REPO/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v1.json').read_text())
    denials=install_heldout_read_seal(contract,OUT/'denials.jsonl')
    opens=set()
    def audit(event,args):
        if event != 'open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0])).resolve()
        mode=args[1];flags=args[2] or 0
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing and not path.is_relative_to(OUT):raise PermissionError('forensics_external_writes_only: '+str(path))
        if not writing and ('/develop_logs/test_runs/' in str(path) or '/datasets/' in str(path)):
            opens.add(str(path))
    sys.addaudithook(audit)
    if args.phase=='prepare':prepare()
    elif args.phase=='cache':cache_sources(args.actor)
    elif args.phase=='bounds':bounds()
    elif args.phase=='andy':andy()
    elif args.phase=='bvh':bvh()
    elif args.phase=='budget':budget()
    elif args.phase=='geometry_model':geometry_model()
    elif args.phase=='ankle_axis':ankle_axis()
    elif args.phase=='finalize':finalize()
    for ref in read(asset(OUT/'registration.json'))['protected']:verify_asset(ref)
    save(OUT/('access_'+args.phase+('_'+args.actor.replace('/','__') if args.actor else '')+'.json'),
         dict(read_paths=sorted(opens), denied_heldout=denials, protected_hashes_unchanged=True, completed_unix=time.time()))


if __name__ == '__main__':
    main()
