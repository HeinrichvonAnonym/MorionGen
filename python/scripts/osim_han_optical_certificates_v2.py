#!/usr/bin/env python
"""Han v2 production: preregistered three actions; exact D reuse; strict scoped gates."""
from pathlib import Path
import argparse,ast,copy,json,multiprocessing,shutil,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import osim_optical_pilot_support as u
from motiogen.evalkit.alignment import han_optical_protocol_v2 as adapter
from motiogen.evalkit.alignment import native_optical_tracking as native
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import certification as cert

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_optical_certificates_v2')
V1=u.ROOT/'develop_logs/test_runs/20261128_han_optical_certificates/run_v3'
D=OUT.parent/'20261128_han_pelvis_controls_cd/run_v1'
BASE='b0ddb2fdc83a0db29c681068ad9f94b7f4a4cb8e'
PROTOCOL=u.CFG/'han_optical_protocol_v2.json'
DENIALS=u.DENIALS


def write(path,value):
    path=Path(path);assert path.is_relative_to(OUT);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as h:json.dump(value,h,indent=2,ensure_ascii=False,allow_nan=False);h.write('\n')
    return u.asset(path)


def pulse(path,value):
    assert Path(path).is_relative_to(OUT);Path(path).write_text(json.dumps(value)+'\n')


def registration(out):
    reg=u.read(out/'registration.json')
    for ref in reg['frozen_inputs']:cert.verify_asset(ref)
    return reg


def numerical_provenance():
    old=u.ROOT/'utils/motiogen/evalkit/han_pelvis_diagnostics.py';new=Path(adapter.__file__)
    def functions(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
    a,b=functions(old),functions(new)
    assert all(a[k]==b[k] for k in ('geometry_update','calibrate_three'))
    assert adapter.ReviewedFixedTreeIK is solver.ReviewedFixedTreeIK
    assert adapter.causal_analytic_initial is solver.causal_analytic_initial
    return dict(original=u.asset(old),production=u.asset(new),calibration_functions_AST_identical=True,
        solver='unchanged core.fixed_tree_solver.solve',no_translation_release=True)


def register(out):
    assert u.read(OUT/'protection_before.json')['baseline']==BASE
    out.mkdir(exist_ok=False);old=u.read(V1/'registration.json');policy=u.read(PROTOCOL);actors=copy.deepcopy(old['actors'])
    for a,p in zip(actors,policy['actors']):
        assert a['actor_id']==p['actor_id']
        selected,_=adapter.select_added_action(a);assert p['calibration_motions']==a['calibration_motions']+[selected['motion']]
        a['production_calibration_motions']=p['calibration_motions']
        for key in ['retained_motions','quarantined_motions','unscored_nonisomorphic_motions','mandatory_disclosures']:assert a[key]==p[key]
    assert sum(len(a['records']) for a in actors)==403 and sum(sum(r['frames'] for r in a['records']) for a in actors)==1581818
    assert sum(len(a['production_calibration_motions']) for a in actors)==21
    deps=u.dependencies(__file__);provenance=numerical_provenance()
    refs=[*deps['static_graph'],u.asset(PROTOCOL),u.asset(u.CFG/'active_architecture_v1.json'),u.asset(OUT/'preselection.json'),u.asset(V1/'registration.json'),u.asset(D/'registration.json'),
        old['source_disposition'],old['frozen_handoff'],old['acceptance_contract'],old['ROM_contract'],old['feature_policy'],provenance['original']]
    for a in actors:refs.append(u.asset(V1/a['actor_id'].replace('/','_')/'prepared.json'))
    for aid in policy['reuse_actors']:refs.append(u.asset(D/'D'/aid.replace('/','_')/'prepared.json'))
    for ref in deps['static_graph']:
        p=Path(ref['path']);dest=out/'implementation'/p.relative_to(u.ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    write(out/'registration.json',dict(baseline=BASE,source='han',actors=actors,config=old['config'],policy=policy,protocol=u.asset(PROTOCOL),
        source_disposition=u.asset(PROTOCOL),original_source_disposition=old['source_disposition'],frozen_handoff=old['frozen_handoff'],acceptance_contract=old['acceptance_contract'],ROM_contract=old['ROM_contract'],feature_policy=old['feature_policy'],
        frozen_inputs=refs,dependency_audit=deps,numerical_provenance=provenance,environment=u.environment(),validation_workers=old['validation_workers'],
        source_mask_roles_unchanged=True,production_calibration_role_override_explicit=True,**DENIALS))


def prepare(out,actor):
    reg=registration(out);cfg=reg['config'];aid=actor['actor_id'];folder=out/aid.replace('/','_');folder.mkdir(exist_ok=False)
    oldprep=u.read(V1/aid.replace('/','_')/'prepared.json');fullnames=list(cfg['markers']);names=adapter.primary_names(cfg,'B');ix=[fullnames.index(n) for n in names]
    sk,owners,sites,raws,frames,seed=adapter.prepare_inputs(actor,cfg,oldprep,u.read)
    if aid in reg['policy']['reuse_actors']:
        old=u.read(D/'D'/aid.replace('/','_')/'prepared.json');cal=copy.deepcopy(u.read(old['calibration']));receipt=copy.deepcopy(u.read(cal['actor_receipt']))
        oldreg=u.read(D/'registration.json');assert oldreg['config']==cfg
        assert cal['primary_names']==names and cal['owners']==owners.tolist() and cal['seed']==seed and cal['prescreen']==oldprep['prescreen']
        assert cal['calibration']['calibration_ids']==actor['production_calibration_motions']
        assert np.array_equal(sites[ix],np.array(cal['calibration']['initial_sites_m'])) and np.array_equal(sk.offsets_m,np.array(cal['calibration']['initial_offsets_m']))
        prior=cal['actor_receipt'];receipt['diagnostic_candidate']=False
        receipt['geometry_evidence']=dict(status='passed',reference_origin='user_approved_D_protocol_v2_promotion',original_receipt=prior,protocol=reg['protocol'],geometry_stable=cal['calibration']['geometry_stable'])
        receipt['production_promotion']=dict(protocol=reg['protocol'],model_bytes_unchanged=True,source_receipt=prior)
        cal['actor_receipt']=write(folder/'actor.actor.json',receipt)
        reuse=write(folder/'reuse.json',dict(passed=True,source_preparation=u.asset(D/'D'/aid.replace('/','_')/'prepared.json'),source_calibration=old['calibration'],
            model=cal['model'],all_local_sites_and_offsets_unchanged=True,numerical_implementation=reg['numerical_provenance'],initial_sites_offsets_seed_equal=True,original_masks_equal=True,
            calibration_motions_equal=True,source_actor_records_equal=actor['records']==old['records'],new_calibrations=0,new_IK_runs=0,**DENIALS))
        assert actor['records']==old['records'];local=cal['local_sites_m'];sk=compiler.FixedSkeleton.from_dict(cal['geometry'])
    else:
        sk,primary,metadata,poses=adapter.calibrate_three(sk,names,owners[ix],sites[ix],raws,oldprep['prescreen'],frames,cfg=cfg,
            calibration_ids=actor['production_calibration_motions'],progress=lambda r:pulse(folder/'progress.json',dict(phase='calibration',**r)))
        local=dict(zip(names,primary.tolist()));monitors,monitor_meta=adapter.monitoring_sites(sk,cfg,raws,metadata,poses);local.update(monitors)
        with (folder/'calibration_poses.npz').open('xb') as h:np.savez_compressed(h,**poses)
        receipt=compiler.compile_osim(sk,folder/'actor.osim',actor_id=aid+':optical:v2',diagnostic_candidate=not metadata['geometry_stable'],
            geometry_evidence=dict(status='passed' if metadata['geometry_stable'] else 'failed',reference_origin='approved_three_action_D_protocol',protocol=reg['protocol'],geometry_stable=metadata['geometry_stable']),
            world_up='Y',offset_frame='parent',landmarks={b:{n:local[n] for n in fullnames if cfg['markers'][n]['body']==b} for b in cfg['names']})
        cal=dict(actor_id=aid,model=receipt['model'],actor_receipt=u.asset(folder/'actor.actor.json'),geometry=sk.as_dict(),local_sites_m=local,owners=owners.tolist(),primary_names=names,primary_owners=owners[ix].tolist(),seed=seed,
            calibration=metadata,monitor_attachment_estimation=monitor_meta,prescreen=oldprep['prescreen'],source_mapping=cfg,**DENIALS);reuse=None
    compiler.audit_model(receipt)
    cal.update(variant='production_v2',production_protocol=reg['protocol'],production_calibration_motions=actor['production_calibration_motions'],reuse=reuse)
    calref=write(folder/'calibration.json',cal);mapping=native.han_features(sk,cal['model'],local);feature=write(folder/'public_features.json',mapping)
    if reuse:assert mapping==u.read(old['public_features'])
    probes=cert.validate(sk,mapping,receipt);probe=write(folder/'feature_probes.json',probes)
    assert probes['status']=='passed' and max(probes['formula_max_error_deg'],probes['world_invariance_max_deg'])<=1e-8
    result=write(folder/'prepared.json',dict(actor_id=aid,calibration=calref,public_features=feature,feature_probes=probe,prescreen=oldprep['prescreen'],records=actor['records'],registration=u.asset(out/'registration.json'),reuse=reuse,**DENIALS))
    if reuse:
        for row in actor['records']:
            oldref=u.asset(D/'D'/aid.replace('/','_')/'records'/row['motion']/'result.json');r=u.read(oldref)
            for k in ['states','iterations','native_FK','ROM','observability_mask']:cert.verify_asset(r[k])
            r.update(variant='production_v2',calibration=calref,public_features=feature,prepared=result,reused_result=oldref,production_protocol=reg['protocol'])
            assert r['role']==('calibration' if r['motion'] in actor['production_calibration_motions'] else 'validation')
            write(folder/'records'/r['motion']/'result.json',r)
    pulse(folder/'progress.json',dict(phase='prepared',stable=cal['calibration']['geometry_stable'],reused=bool(reuse)));return result


def evaluate_record(out,aid,row):
    reg=registration(out);cfg=reg['config'];folder=out/aid.replace('/','_')/'records'/row['motion']
    folder.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    prep_ref=u.asset(out/aid.replace('/','_')/'prepared.json');prep=u.read(prep_ref);cal=u.read(prep['calibration'])
    raw=native.load_motion(row,cfg);fullnames=list(cfg['markers']);names=cal['primary_names'];ix=[fullnames.index(n) for n in names]
    sk=compiler.FixedSkeleton.from_dict(cal['geometry']);fullowners=np.array(cal['owners']);owners=fullowners[ix]
    sites=np.array([cal['local_sites_m'][n] for n in fullnames]);R=adapter.initialization(raw,cal,cfg,'B')
    result=solver.solve(sk,names,owners,sites[ix],raw,prep['prescreen'],analytic_world_rotations=R,
        settings=cfg['ik'],history_max_age_s=cfg['history_max_age_s'],block_frames=cfg['causal_block_frames'],
        progress=lambda n:pulse(folder/'progress.json',dict(phase='IK',done=int(n),frames=len(raw.times))))
    solve_s=time.monotonic()-start;pulse(folder/'progress.json',dict(phase='native_FK',frames=len(raw.times)))
    receipt=u.read(cal['actor_receipt']);check=compiler.check_native_fk(receipt,result['rotations_rad'],result['root_translation_m'])
    T=compiler.NativeOSIM(receipt).evaluate(result['rotations_rad'],result['root_translation_m'])
    predicted=native.native_markers(T,fullowners,sites)
    roundtrip=float(np.linalg.norm(predicted[:,ix]-result['predictions_m'],axis=-1).max())
    assert max(check['native_FK_position_max_m'],check['native_FK_matrix_max'],roundtrip)<=1e-10
    err=np.linalg.norm(predicted-raw.original_only(),axis=-1);assert np.array_equal(np.isfinite(err),raw.reasons==0)
    e=err[:,ix];values=cert.evaluate(sk,T,u.read(prep['public_features']))
    rom=write(folder/'ROM.json',cert.rom_report(values,u.read(prep['public_features']),u.read(reg['ROM_contract'])))
    monitor_ix=[fullnames.index(n) for n in adapter.MONITORS]
    with (folder/'states.npz').open('xb') as f:
        np.savez_compressed(f,time=raw.times,marker_names=names,marker_residual_m=e,
            all_marker_names=fullnames,all_marker_residual_m=err,monitor_marker_names=adapter.MONITORS,
            monitor_residual_m=err[:,monitor_ix],rotations_rad=result['rotations_rad'],root_translation_m=result['root_translation_m'],
            solver_status=result['solver_status'],solver_iterations=result['solver_iterations'],
            final_gradient_inf=result['final_gradient_inf'],final_check_reclassified=result['final_check_reclassified'],
            initial_history_source=result['initial_history_source'],initial_analytic_source=result['initial_analytic_source'],
            **{'feature_'+k:v for k,v in values.items()})
    with (folder/'iterations.npz').open('xb') as f:np.savez_compressed(f,fields=result['trace_fields'],records=result['trace'])
    primary_raw=pre.RawMotion(raw.actor,raw.motion,raw.role,tuple(names),raw.points[:,ix],raw.times,raw.reasons[:,ix],raw.metadata)
    counts,ranks=native.observability(primary_raw,cfg)
    with (folder/'observability.npz').open('xb') as f:np.savez_compressed(f,body_names=cfg['names'],original_reliable_count=counts,original_point_affine_rank=ranks)
    native_ref=write(folder/'native_FK.json',dict(check,marker_roundtrip_max_m=roundtrip))
    n=int(np.isfinite(e).sum());fulln=int(np.isfinite(err).sum());status=result['solver_status']
    ref=write(folder/'result.json',dict(actor_id=aid,variant='production_v2',motion=row['motion'],role=('calibration' if row['motion'] in cal['production_calibration_motions'] else 'validation'),original_source_role=row['role'],frames=len(raw.times),
        source=row['source'],prescreen_evidence=row['prescreen_evidence'],source_mask=raw.metadata['source_mask'],
        prepared=prep_ref,calibration=prep['calibration'],model=cal['model'],public_features=prep['public_features'],
        states=u.asset(folder/'states.npz'),iterations=u.asset(folder/'iterations.npz'),ROM=rom,native_FK=native_ref,
        native_FK_max_m=max(check['native_FK_position_max_m'],roundtrip),native_matrix_max=check['native_FK_matrix_max'],all_frame_native_FK_count=len(raw.times),
        original_reliable_points=n,original_95_reliable_points=fulln,repaired_samples_used=0,converged_frames=int((status>0).sum()),
        counts=dict(modeled_slots=len(raw.times)*len(names),original_reliable=n,repaired_used=0),
        fit_errors_m=cert.distribution(e),full95_errors_m=cert.distribution(err),monitor_errors_m=cert.distribution(err[:,monitor_ix]),
        regions_m={b:cert.distribution(e[:,owners==j]) for j,b in enumerate(cfg['names'])},
        marker_errors_m={n:cert.distribution(err[:,i]) for i,n in enumerate(fullnames)},
        monitor_point_errors_m={n:cert.distribution(err[:,fullnames.index(n)]) for n in adapter.MONITORS},
        observability_mask=u.asset(folder/'observability.npz'),solve_elapsed_s=solve_s,elapsed_s=time.monotonic()-start,
        formal_certificate_issued=False,**u.DENIALS))
    pulse(folder/'progress.json',dict(phase='completed',frames=len(raw.times)))
    return ref


def run_pool(tasks,workers):
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs={pool.submit(fn,*args):label for fn,args,label in tasks}
        for i,future in enumerate(as_completed(jobs),1):
            try:ref=future.result()
            except BaseException:
                traceback.print_exc()
                for p in pool._processes.values():p.terminate()
                raise
            print(json.dumps(dict(done=i,total=len(jobs),case=jobs[future],result=ref)),flush=True)


def pooled_diagnostics(rows,cfg,scope):
    fullnames=list(cfg['markers']);selected_rows=[r for r in rows if scope=='retained_all' or r['role']!='calibration'];values=[]
    for r in selected_rows:
        cert.verify_asset(r['states'])
        with np.load(r['states']['path']) as z:
            if 'all_marker_residual_m' in z:
                assert z['all_marker_names'].tolist()==fullnames;e=z['all_marker_residual_m']
            else:
                assert z['marker_names'].tolist()==fullnames;e=z['marker_residual_m']
            values.append(e)
    E=np.concatenate(values);result={}
    for key,names in [('all95',fullnames),('common89',adapter.primary_names(cfg,'B')),('monitor6',list(adapter.MONITORS))]:
        ids=[fullnames.index(n) for n in names];v=E[:,ids]
        result[key]=dict(whole=cert.distribution(v),regions={b:cert.distribution(E[:,[fullnames.index(n) for n in names if cfg['markers'][n]['body']==b]]) for b in cfg['names']},
            marker_names=names,observations=int(np.isfinite(v).sum()))
    result['per_monitor']={n:cert.distribution(E[:,fullnames.index(n)]) for n in adapter.MONITORS}
    return result

def run(out):
    reg=registration(out)
    tasks=[(prepare,(out,a),'prepare:'+a['actor_id']) for a in reg['actors'] if not (out/a['actor_id'].replace('/','_')/'prepared.json').exists()]
    run_pool(tasks,reg['validation_workers'])
    tasks=[(evaluate_record,(out,a['actor_id'],r),a['actor_id']+':'+r['motion']) for a in reg['actors'] if a['actor_id'] in reg['policy']['new_IK_actors'] for r in a['records'] if not (out/a['actor_id'].replace('/','_')/'records'/r['motion']/'result.json').exists()]
    run_pool(tasks,reg['validation_workers']);registration(out)
    write(out/'execution.json',dict(completed=True,total_records=403,new_IK_records=268,reused_IK_records=135,new_IK_frames=1043325,reused_IK_frames=538493,**DENIALS))


def geometry_changes(cfg,cal,reference,label):
    result=[];names=adapter.primary_names(cfg,'B')
    for body in cfg['names']:
        ns=[n for n in names if cfg['markers'][n]['body']==body]
        x=np.array([reference['local_sites_m'][n] for n in ns]);y=np.array([cal['local_sites_m'][n] for n in ns])
        X=x-x.mean(0);Y=y-y.mean(0);U,s,Vt=np.linalg.svd(X.T@Y);R=U@np.diag([1,1,np.linalg.det(U@Vt)])@Vt
        shape=np.linalg.norm(X@R-Y,axis=1)
        pairs=[abs(np.linalg.norm(y[i]-y[j])-np.linalg.norm(x[i]-x[j])) for i in range(len(x)) for j in range(i+1,len(x))]
        singular=np.linalg.svd(Y,compute_uv=False)
        result.append(dict(body=body,reference=label,markers=ns,centroid_shift_m=(y.mean(0)-x.mean(0)).tolist(),centroid_shift_norm_m=float(np.linalg.norm(y.mean(0)-x.mean(0))),
            proper_rigid_aligned_shape_change_m=cert.distribution(shape),pair_distance_change_m=cert.distribution(pairs),template_singular_values_m=singular.tolist(),
            template_rank=int(np.linalg.matrix_rank(Y)),fixed_over_all_motion_frames=True,anatomical_center_proven=False))
    return result


def verify_source_asset(descriptor):
    """Validate C3D bytes while keeping source action metadata in its bound record."""
    return cert.verify_asset({key:descriptor[key] for key in ('path','sha256')})


def audit_actor(out,actor):
    from scipy.spatial.transform import Rotation
    reg=registration(out);cfg=reg['config'];aid=actor['actor_id'];folder=out/aid.replace('/','_');prep=u.read(folder/'prepared.json');cal=u.read(prep['calibration'])
    sk=compiler.FixedSkeleton.from_dict(cal['geometry']);receipt=u.read(cal['actor_receipt']);compiler.audit_model(receipt)
    assert sk.as_dict()['offsets_m']==receipt['geometry']['offsets_m']
    assert list(sk.names)==cfg['names'] and list(sk.parents)==cfg['parents'] and list(sk.orders)==cfg['intrinsic_orders']
    import xml.etree.ElementTree as ET
    xml=ET.parse(receipt['model']['path']);assert len(xml.findall('.//Coordinate'))==54
    for joint in xml.findall('.//CustomJoint'):
        frames=joint.findall('./frames/PhysicalOffsetFrame')
        assert np.array_equal(np.fromstring(frames[1].findtext('translation'),sep=' '),np.zeros(3))
    full=list(cfg['markers']);primary=adapter.primary_names(cfg,'B');ix=[full.index(n) for n in primary];mi=[full.index(n) for n in adapter.MONITORS]
    owners=np.array(cal['owners']);sites=np.array([cal['local_sites_m'][n] for n in full]);m=cal['calibration']
    assert m['calibration_ids']==actor['production_calibration_motions'] and len(set(m['calibration_ids']))==3
    assert np.allclose(m['action_weight_sums'],1/3,rtol=0,atol=1e-15)
    assert m['free_offset_bodies']==m['free_attachment_prior_bodies']==['Thorax','LThigh','RThigh']
    assert m['calibration_max_iterations']==100 and m['geometry_stop_m']==.0001 and m['repaired_samples_used']==0
    assert m['diagnostic_holdout_records_used']==0 and m['original_roles']==['calibration','calibration','validation']
    assert len(m['history'])<=100 and m['geometry_stable']==(m['history'][-1]['geometry_change_max_m']<=.0001)
    poses_path=(D/'D'/aid.replace('/','_') if prep['reuse'] else folder)/'calibration_poses.npz'
    by={r['motion']:r for r in actor['records']};raws=[native.load_motion(by[n],cfg) for n in actor['production_calibration_motions']]
    with np.load(poses_path) as z:poses={k:z[k] for k in z.files}
    monitor,_=adapter.monitoring_sites(sk,cfg,raws,m,poses)
    monitor_error=max(float(np.max(abs(np.array(monitor[n])-cal['local_sites_m'][n]))) for n in adapter.MONITORS);assert monitor_error<=1e-12
    rows=[];fresh=[];max_age=max_rebuilt=max_native=max_matrix=0.
    for entry in actor['records']:
        p=folder/'records'/entry['motion']/'result.json';r=u.read(p);old=u.read(V1/aid.replace('/','_')/'records'/entry['motion']/'result.json')
        verify_source_asset(entry['source'])
        assert r['source']==old['source'] and r['source_mask']==old['source_mask'] and r['frames']==old['frames']
        assert r['original_source_role']==entry['role'] and r['role']==('calibration' if r['motion'] in actor['production_calibration_motions'] else 'validation')
        assert r['model']==cal['model'] and r['calibration']==prep['calibration'] and r['public_features']==prep['public_features'] and r['repaired_samples_used']==0
        for key in ['states','iterations','native_FK','ROM','observability_mask']:cert.verify_asset(r[key])
        raw=native.load_motion(entry,cfg)
        with np.load(r['states']['path']) as z:
            E=z['all_marker_residual_m'];assert np.array_equal(z['time'],raw.times) and z['all_marker_names'].tolist()==full and z['marker_names'].tolist()==primary
            assert np.array_equal(np.isfinite(E),raw.reasons==0) and np.array_equal(z['marker_residual_m'],E[:,ix],equal_nan=True) and np.array_equal(z['monitor_residual_m'],E[:,mi],equal_nan=True)
            assert np.isfinite(z['rotations_rad']).all() and np.isfinite(z['root_translation_m']).all() and z['solver_iterations'].max()<=120
            assert int((z['solver_status']>0).sum())==r['converged_frames']
            assert int(np.isfinite(E).sum())==r['original_95_reliable_points']==old['original_reliable_points']
            for key in ['initial_history_source','initial_analytic_source']:
                ids=z[key];current=np.arange(len(raw.times));current=np.broadcast_to(current[:,None],ids.shape) if ids.ndim==2 else current
                good=ids>=0;assert np.all(ids[good]<=current[good]);age=raw.times[current[good]]-raw.times[ids[good]]
                assert np.all(age<=.1+1e-12)
                if len(age):max_age=max(max_age,float(age.max()))
            local=np.stack([Rotation.from_euler(order,z['rotations_rad'][:,j]).as_matrix() for j,order in enumerate(sk.orders)],axis=1)
            world,origin=adapter.selected.forward(sk,local,z['root_translation_m']);prediction=origin[:,owners]+np.einsum('nmij,mj->nmi',world[:,owners],sites)
            difference=float(np.nanmax(abs(np.linalg.norm(prediction-raw.original_only(),axis=-1)-E)));assert difference<=1e-10;max_rebuilt=max(max_rebuilt,difference)
            if prep['reuse']:
                check=compiler.check_native_fk(receipt,z['rotations_rad'],z['root_translation_m'])
                T=compiler.NativeOSIM(receipt).evaluate(z['rotations_rad'],z['root_translation_m']);npred=native.native_markers(T,owners,sites)
                check['all95_marker_roundtrip_max_m']=float(np.max(np.linalg.norm(npred-prediction,axis=-1)))
                assert max(check['native_FK_position_max_m'],check['native_FK_matrix_max'],check['all95_marker_roundtrip_max_m'])<=1e-10
                fresh.append(write(folder/'fresh_native_FK'/entry['motion'].replace('/','_')/'check.json',check))
                max_native=max(max_native,check['native_FK_position_max_m'],check['all95_marker_roundtrip_max_m']);max_matrix=max(max_matrix,check['native_FK_matrix_max'])
        with np.load(r['observability_mask']['path']) as z:
            primary_raw=pre.RawMotion(raw.actor,raw.motion,raw.role,tuple(primary),raw.points[:,ix],raw.times,raw.reasons[:,ix],raw.metadata)
            count,rank=native.observability(primary_raw,cfg)
            assert np.array_equal(count,z['original_reliable_count']) and np.array_equal(rank,z['original_point_affine_rank'])
        max_native=max(max_native,r['native_FK_max_m']);max_matrix=max(max_matrix,r['native_matrix_max']);rows.append(u.asset(p))
    original=u.read(u.read(V1/aid.replace('/','_')/'prepared.json')['calibration'])
    shape=geometry_changes(cfg,cal,original,'v1_95_model_restricted_to_same_89_markers')
    if prep['reuse']:
        b=OUT.parent/'20261128_opencap_s11_and_han_pilot_v2/han_pilot/run_v1/B'/aid.replace('/','_')
        shape+=geometry_changes(cfg,cal,u.read(u.read(b/'prepared.json')['calibration']),'36724dbf_B_same_89_markers')
    geometry=write(folder/'geometry_audit.json',dict(actor_id=aid,bodies=shape,monitor_estimation_max_error_m=monitor_error,shape_not_assumed_unchanged=True,no_shape_acceptance_threshold_invented=True,**DENIALS))
    probes=cert.validate(sk,u.read(prep['public_features']),receipt);probe=write(folder/'audit_feature_probes.json',probes)
    assert max(probes['formula_max_error_deg'],probes['world_invariance_max_deg'])<=1e-8
    return write(folder/'audit.json',dict(passed=True,actor_id=aid,records=rows,frames=sum(r['frames'] for r in actor['records']),geometry_stable=m['geometry_stable'],
        original_masks_and_clock_and_95_domains_preserved=True,max_history_s=max_age,max_rebuilt_residual_m=max_rebuilt,native_FK_max_m=max_native,native_matrix_max=max_matrix,
        all_frame_native_FK_count=sum(r['frames'] for r in actor['records']),fresh_reused_native_FK=fresh,feature_probes=probe,geometry_audit=geometry,**DENIALS))


def audit(out):
    reg=registration(out);run_pool([(audit_actor,(out,a),'audit:'+a['actor_id']) for a in reg['actors']],reg['validation_workers'])
    refs=[u.asset(out/a['actor_id'].replace('/','_')/'audit.json') for a in reg['actors']];rows=[u.read(r) for r in refs]
    assert sum(r['frames'] for r in rows)==1581818 and all(r['passed'] for r in rows)
    write(out/'delivery_audit.json',dict(passed=True,actors=refs,records=403,frames=1581818,new_IK_records=268,reused_records=135,max_native_m=max(r['native_FK_max_m'] for r in rows),
        max_matrix=max(r['native_matrix_max'] for r in rows),max_history_s=max(r['max_history_s'] for r in rows),**DENIALS))


def certify(out):
    reg=registration(out);assert u.read(out/'delivery_audit.json')['passed'];cfg=reg['config'];contract=u.read(reg['acceptance_contract']);summaries=[]
    names=adapter.primary_names(cfg,'B');owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in names])
    for actor in reg['actors']:
        aid=actor['actor_id'];folder=out/aid.replace('/','_');prep=u.read(folder/'prepared.json');cal=u.read(prep['calibration']);audit_ref=u.asset(folder/'audit.json');audit=u.read(audit_ref)
        refs=[u.asset(folder/'records'/r['motion']/'result.json') for r in actor['records']];rows=[u.read(r) for r in refs]
        scopes=cert.optical_scopes(rows,names,cfg['names'],owners);diagnostics={s:pooled_diagnostics(rows,cfg,s) for s in scopes}
        diagnostic_ref=write(folder/'all95_and_monitor6.json',dict(scopes=diagnostics,original_surface_markers=95,primary_markers=89,monitor_markers=list(adapter.MONITORS),**DENIALS))
        obs=write(folder/'observability.json',dict(body_capabilities={b:dict(markers=[n for n in names if cfg['markers'][n]['body']==b],rotation_claim='surface frame only at original affine rank >=2; sparse axial rotations remain conventions') for b in cfg['names']},
            records=[dict(motion=r['motion'],mask=r['observability_mask']) for r in rows],independent_subtalar=False,independent_MTP=False,**DENIALS))
        numerical={k:audit[k] for k in ['native_FK_max_m','native_matrix_max','all_frame_native_FK_count']}
        source_ok=audit['passed'] and audit['geometry_stable'] and audit['original_masks_and_clock_and_95_domains_preserved']
        source_ref=write(folder/'source_validation.json',dict(actor_id=aid,records=refs,protocol=reg['protocol'],original_disposition=reg['original_source_disposition'],
            production_calibration_motions=actor['production_calibration_motions'],audit=audit_ref,source_model_and_mask_identity_passed=source_ok,numerical=numerical,prescreen=prep['prescreen'],no_residual_based_removal=True,**DENIALS))
        rom=u.read(reg['ROM_contract']);rom_sets=dict(path=rom['rom']['npz'],sha256=rom['rom']['npz_sha256'])
        binding=dict(object_id=aid+':optical:retained_89_plus_6_public_ROM_v2',actor_id=aid,modality='optical',model=cal['model'],actor_receipt=cal['actor_receipt'],source_mapping=prep['calibration'],source_validation=source_ref,
            source_disposition=reg['protocol'],original_source_disposition=reg['original_source_disposition'],frozen_handoff=reg['frozen_handoff'],public_features=prep['public_features'],ROM_contract=reg['ROM_contract'],ROM_sets=rom_sets,
            feature_policy=reg['feature_policy'],observability=obs,implementation_registration=u.asset(out/'registration.json'),acceptance_contract=reg['acceptance_contract'],production_protocol=reg['protocol'])
        write(folder/'object.json',binding);probes,covered=cert.validate_binding(binding);probe=write(folder/'final_feature_probes.json',probes)
        triggers=cert.disclosure_triggers(scopes,contract);attribution=[]
        for trigger in triggers:
            chosen=[r for r in rows if trigger['scope']=='retained_all' or r['role']!='calibration'];body=trigger['region'];items=[]
            for r in chosen:
                evidence=u.read(r['prescreen_evidence']);pairs={b:v for b,v in evidence['raw_layout']['groups'].items() if body=='whole' or b==body}
                items.append(dict(motion=r['motion'],role=r['role'],errors=r['fit_errors_m'] if body=='whole' else r['regions_m'][body],
                    primary_marker_errors={n:r['marker_errors_m'][n] for n in names if body=='whole' or cfg['markers'][n]['body']==body},raw_pair_evidence=pairs,
                    source=r['source'],source_mask=r['source_mask'],states=r['states']))
            attribution.append(dict(trigger,read_only_attribution_completed=True,motions=items,unique_physical_cause_proven=False,source_changed=False))
        attrib=write(folder/'attribution.json',dict(triggers=attribution,mandatory_source_disclosures=actor['mandatory_disclosures'],all_six_monitors=diagnostic_ref,
            monitor_per_motion=[dict(motion=r['motion'],markers={n:r['marker_errors_m'][n] for n in adapter.MONITORS}) for r in rows],**DENIALS))
        disclosures=dict(threshold_triggers=triggers,source_findings=actor['mandatory_disclosures'],attribution=attrib,all95_and_six_monitor_residuals=diagnostic_ref,geometry_changes=audit['geometry_audit'],
            thumb_risk='hand/thmb remain primary; thumb micromotion can violate rigidity',auxiliary='trunk_abdl and three extra head fields unscored',
            primary_scope='89 rigid-core surface markers; six joint-capsule monitoring points retained in 95 denominator but not primary gates',
            historical_exposure='all source records development-exposed, including the two pilot actors; strict noncalibration is not blind validation',
            calibration_prior_release='Selected attachment priors are zero; templates may change shape, not proof of anatomical centres')
        checks,failures=cert.optical_checks(binding,scopes,probes,numerical,source_ok=source_ok,observability_ok=covered,disclosures=disclosures)
        if not audit['geometry_stable']:failures.append('calibration_geometry_not_stable')
        evidence_refs=dict(frozen_model_and_source_scope=[source_ref,reg['protocol'],reg['original_source_disposition'],prep['calibration'],audit_ref],
            native_FK_all_frames=[audit_ref,*audit['fresh_reused_native_FK'],*[r['native_FK'] for r in rows]],signed_axes_zero_known_states_and_perturbations=[probe,prep['public_features']],
            approved_ROM_asset_and_observability=[obs,reg['feature_policy'],rom_sets],optical_IK_retained_all=refs,
            optical_IK_retained_noncalibration=[ref for ref,r in zip(refs,rows) if r['role']!='calibration'],tail_disclosures=[attrib,diagnostic_ref,audit['geometry_audit']])
        result=cert.issue(folder,binding,checks=checks,failures=failures,evidence_refs=evidence_refs,evaluation_fields=dict(scopes=scopes,numerical=numerical,feature_probes=probe,
            disclosures=disclosures,retained_motions=actor['retained_motions'],quarantined_motions=actor['quarantined_motions'],unscored_nonisomorphic_motions=actor['unscored_nonisomorphic_motions'],
            calibration_motions=actor['production_calibration_motions'],calibration_geometry_stable=audit['geometry_stable'],attribution=attrib))
        summaries.append(dict(actor_id=aid,result=result,scopes=scopes,failures=failures,numerical=numerical,formula_error_deg=max(probes['formula_max_error_deg'],probes['world_invariance_max_deg']),
            diagnostics=diagnostic_ref,geometry_audit=audit['geometry_audit'],calibration_iterations=len(cal['calibration']['history']),reuse=prep['reuse'],disclosure_count=len(triggers)))
        print(json.dumps(dict(actor=aid,PASS=result['passed'],failures=failures,scopes={k:v['fit_errors_m'] for k,v in scopes.items()})),flush=True)
    assert sum(s['scopes']['retained_noncalibration']['motions'] for s in summaries)==382
    write(out/'summary.json',dict(source='han',actors=summaries,PASS=sum(s['result']['passed'] for s in summaries),FAIL=sum(not s['result']['passed'] for s in summaries),
        original_actors=7,original_records=415,original_frames=1625112,retained_records=403,retained_frames=1581818,calibration_records=21,noncalibration_records=382,
        protocol=reg['protocol'],acceptance_contract=reg['acceptance_contract'],**DENIALS))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run','audit','certify']);p.add_argument('--run',default='run_v1');a=p.parse_args()
    u.environment();{'register':register,'run':run,'audit':audit,'certify':certify}[a.phase](OUT/a.run)
