#!/usr/bin/env python
"""Preregistered C translation-release and D three-action calibration controls."""
from pathlib import Path
import argparse,copy,json,os,shutil,time,traceback,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import osim_optical_pilot_support as u
import osim_han_anchor_pilot as ab
from motiogen.evalkit import han_pelvis_diagnostics as diag
from motiogen.evalkit.alignment import native_optical_tracking as native
from motiogen.evalkit.alignment import han_anchor_pilot as roles
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import certification as cert

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_pelvis_controls_cd')
OLD=u.OUT/'han_pilot/run_v1'
FORENSICS=OUT.parent/'20261128_han_pelvis_tug_of_war_forensics/run_v1'
BASE='b74c4c0904a79ce8d93dd5e195c224bfb175afa1'
DENIALS=dict(u.DENIALS,formal_certificates_issued=0,formal_calibration_registration_changed=False)


def write(path,value):
    path=Path(path);assert path.is_relative_to(OUT);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    return u.asset(path)


def pulse(path,value):
    assert Path(path).is_relative_to(OUT);Path(path).write_text(json.dumps(value)+'\n')


def register(run):
    assert u.read(OUT/'protection_before.json')['baseline']==BASE
    run.mkdir(exist_ok=False);old=u.read(OLD/'registration.json');policy=u.read(OUT/'preselection.json');deps=u.dependencies(__file__)
    for ref in deps['static_graph']:
        p=Path(ref['path']);dest=run/'implementation'/p.relative_to(u.ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    refs=[*deps['static_graph'],u.asset(OUT/'preselection.json'),u.asset(OLD/'registration.json'),u.asset(FORENSICS/'audit.json'),
          old['source_disposition'],old['acceptance_contract'],old['ROM_contract'],old['feature_policy']]
    actors=old['actors'];assert [len(a['records']) for a in actors]==[66,69]
    for actor,selection in zip(actors,policy['actors']):
        assert actor['actor_id']==selection['actor'];actor['diagnostic_calibration']=actor['calibration_motions']+[selection['added']]
        assert len(set(actor['diagnostic_calibration']))==3
        refs.append(u.asset(OLD/'B'/actor['actor_id'].replace('/','_')/'prepared.json'))
    write(run/'registration.json',dict(baseline=BASE,reference_B='36724dbf',actors=actors,config=old['config'],policy=policy,environment=u.environment(),
        dependency_audit=deps,experimental_adapter='utils/motiogen/evalkit/han_pelvis_diagnostics.py (run-local registered diagnostic source adapter; production architecture unchanged)',
        frozen_inputs=refs,acceptance_contract=old['acceptance_contract'],ROM_contract=old['ROM_contract'],feature_policy=old['feature_policy'],
        source_disposition=old['source_disposition'],validation_workers=old['validation_workers'],**DENIALS))


def registration(run):
    reg=u.read(run/'registration.json')
    for ref in reg['frozen_inputs']:cert.verify_asset(ref)
    return reg


def d1(run):
    reg=registration(run);results=[]
    for actor in reg['actors']:
        tag=actor['actor_id'].split('/')[-1];summary=u.read(FORENSICS/tag/'summary.json');rows=u.read(FORENSICS/tag/'motions.json')
        with np.load(FORENSICS/tag/'independent_poses.npz') as z:data={k:z[k] for k in z.files}
        motion=np.concatenate([np.full(r['frames'],r['motion'],object) for r in rows]);strict=~np.isin(motion,actor['diagnostic_calibration'])
        assert len(rows)==len(actor['records']) and strict.sum()>0
        for body in ['Thorax','LThigh','RThigh']:
            valid=data['Pelvis_valid']&data[body+'_valid'];R=data['Pelvis_R'];S=data[body+'_R'];y=data[body+'_t']-data['Pelvis_t']
            allA=np.concatenate([R,-S],axis=2);fits={}
            for label,names in [('two_equal_action',actor['calibration_motions']),('three_equal_action',actor['diagnostic_calibration'])]:
                w=np.zeros(len(motion))
                for name in names:
                    selected=valid&(motion==name);assert selected.any();w[selected]=1/(len(names)*selected.sum())
                choose=w>0;A=(allA[choose]*np.sqrt(w[choose])[:,None,None]).reshape(-1,6)
                target=(y[choose]*np.sqrt(w[choose])[:,None]).reshape(-1);x,_,rank,s=np.linalg.lstsq(A,target,rcond=None)
                gap=np.linalg.norm(np.einsum('nij,j->ni',allA[valid],x)-y[valid],axis=1)
                fits[label]=dict(parent_m=x[:3].tolist(),child_m=x[3:].tolist(),design_condition=float(s[0]/s[-1]),normal_condition=float((s[0]/s[-1])**2),
                    singular_values=s.tolist(),normal_singular_values=(s*s).tolist(),rank=int(rank),
                    strict_noncalibration_gap=cert.distribution(gap[strict[valid]]),retained_all_gap=cert.distribution(gap),
                    original_two_calibration_gap=cert.distribution(gap[np.isin(motion,actor['calibration_motions'])[valid]]),
                    action_weight_sums={name:float(w[motion==name].sum()) for name in names})
            old=summary['joints'][body]['fits'];oracle=np.r_[old['oracle']['parent_m'],old['oracle']['child_m']]
            g=np.linalg.norm(np.einsum('nij,j->ni',allA[valid],oracle)-y[valid],axis=1)
            results.append(dict(actor=actor['actor_id'],joint=body,fits=fits,historical_two_frame_weighted=old['calibration'],
                historical_oracle_strict_gap=cert.distribution(g[strict[valid]]),strict_holdout_motions=int(sum(r['motion'] not in actor['diagnostic_calibration'] for r in rows)),
                strict_holdout_frames=int(strict.sum()),source_poses=u.asset(FORENSICS/tag/'independent_poses.npz'),oracle_not_a_calibration=True,**DENIALS))
    write(run/'D1.json',dict(results=results,policy='Equal action weight in both 2/3 comparisons; same strict holdout',**DENIALS))
    print(json.dumps(dict(D1=[dict(actor=r['actor'],joint=r['joint'],fits={k:dict(condition=v['design_condition'],gap=v['strict_noncalibration_gap']) for k,v in r['fits'].items()}) for r in results])),flush=True)


def prepare(run,variant,actor):
    reg=registration(run);cfg=reg['config'];folder=run/variant/actor['actor_id'].replace('/','_');folder.mkdir(parents=True,exist_ok=False)
    oldprep=u.read(OLD/'B'/actor['actor_id'].replace('/','_')/'prepared.json');oldcal=u.read(oldprep['calibration'])
    fullnames=list(cfg['markers']);names=roles.primary_names(cfg,'B');ix=[fullnames.index(n) for n in names]
    if variant=='C':
        receipt=diag.export_translation_probe(u.read(oldcal['actor_receipt']),folder/'actor.osim',u.asset,write)
        cal=copy.deepcopy(oldcal);cal.update(model=receipt['model'],actor_receipt=u.asset(folder/'actor.actor.json'),variant='C',
            source_frozen_calibration=oldprep['calibration'],calibration_reruns=0,only_added_DOF='three Pelvis->Thorax translations, analytically eliminated per current original frame')
        sk=compiler.FixedSkeleton.from_dict(cal['geometry']);local=cal['local_sites_m']
    else:
        assert (run/'D1.json').exists()
        seedprep,seedold,original,sk,owners,sites,frames,seed=ab.seed_inputs(actor,cfg)
        assert np.array_equal(sk.offsets_m,np.array(oldcal['calibration']['initial_offsets_m']))
        assert np.array_equal(sites[ix],np.array(oldcal['calibration']['initial_sites_m']))
        by={r.motion:(r,a) for r,a in zip(original,frames)}
        added=next(row for row in actor['records'] if row['motion']==actor['diagnostic_calibration'][-1])
        raw=native.load_motion(added,cfg);by[raw.motion]=(raw,native.han_frames(raw,cfg,seed['dimensions'])[0])
        raws=[by[n][0] for n in actor['diagnostic_calibration']];analytic=[by[n][1] for n in actor['diagnostic_calibration']]
        sk,primary,metadata,poses=diag.calibrate_three(sk,names,owners[ix],sites[ix],raws,oldprep['prescreen'],analytic,cfg=cfg,
            calibration_ids=actor['diagnostic_calibration'],progress=lambda r:pulse(folder/'progress.json',dict(phase='calibration',**r)))
        local=dict(zip(names,primary.tolist()));monitors,monitor_meta=roles.monitoring_sites(sk,cfg,raws,metadata,poses);local.update(monitors)
        with (folder/'calibration_poses.npz').open('xb') as f:np.savez_compressed(f,**poses)
        receipt=compiler.compile_osim(sk,folder/'actor.osim',actor_id=actor['actor_id']+':D_diagnostic',diagnostic_candidate=True,
            geometry_evidence=dict(status='passed' if metadata['geometry_stable'] else 'failed',reference_origin='three_preregistered_diagnostic_actions',geometry_stable=metadata['geometry_stable']),
            world_up='Y',offset_frame='parent',landmarks={b:{n:local[n] for n in fullnames if cfg['markers'][n]['body']==b} for b in cfg['names']})
        compiler.audit_model(receipt)
        cal=dict(actor_id=actor['actor_id'],variant='D',model=receipt['model'],actor_receipt=u.asset(folder/'actor.actor.json'),
            geometry=sk.as_dict(),local_sites_m=local,owners=owners.tolist(),primary_names=names,primary_owners=owners[ix].tolist(),seed=seed,
            calibration=metadata,monitor_attachment_estimation=monitor_meta,prescreen=oldprep['prescreen'],source_mapping=cfg,**DENIALS)
    mapping=native.han_features(sk,receipt['model'],local);feature=write(folder/'public_features.json',mapping)
    probes=cert.validate(sk,mapping,receipt)
    assert probes['status']=='passed' and max(probes['formula_max_error_deg'],probes['world_invariance_max_deg'])<=1e-8
    if variant=='C':
        rng=np.random.default_rng(561);q=rng.uniform(-.2,.2,(8,len(sk.names),3));r=rng.uniform(-.1,.1,(8,3));delta=rng.uniform(-.2,.2,(8,3))
        n=diag.TranslationProbeNative(receipt);T=n.evaluate(q,r,delta);T0=n.evaluate(q,r,np.zeros_like(delta))
        a=cert.evaluate(sk,T,mapping);b=cert.evaluate(sk,T0,mapping)
        probes['released_translation_feature_invariance_deg']=max(float(np.nanmax(abs(a[k]-b[k]))) for k in a)
        assert probes['released_translation_feature_invariance_deg']<=1e-8
    probe=write(folder/'feature_probes.json',probes);calref=write(folder/'calibration.json',cal)
    result=write(folder/'prepared.json',dict(actor_id=actor['actor_id'],variant=variant,calibration=calref,public_features=feature,feature_probes=probe,
        prescreen=oldprep['prescreen'],registration=u.asset(run/'registration.json'),records=actor['records'],**DENIALS))
    pulse(folder/'progress.json',dict(phase='prepared',geometry_stable=cal['calibration']['geometry_stable']));return result


def evaluate_record(run,variant,actor,row):
    reg=registration(run);cfg=reg['config'];aid=actor['actor_id'];folder=run/variant/aid.replace('/','_')/'records'/row['motion'];folder.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();prep=u.read(run/variant/aid.replace('/','_')/'prepared.json');cal=u.read(prep['calibration']);raw=native.load_motion(row,cfg)
    names=cal['primary_names'];fullnames=list(cfg['markers']);ix=[fullnames.index(n) for n in names];owners=np.array(cal['owners']);sk=compiler.FixedSkeleton.from_dict(cal['geometry'])
    sites=np.array([cal['local_sites_m'][n] for n in fullnames]);frames=roles.initialization(raw,cal,cfg,'B')
    method=diag.solve_translation_release if variant=='C' else solver.solve
    result=method(sk,names,owners[ix],sites[ix],raw,prep['prescreen'],analytic_world_rotations=frames,settings=cfg['ik'],
        history_max_age_s=cfg['history_max_age_s'],block_frames=cfg['causal_block_frames'],progress=lambda n:pulse(folder/'progress.json',dict(phase='IK',done=int(n),frames=len(raw.times))))
    receipt=u.read(cal['actor_receipt']);extra={}
    if variant=='C':
        world,origin=diag.selected.forward(sk,result['local_rotations'],result['root_translation_m']);delta=result['thorax_translation_world_m']
        parent_delta=np.einsum('nji,nj->ni',world[:,0],delta)
        T=diag.TranslationProbeNative(receipt).evaluate(result['rotations_rad'],result['root_translation_m'],parent_delta)
        upper=np.array([j==1 or 1 in ancestors(sk,j) for j in range(len(sk.names))]);origin[:,upper]+=delta[:,None]
        position_max=float(np.linalg.norm(T[:,:,:3,3]-origin,axis=-1).max());matrix_max=float(np.max(abs(T[:,:,:3,:3]-world)))
        extra=dict(thorax_translation_world_m=delta,thorax_translation_parent_m=parent_delta,translation_observed_primary_points=result['translation_observed_primary_points'])
    else:
        check=compiler.check_native_fk(receipt,result['rotations_rad'],result['root_translation_m']);position_max=check['native_FK_position_max_m'];matrix_max=check['native_FK_matrix_max']
        T=compiler.NativeOSIM(receipt).evaluate(result['rotations_rad'],result['root_translation_m'])
    pred=native.native_markers(T,owners,sites);roundtrip=float(np.linalg.norm(pred[:,ix]-result['predictions_m'],axis=-1).max())
    assert max(position_max,matrix_max,roundtrip)<=1e-10
    err=np.linalg.norm(pred-raw.original_only(),axis=-1);assert np.array_equal(np.isfinite(err),raw.reasons==0)
    e=err[:,ix];values=cert.evaluate(sk,T,u.read(prep['public_features']));rom=write(folder/'ROM.json',cert.rom_report(values,u.read(prep['public_features']),u.read(reg['ROM_contract'])))
    mi=[fullnames.index(n) for n in roles.MONITORS]
    with (folder/'states.npz').open('xb') as f:np.savez_compressed(f,time=raw.times,marker_names=names,marker_residual_m=e,
        all_marker_names=fullnames,all_marker_residual_m=err,monitor_marker_names=roles.MONITORS,monitor_residual_m=err[:,mi],
        rotations_rad=result['rotations_rad'],root_translation_m=result['root_translation_m'],solver_status=result['solver_status'],solver_iterations=result['solver_iterations'],
        final_gradient_inf=result['final_gradient_inf'],final_check_reclassified=result['final_check_reclassified'],initial_history_source=result['initial_history_source'],
        initial_analytic_source=result['initial_analytic_source'],**extra,**{'feature_'+k:v for k,v in values.items()})
    with (folder/'iterations.npz').open('xb') as f:np.savez_compressed(f,fields=result['trace_fields'],records=result['trace'])
    primary_raw=pre.RawMotion(raw.actor,raw.motion,raw.role,tuple(names),raw.points[:,ix],raw.times,raw.reasons[:,ix],raw.metadata)
    counts,ranks=native.observability(primary_raw,cfg)
    with (folder/'observability.npz').open('xb') as f:np.savez_compressed(f,body_names=cfg['names'],original_reliable_count=counts,original_point_affine_rank=ranks)
    fk=write(folder/'native_FK.json',dict(status='passed',frames=len(raw.times),native_FK_position_max_m=position_max,native_FK_matrix_max=matrix_max,marker_roundtrip_max_m=roundtrip))
    native_n=int(np.isfinite(e).sum());status=result['solver_status'];primary_owners=owners[ix]
    row_role='calibration' if variant=='D' and row['motion'] in actor['diagnostic_calibration'] else row['role']
    result_ref=write(folder/'result.json',dict(actor_id=aid,variant=variant,motion=row['motion'],role=row_role,original_source_role=row['role'],frames=len(raw.times),
        source=row['source'],prescreen_evidence=row['prescreen_evidence'],source_mask=raw.metadata['source_mask'],calibration=prep['calibration'],model=cal['model'],
        public_features=prep['public_features'],states=u.asset(folder/'states.npz'),iterations=u.asset(folder/'iterations.npz'),ROM=rom,native_FK=fk,
        native_FK_max_m=max(position_max,roundtrip),native_matrix_max=matrix_max,all_frame_native_FK_count=len(raw.times),original_reliable_points=native_n,
        original_95_reliable_points=int(np.isfinite(err).sum()),repaired_samples_used=0,converged_frames=int((status>0).sum()),
        counts=dict(modeled_slots=len(raw.times)*len(names),original_reliable=native_n,repaired_used=0),fit_errors_m=cert.distribution(e),full95_errors_m=cert.distribution(err),
        regions_m={b:cert.distribution(e[:,primary_owners==j]) for j,b in enumerate(cfg['names'])},marker_errors_m={n:cert.distribution(err[:,j]) for j,n in enumerate(fullnames)},
        monitor_point_errors_m={n:cert.distribution(err[:,fullnames.index(n)]) for n in roles.MONITORS},
        observability_mask=u.asset(folder/'observability.npz'),elapsed_s=time.monotonic()-start,**DENIALS))
    pulse(folder/'progress.json',dict(phase='completed',frames=len(raw.times)));return result_ref


def ancestors(sk,j):
    result=[]
    while sk.parents[j]>=0:j=sk.parents[j];result.append(j)
    return result


def pool(tasks,workers):
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as p:
        jobs={p.submit(fn,*args):label for fn,args,label in tasks}
        for count,future in enumerate(as_completed(jobs),1):
            try:result=future.result()
            except BaseException:
                traceback.print_exc()
                for process in p._processes.values():process.terminate()
                raise
            print(json.dumps(dict(done=count,total=len(jobs),case=jobs[future],result=result)),flush=True)


def run_all(run):
    reg=registration(run);assert (run/'D1.json').exists()
    tasks=[(prepare,(run,v,a),v+':'+a['actor_id']) for v in ['C','D'] for a in reg['actors'] if not (run/v/a['actor_id'].replace('/','_')/'prepared.json').exists()]
    pool(tasks,reg['validation_workers'])
    tasks=[(evaluate_record,(run,v,a,r),v+':'+a['actor_id']+':'+r['motion']) for v in ['C','D'] for a in reg['actors'] for r in a['records'] if not (run/v/a['actor_id'].replace('/','_')/'records'/r['motion']/'result.json').exists()]
    pool(tasks,reg['validation_workers']);registration(run)
    write(run/'execution.json',dict(completed=True,full_IK_record_runs=270,full_IK_frames=1076986,actors=['s001','s006'],variants=['C','D'],**DENIALS))


def evaluate(run):
    reg=registration(run);cfg=reg['config'];contract=u.read(reg['acceptance_contract']);cases=[]
    for actor in reg['actors']:
        for variant in ['B','C','D']:
            folder=(OLD/'B' if variant=='B' else run/variant)/actor['actor_id'].replace('/','_')
            refs=[u.asset(folder/'records'/r['motion']/'result.json') for r in actor['records']];rows=[u.read(r) for r in refs]
            # Change only the in-memory comparison view; never the source ledger/mask digest.
            view=[dict(r,role='calibration' if r['motion'] in actor['diagnostic_calibration'] else 'validation') for r in rows]
            prep=u.read(folder/'prepared.json');cal=u.read(prep['calibration']);names=roles.primary_names(cfg,'B');owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in names])
            scopes=cert.optical_scopes(view,names,cfg['names'],owners);failures=cert.acceptance(scopes,contract)
            assert scopes['retained_noncalibration']['motions']==(63 if actor['actor_id']=='han/s001' else 66)
            case=dict(actor_id=actor['actor_id'],variant=variant,model=cal['model'],source_records=refs,scopes=scopes,engineering_failures=failures,
                engineering_gate_passed=not failures,calibration_stable=cal['calibration']['geometry_stable'],
                numerical=dict(native_FK_max_m=max(r['native_FK_max_m'] for r in rows),native_matrix_max=max(r['native_matrix_max'] for r in rows),feature_probes=prep['feature_probes']),
                diagnostics={scope:ab.pooled_diagnostics(view,cfg,scope) for scope in scopes},mandatory_threshold_disclosures=cert.disclosure_triggers(scopes,contract),**DENIALS)
            if variant!='D':case['original_two_calibration_scopes']=cert.optical_scopes(rows,names,cfg['names'],owners)
            if variant!='B':write(folder/'evaluation.json',case)
            cases.append(case);print(json.dumps(dict(actor=actor['actor_id'],variant=variant,failures=failures,scopes={k:v['fit_errors_m'] for k,v in scopes.items()},calibration_stable=case['calibration_stable'])),flush=True)
    for actor in reg['actors']:
        chosen=[c for c in cases if c['actor_id']==actor['actor_id']]
        for scope in ['retained_all','retained_noncalibration']:
            assert len({c['scopes'][scope]['fit_errors_m']['n'] for c in chosen})==1
            assert all(c['scopes'][scope]['motion_names']==chosen[0]['scopes'][scope]['motion_names'] for c in chosen)
    write(run/'comparison.json',dict(cases=cases,paired_common_three_action_holdout=True,acceptance_contract=reg['acceptance_contract'],**DENIALS))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','D1','run','evaluate']);p.add_argument('--run',default='run_v1');a=p.parse_args()
    u.environment();folder=OUT/a.run
    {'register':register,'D1':d1,'run':run_all,'evaluate':evaluate}[a.phase](folder)
