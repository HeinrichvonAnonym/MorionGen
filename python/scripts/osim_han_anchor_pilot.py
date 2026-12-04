#!/usr/bin/env python
"""Two-actor paired A/B pilot; no Han certificates and no source changes."""
from pathlib import Path
import argparse,copy,json,os,shutil,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import numpy as np
import osim_optical_pilot_support as u
from motiogen.evalkit.alignment import native_optical_tracking as native
from motiogen.evalkit.alignment import han_anchor_pilot as adapter
from motiogen.evalkit.alignment.core import selected_anchor_calibration as selected
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import certification as cert

OLD=u.ROOT/'develop_logs/test_runs/20261128_han_optical_certificates/run_v3'
BASE='87ad256f897d0a250dd4eb774fb930fe84574bb7'


def pulse(path,value):
    assert Path(path).is_relative_to(u.OUT)
    Path(path).write_text(json.dumps(value,ensure_ascii=False)+'\n')


def registration(out):
    reg=u.read(out/'registration.json')
    for ref in reg['frozen_inputs']:cert.verify_asset(ref)
    return reg


def register(out):
    assert out.is_relative_to(u.OUT/'han_pilot')
    assert u.read(u.OUT/'han_pilot/protection_before.json')['baseline']==BASE
    out.mkdir(parents=True,exist_ok=False)
    old=u.read(OLD/'registration.json');policy=u.read(u.CFG/'han_s001_s006_ablation_v2.json')
    actors=[a for a in old['actors'] if a['actor_id'] in policy['actors']]
    assert [len(a['records']) for a in actors]==[66,69]
    assert [sum(r['frames'] for r in a['records']) for a in actors]==[268354,270139]
    assert all(len(a['calibration_motions'])==2 for a in actors)
    deps=u.dependencies(__file__)
    for ref in deps['static_graph']:
        p=Path(ref['path']);target=out/'implementation'/p.relative_to(u.ROOT)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    frozen=[*deps['static_graph'],u.asset(u.CFG/'active_architecture_v1.json'),
        u.asset(u.CFG/'han_s001_s006_ablation_v2.json'),u.asset(OLD/'registration.json'),
        old['source_disposition'],old['acceptance_contract'],old['ROM_contract'],old['feature_policy']]
    for a in actors:
        frozen.append(u.asset(OLD/a['actor_id'].replace('/','_')/'prepared.json'))
    u.write(out/'registration.json',dict(baseline=BASE,original_model_milestone='09e80de',environment=u.environment(),
        actors=actors,config=old['config'],policy=policy,acceptance_contract=old['acceptance_contract'],
        ROM_contract=old['ROM_contract'],feature_policy=old['feature_policy'],source_disposition=old['source_disposition'],
        frozen_inputs=frozen,dependency_audit=deps,validation_workers=old['validation_workers'],
        original_calibration_and_source_masks_unchanged=True,formal_Han_certificate_issued=False,**u.DENIALS))


def seed_inputs(actor,cfg):
    prep=u.read(OLD/actor['actor_id'].replace('/','_')/'prepared.json');oldcal=u.read(prep['calibration'])
    raws=[native.load_motion(r,cfg) for r in actor['records'] if r['role']=='calibration']
    sk,owners,sites,frames,seed=native.han_seed(raws,cfg)
    assert np.array_equal(sk.offsets_m,np.array(oldcal['calibration']['initial_offsets_m']))
    assert np.array_equal(sites,np.array(oldcal['calibration']['initial_sites_m']))
    return prep,oldcal,raws,sk,owners,sites,frames,seed


def cal_options(cfg,frames):
    return dict(analytic_world_rotations=frames,settings=cfg['ik'],interval_s=cfg['calibration_interval_s'],
        maximum_iterations=cfg['calibration_max_iterations'],geometry_stop_m=cfg['geometry_stop_m'],
        geometry_objective=cfg['calibration_objective'],history_max_age_s=cfg['history_max_age_s'])


def reproduce(out,actor):
    reg=registration(out);cfg=reg['config'];folder=out/'baseline_reproduction'/actor['actor_id'].replace('/','_')
    folder.mkdir(parents=True,exist_ok=False)
    prep,oldcal,raws,sk,owners,sites,frames,seed=seed_inputs(actor,cfg)
    fitted,local,receipt=selected.calibrate_selected_anchors(sk,list(cfg['markers']),owners,sites,raws,prep['prescreen'],
        **cal_options(cfg,frames),progress=lambda r:pulse(folder/'progress.json',r))
    original=np.array([oldcal['local_sites_m'][n] for n in cfg['markers']])
    errors={'offset_max_m':float(np.max(abs(fitted.offsets_m-np.array(oldcal['geometry']['offsets_m'])))),
            'site_max_m':float(np.max(abs(local-original)))}
    assert max(errors.values())<1e-12,errors
    assert receipt['history']==oldcal['calibration']['history']
    return u.write(folder/'result.json',dict(passed=True,actor=actor['actor_id'],errors=errors,
        original_calibration=prep['calibration'],history_exactly_equal=True,calibration=receipt,
        full_motion_IK_runs=0,**u.DENIALS))


def prepare(out,variant,actor):
    reg=registration(out);cfg=reg['config'];folder=out/variant/actor['actor_id'].replace('/','_')
    folder.mkdir(parents=True,exist_ok=False)
    assert u.read(out/'baseline_reproduction'/actor['actor_id'].replace('/','_')/'result.json')['passed']
    oldprep,oldcal,raws,sk,owners,sites,frames,seed=seed_inputs(actor,cfg)
    fullnames=list(cfg['markers']);names=adapter.primary_names(cfg,variant);ix=[fullnames.index(n) for n in names]
    fitted,primary,metadata,poses=selected.calibrate_selected_anchors(sk,names,owners[ix],sites[ix],raws,oldprep['prescreen'],
        **cal_options(cfg,frames),free_offset_bodies=adapter.FREE_ANCHORS,return_quadrature_poses=True,
        progress=lambda r:pulse(folder/'progress.json',dict(phase='calibration',**r)))
    local=dict(zip(names,primary.tolist()))
    if variant=='B':
        auxiliary,monitor_receipt=adapter.monitoring_sites(fitted,cfg,raws,metadata,poses);local.update(auxiliary)
    else:monitor_receipt=dict(method='All six monitoring readouts are also primary points in A',geometry_or_pose_feedback=True)
    assert set(local)==set(fullnames) and all(np.isfinite(local[n]).all() for n in local)
    with (folder/'calibration_quadrature_poses.npz').open('xb') as f:np.savez_compressed(f,**poses)
    receipt=compiler.compile_model(fitted,folder/'actor.osim',actor_id=actor['actor_id']+':Han_pilot_'+variant,
        geometry_evidence=dict(status='passed',reference_origin='original_two_calibrations_selected_anchor_prior_ablation',
            geometry_stable=metadata['geometry_stable'],original_calibration_sources=[r.metadata['source'] for r in raws],
            original_reliable_only=True,source_prior_changes=list(adapter.FREE_ANCHORS),anatomical_truth=False),
        world_up='Y',landmarks={b:{n:local[n] for n in fullnames if cfg['markers'][n]['body']==b} for b in cfg['names']},offset_frame='parent')
    cal=u.write(folder/'calibration.json',dict(actor_id=actor['actor_id'],variant=variant,model=receipt['model'],
        actor_receipt=u.asset(folder/'actor.actor.json'),geometry=fitted.as_dict(),local_sites_m=local,
        owners=owners.tolist(),primary_names=names,primary_owners=owners[ix].tolist(),seed=seed,
        calibration=metadata,monitor_attachment_estimation=monitor_receipt,original_calibration=oldprep['calibration'],
        prescreen=oldprep['prescreen'],source_mapping=cfg,**u.DENIALS))
    mapping=native.han_features(fitted,receipt['model'],local);feature=u.write(folder/'public_features.json',mapping)
    probes=cert.validate(fitted,mapping,receipt);probe=u.write(folder/'feature_probes.json',probes)
    assert probes['status']=='passed' and max(probes['formula_max_error_deg'],probes['world_invariance_max_deg'])<=1e-8
    result=u.write(folder/'prepared.json',dict(actor_id=actor['actor_id'],variant=variant,calibration=cal,
        public_features=feature,feature_probes=probe,prescreen=oldprep['prescreen'],
        registration=u.asset(out/'registration.json'),records=actor['records'],**u.DENIALS))
    pulse(folder/'progress.json',dict(phase='prepared',stable=metadata['geometry_stable']))
    return result


def evaluate_record(out,variant,aid,row):
    reg=registration(out);cfg=reg['config'];folder=out/variant/aid.replace('/','_')/'records'/row['motion']
    folder.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    prep_ref=u.asset(out/variant/aid.replace('/','_')/'prepared.json');prep=u.read(prep_ref);cal=u.read(prep['calibration'])
    raw=native.load_motion(row,cfg);fullnames=list(cfg['markers']);names=cal['primary_names'];ix=[fullnames.index(n) for n in names]
    sk=compiler.FixedSkeleton.from_dict(cal['geometry']);fullowners=np.array(cal['owners']);owners=fullowners[ix]
    sites=np.array([cal['local_sites_m'][n] for n in fullnames]);R=adapter.initialization(raw,cal,cfg,variant)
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
    rom=u.write(folder/'ROM.json',cert.rom_report(values,u.read(prep['public_features']),u.read(reg['ROM_contract'])))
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
    native_ref=u.write(folder/'native_FK.json',dict(check,marker_roundtrip_max_m=roundtrip))
    n=int(np.isfinite(e).sum());fulln=int(np.isfinite(err).sum());status=result['solver_status']
    ref=u.write(folder/'result.json',dict(actor_id=aid,variant=variant,motion=row['motion'],role=row['role'],frames=len(raw.times),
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


def run(out):
    reg=registration(out);tasks=[]
    for a in reg['actors']:
        if not (out/'baseline_reproduction'/a['actor_id'].replace('/','_')/'result.json').exists():
            tasks.append((reproduce,(out,a),'control:'+a['actor_id']))
    run_pool(tasks,2)
    tasks=[]
    for variant in ('A','B'):
        for a in reg['actors']:
            if not (out/variant/a['actor_id'].replace('/','_')/'prepared.json').exists():
                tasks.append((prepare,(out,variant,a),variant+':'+a['actor_id']))
    run_pool(tasks,reg['validation_workers'])
    tasks=[]
    for variant in ('A','B'):
        for a in reg['actors']:
            for row in a['records']:
                if not (out/variant/a['actor_id'].replace('/','_')/'records'/row['motion']/'result.json').exists():
                    tasks.append((evaluate_record,(out,variant,a['actor_id'],row),variant+':'+a['actor_id']+':'+row['motion']))
    run_pool(tasks,reg['validation_workers'])
    registration(out)
    u.write(out/'execution.json',dict(completed=True,variants=['A','B'],actors=[a['actor_id'] for a in reg['actors']],
        retained_records_per_variant=135,frames_per_variant=538493,full_motion_IK_records=270,formal_certificates_issued=0,**u.DENIALS))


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


def evaluate(out):
    reg=registration(out);cfg=reg['config'];contract=u.read(reg['acceptance_contract']);allcases=[]
    for a in reg['actors']:
        for variant in ('baseline','A','B'):
            folder=OLD/a['actor_id'].replace('/','_') if variant=='baseline' else out/variant/a['actor_id'].replace('/','_')
            refs=[u.asset(folder/'records'/r['motion']/'result.json') for r in a['records']];rows=[u.read(r) for r in refs]
            prep=u.read(folder/'prepared.json');cal=u.read(prep['calibration']);names=adapter.primary_names(cfg,'B' if variant=='B' else 'A')
            owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in names])
            scopes=cert.optical_scopes(rows,names,cfg['names'],owners)
            failures=cert.acceptance(scopes,contract);probes=u.read(prep['feature_probes'])
            numerical=dict(native_FK_max_m=max(r['native_FK_max_m'] for r in rows),native_matrix_max=max(r['native_matrix_max'] for r in rows),
                frames=sum(r['all_frame_native_FK_count'] for r in rows),formula_max_error_deg=probes['formula_max_error_deg'])
            triggers=cert.disclosure_triggers(scopes,contract)
            case=dict(actor_id=a['actor_id'],variant=variant,primary_marker_count=len(names),model=cal['model'],
                source_records=refs,scopes=scopes,engineering_failures=failures,engineering_gate_passed=not failures,
                numerical=numerical,calibration_stable=cal['calibration']['geometry_stable'],
                diagnostics={scope:pooled_diagnostics(rows,cfg,scope) for scope in scopes},
                geometry_offsets_m=cal['geometry']['offsets_m'],offset_names=cal['geometry']['names'],
                mandatory_threshold_disclosures=triggers,formal_certificate_issued=False,**u.DENIALS)
            if variant!='baseline':
                assert numerical['native_FK_max_m']<=1e-10 and numerical['native_matrix_max']<=1e-10 and numerical['formula_max_error_deg']<=1e-8
                attribution=[]
                for trigger in triggers:
                    chosen=[r for r in rows if trigger['scope']=='retained_all' or r['role']!='calibration'];b=trigger['region']
                    attribution.append(dict(trigger,read_only_attribution_completed=True,records=[dict(motion=r['motion'],
                        errors=r['fit_errors_m'] if b=='whole' else r['regions_m'][b],
                        source=r['prescreen_evidence'],states=r['states'],
                        primary_marker_errors={n:r['marker_errors_m'][n] for n in names if b=='whole' or cfg['markers'][n]['body']==b}) for r in chosen]))
                case['attribution']=u.write(folder/'attribution.json',dict(triggers=attribution,monitor_points_always_disclosed=list(adapter.MONITORS),source_disposition_changed=False,**u.DENIALS))
                u.write(folder/'pilot_evaluation.json',case)
            allcases.append(case)
            print(json.dumps(dict(actor=a['actor_id'],variant=variant,failures=failures,scopes={k:v['fit_errors_m'] for k,v in scopes.items()})),flush=True)
    for a in reg['actors']:
        cases=[c for c in allcases if c['actor_id']==a['actor_id']]
        for scope in ('retained_all','retained_noncalibration'):
            assert len({c['diagnostics'][scope]['all95']['observations'] for c in cases})==1
            assert len({c['diagnostics'][scope]['common89']['observations'] for c in cases})==1
    u.write(out/'comparison.json',dict(cases=allcases,common_original_record_and_observation_denominators_verified=True,
        source_disposition=reg['source_disposition'],acceptance_contract=reg['acceptance_contract'],no_formal_Han_certificates=True,**u.DENIALS))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run','evaluate']);p.add_argument('--run',default='run_v1')
    a=p.parse_args();out=u.OUT/'han_pilot'/a.run
    u.environment()
    if a.phase=='register':register(out)
    elif a.phase=='run':run(out)
    else:evaluate(out)


if __name__=='__main__':main()
