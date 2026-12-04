#!/usr/bin/env python
"""Sequential source-specific optical qualification through the shared core."""
from pathlib import Path
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment import native_optical_tracking as adapter
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import certification as cert

CFG=ROOT/'config/evalkit_osim_alignment_v1'
PRIOR=ROOT/'develop_logs/test_runs/20261127_han_opencap_prescreen'
asset=adapter.asset;read=adapter.read;write=adapter.write
BASELINE='9f32ed2ffa5d3dfd7550b7879ab0e25f424cb23f'
DENIALS=adapter.DENIALS


def environment():
    expected=read(ROOT/'develop_logs/test_runs/20261127_k5_core_consolidation/environment.json')
    assert sys.version==expected['python_version'] and np.__version__==expected['numpy'] and scipy.__version__==expected['scipy']
    assert Path(sys.executable).resolve()==Path(expected['python']).resolve()
    assert all(os.environ.get(k)=='1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'])
    import opensim
    assert opensim.GetVersionAndDate()==expected['opensim']
    return expected


def dependency_audit():
    classes={r['path']:r['class'] for r in read(CFG/'active_architecture_v1.json')['entries']}
    queue=[Path(__file__)];seen=set()
    while queue:
        p=queue.pop().resolve()
        if p in seen:continue
        seen.add(p);rel=str(p.relative_to(ROOT))
        if classes.get(rel)=='frozen_historical':raise ValueError('Historical import: '+rel)
        package='' if p==Path(__file__).resolve() else '.'.join(p.relative_to(ROOT/'utils').with_suffix('').parts[:-1])
        for n in ast.walk(ast.parse(p.read_text())):
            names=[]
            if isinstance(n,ast.ImportFrom):
                name=importlib.util.resolve_name('.'*n.level+(n.module or ''),package) if n.level else n.module
                if name:names=[name]+[name+'.'+a.name for a in n.names]
            elif isinstance(n,ast.Import):names=[a.name for a in n.names]
            for name in names:
                if name.startswith('motiogen.'):
                    q=(ROOT/'utils').joinpath(*name.split('.'))
                    queue.extend(x for x in [q.with_suffix('.py'),q/'__init__.py'] if x.exists())
    loaded=[]
    for name,module in list(sys.modules.items()):
        f=getattr(module,'__file__',None)
        if name.startswith('motiogen.') and f:
            rel=str(Path(f).resolve().relative_to(ROOT));loaded.append(rel)
            assert classes.get(rel)!='frozen_historical',rel
    return {'static_graph':[asset(p) for p in sorted(seen)],'loaded_modules':sorted(loaded),
            'frozen_historical_imports':[],'new_source_adapters':['native_optical_tracking.py']}


def prior_asset(path):
    ref=asset(path);rel=str(Path(path).relative_to(ROOT))
    original=subprocess.check_output(['git','show',BASELINE+':'+rel],cwd=ROOT)
    assert hashlib.sha256(original).hexdigest()==ref['sha256']
    return ref


def register(source,output,reuse_preparation=None):
    if source!='han':raise ValueError('OpenCap stage requires its separate reviewed endpoint adapter')
    output.mkdir(parents=True,exist_ok=False);cfg=adapter.profile(ROOT,source)
    cfg['ik']=dict(solver.DEFAULT_IK)
    prior_rows=read(PRIOR/'run_v1'/source/'records_index.json')
    full=read(ROOT/'develop_logs/test_runs/20261125_osim_han_optical_full/decoded_v2/receipt.json')['rows']
    old_excluded=read(PRIOR/'run_v1/han/excluded_original_records.json')
    evidence=[prior_asset(PRIOR/p) for p in ['handoff.json','run_v1/han/summary.json','run_v1/han/tree_design.json',
        'single_interchange_review/results.json','pelvis_chirality_review/results.json','run_v1_review_v2/summary.json']]
    newly={'han/s002':['hopping_4'],'han/s003':['taichi_1'],'han/s005':['lambadadance_1','step_3']}
    original=[];records=[];actors=[]
    by_source={r['source_metadata']['source']['path']:r for r in [read(v['evidence']) for v in prior_rows]}
    by_ref={(r['actor'],r['motion']):r['evidence'] for r in prior_rows}
    old={r['source']['path'] for r in old_excluded}
    for row in full:
        assert asset(row['source']['path'])['sha256']==row['source']['sha256']
        actor=row['actor_id'];motion=Path(row['source']['path']).stem
        short=motion.split('_',2)[2]
        decision=('existing_quarantine' if row['source']['path'] in old else
                  'new_quarantine' if short in newly.get(actor,[]) else
                  'nonisomorphic_static_unscored' if actor=='han/s006' and short=='static_1' else 'retained')
        if decision in ['new_quarantine','nonisomorphic_static_unscored']:assert row['role']!='calibration'
        r={'actor_id':actor,'motion':motion,'role':row['role'],'frames':row['frames'],'source':row['source'],
           'decision':decision,'original_label_unchanged':True}
        if (actor,motion) in by_ref:r['prescreen_evidence']=by_ref[actor,motion]
        original.append(r)
        if decision=='retained':records.append(r)
    assert len(full)==415 and sum(r['frames'] for r in full)==1625112
    assert len(records)==403 and sum(r['role']=='calibration' for r in records)==14
    assert sum(r['decision']=='new_quarantine' for r in original)==4
    assert sum(r['decision']=='existing_quarantine' for r in original)==7
    for actor in sorted({r['actor_id'] for r in original}):
        all_rows=[r for r in original if r['actor_id']==actor];kept=[r for r in records if r['actor_id']==actor]
        quarantine=[r['motion'] for r in all_rows if 'quarantine' in r['decision']]
        cal=[r['motion'] for r in kept if r['role']=='calibration'];assert len(cal)==2 and not set(cal)&set(quarantine)
        disclosures=['thmb thumb micro-motion is a known nonrigidity risk; both hand/thmb remain bound and scored',
            'single-point shoulder girdle and two-point hand rotations are not independently observed bone rotations',
            'trunk_abdl and three extra head fields are auxiliary, not fitted or scored',
            'hip centres and axial anchors are optical tracking conventions, not independent anatomical truth',
            'all earlier layout candidates not explicitly quarantined by the user remain in full IK and acceptance']
        if actor=='han/s006':disclosures+=['41-point static retained in original ledger; nonisomorphic and unscored; jumpingjack_1 and walk_1 remain calibration']
        actors.append({'actor_id':actor,'excluded_actor':False,'original_count':len(all_rows),
            'original_frames':sum(r['frames'] for r in all_rows),'retained_motions':[r['motion'] for r in kept],
            'calibration_motions':cal,'quarantined_motions':quarantine,
            'unscored_nonisomorphic_motions':[r['motion'] for r in all_rows if r['decision']=='nonisomorphic_static_unscored'],
            'new_quarantine_count':sum(r['decision']=='new_quarantine' for r in all_rows),
            'new_quarantine_fraction_original':sum(r['decision']=='new_quarantine' for r in all_rows)/len(all_rows),
            'mandatory_disclosures':disclosures,'records':kept})
    disp_path=CFG/'han_optical_disposition_v1.json'
    disposition={'schema':'optical-source-disposition-v1','source':'Han optical','approval':'user explicit approval 2026-11-28',
        'original_records':415,'original_frames':1625112,'retained_dynamic_records':403,
        'retained_frames':sum(r['frames'] for r in records),'existing_quarantines':7,'new_quarantines':4,
        'nonisomorphic_unscored_records':1,'baseline_commit':BASELINE,'original_evidence':evidence,
        'frozen_source_handoff':evidence[0],'records':original,'actors':actors,
        'ten_percent_is_motion_fraction_not_distance_threshold':True,
        'calibration_changed':False,'source_labels_changed':False,'residual_based_disposition':False,**DENIALS}
    if disp_path.exists():
        assert read(disp_path)==disposition,'Existing approved disposition must not be overwritten'
        disposition_ref=asset(disp_path)
    else:disposition_ref=write(disp_path,disposition)
    dependency=dependency_audit();env=environment()
    for ref in dependency['static_graph']:
        p=Path(ref['path']);target=output/'implementation'/p.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    contract=asset(CFG/'optical_public_binding_acceptance_v1.json')
    policy=asset(CFG/'fixed_skeleton_public_features_v1.json')
    rom=asset(ROOT/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json')
    frozen=[disposition_ref,contract,policy,rom,*evidence,*dependency['static_graph'],
        asset(CFG/'active_architecture_v1.json'),
        asset(PRIOR/'run_v1/han/records_index.json'),
        asset(ROOT/'develop_logs/test_runs/20261125_osim_han_optical_full/decoded_v2/receipt.json')]
    reused={}
    if reuse_preparation is not None:
        prior=Path(reuse_preparation).resolve();prior_reg=read(prior/'registration.json')
        assert prior_reg['config']==cfg and prior_reg['actors']==actors
        assert prior_reg['source_disposition']==disposition_ref
        # Confirm the functions that produced geometry did not change. The only
        # numerical fix is the post-IK native marker indexing, not calibration.
        for current,functions in [(Path(__file__),['prepare_one']),
                (Path(adapter.__file__),['profile','load_motion','han_frames','han_seed','unit','frame_yz','frame_yx','basis'])]:
            old=prior/'implementation'/current.relative_to(ROOT)
            def definitions(p):
                return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text()).body if isinstance(n,ast.FunctionDef)}
            before,after=definitions(old),definitions(current)
            assert all(before[n]==after[n] for n in functions)
        assert asset(prior/'implementation/utils/motiogen/evalkit/alignment/core/fixed_tree_solver.py')['sha256']==asset(ROOT/'utils/motiogen/evalkit/alignment/core/fixed_tree_solver.py')['sha256']
        for actor in actors:
            ref=asset(prior/actor['actor_id'].replace('/','_')/'prepared.json');p=read(ref)
            for key in ['calibration','public_features','feature_probes','prescreen']:cert.verify_asset(p[key])
            cal=read(p['calibration']);cert.verify_asset(cal['model']);cert.verify_asset(cal['actor_receipt'])
            reused[actor['actor_id']]=ref;frozen.append(ref)
        frozen.append(asset(prior/'registration.json'))
    registration=write(output/'registration.json',{'source':source,'baseline':BASELINE,'environment':env,
        'source_disposition':disposition_ref,'frozen_handoff':evidence[0],'config':cfg,'actors':actors,
        'acceptance_contract':contract,'feature_policy':policy,'ROM_contract':rom,
        'dependency_audit':dependency,'frozen_inputs':frozen,'validation_workers':4,
        'entire_original_calibration_and_noncalibration_frames_in_acceptance':True,
        'new_scope_before_any_model_or_IK':True,'reused_preparations':reused,
        'calibration_functions_unchanged':True,'reuse_reason':'Native marker result indexing repair only; previous frozen geometry and masks retained' if reused else None,**DENIALS})
    for actor,ref in reused.items():
        value=read(ref);value=dict(value,registration=registration,reused_frozen_preparation=ref)
        write(output/actor.replace('/','_')/'prepared.json',value)
    print(json.dumps({'registered':registration,'retained_records':len(records),'retained_frames':disposition['retained_frames']}),flush=True)
    return registration


def check_registration(output):
    reg=read(output/'registration.json');environment()
    for ref in reg['frozen_inputs']:cert.verify_asset(ref)
    return reg


def pulse(path,data):
    # Only an explicitly mutable progress view; scientific receipts are create-only.
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False)+'\n')


def prepare_one(output,actor):
    output=Path(output);reg=check_registration(output);cfg=reg['config']
    folder=output/actor['actor_id'].replace('/','_');folder.mkdir(exist_ok=False)
    groups={b:{'markers':[n for n,v in cfg['markers'].items() if v['body']==b],
        'interpretation':'approved native surface ownership, no independent bone claim'} for b in cfg['names']}
    # Entire retained actor is scanned BEFORE the first geometry optimization.
    ps=pre.scan_dataset((adapter.load_motion(r,cfg) for r in actor['records']),
        expected=[(r['actor_id'],r['motion'],r['role']) for r in actor['records']],groups=groups,
        bilateral={'pelvis_front_vs_back':[['pelvis_r_asis','pelvis_l_asis'],['pelvis_r_psis','pelvis_l_psis']]},
        output=folder/'prescreen.json')
    original=[adapter.load_motion(r,cfg) for r in actor['records'] if r['role']=='calibration']
    sk,owners,sites,frames,seed=adapter.han_seed(original,cfg)
    sk,sites,calib=solver.calibrate(sk,list(cfg['markers']),owners,sites,original,ps,
        analytic_world_rotations=frames,settings=cfg['ik'],interval_s=cfg['calibration_interval_s'],
        maximum_iterations=cfg['calibration_max_iterations'],geometry_stop_m=cfg['geometry_stop_m'],
        geometry_objective=cfg['calibration_objective'],history_max_age_s=cfg['history_max_age_s'],
        progress=lambda r:pulse(folder/'progress.json',{'phase':'calibration',**r}))
    names=list(cfg['markers']);local_sites=dict(zip(names,sites.tolist()))
    landmarks={b:{n:local_sites[n] for n in names if cfg['markers'][n]['body']==b} for b in sk.names}
    receipt=compiler.compile_model(sk,folder/'actor.osim',actor_id=actor['actor_id']+':optical',
        geometry_evidence={'status':'passed','reference_origin':'frozen_original_optical_calibration',
            'passed_scope':'finite shared calibration parameters and explicit parent-offset topology only; engineering A acceptance pending',
            'original_calibration_sources':[r.metadata['source'] for r in original],
            'repaired_points_used':0,'anatomical_truth':False,'geometry_stable':calib['geometry_stable']},
        world_up='Y',landmarks=landmarks,offset_frame='parent')
    cal=write(folder/'calibration.json',{'actor_id':actor['actor_id'],'model':receipt['model'],
        'actor_receipt':asset(folder/'actor.actor.json'),'geometry':sk.as_dict(),'local_sites_m':local_sites,
        'owners':owners.tolist(),'seed':seed,'calibration':calib,'source_mapping':cfg,
        'prescreen':ps,'original_calibration_sources':[r.metadata['source'] for r in original],**DENIALS})
    mapping=adapter.han_features(sk,receipt['model'],local_sites)
    feature_ref=write(folder/'public_features.json',mapping)
    probes=cert.validate(sk,mapping,receipt);probe_ref=write(folder/'feature_probes.json',probes)
    if probes['status']!='passed':raise ValueError('Known-state public feature numerical check failed')
    prepared=write(folder/'prepared.json',{'actor_id':actor['actor_id'],'calibration':cal,
        'public_features':feature_ref,'feature_probes':probe_ref,'prescreen':ps,
        'records':actor['records'],'registration':asset(output/'registration.json'),**DENIALS})
    pulse(folder/'progress.json',{'phase':'prepared','model':receipt['model'],'geometry_stable':calib['geometry_stable']})
    return prepared


def evaluate_one(output,actor_id,row):
    output=Path(output);reg=check_registration(output);cfg=reg['config'];started=time.monotonic()
    actor_folder=output/actor_id.replace('/','_');prep_ref=asset(actor_folder/'prepared.json');prep=read(prep_ref)
    cal=read(prep['calibration']);sk=compiler.FixedSkeleton.from_dict(cal['geometry'])
    folder=actor_folder/'records'/row['motion'];folder.mkdir(parents=True,exist_ok=False)
    raw=adapter.load_motion(row,cfg);names=list(cfg['markers']);owners=np.array(cal['owners'])
    sites=np.array([cal['local_sites_m'][n] for n in names]);R=adapter.current_surface_rotations(raw,cal,cfg)
    last=[0.]
    def progress(n):
        if time.monotonic()-last[0]>10:
            pulse(folder/'progress.json',{'phase':'IK','frames':len(raw.times),'done':int(n)});last[0]=time.monotonic()
    result=solver.solve(sk,names,owners,sites,raw,prep['prescreen'],analytic_world_rotations=R,
        settings=cfg['ik'],history_max_age_s=cfg['history_max_age_s'],block_frames=cfg['causal_block_frames'],progress=progress)
    solve_s=time.monotonic()-started;pulse(folder/'progress.json',{'phase':'native_OSIM_FK','frames':len(raw.times)})
    receipt=read(cal['actor_receipt'])
    check=compiler.check_native_fk(receipt,result['rotations_rad'],result['root_translation_m'])
    T=compiler.NativeOSIM(receipt).evaluate(result['rotations_rad'],result['root_translation_m'])
    predicted=adapter.native_markers(T,owners,sites)
    marker_roundtrip=float(np.linalg.norm(predicted-result['predictions_m'],axis=-1).max())
    mapping=read(prep['public_features']);values=cert.evaluate(sk,T,mapping)
    rom_ref=write(folder/'ROM.json',cert.rom_report(values,mapping,read(reg['ROM_contract'])))
    err=np.linalg.norm(predicted-raw.original_only(),axis=-1);count=int((raw.reasons==0).sum())
    assert np.isfinite(err).sum()==count
    with (folder/'states.npz').open('xb') as f:
        np.savez_compressed(f,time=raw.times,marker_names=names,marker_residual_m=err,
            rotations_rad=result['rotations_rad'],root_translation_m=result['root_translation_m'],
            solver_status=result['solver_status'],solver_iterations=result['solver_iterations'],
            final_gradient_inf=result['final_gradient_inf'],final_check_reclassified=result['final_check_reclassified'],
            initial_history_source=result['initial_history_source'],initial_analytic_source=result['initial_analytic_source'],
            **{'feature_'+k:v for k,v in values.items()})
    with (folder/'iterations.npz').open('xb') as f:np.savez_compressed(f,fields=result['trace_fields'],records=result['trace'])
    counts,ranks=adapter.observability(raw,cfg)
    with (folder/'observability.npz').open('xb') as f:
        np.savez_compressed(f,body_names=sk.names,original_reliable_count=counts,original_point_affine_rank=ranks)
    status=result['solver_status'];check_ref=write(folder/'native_FK.json',dict(check,marker_roundtrip_max_m=marker_roundtrip))
    ref=write(folder/'result.json',{'actor_id':actor_id,'motion':row['motion'],'role':row['role'],'frames':len(raw.times),
        'source':row['source'],'prescreen_evidence':row['prescreen_evidence'],'source_mask':raw.metadata['source_mask'],
        'source_basis_roundtrip_max_m':raw.metadata['basis_roundtrip_max_m'],'prepared':prep_ref,
        'calibration':prep['calibration'],'model':cal['model'],'public_features':prep['public_features'],
        'states':asset(folder/'states.npz'),'iterations':asset(folder/'iterations.npz'),'ROM':rom_ref,
        'native_FK':check_ref,'native_FK_max_m':max(check['native_FK_position_max_m'],marker_roundtrip),
        'native_matrix_max':check['native_FK_matrix_max'],'all_frame_native_FK_count':len(raw.times),
        'original_reliable_points':count,'repaired_samples_used':0,'converged_frames':int((status>0).sum()),
        'counts':{'modeled_slots':len(raw.times)*len(names),'original_reliable':count,'repaired_used':0},
        'fit_errors_m':cert.distribution(err),'regions_m':{b:cert.distribution(err[:,owners==i]) for i,b in enumerate(sk.names)},
        'marker_errors_m':{n:cert.distribution(err[:,i]) for i,n in enumerate(names)},
        'observability_mask':asset(folder/'observability.npz'),
        'body_observations':{b:{'position_frames':int((counts[:,i]>=1).sum()),'direction_frames':int((ranks[:,i]>=1).sum()),
            'noncollinear_surface_frame_frames':int((ranks[:,i]>=2).sum())} for i,b in enumerate(sk.names)},
        'solve_elapsed_s':solve_s,'elapsed_s':time.monotonic()-started,
        'no_observation_policy':'unobserved finite rest placeholder, status -1, full denominator retained and causal history reset',**DENIALS})
    pulse(folder/'progress.json',{'phase':'completed','elapsed_s':time.monotonic()-started})
    return ref


def run(output):
    output=Path(output);reg=check_registration(output);started=time.monotonic()
    workers=reg['validation_workers'];context=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(workers,mp_context=context) as pool:
        pending={}
        for actor in reg['actors']:
            prepared=output/actor['actor_id'].replace('/','_')/'prepared.json'
            if prepared.exists():
                p=read(prepared);assert p['registration']==asset(output/'registration.json')
            else:pending[pool.submit(prepare_one,str(output),actor)]=actor['actor_id']
        for future in as_completed(pending):
            print(json.dumps({'prepared':pending[future],'result':future.result()}),flush=True)
        pending={};results=[]
        for actor in reg['actors']:
            for row in actor['records']:
                target=output/actor['actor_id'].replace('/','_')/'records'/row['motion']/'result.json'
                if target.exists():
                    result=read(target);cert.verify_asset(result['states']);results.append(asset(target))
                else:pending[pool.submit(evaluate_one,str(output),actor['actor_id'],row)]=(actor['actor_id'],row['motion'])
        for future in as_completed(pending):
            try:ref=future.result()
            except BaseException:
                traceback.print_exc();sys.stderr.flush()
                for queued in pending:queued.cancel()
                for process in pool._processes.values():process.terminate()
                raise
            results.append(ref)
            print(json.dumps({'completed':len(results),'total':sum(len(a['records']) for a in reg['actors']),
                'record':pending[future],'elapsed_s':time.monotonic()-started}),flush=True)
    check_registration(output)
    if not (output/'execution.json').exists():write(output/'execution.json',{'records':results,'elapsed_s':time.monotonic()-started,**DENIALS})


def certify(output):
    output=Path(output);reg=check_registration(output);contract=read(reg['acceptance_contract'])
    disposition=read(reg['source_disposition']);summary=[]
    for actor in reg['actors']:
        aid=actor['actor_id'];folder=output/aid.replace('/','_');prep=read(folder/'prepared.json');cal=read(prep['calibration'])
        refs=[asset(folder/'records'/r['motion']/'result.json') for r in actor['records']];rows=[read(r) for r in refs]
        assert {r['motion'] for r in rows}==set(actor['retained_motions'])
        cfg=reg['config'];sk=compiler.FixedSkeleton.from_dict(cal['geometry']);owners=np.array(cal['owners'])
        scopes=cert.optical_scopes(rows,list(cfg['markers']),sk.names,owners)
        capabilities={b:{'markers':[n for n,v in cfg['markers'].items() if v['body']==b],
            'rotation_claim':'surface frame only where affine rank >= 2; sparse axes convention, never bone truth'} for b in sk.names}
        obs_ref=write(folder/'observability.json',{'body_capabilities':capabilities,
            'records':[{'motion':r['motion'],'mask':r['observability_mask'],'body_observations':r['body_observations']} for r in rows],
            'rank_basis':'original reliable points only, numerical affine rank; no fitted residual masking',
            'independent_subtalar':False,'independent_MTP':False,'repaired_samples_used':0,**DENIALS})
        numerical={'native_FK_max_m':max(r['native_FK_max_m'] for r in rows),
            'native_matrix_max':max(r['native_matrix_max'] for r in rows),
            'all_frame_native_FK_count':sum(r['all_frame_native_FK_count'] for r in rows)}
        source_ok=all(r['model']==cal['model'] and r['calibration']==prep['calibration'] and
            r['public_features']==prep['public_features'] and r['repaired_samples_used']==0 for r in rows)
        source_ref=write(folder/'source_validation.json',{'actor_id':aid,'records':refs,
            'original_scope':reg['source_disposition'],'source_model_and_mask_identity_passed':source_ok,
            'numerical':numerical,'prescreen':prep['prescreen'],'no_residual_based_removal':True,**DENIALS})
        rom=read(reg['ROM_contract']);rom_sets={'path':rom['rom']['npz'],'sha256':rom['rom']['npz_sha256']}
        binding={'object_id':aid+':optical:retained_native_tracking_public_ROM_v1','actor_id':aid,'modality':'optical',
            'model':cal['model'],'actor_receipt':cal['actor_receipt'],'source_mapping':prep['calibration'],
            'source_validation':source_ref,'source_disposition':reg['source_disposition'],'frozen_handoff':reg['frozen_handoff'],
            'public_features':prep['public_features'],'ROM_contract':reg['ROM_contract'],'ROM_sets':rom_sets,
            'feature_policy':reg['feature_policy'],'observability':obs_ref,'implementation_registration':asset(output/'registration.json'),
            'acceptance_contract':reg['acceptance_contract']}
        write(folder/'object.json',binding)
        probes,covered=cert.validate_binding(binding);probe_ref=write(folder/'final_feature_probes.json',probes)
        triggers=cert.disclosure_triggers(scopes,contract);attribution=[]
        for trigger in triggers:
            selected=[r for r in rows if trigger['scope']=='retained_all' or r['role']!='calibration'];body=trigger['region'];items=[]
            names=[n for n,v in cfg['markers'].items() if body=='whole' or v['body']==body]
            for r in selected:
                original=read(r['prescreen_evidence']);raw_pairs=original['raw_layout']['groups']
                pair_evidence={k:v for b,g in raw_pairs.items() if body=='whole' or b==body for k,v in g['pairs'].items()}
                items.append({'motion':r['motion'],'role':r['role'],
                    'errors':r['fit_errors_m'] if body=='whole' else r['regions_m'][body],
                    'largest_marker_P95':sorted([dict(marker=n,**r['marker_errors_m'][n]) for n in names
                        if r['marker_errors_m'][n]['p95'] is not None],key=lambda x:-x['p95'])[:3],
                    'original_source_pairs':pair_evidence,'source':r['source'],'source_mask':r['source_mask'],'states':r['states']})
            items.sort(key=lambda x:-(x['errors'][trigger['metric']] or 0))
            attribution.append(dict(trigger,read_only_attribution_completed=True,motions=items,
                unique_physical_cause_proven=False,source_changed=False,IK_rerun=False))
        attrib=write(folder/'attribution.json',{'triggers':attribution,'mandatory_source_disclosures':actor['mandatory_disclosures'],**DENIALS})
        disclosures={'threshold_triggers':triggers,'source_findings':actor['mandatory_disclosures'],'attribution':attrib,
                     'historical_exposure':'all source records development-exposed; not blind validation'}
        checks,failures=cert.optical_checks(binding,scopes,probes,numerical,source_ok=source_ok,
                                           observability_ok=covered,disclosures=disclosures)
        evidence_refs={'frozen_model_and_source_scope':[source_ref,reg['source_disposition'],prep['calibration']],
            'native_FK_all_frames':[source_ref,*[r['native_FK'] for r in rows]],
            'signed_axes_zero_known_states_and_perturbations':[probe_ref,prep['public_features']],
            'approved_ROM_asset_and_observability':[obs_ref,reg['feature_policy'],rom_sets],
            'optical_IK_retained_all':refs,'optical_IK_retained_noncalibration':[ref for ref,r in zip(refs,rows) if r['role']!='calibration'],
            'tail_disclosures':[attrib]}
        result=cert.issue(folder,binding,checks=checks,failures=failures,evidence_refs=evidence_refs,
            evaluation_fields={'retained_motions':actor['retained_motions'],'quarantined_motions':actor['quarantined_motions'],
                'unscored_nonisomorphic_motions':actor['unscored_nonisomorphic_motions'],
                'scopes':scopes,'numerical':numerical,'feature_probes':probe_ref,'disclosures':disclosures,
                'attribution':attrib,'calibration_geometry_stable':cal['calibration']['geometry_stable']})
        summary.append({'actor_id':aid,'result':result,'scopes':scopes,'failures':failures,
                        'numeric':numerical,'formula_error_deg':probes['formula_max_error_deg'],'disclosure_count':len(triggers)})
        print(json.dumps({'actor':aid,'failures':failures,'records':scopes['retained_all']['motions']}),flush=True)
    write(output/'summary.json',{'source':reg['source'],'actors':summary,'original_records':disposition['original_records'],
        'original_frames':disposition['original_frames'],'retained_records':sum(s['scopes']['retained_all']['motions'] for s in summary),
        'retained_frames':sum(s['scopes']['retained_all']['frames'] for s in summary),
        'PASS':sum(not s['failures'] for s in summary),'FAIL':sum(bool(s['failures']) for s in summary),
        'acceptance_contract':reg['acceptance_contract'],'source_disposition':reg['source_disposition'],**DENIALS})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','run','certify'])
    p.add_argument('--source',choices=['han','opencap'],default='han');p.add_argument('--output',required=True,type=Path)
    p.add_argument('--reuse-preparation',type=Path)
    a=p.parse_args();out=a.output.resolve()
    if a.phase=='register':register(a.source,out,a.reuse_preparation)
    elif a.phase=='run':run(out)
    else:certify(out)


if __name__=='__main__':main()
