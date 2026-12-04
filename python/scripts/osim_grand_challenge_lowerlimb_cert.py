#!/usr/bin/env python
"""Frozen 207-record Grand Challenge lower-limb production; no result selection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,copy,json,shutil,subprocess,time
import numpy as np
import osim_optical_pilot_support as u
from motiogen.evalkit.alignment import grand_challenge_tracking as adapter
from motiogen.evalkit.alignment import grand_challenge_lowerlimb as ll
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import certification as cert

BASE='cbec4fe5a4cdef043c951ed85eaf2161c71c80c0'
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_grand_challenge_lowerlimb_cert_v1')
PREV=OUT.parent/'20261128_grand_challenge_lowerlimb_prep_v1'
PROTOCOL=u.CFG/'grand_challenge_lowerlimb_protocol_v1.json'
EXECUTION=u.CFG/'grand_challenge_lowerlimb_execution_v1.json'
POLICY=u.CFG/'grand_challenge_lowerlimb_features_v1.json'
DENIALS=u.DENIALS
EXPECTED={'1':31,'2':35,'3':56,'4':25,'5':28,'6':32}


def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    return v


def write(path,value):
    path=Path(path);assert path.is_relative_to(OUT);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as h:json.dump(clean(value),h,ensure_ascii=False,allow_nan=False,separators=(',',':'));h.write('\n')
    return u.asset(path)


def pulse(path,value):
    assert Path(path).is_relative_to(OUT)
    Path(path).write_text(json.dumps(clean(value))+'\n')


def frozen_baseline(path):
    import hashlib
    path=Path(path);rel=str(path.relative_to(u.ROOT))
    expected=subprocess.check_output(['git','show',BASE+':'+rel],cwd=u.ROOT)
    if hashlib.sha256(expected).hexdigest()!=u.sha(path):raise ValueError('Frozen baseline changed: '+rel)
    return u.asset(path)


def select_actors(protocol,ledger):
    actors=[]
    for unit in protocol['attachment_units']:
        if not unit['production_trials']:continue
        c=unit['competition'];assert unit['id']==f'collection_{c}_layout_1'
        aid='grand_challenge/'+unit['id'];cfg=adapter.profile(c)
        assert protocol['core_markers'][c]==ll.core_groups(c)
        rows=[copy.deepcopy(r) for r in ledger['rows'] if r['competition']==c and r['trial'] in unit['production_trials']]
        if len(rows)!=EXPECTED[c] or len({r['trial'] for r in rows})!=len(rows):raise ValueError('Preregistered record denominator changed')
        if set(unit['formal_calibration'])-set(r['trial'] for r in rows) or len(unit['formal_calibration'])!=4:raise ValueError('Four preregistered calibration actions required')
        for row in rows:
            assert row['production_status']=='preregistered' and row['attachment_unit']==unit['id']
            row.update(actor_id=aid,role='calibration' if row['trial'] in unit['formal_calibration'] else 'validation')
        findings=['Only seven lower-limb surface tracking segments; thorax, arms, head and hands are outside this certificate',
            'All 1159 original members, 356 trial keys and frozen deferred/quarantined/unparsed dispositions remain in the original ledger',
            'Inferred joint pivots and source tracking axes are not independently observed bone centres or anatomical truth',
            'No Patella, static medial/lateral knee/ankle/toe, provider virtual centre, global axis or equipment enters core fitting/scoring',
            'Within-collection attachment layout 1 only; other layouts are deferred and not covered by this model',
            'Approved ROM formula binding is not all-frame ROM compliance or blind validation',
            'Measured knee-load positive time overlap does not verify force units, side, synchronization, instrument calibration or dynamics']
        if c=='1':findings+=['First-competition supplied bone geometry is not measured JW anatomy and is not used']
        if c=='6':findings+=['Sixth-competition DM cross-collection natural identity link to competition2 remains unqualified']
        if c=='3':findings+=['Twelve original native C3D replacements preserve native validity and clocks; ~1.667ms publisher optical clock difference is not corrected or called verified synchronization']
        actors.append(dict(actor_id=aid,unit=unit['id'],competition=c,source_code=unit['natural_code'],excluded_actor=False,
            retained_motions=list(unit['production_trials']),calibration_motions=list(unit['formal_calibration']),
            quarantined_motions=[],deferred_motions=[r['trial'] for r in ledger['rows'] if r['competition']==c and r['trial'] not in unit['production_trials']],
            mandatory_disclosures=findings,records=rows,config=cfg))
    if {a['competition']:len(a['records']) for a in actors}!=EXPECTED:raise ValueError('Six exact attachment scopes required')
    assert sum(len(a['calibration_motions']) for a in actors)==24
    return actors


def register():
    assert u.read(OUT/'protection_before.json')['baseline']==BASE
    policy=u.read(PROTOCOL);execution=u.read(EXECUTION);ledger=u.read(policy['evidence']['effective_capture_ledger'])
    actors=select_actors(policy,ledger);original=u.read(policy['disposition'])
    assert len([i for v in original['source_decisions'].values() for i in v])==1159
    refs=[frozen_baseline(PROTOCOL),frozen_baseline(u.CFG/'grand_challenge_optical_disposition_v2.json'),
        frozen_baseline(u.CFG/'optical_public_binding_acceptance_v1.json')]
    assert policy['acceptance_contract']==refs[-1]
    for actor in actors:
        for row in actor['records']:
            for field in ('source','source_mask','decoded'):
                if field in row:cert.verify_asset(row[field])
            raw=adapter.load_motion(row,actor['config']);assert len(raw.times)==row['frames']
            assert raw.role==row['role'] and raw.names==tuple(actor['config']['marker_names'])
    deps=u.dependencies(__file__);env=u.environment()
    for ref in deps['static_graph']:
        p=Path(ref['path']);dest=OUT/'implementation'/p.relative_to(u.ROOT);dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as h:h.write(p.read_bytes())
    scope=write(OUT/'certification_scope.json',dict(schema='optical-source-disposition-projection-v1',original_disposition=policy['disposition'],
        frozen_protocol=u.asset(PROTOCOL),original_source_decisions_changed=False,original_denominator=original['original_denominator'],
        actors=[{k:v for k,v in a.items() if k not in ('records','config')} for a in actors],**DENIALS))
    rom=u.asset(u.ROOT/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json')
    frozen=[*refs,u.asset(EXECUTION),u.asset(POLICY),rom,scope,policy['evidence']['effective_capture_ledger'],u.asset(PREV/'delivery_manifest.json'),
        u.asset(u.CFG/'active_architecture_v1.json'),*deps['static_graph']]
    write(OUT/'registration.json',dict(baseline=BASE,protocol=u.asset(PROTOCOL),execution=u.asset(EXECUTION),config=execution,
        original_source_disposition=policy['disposition'],source_disposition=scope,frozen_handoff=u.asset(PREV/'delivery_manifest.json'),
        acceptance_contract=policy['acceptance_contract'],feature_policy=u.asset(POLICY),ROM_contract=rom,
        actors=actors,original_member_denominator=1159,retained_records=207,retained_frames=sum(r['frames'] for a in actors for r in a['records']),
        calibration_records=24,noncalibration_records=183,frozen_inputs=frozen,dependency_audit=deps,environment=env,
        no_result_selection=True,parameter_registration_before_calibration=True,**DENIALS))
    print(json.dumps(dict(registered=6,records=207,frames=sum(r['frames'] for a in actors for r in a['records']))),flush=True)


def registration():
    reg=u.read(OUT/'registration.json')
    for ref in reg['frozen_inputs']:cert.verify_asset(ref)
    u.environment();u.dependencies(__file__)
    return reg


def actor_folder(actor):return OUT/actor['unit']


def prescreen(actor):
    folder=actor_folder(actor);folder.mkdir(exist_ok=False)
    raws=[adapter.load_motion(row,actor['config']) for row in actor['records']]
    groups={b:dict(markers=ms,interpretation='Frozen lower-limb core surface markers; original-only observations') for b,ms in ll.core_groups(actor['competition']).items()}
    ref=pre.scan_dataset(raws,expected=[(r.actor,r.motion,r.role) for r in raws],groups=groups,bilateral={},output=folder/'prescreen.json')
    return ref,raws


def prepare(unit):
    reg=registration();actor=next(a for a in reg['actors'] if a['unit']==unit);cfg=actor['config'];settings=reg['config'];folder=actor_folder(actor)
    prescreen_ref,raws=prescreen(actor);by={r.motion:r for r in raws};calibration=[by[n] for n in actor['calibration_motions']]
    sk,owners,sites,frames,seed=adapter.seed(calibration,cfg)
    write(folder/'seed.json',dict(geometry=sk.as_dict(),sites_m=sites,owners=owners,evidence=seed,**DENIALS))
    sk,sites,metadata=adapter.calibrate_actions(sk,cfg['marker_names'],owners,sites,calibration,prescreen_ref,
        analytic_world_rotations=frames,settings=settings['ik'],interval_s=settings['calibration_interval_s'],
        maximum_iterations=settings['calibration_max_iterations'],geometry_stop_m=settings['geometry_stop_m'],
        geometry_objective=settings['calibration_objective'],history_max_age_s=settings['history_max_age_s'],
        progress=lambda row:pulse(folder/'progress.json',dict(phase='calibration',**row)))
    local=dict(zip(cfg['marker_names'],sites.tolist()))
    # Noncollinearity is observed support, not a source deletion criterion.
    shape_audit=[]
    initial=np.asarray(metadata['initial_sites_m'])
    for j,b in enumerate(cfg['names']):
        x=initial[owners==j];y=sites[owners==j];xc=x-x.mean(0);yc=y-y.mean(0)
        U,_,Vh=np.linalg.svd(xc.T@yc);D=np.eye(3);D[2,2]=np.linalg.det(U@Vh);aligned=xc@(U@D@Vh)
        singular=np.linalg.svd(yc,compute_uv=False);rank=int(np.sum(singular>singular[0]*max(yc.shape)*np.finfo(float).eps))
        if rank<2:raise ValueError('Calibrated core template became unobservable: '+b)
        shape_audit.append(dict(body=b,centroid_translation_m=float(np.linalg.norm(y.mean(0)-x.mean(0))),
            rigid_aligned_shape_rms_m=float(np.sqrt(np.mean(np.sum((aligned-yc)**2,axis=1)))),rank=rank))
    receipt=compiler.compile_osim(sk,folder/'actor.osim',actor_id=actor['actor_id']+':lowerlimb7',diagnostic_candidate=not metadata['geometry_stable'],
        geometry_evidence=dict(status='passed' if metadata['geometry_stable'] else 'failed',geometry_stable=metadata['geometry_stable'],
            reference_origin='preregistered_four_equal_action_core_geometry',protocol=reg['protocol'],execution=reg['execution']),
        world_up='Y',offset_frame='parent',landmarks={b:{n:local[n] for n in cfg['marker_names'] if cfg['markers'][n]['body']==b} for b in cfg['names']})
    model_audit=compiler.audit_model(receipt)
    calref=write(folder/'calibration.json',dict(actor_id=actor['actor_id'],model=receipt['model'],actor_receipt=u.asset(folder/'actor.actor.json'),
        geometry=sk.as_dict(),local_sites_m=local,owners=owners,calibration=metadata,seed=seed,shape_audit=shape_audit,model_audit=model_audit,
        source_mapping=cfg,calibration_motions=actor['calibration_motions'],prescreen=prescreen_ref,**DENIALS))
    mapping=adapter.public_features(sk,receipt['model'],local);feature=write(folder/'public_features.json',mapping)
    probes=cert.validate(sk,mapping,receipt);probe=write(folder/'feature_probes.json',probes)
    # Probe failures are mandatory FAIL evidence, never reason to select a new model.
    ref=write(folder/'prepared.json',dict(actor_id=actor['actor_id'],calibration=calref,public_features=feature,feature_probes=probe,
        prescreen=prescreen_ref,registration=u.asset(OUT/'registration.json'),**DENIALS))
    pulse(folder/'progress.json',dict(phase='prepared',stable=metadata['geometry_stable'],iterations=len(metadata['history']),formula_status=probes['status']))
    return ref


def evaluate_record(unit,row):
    reg=registration();actor=next(a for a in reg['actors'] if a['unit']==unit);cfg=actor['config'];settings=reg['config'];folder=actor_folder(actor)/'records'/row['trial']
    folder.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    prep_ref=u.asset(actor_folder(actor)/'prepared.json');prep=u.read(prep_ref);cal=u.read(prep['calibration']);raw=adapter.load_motion(row,cfg)
    sk=compiler.FixedSkeleton.from_dict(cal['geometry']);owners=np.array(cal['owners']);sites=np.array([cal['local_sites_m'][n] for n in cfg['marker_names']])
    R=adapter.current_surface_rotations(raw,cal,cfg)
    result=solver.solve(sk,cfg['marker_names'],owners,sites,raw,prep['prescreen'],analytic_world_rotations=R,settings=settings['ik'],
        history_max_age_s=settings['history_max_age_s'],block_frames=settings['causal_block_frames'],
        progress=lambda n:pulse(folder/'progress.json',dict(phase='IK',done=int(n),frames=len(raw.times))))
    elapsed=time.monotonic()-start;pulse(folder/'progress.json',dict(phase='native_FK',frames=len(raw.times)))
    receipt=u.read(cal['actor_receipt']);check=compiler.check_native_fk(receipt,result['rotations_rad'],result['root_translation_m'])
    T=compiler.NativeOSIM(receipt).evaluate(result['rotations_rad'],result['root_translation_m']);predicted=adapter.native_markers(T,owners,sites)
    roundtrip=float(np.linalg.norm(predicted-result['predictions_m'],axis=-1).max())
    e=np.linalg.norm(predicted-raw.original_only(),axis=-1)
    assert np.array_equal(np.isfinite(e),raw.reasons==0)
    values=cert.evaluate(sk,T,u.read(prep['public_features']));rom=write(folder/'ROM.json',cert.rom_report(values,u.read(prep['public_features']),u.read(reg['ROM_contract'])))
    with (folder/'states.npz').open('xb') as h:np.savez_compressed(h,time=raw.times,marker_names=cfg['marker_names'],marker_residual_m=e,
        rotations_rad=result['rotations_rad'],root_translation_m=result['root_translation_m'],solver_status=result['solver_status'],
        solver_iterations=result['solver_iterations'],final_gradient_inf=result['final_gradient_inf'],final_check_reclassified=result['final_check_reclassified'],
        initial_history_source=result['initial_history_source'],initial_analytic_source=result['initial_analytic_source'],**{'feature_'+k:v for k,v in values.items()})
    with (folder/'iterations.npz').open('xb') as h:np.savez_compressed(h,fields=result['trace_fields'],records=result['trace'])
    counts,ranks=adapter.observability(raw,cfg)
    with (folder/'observability.npz').open('xb') as h:np.savez_compressed(h,body_names=cfg['names'],original_reliable_count=counts,original_point_affine_rank=ranks)
    native=write(folder/'native_FK.json',dict(check,marker_roundtrip_max_m=roundtrip))
    valid=int(np.isfinite(e).sum());status=result['solver_status']
    ref=write(folder/'result.json',dict(actor_id=actor['actor_id'],motion=row['trial'],role=row['role'],frames=len(raw.times),source=row['source'],source_mask=row['source_mask'],
        prepared=prep_ref,calibration=prep['calibration'],model=cal['model'],public_features=prep['public_features'],states=u.asset(folder/'states.npz'),
        iterations=u.asset(folder/'iterations.npz'),ROM=rom,native_FK=native,observability_mask=u.asset(folder/'observability.npz'),
        native_FK_max_m=max(check['native_FK_position_max_m'],roundtrip),native_matrix_max=check['native_FK_matrix_max'],all_frame_native_FK_count=len(raw.times),
        original_reliable_points=valid,repaired_samples_used=0,converged_frames=int((status>0).sum()),
        counts=dict(modeled_slots=len(raw.times)*len(cfg['marker_names']),original_reliable=valid,repaired_used=0),fit_errors_m=cert.distribution(e),
        regions_m={b:cert.distribution(e[:,owners==j]) for j,b in enumerate(cfg['names'])},
        marker_errors_m={n:cert.distribution(e[:,j]) for j,n in enumerate(cfg['marker_names'])},
        affine_rank_below_two_frames={b:int((ranks[:,j]<2).sum()) for j,b in enumerate(cfg['names'])},IK_wall_s=elapsed,**DENIALS))
    pulse(folder/'progress.json',dict(phase='complete',frames=len(raw.times),converged=int((status>0).sum()),IK_wall_s=elapsed))
    return ref


def run():
    reg=registration();workers=reg['config']['workers']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(prepare,a['unit']):a['unit'] for a in reg['actors']}
        for f in as_completed(futures):print(json.dumps(dict(prepared=futures[f],result=f.result())),flush=True)
    jobs=[(a['unit'],r) for a in reg['actors'] for r in a['records']]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(evaluate_record,*job):job[0]+':'+job[1]['trial'] for job in jobs}
        for f in as_completed(futures):print(json.dumps(dict(completed=futures[f],result=f.result())),flush=True)
    write(OUT/'execution_complete.json',dict(completed=True,models=6,records=207,frames=reg['retained_frames'],new_parameters_selected_from_results=False,**DENIALS))


def audit():
    reg=registration();summaries=[]
    for actor in reg['actors']:
        cfg=actor['config'];folder=actor_folder(actor);prep=u.read(folder/'prepared.json');cal=u.read(prep['calibration']);owners=np.array(cal['owners']);names=cfg['marker_names']
        sk=compiler.FixedSkeleton.from_dict(cal['geometry']);sites=np.array([cal['local_sites_m'][n] for n in names]);receipt=u.read(cal['actor_receipt']);proof=[]
        for row in actor['records']:
            ref=u.asset(folder/'records'/row['trial']/'result.json');r=u.read(ref);raw=adapter.load_motion(row,cfg);pre.require_prescreen(prep['prescreen'],raw)
            assert r['source']==row['source'] and r['source_mask']==row['source_mask'] and r['role']==row['role']
            assert r['model']==cal['model'] and r['calibration']==prep['calibration'] and r['frames']==len(raw.times)
            for k in ('states','iterations','native_FK','ROM','observability_mask'):cert.verify_asset(r[k])
            with np.load(r['states']['path']) as z:
                assert z['marker_names'].tolist()==names and np.array_equal(z['time'],raw.times)
                e=z['marker_residual_m'];status=z['solver_status'];times=raw.times;indices=np.arange(len(times))
                for k in ('initial_history_source','initial_analytic_source'):
                    src=z[k];frame=indices if src.ndim==1 else indices[:,None];good=src>=0
                    assert np.all(np.where(good,src<=frame,True))
                    age=times[frame]-times[np.maximum(src,0)];assert not np.any(good&(age>reg['config']['history_max_age_s']+1e-12))
                T=compiler.NativeOSIM(receipt).evaluate(z['rotations_rad'],z['root_translation_m'])
                fresh=np.linalg.norm(adapter.native_markers(T,owners,sites)-raw.original_only(),axis=-1)
                assert np.array_equal(e,fresh,equal_nan=True)
                assert np.array_equal(np.isfinite(e),raw.reasons==0) and r['converged_frames']==int((status>0).sum())
                assert r['fit_errors_m']==clean(cert.distribution(e))
            proof.append(dict(motion=row['trial'],role=row['role'],frames=len(raw.times),original_reliable_points=r['original_reliable_points'],
                all_frame_native_residual_exact_replay=True,bounded_causal_seed_verified=True,result=ref))
        numerical=dict(native_FK_max_m=max(u.read(r['result'])['native_FK_max_m'] for r in proof),
            native_matrix_max=max(u.read(r['result'])['native_matrix_max'] for r in proof),all_frame_native_FK_count=sum(r['frames'] for r in proof))
        ref=write(folder/'delivery_audit.json',dict(passed=True,records=proof,frames=numerical['all_frame_native_FK_count'],numerical=numerical,
            geometry_stable=cal['calibration']['geometry_stable'],original_masks_and_clocks_and_scope_preserved=True,repaired_points_used=0,**DENIALS))
        summaries.append(ref)
    write(OUT/'delivery_audit.json',dict(passed=True,actors=summaries,records=207,frames=reg['retained_frames'],**DENIALS))


def certify():
    reg=registration();contract=u.read(reg['acceptance_contract']);summaries=[];coverage=u.read(PREV/'load_coverage.json')['collections']
    for actor in reg['actors']:
        cfg=actor['config'];folder=actor_folder(actor);prep=u.read(folder/'prepared.json');cal=u.read(prep['calibration']);names=cfg['marker_names'];owners=np.array(cal['owners'])
        refs=[u.asset(folder/'records'/r['trial']/'result.json') for r in actor['records']];rows=[u.read(r) for r in refs]
        scopes=cert.optical_scopes(rows,names,cfg['names'],owners);auditref=u.asset(folder/'delivery_audit.json');aud=u.read(auditref);numerical=aud['numerical']
        obs=write(folder/'observability.json',dict(scope='seven lower-limb surface rigid frames only',body_names=cfg['names'],marker_names=names,
            per_motion=[dict(motion=r['motion'],affine_rank_below_two_frames=r['affine_rank_below_two_frames'],evidence=r['observability_mask']) for r in rows],
            unobservable=adapter.UNOBSERVABLE,original_missing_frames_retained=True,independent_bone_axes=False,**DENIALS))
        source_ok=aud['passed'] and aud['geometry_stable'] and aud['original_masks_and_clocks_and_scope_preserved']
        source_ref=write(folder/'source_validation.json',dict(actor_id=actor['actor_id'],records=refs,protocol=reg['protocol'],execution=reg['execution'],
            original_disposition=reg['original_source_disposition'],audit=auditref,source_model_and_mask_identity_passed=source_ok,numerical=numerical,
            calibration_motions=actor['calibration_motions'],prescreen=prep['prescreen'],no_residual_based_removal=True,**DENIALS))
        rom=u.read(reg['ROM_contract']);romsets=dict(path=rom['rom']['npz'],sha256=rom['rom']['npz_sha256'])
        binding=dict(object_id=actor['actor_id']+':optical:lowerlimb7',actor_id=actor['actor_id'],modality='optical',model=cal['model'],actor_receipt=cal['actor_receipt'],
            source_mapping=prep['calibration'],source_validation=source_ref,source_disposition=reg['source_disposition'],original_source_disposition=reg['original_source_disposition'],
            frozen_handoff=reg['frozen_handoff'],public_features=prep['public_features'],ROM_contract=reg['ROM_contract'],ROM_sets=romsets,
            feature_policy=reg['feature_policy'],observability=obs,implementation_registration=u.asset(OUT/'registration.json'),acceptance_contract=reg['acceptance_contract'],
            production_protocol=reg['protocol'],scope='seven lower-limb surface segments only; no thorax/upper limbs/head/hands; no dynamics or anatomical bone truth')
        write(folder/'object.json',binding);probes,covered=cert.validate_binding(binding);probe=write(folder/'final_feature_probes.json',probes)
        triggers=cert.disclosure_triggers(scopes,contract);attribution=[]
        for trigger in triggers:
            chosen=[r for r in rows if trigger['scope']=='retained_all' or r['role']!='calibration'];body=trigger['region']
            items=[]
            for row in chosen:
                original=next(r for r in actor['records'] if r['trial']==row['motion'])
                items.append(dict(motion=row['motion'],role=row['role'],errors=row['fit_errors_m'] if body=='whole' else row['regions_m'][body],
                    marker_errors_m={n:row['marker_errors_m'][n] for n in names if body=='whole' or cfg['markers'][n]['body']==body},
                    raw_pair_evidence={b:v for b,v in original['core_pairs'].items() if body=='whole' or b==body},source=row['source'],source_mask=row['source_mask'],states=row['states']))
            attribution.append(dict(trigger,read_only_attribution_completed=True,motions=items,unique_physical_cause_proven=False,source_changed=False))
        attrib=write(folder/'attribution.json',dict(triggers=attribution,mandatory_source_disclosures=actor['mandatory_disclosures'],
            all_motion_and_marker_distributions=refs,shape_audit=cal['shape_audit'],**DENIALS))
        disclosures=dict(threshold_triggers=triggers,source_findings=actor['mandatory_disclosures'],attribution=attrib,
            qualification_scope='only preregistered lower-limb7 layout surface kinematics; force_eligible=false',
            calibration_only_functional_pivots=cal['seed'],template_shape_audit=cal['shape_audit'])
        checks,failures=cert.optical_checks(binding,scopes,probes,numerical,source_ok=source_ok,observability_ok=covered,disclosures=disclosures)
        if not aud['geometry_stable']:failures.append('calibration_geometry_not_stable')
        evidence_refs=dict(frozen_model_and_source_scope=[source_ref,reg['protocol'],reg['original_source_disposition'],reg['source_disposition'],prep['calibration'],auditref],
            native_FK_all_frames=[auditref,*[r['native_FK'] for r in rows]],signed_axes_zero_known_states_and_perturbations=[probe,prep['public_features']],
            approved_ROM_asset_and_observability=[obs,reg['feature_policy'],romsets],optical_IK_retained_all=refs,
            optical_IK_retained_noncalibration=[ref for ref,r in zip(refs,rows) if r['role']!='calibration'],tail_disclosures=[attrib])
        result=cert.issue(folder,binding,checks=checks,failures=failures,evidence_refs=evidence_refs,evaluation_fields=dict(scopes=scopes,numerical=numerical,
            feature_probes=probe,disclosures=disclosures,retained_motions=actor['retained_motions'],quarantined_motions=[],
            calibration_motions=actor['calibration_motions'],calibration_geometry_stable=aud['geometry_stable'],attribution=attrib))
        cov=next(r for r in coverage if r['competition']==actor['competition']);positive=sorted(set(actor['retained_motions'])&set(cov['retained_positive_overlap_trials']))
        summaries.append(dict(actor_id=actor['actor_id'],unit=actor['unit'],competition=actor['competition'],result=result,scopes=scopes,failures=failures,numerical=numerical,
            formula_error_deg=max(probes['formula_max_error_deg'],probes['world_invariance_max_deg']),calibration_iterations=len(cal['calibration']['history']),
            final_geometry_change_m=cal['calibration']['history'][-1]['geometry_change_max_m'],geometry_stable=aud['geometry_stable'],disclosure_count=len(triggers),
            knee_positive_overlap_trials=positive,kinematic_PASS_knee_positive_overlap_trials=positive if result['passed'] else [],
            clean_publisher_sync_overlap_trials=sorted(set(positive)&set(cov['clean_publisher_sync_overlap_trials']))))
        print(json.dumps(dict(unit=actor['unit'],PASS=result['passed'],failures=failures)),flush=True)
    assert sum(a['scopes']['retained_all']['motions'] for a in summaries)==207
    assert sum(a['scopes']['retained_noncalibration']['motions'] for a in summaries)==183
    assert sum(len(a['knee_positive_overlap_trials']) for a in summaries)==160
    write(OUT/'summary.json',dict(source='Grand Challenge lowerlimb7',actors=summaries,PASS=sum(a['result']['passed'] for a in summaries),FAIL=sum(not a['result']['passed'] for a in summaries),
        records=207,frames=reg['retained_frames'],calibration_records=24,noncalibration_records=183,original_members=1159,original_capture_keys=356,
        knee_positive_overlap_registered=160,knee_positive_overlap_original=264,
        kinematic_PASS_knee_positive_overlap=sum(len(a['kinematic_PASS_knee_positive_overlap_trials']) for a in summaries),
        load_streams_dynamically_verified=False,protocol=reg['protocol'],acceptance_contract=reg['acceptance_contract'],**DENIALS))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['register','run','audit','certify']);args=parser.parse_args()
    u.environment();globals()[args.phase]()
