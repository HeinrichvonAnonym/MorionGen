"""Step 1b: hash-bound optical acceptance, without IK or recalibration."""
from pathlib import Path
import json
import subprocess
import time
import numpy as np
from .artifacts import asset, verify_asset, write_new
from .optical_pipeline import read
from .closure_distributions import summarize
from .articulated import FixedSkeleton
from .fixed_skeleton_features import build_mapping, DENIALS
from .fixed_feature_validation import validate
from .pig_tracking import observability
from .scoped_bvh_certificates import scoped_issues


def acceptance(scopes, contract):
    """Pooled points and ALL frames; missing/failed frames never leave the rate."""
    failures=[]; p=contract['optical_IK']
    for name in p['required_scopes']:
        s=scopes.get(name)
        if not s or not s['motions'] or not s['frames'] or not s['fit_errors_m']['n']:
            failures.append(name+':missing_denominator'); continue
        for key, limit in [('p50','P50_max_m'),('rms','RMS_max_m'),('p95','P95_max_m')]:
            v=s['fit_errors_m'].get(key)
            if v is None or not np.isfinite(v) or v>p[limit]: failures.append(name+':'+key)
        rate=s.get('converged_fraction')
        if rate is None or not np.isfinite(rate) or rate<p['convergence_min']:
            failures.append(name+':convergence')
    return failures


def disclosure_triggers(scopes, contract):
    p=contract['disclosure_triggers']; result=[]
    for scope in p['scopes']:
        s=scopes[scope]
        if s['fit_errors_m']['p99'] is not None and s['fit_errors_m']['p99']>p['P99_strictly_greater_m']:
            result.append({'id':scope+':whole:P99','scope':scope,'region':'whole','metric':'p99',
                           'value_m':s['fit_errors_m']['p99'],'trigger_m':p['P99_strictly_greater_m']})
        for body, v in s['regions_m'].items():
            if v['p95'] is not None and v['p95']>p['region_P95_strictly_greater_m']:
                result.append({'id':scope+':'+body+':P95','scope':scope,'region':body,'metric':'p95',
                               'value_m':v['p95'],'trigger_m':p['region_P95_strictly_greater_m']})
    return result


def scope_from_summary(s, records, noncalibration=False):
    rows=[r for r in records if not noncalibration or r['role']!='calibration']
    v=s['noncalibration_only'] if noncalibration else s
    return {'motions':len(rows),'motion_names':[r['motion'] for r in rows],
        'frames':sum(r['frames'] for r in rows),'converged_frames':sum(r['converged_frames'] for r in rows),
        'converged_fraction':v['converged_fraction'],'fit_errors_m':v['fit_errors_m'],
        'numerical_budget_failure_frames':sum(r['status_counts'].get('0',0) for r in rows),
        'no_observation_frames':sum(r['empty_observation_frames'] for r in rows),
        'counts':{key:sum(r['counts'][key] for r in rows) for key in rows[0]['counts']},
        'regions_m':{b:r['noncalibration_errors_m' if noncalibration else 'fit_errors_m'] for b,r in s['regions'].items()},
        'repaired_samples_used':0}


def mask_audit(records, cfg, folder):
    """Read original coordinates only to count per-frame observable dimensions."""
    names=list(cfg['markers']); bodies=cfg['names']; rows=[]
    for r in records:
        src=read(r['source']); mr=read(r['source_mask'])
        with np.load(src['decoded']['path']) as z:raw=z['points']; raw_names=z['names'].tolist()
        with np.load(mr['mask']['path']) as z:
            reasons=z['reasons']; imputed=z['imputed']; assert z['names'].tolist()==raw_names
        order=[raw_names.index(n) for n in names]; reliable=reasons[:,order]==0
        with np.load(r['states']['path']) as z:
            assert z['marker_names'].tolist()==names
            assert np.array_equal(reliable,np.isfinite(z['marker_residual_m']))
            assert int((z['solver_status']>0).sum())==r['converged_frames']
        assert not (imputed[:,order]&reliable).any() and r['repaired_samples_used']==0
        p=raw[:,order]; counts=[]; ranks=[]
        for body in bodies:
            indices=[i for i,n in enumerate(names) if cfg['markers'][n]['body']==body]
            valid=reliable[:,indices]; v=p[:,indices]; count=valid.sum(1)
            centre=np.where(valid[...,None],v,0).sum(1)/np.maximum(count,1)[:,None]
            centered=np.where(valid[...,None],v-centre[:,None],0)
            singular=np.linalg.svd(centered,compute_uv=False)
            tol=singular[:,0]*max(3,len(indices))*np.finfo(float).eps
            rank=(singular>tol[:,None]).sum(1)
            counts.append(count); ranks.append(rank)
        count=np.stack(counts,1).astype(np.uint8); rank=np.stack(ranks,1).astype(np.uint8)
        target=folder/(r['motion']+'.npz')
        with target.open('xb') as f:np.savez_compressed(f,body_names=bodies,original_reliable_count=count,original_point_affine_rank=rank)
        rows.append({'motion':r['motion'],'frames':r['frames'],'source':r['source'],'source_mask':r['source_mask'],
            'states':r['states'],'mask':asset(target),'original_reliable_points':int(reliable.sum()),
            'bodies':{b:{'position_frames':int((count[:,i]>=1).sum()),'direction_frames':int((rank[:,i]>=1).sum()),
                'noncollinear_surface_frame_frames':int((rank[:,i]>=2).sum())} for i,b in enumerate(bodies)}})
    return rows


def attribution(triggers, scan, disposition, cfg, rows):
    retained={r['motion']:r for r in rows}; out=[]
    for trigger in triggers:
        body=trigger['region']; entries=[]
        for m in scan['motions']:
            if m['motion'] not in retained or (trigger['scope']=='retained_noncalibration' and m['role']=='calibration'):continue
            markers=[n for n,v in cfg['markers'].items() if body=='whole' or v['body']==body]
            values=m['fit_errors_m'] if body=='whole' else m['regions_m'][body]
            pairs={k:v for k,v in m['source_pairs'].items() if all(n in markers for n in k.split('/'))}
            top=sorted([{'marker':n,**m['marker_errors'][n]} for n in markers
                if m['marker_errors'][n]['p95'] is not None],key=lambda v:-v['p95'])[:3]
            entries.append({'motion':m['motion'],'role':m['role'],'fit_errors_m':values,
                'top_markers_by_P95':top,'same_segment_raw_pair_evidence':pairs,
                'source':m['source'],'source_mask':m['source_mask'],'states':m['states']})
        entries.sort(key=lambda m:-(m['fit_errors_m'][trigger['metric']] or 0))
        out.append({**trigger,'read_only_attribution_completed':True,'motions':entries,
            'finding':'Residual concentration, marker attribution and available same-segment raw geometry are disclosed. Residual alone does not establish a bad source or anatomical error.',
            'known_source_findings':disposition['mandatory_disclosures'],
            'unique_physical_cause_proven':False,'IK_rerun':False,'source_changed':False})
    return out


def optical_certificate_issues(binding, cert):
    issues=scoped_issues(binding,cert)
    try:
        contract=read(binding['acceptance_contract']); e=read(cert['evaluation'])
        failures=acceptance(e['scopes'],contract)
        if failures:issues+=['engineering:'+f for f in failures]
        triggers=disclosure_triggers(e['scopes'],contract)
        if cert.get('disclosures')!=e['disclosures']:issues.append('disclosures_changed_or_missing')
        audit=read(e['attribution'])
        if {x['id'] for x in audit['triggers']}!={x['id'] for x in triggers}:issues.append('disclosure_trigger_coverage')
        if any(not x['read_only_attribution_completed'] for x in audit['triggers']):issues.append('attribution_incomplete')
        if e['binding']!=binding or e['status']!='PASS':issues.append('evaluation_binding_or_status')
        if any(not v for v in e['check_statuses'].values()):issues.append('failed_required_check')
        if e['retained_motions']!=cert.get('retained_motions'):issues.append('retained_scope_changed')
        d=next(x for x in read(binding['source_disposition'])['actors'] if x['actor_id']==binding['actor_id'])
        if d['excluded_actor'] or d['retained_motions']!=e['retained_motions']:issues.append('source_disposition_scope')
        if set(e['scopes']['retained_all']['motion_names'])!=set(d['retained_motions']):issues.append('all_motion_scope')
        expected=set(d['retained_motions'])-set(d['calibration_motions'])
        if set(e['scopes']['retained_noncalibration']['motion_names'])!=expected:issues.append('noncalibration_scope')
        numeric=e['numerical']; probe=read(e['feature_probes'])
        if (max(probe['formula_max_error_deg'],probe['world_invariance_max_deg'])>contract['formula_precision_deg']
                or numeric['native_FK_max_m']>contract['native_FK_precision_m']
                or numeric['native_matrix_max']>contract['native_matrix_precision']):issues.append('numerical_bounds')
        if numeric['all_frame_native_FK_count']!=e['scopes']['retained_all']['frames']:issues.append('native_FK_frame_coverage')
        if not set(read(binding['public_features'])['features']).issubset({c['feature'] for c in probe['cases']}):
            issues.append('missing_formula_feature')
    except (OSError,KeyError,ValueError,TypeError):issues.append('optical_evaluation_evidence')
    return issues


def run(output,root):
    from osim_alignment import environment
    started=time.monotonic(); output.mkdir(parents=True,exist_ok=True)
    config=root/'config/evalkit_osim_alignment_v1'; base=root/'develop_logs/test_runs/20261127_andy_bvh_closure'
    contract_ref=asset(config/'optical_public_binding_acceptance_v1.json'); contract=read(contract_ref)
    disposition_ref=asset(config/'andy_optical_disposition_v1.json'); disposition=read(disposition_ref)
    idx_ref=asset(base/'andy_full_v3/index.json'); idx=read(idx_ref);cfg=read(idx['registration'])['config']
    audit_ref=asset(base/'andy_publication_v2/audit.json'); old_audit=read(audit_ref)
    assert old_audit['all_checks_passed'] and old_audit['source']==idx_ref
    actor_refs={r['actor_id']:r['result'] for r in idx['actors']}
    rom_ref=asset(root/'config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json'); rom=read(rom_ref)
    rom_sets={'path':rom['rom']['npz'],'sha256':rom['rom']['npz_sha256']}
    policy_ref=asset(config/'fixed_skeleton_public_features_v1.json');policy=read(policy_ref)
    assert len(actor_refs)==13 and set(actor_refs)=={r['actor_id'] for r in disposition['actors']}
    paths=[Path(__file__),root/'python/scripts/osim_optical_scoped_certificates.py',
        *[root/('utils/motiogen/evalkit/alignment/'+n+'.py') for n in ('fixed_feature_validation','fixed_skeleton_features',
        'certificates','scoped_bvh_certificates','closure_distributions','pig_tracking','articulated')]]
    identities=[asset(p) for p in paths]+[contract_ref,disposition_ref,idx_ref,audit_ref,rom_ref,rom_sets,policy_ref]
    registration=write_new(output/'registration.json',{'schema':'optical-scoped-acceptance-run-v1','identities':identities,
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'environment':environment(),
        'IK_rerun':False,'model_recalibrated':False,'historical_exposure':'development-exposed; not blind validation',
        'contract_frozen_before_evaluation':True,'A_qualified':False,**DENIALS})
    results=[]
    for d in disposition['actors']:
        aid=d['actor_id'];folder=output/aid.replace('/','_');folder.mkdir(exist_ok=False)
        actor=read(actor_refs[aid]);prep=read(actor['prepared']);cal=read(prep['calibration'])
        refs=[r['result'] for r in actor['records']]; records=[read(r) for r in refs]
        original_ref=asset(base/'andy_distributions_v3'/(aid.replace('/','_')+'.json')); original=read(original_ref)
        original_scopes={'original_all':scope_from_summary(original,records),
            'original_noncalibration':scope_from_summary(original,records,True)}
        assert len(records)==15 and original['motions']==15 and len([r for r in records if r['role']=='calibration'])==2
        assert not set(d['calibration_motions'])&set(d['quarantined_motions'])
        if d['excluded_actor']:
            ref=write_new(folder/'evaluation.json',{'actor_id':aid,'status':'EXCLUDED','reason':d['reason'],
                'source_disposition':disposition_ref,'original_summary':original_ref,'scopes':original_scopes,
                'original_records':15,'retained_motions':[],'certificate_issued':False,'A_qualified':False,**DENIALS})
            results.append({'actor_id':aid,'status':'EXCLUDED','evaluation':ref,'passed':False,'certificate':None});continue
        kept_refs=[ref for ref,r in zip(refs,records) if r['motion'] in d['retained_motions']]
        kept=[r for r in records if r['motion'] in d['retained_motions']]
        assert len(kept)==len(d['retained_motions']) and {r['motion'] for r in kept if r['role']=='calibration'}==set(d['calibration_motions'])
        # Reuse exact pooled distributions unless the approved scope changed.
        stats=summarize(kept_refs,cfg) if d['quarantined_motions'] else original
        scopes={**original_scopes,'retained_all':scope_from_summary(stats,kept),
            'retained_noncalibration':scope_from_summary(stats,kept,True)}
        mask_folder=folder/'observability_masks';mask_folder.mkdir()
        masks=mask_audit(kept,cfg,mask_folder)
        expected_obs=observability(cfg);assert cal['body_observability']==expected_obs
        obs=write_new(folder/'observability.json',{'body_capabilities':expected_obs,'records':masks,
            'rank_basis':'SVD affine rank of original reliable coordinates, NumPy float64 numerical rank tolerance; no IK residual threshold',
            'surface_frames_are_not_bone_truth':True,'independent_subtalar':False,'independent_MTP':False,'repaired_samples_used':0})
        sk=FixedSkeleton.from_dict(cal['geometry']);mapping=read(prep['public_features'])
        same_map=mapping==build_mapping(sk,cal['model'],'pig17',cal['local_sites_m'])
        probes=validate(sk,mapping,read(cal['actor_receipt']));probe_ref=write_new(folder/'feature_probes.json',probes)
        numerical={'formula_max_error_deg':probes['formula_max_error_deg'],'world_invariance_max_deg':probes['world_invariance_max_deg'],
            'known_state_native_FK_max_m':probes['native_FK_position_max_m'],
            'native_FK_max_m':max(r['native_FK_max_m'] for r in kept),
            'native_matrix_max':max(r['native_matrix_max'] for r in kept),'all_frame_native_FK_count':sum(r['frames'] for r in kept),
            'all_frame_native_FK_reused_not_rerun':True,'feature_case_count':probes['case_count']}
        source_ok=all(r['model']==cal['model'] and r['calibration']==prep['calibration'] and
            r['public_features']==prep['public_features'] and r['repaired_samples_used']==0 for r in records)
        source=write_new(folder/'source_validation.json',{'actor_id':aid,'records':refs,'retained_records':kept_refs,
            'original_roles':[{'motion':r['motion'],'role':r['role']} for r in records],
            'original_frozen_accounting_audit':audit_ref,'frozen_prepared':actor['prepared'],'numerical':numerical,
            'source_model_and_mask_identity_passed':source_ok,'no_additional_frame_exclusions':True})
        binding={'object_id':aid+':optical:retained_tracking_public_ROM_v1','actor_id':aid,'modality':'optical',
            'model':cal['model'],'actor_receipt':cal['actor_receipt'],'source_mapping':prep['calibration'],
            'source_validation':source,'source_disposition':disposition_ref,'frozen_handoff':disposition['frozen_source_handoff'],
            'public_features':prep['public_features'],'ROM_contract':rom_ref,'ROM_sets':rom_sets,'feature_policy':policy_ref,
            'observability':obs,'implementation_registration':registration,'acceptance_contract':contract_ref}
        write_new(folder/'object.json',binding)
        scan=read(d['original_evidence'][0]); triggers=disclosure_triggers(scopes,contract)
        attrib=write_new(folder/'attribution.json',{'actor_id':aid,'source_scan':d['original_evidence'][0],
            'triggers':attribution(triggers,scan,d,cfg,kept),'original_evidence':d['original_evidence'],
            'mandatory_source_disclosures':d['mandatory_disclosures'],'IK_rerun':False,'A_qualified':False,**DENIALS})
        disclosed={'threshold_triggers':triggers,'source_findings':d['mandatory_disclosures'],'attribution':attrib,
            'historical_exposure':'not blind; all records previously exposed during development'}
        failures=acceptance(scopes,contract)
        ok_rom=({n for n,s in mapping['features'].items() if s['approved_range']}==set(policy['approved_range_bindings'])
            and {n for n,s in mapping['features'].items() if s['approved_range'] is None}==set(policy['reported_no_approved_range'])
            and mapping['unobservable']==policy['unobservable'])
        checks={'frozen_model_and_source_scope':source_ok and same_map,
            'native_FK_all_frames':numerical['native_FK_max_m']<=contract['native_FK_precision_m'] and numerical['native_matrix_max']<=contract['native_matrix_precision'],
            'signed_axes_zero_known_states_and_perturbations':probes['status']=='passed' and max(probes['formula_max_error_deg'],probes['world_invariance_max_deg'])<=contract['formula_precision_deg'],
            'approved_ROM_asset_and_observability':ok_rom,
            'optical_IK_retained_all':not any(f.startswith('retained_all:') for f in failures),
            'optical_IK_retained_noncalibration':not any(f.startswith('retained_noncalibration:') for f in failures),
            'tail_disclosures':True}
        failures += [k for k,v in checks.items() if not v and not k.startswith('optical_IK')]
        passed=not failures
        evaluation=write_new(folder/'evaluation.json',{'actor_id':aid,'binding':binding,'status':'PASS' if passed else 'FAIL',
            'retained_motions':d['retained_motions'],'quarantined_motions':d['quarantined_motions'],
            'scopes':scopes,'check_statuses':checks,'failures':failures,'disclosures':disclosed,'attribution':attrib,
            'numerical':numerical,'feature_probes':probe_ref,'original_summary':original_ref,'A_qualified':False,**DENIALS})
        cert_ref=None;issues=[]
        if passed:
            claims={n:{'status':'passed','qualification':'A_check','k_fit_used':False,'independent_reference':True,
                'reference_class':contract['checks'][n]['reference_class'],'reference_origin':contract['checks'][n]['reference_origins'][0],
                'binding':binding} for n in checks}
            evidence=write_new(folder/'evidence.json',{'qualification_claims':claims,'evaluation':evaluation,
                'feature_probes':probe_ref,'observability':obs,'attribution':attrib,'raw_reference_not_derived_from_K':True,
                'calibration_fit_is_not_independent_validation':True,'blind_validation':False})
            cert={'schema':'osim-alignment-certificate-v1','binding':binding,'status':'passed','independent_validation':True,
                'qualification_scope':'complete_A_object','scope':contract['object_scope'],'grants':contract['grants'],
                'checks':{n:{'asset':evidence,'claim_id':n} for n in checks},'evaluation':evaluation,
                'retained_motions':d['retained_motions'],'quarantined_motions':d['quarantined_motions'],'disclosures':disclosed,
                'kinematic_representation_qualified':True,'available_ROM_binding_qualified':True,
                'all_motion_frames_ROM_qualified':False,'k_fit_used':False,'A_qualified':False,'global_A_qualified':False,**DENIALS}
            issues=optical_certificate_issues(binding,cert)
            if issues:raise ValueError((aid,issues))
            cert_ref=write_new(folder/'certificate.json',cert)
        gate=write_new(folder/'gate.json',{'actor_id':aid,'object':binding,'evaluation':evaluation,'certificate':cert_ref,
            'passed':passed,'issues':issues if passed else failures,'global_A_qualified':False,'A_qualified':False,**DENIALS})
        results.append({'actor_id':aid,'status':'PASS' if passed else 'FAIL','evaluation':evaluation,'gate':gate,
            'certificate':cert_ref,'passed':passed,'numerical':numerical,'disclosure_count':len(triggers)})
        print(json.dumps({'actor':aid,'status':results[-1]['status'],'failures':failures,'disclosures':len(triggers)}),flush=True)
    for ref in identities:verify_asset(ref)
    return write_new(output/'index.json',{'schema':'andy-optical-scoped-certificates-v1','registration':registration,
        'acceptance_contract':contract_ref,'source_disposition':disposition_ref,'actors':results,
        'original_actors':13,'original_motions':195,'excluded_actors':3,'retained_actors':10,'quarantined_motions':1,
        'retained_motions':149,'passed_actors':sum(r['passed'] for r in results),'failed_retained_actors':sum(r['status']=='FAIL' for r in results),
        'elapsed_s':time.monotonic()-started,'IK_rerun':False,'model_recalibrated':False,'global_A_qualified':False,'A_qualified':False,**DENIALS})
