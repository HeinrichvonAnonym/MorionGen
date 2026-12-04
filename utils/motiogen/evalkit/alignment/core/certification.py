"""Shared feature validation, exact pooled gates and scoped certificate writer.

The numerical primitives and certificate validator are reused unchanged.
Small pure statistics/gates are isolated from the frozen orchestration modules:
optical_full_roster.distribution, scoped_optical_certificates.acceptance /
disclosure_triggers and scoped_bvh_certificates.source_evidence_ok. Provenance
and bit-for-bit fixture comparisons are recorded in the architecture catalog.
Source adapters supply semantic feature maps, observability and raw evidence.
"""
import numpy as np
from ..articulated import FixedSkeleton
from ..fixed_feature_validation import validate, prescribed_states
from ..fixed_skeleton_features import evaluate, rom_report
from ..certificates import certificate_issues
from ._io import read, write_new, verify_asset, DENIALS


def validate_a_certificate(ref):
    """Read the exact old A identity without promoting any of its grants."""
    cert = read(ref)
    issues = certificate_issues(cert['binding'], cert)
    contract = read(cert['binding']['acceptance_contract'])
    for flag in contract['required_false_flags']:
        if cert.get(flag) is not False:
            issues.append('unauthorized_scope:' + flag)
    if 'evaluation' in cert:
        verify_asset(cert['evaluation'])
    for claim_ref in cert['checks'].values():
        evidence = read(claim_ref['asset'])
        # The frozen v1 producers put probes, ROM and attribution beside the
        # claim table, rather than inside each claim's supporting_assets.
        for value in evidence.values():
            if isinstance(value, dict) and {'path', 'sha256'} <= value.keys():
                verify_asset(value)
        claim = evidence['qualification_claims'][claim_ref['claim_id']]
        for support in claim.get('supporting_assets', []):
            verify_asset(support)
    if issues:
        raise ValueError(issues)
    return cert


def issue_representation(output, binding, evaluation):
    """A separate scoped representation certificate, never an actor A grant."""
    contract = read(binding['acceptance_contract'])
    for key in contract['required_binding_assets']:
        verify_asset(binding[key])
    checks = evaluation['checks']
    if set(checks) != set(contract['checks']) or any(type(v) is not bool for v in checks.values()):
        raise ValueError('Exact representation check set and boolean results required')
    _representation_evidence(contract, evaluation)
    if not evaluation['evidence']:
        raise ValueError('Representation evidence must not be empty')
    for ref in evaluation['evidence']:
        verify_asset(ref)
    for flag in contract['required_false_flags']:
        if evaluation.get(flag) is not False:
            raise ValueError('Unauthorized representation scope: ' + flag)
    obs = read(binding['observability'])
    if not obs['bodies'] or not obs['features'] or obs['missing_is_zero'] is not False:
        raise ValueError('Explicit observation masks required')
    failures = [k for k, passed in checks.items() if not passed]
    ev = write_new(output/'evaluation.json', dict(evaluation, binding=binding,
                   status='FAIL' if failures else 'PASS', failures=failures))
    certificate = None
    if not failures:
        certificate = write_new(output/'certificate.json', {
            'schema': 'baseline-scoped-binding-v1', 'status': 'passed',
            'method': binding['method'], 'binding': binding, 'evaluation': ev,
            'scope': obs['scope'], 'grants': obs['grants'],
            'disclosures': evaluation['disclosures'],
            'kinematic_representation_qualified': True,
            'ROM_binding_scope': obs['ROM_binding_scope'],
            'full_SE3_qualified': False, 'all_motion_frames_ROM_qualified': False,
            'natural_actor_compatibility_qualified': False,
            'dynamics_model_derived': False, **DENIALS})
    return {'method': binding['method'], 'passed': not failures,
            'evaluation': ev, 'certificate': certificate}


def _representation_evidence(contract, evaluation):
    per_check = evaluation.get('check_evidence', {})
    if set(per_check) != set(contract['checks']) or any(not refs for refs in per_check.values()):
        raise ValueError('Each mandatory representation check requires explicit evidence')
    for refs in per_check.values():
        for ref in refs:
            verify_asset(ref)


def validate_representation_certificate(ref):
    c = read(ref)
    b = c['binding']; contract = read(b['acceptance_contract'])
    for key in contract['required_binding_assets']:
        verify_asset(b[key])
    e = read(c['evaluation']); o = read(b['observability'])
    _representation_evidence(contract, e)
    if (c['schema'] != 'baseline-scoped-binding-v1' or c['status'] != 'passed'
            or e['status'] != 'PASS' or e['binding'] != b or c['method'] != b['method']
            or set(e['checks']) != set(contract['checks'])
            or not all(v is True for v in e['checks'].values()) or e['failures']
            or c['scope'] != o['scope'] or c['grants'] != o['grants']
            or c['ROM_binding_scope'] != o['ROM_binding_scope']
            or c['disclosures'] != e['disclosures'] or not e['evidence']
            or b['method'] not in contract['methods']):
        raise ValueError('Representation binding, scope or evidence changed')
    for flag in contract['required_false_flags']:
        if c.get(flag) is not False or e.get(flag) is not False:
            raise ValueError('Unauthorized representation scope: ' + flag)
    for evidence in e['evidence']:
        verify_asset(evidence)
    return c


def distribution(values):
    v=np.asarray(values).ravel();v=v[np.isfinite(v)]
    if not len(v):return {'n':0,**{k:None for k in ('rms','p50','p90','p95','p99','max')}}
    return {'n':len(v),'rms':float(np.sqrt(np.mean(v*v))),
        **dict(zip(('p50','p90','p95','p99'),map(float,np.percentile(v,[50,90,95,99])))),'max':float(v.max())}


def optical_scopes(records, marker_names, body_names, owners):
    """Pool original reliable residuals; calibration and failed frames stay in.

    Records are the shared frozen trajectory ledger, NOT per-motion quantiles.
    Their observed denominator is checked before any statistics are returned.
    Source adapters must provide original-only marker_residual_m in this schema.
    """
    owners=np.asarray(owners); errors=[];statuses=[]
    if owners.shape!=(len(marker_names),) or np.any((owners<0)|(owners>=len(body_names))):
        raise ValueError('Marker ownership does not cover the declared body list')
    for r in records:
        verify_asset(r['states'])
        with np.load(r['states']['path']) as z:
            if z['marker_names'].tolist()!=list(marker_names):raise ValueError('Marker ordering changed')
            e=z['marker_residual_m'];s=z['solver_status']
        count=r['original_reliable_points']
        if (len(s)!=r['frames'] or e.shape!=(len(s),len(marker_names)) or np.isfinite(e).sum()!=count
                or r['repaired_samples_used']!=0 or int((s>0).sum())!=r['converged_frames']):
            raise ValueError('Original point or all-frame denominator changed')
        errors.append(e);statuses.append(s)
    result={}
    for label,noncal in [('retained_all',False),('retained_noncalibration',True)]:
        ids=[i for i,r in enumerate(records) if not noncal or r['role']!='calibration']
        rows=[records[i] for i in ids]
        E=np.concatenate([errors[i] for i in ids]) if ids else np.empty((0,len(marker_names)))
        S=np.concatenate([statuses[i] for i in ids]) if ids else np.empty(0)
        result[label]={'motions':len(rows),'motion_names':[r['motion'] for r in rows],
            'frames':len(S),'converged_frames':int((S>0).sum()),
            'converged_fraction':float(np.mean(S>0)) if len(S) else None,
            'fit_errors_m':distribution(E),'numerical_budget_failure_frames':int((S==0).sum()),
            'no_observation_frames':int((S<0).sum()),
            'counts':{k:sum(r['counts'][k] for r in rows) for k in rows[0].get('counts',{})} if rows else {},
            'regions_m':{b:distribution(E[:,owners==i]) for i,b in enumerate(body_names)},
            'repaired_samples_used':0}
    return result


def acceptance(scopes, contract):
    failures=[]; p=contract['optical_IK']
    for name in p['required_scopes']:
        s=scopes.get(name)
        if not s or not s['motions'] or not s['frames'] or not s['fit_errors_m']['n']:
            failures.append(name+':missing_denominator'); continue
        for key, limit in [('p50','P50_max_m'),('rms','RMS_max_m'),('p95','P95_max_m')]:
            v=s['fit_errors_m'].get(key)
            if v is None or not np.isfinite(v) or v>p[limit]:failures.append(name+':'+key)
        rate=s.get('converged_fraction')
        if rate is None or not np.isfinite(rate) or rate<p['convergence_min']:failures.append(name+':convergence')
        if s.get('repaired_samples_used')!=0:failures.append(name+':repaired_points')
    return failures


def disclosure_triggers(scopes, contract):
    p=contract['disclosure_triggers']; result=[]
    for scope in p['scopes']:
        s=scopes[scope]
        if s['fit_errors_m']['p99'] is not None and s['fit_errors_m']['p99']>p['P99_strictly_greater_m']:
            result.append({'id':scope+':whole:P99','scope':scope,'region':'whole','metric':'p99',
                'value_m':s['fit_errors_m']['p99'],'trigger_m':p['P99_strictly_greater_m']})
        for body,v in s['regions_m'].items():
            if v['p95'] is not None and v['p95']>p['region_P95_strictly_greater_m']:
                result.append({'id':scope+':'+body+':P95','scope':scope,'region':body,'metric':'p95',
                    'value_m':v['p95'],'trigger_m':p['region_P95_strictly_greater_m']})
    return result


def validate_binding(binding):
    """Fresh known states/perturbations on the supplied tree and semantic map."""
    contract=read(binding['acceptance_contract'])
    for key in contract['required_binding_assets']:verify_asset(binding[key])
    receipt=read(binding['actor_receipt']); mapping=read(binding['public_features'])
    if receipt['model']!=binding['model'] or mapping['model']!=binding['model']:
        raise ValueError('Model, receipt and feature map identities differ')
    sk=FixedSkeleton.from_dict(receipt['geometry']); probes=validate(sk,mapping,receipt)
    policy=read(binding['feature_policy'])
    covered=(set(k for k,v in mapping['features'].items() if v['approved_range'])==set(policy['approved_range_bindings'])
        and sorted(k for k,v in mapping['features'].items() if v['approved_range'] is None)==sorted(policy['reported_no_approved_range'])
        and mapping['unobservable']==policy['unobservable'])
    # The approved range asset is content-bound, and report-only features stay so.
    rom=read(binding['ROM_contract'])
    if binding['ROM_sets']!={'path':rom['rom']['npz'],'sha256':rom['rom']['npz_sha256']}:
        raise ValueError('Approved ROM asset differs')
    return probes, covered


def optical_checks(binding, scopes, probes, numerical, *, source_ok, observability_ok, disclosures):
    contract=read(binding['acceptance_contract']); failures=acceptance(scopes,contract)
    d=next(r for r in read(binding['source_disposition'])['actors'] if r['actor_id']==binding['actor_id'])
    scope_ok=(not d['excluded_actor'] and set(scopes['retained_all']['motion_names'])==set(d['retained_motions'])
        and set(scopes['retained_noncalibration']['motion_names'])==set(d['retained_motions'])-set(d['calibration_motions'])
        and not set(d['calibration_motions'])&set(d['quarantined_motions']))
    triggers=disclosure_triggers(scopes,contract); audit=read(disclosures['attribution'])
    disclosure_ok=(triggers==disclosures['threshold_triggers'] and d['mandatory_disclosures']==disclosures['source_findings']
        and {r['id'] for r in audit['triggers']}=={r['id'] for r in triggers}
        and all(r['read_only_attribution_completed'] for r in audit['triggers']))
    checks={'frozen_model_and_source_scope':bool(source_ok and scope_ok),
        'native_FK_all_frames':(np.isfinite(numerical['native_FK_max_m'])
            and numerical['native_FK_max_m']<=contract['native_FK_precision_m']
            and numerical['native_matrix_max']<=contract['native_matrix_precision']
            and numerical['all_frame_native_FK_count']==scopes['retained_all']['frames']),
        'signed_axes_zero_known_states_and_perturbations':(probes['status']=='passed'
            and max(probes['formula_max_error_deg'],probes['world_invariance_max_deg'])<=contract['formula_precision_deg']
            and set(read(binding['public_features'])['features'])<={r['feature'] for r in probes['cases']}),
        'approved_ROM_asset_and_observability':bool(observability_ok),
        'optical_IK_retained_all':not any(f.startswith('retained_all:') for f in failures),
        'optical_IK_retained_noncalibration':not any(f.startswith('retained_noncalibration:') for f in failures),
        'tail_disclosures':bool(disclosure_ok)}
    failures += [k for k,v in checks.items() if not v and not k.startswith('optical_IK')]
    return checks, failures


def bvh_source_ok(row, sk):
    records=row['recordings'];p=row['precision']
    return (row['status']=='passed' and row['source_mapping_fixed'] is True
        and row['independent_reference'] is True and row['k_fit_used'] is False
        and row['optimization_used'] is False and set(row['parts'])==set(sk.names)
        and row['known_states']['status']=='passed'
        and row['known_states']['perturbation_response']['status']=='passed'
        and len(records)>0 and all(r['status']=='passed' and r['fixed_geometry_passed']
            and r['maximum_all_frame_geometry_error_m']<=p['translation_m']
            and r['translation_max_m']<=p['translation_m'] and r['rotation_max_rad']<=p['rotation_rad'] for r in records))


def issue(output, binding, *, checks, failures, evidence_refs, evaluation_fields):
    """Standard evaluation/gate/certificate, never a certificate for a failed object.

    `checks` must come from evidence evaluation, and EVERY contract check must
    carry content-bound evidence. No empty/stub check can confer qualification.
    This writer does not grant global A, K, dynamics, inertia or bone truth.
    """
    contract=read(binding['acceptance_contract'])
    if set(checks)!=set(contract['checks']) or set(evidence_refs)!=set(checks):
        raise ValueError('Exact mandatory check and evidence set required')
    for key in contract['required_binding_assets']:verify_asset(binding[key])
    for refs in evidence_refs.values():
        if not refs:raise ValueError('Each check requires concrete evidence')
        for ref in refs:verify_asset(ref)
    failures=list(dict.fromkeys([*failures, *[k for k,v in checks.items() if not v and k not in failures
        and not (k.startswith('optical_IK') and any(f.startswith(k.removeprefix('optical_IK_')+':') for f in failures))]]))
    passed=not failures and all(checks.values())
    result={**evaluation_fields,'actor_id':binding['actor_id'],'binding':binding,
        'status':'PASS' if passed else 'FAIL','check_statuses':checks,'failures':failures,**DENIALS}
    evaluation=write_new(output/'evaluation.json',result)
    cert_ref=None;issues=failures
    if passed:
        claims={n:{'status':'passed','qualification':'A_check','k_fit_used':False,'independent_reference':True,
            'reference_class':contract['checks'][n]['reference_class'],
            'reference_origin':contract['checks'][n]['reference_origins'][0],'binding':binding,
            'supporting_assets':evidence_refs[n]} for n in checks}
        evidence=write_new(output/'evidence.json',{'qualification_claims':claims,'evaluation':evaluation})
        cert={'schema':'osim-alignment-certificate-v1','binding':binding,'status':'passed',
            'independent_validation':True,'qualification_scope':'complete_A_object','scope':contract['object_scope'],
            'grants':contract['grants'],'checks':{n:{'asset':evidence,'claim_id':n} for n in checks},
            'evaluation':evaluation,'k_fit_used':False,'kinematic_representation_qualified':True,
            'available_ROM_binding_qualified':True,'all_motion_frames_ROM_qualified':False,
            **{k:result[k] for k in ('disclosures','retained_motions','quarantined_motions') if k in result},
            'global_A_qualified':False,**DENIALS}
        issues=certificate_issues(binding,cert)
        for flag in contract['required_false_flags']:
            if cert.get(flag) is not False:issues.append('unauthorized_scope:'+flag)
        if issues:raise ValueError(issues)
        cert_ref=write_new(output/'certificate.json',cert)
    gate=write_new(output/'gate.json',{'actor_id':binding['actor_id'],'object':binding,'evaluation':evaluation,
        'certificate':cert_ref,'passed':passed,'issues':issues,'global_A_qualified':False,**DENIALS})
    return {'evaluation':evaluation,'gate':gate,'certificate':cert_ref,'passed':passed}
