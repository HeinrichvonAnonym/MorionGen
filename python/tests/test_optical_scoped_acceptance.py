"""User-approved optical gates: both scopes, no hidden tail exclusions."""
import copy
import json
from pathlib import Path
import pytest
from motiogen.evalkit.alignment.scoped_optical_certificates import acceptance,disclosure_triggers
from motiogen.evalkit.alignment.scoped_optical_certificates import optical_certificate_issues
from motiogen.evalkit.alignment.optical_pipeline import read

ROOT=Path(__file__).resolve().parents[2]
CONTRACT=json.loads((ROOT/'config/evalkit_osim_alignment_v1/optical_public_binding_acceptance_v1.json').read_text())


def scopes():
    s={'motions':13,'frames':1000,'fit_errors_m':{'n':42000,'p50':.006,'rms':.010,'p95':.020,'p99':.040},
       'converged_fraction':.995,'regions_m':{'Head':{'p95':.030}}}
    return {k:copy.deepcopy(s) for k in CONTRACT['optical_IK']['required_scopes']}


def test_exact_boundaries_pass_and_disclosure_is_strict():
    s=scopes();assert acceptance(s,CONTRACT)==[];assert disclosure_triggers(s,CONTRACT)==[]
    s['retained_all']['regions_m']['Head']['p95']=.030000001
    s['retained_noncalibration']['fit_errors_m']['p99']=.040000001
    assert acceptance(s,CONTRACT)==[]
    assert {r['id'] for r in disclosure_triggers(s,CONTRACT)}=={'retained_all:Head:P95','retained_noncalibration:whole:P99'}


@pytest.mark.parametrize('scope',CONTRACT['optical_IK']['required_scopes'])
@pytest.mark.parametrize('metric,value',[('p50',.00601),('rms',.01001),('p95',.02001)])
def test_either_scope_failure_cannot_be_averaged_away(scope,metric,value):
    s=scopes();s[scope]['fit_errors_m'][metric]=value
    assert acceptance(s,CONTRACT)==[scope+':'+metric]


def test_no_observations_and_nonfinite_metrics_fail_closed():
    s=scopes();s['retained_all']['fit_errors_m']['n']=0
    s['retained_noncalibration']['fit_errors_m']['rms']=float('nan')
    assert acceptance(s,CONTRACT)==['retained_all:missing_denominator','retained_noncalibration:rms']


def test_failed_or_missing_frames_stay_in_convergence_denominator():
    s=scopes();s['retained_noncalibration']['converged_fraction']=994/1000
    assert acceptance(s,CONTRACT)==['retained_noncalibration:convergence']


def test_disposition_preserves_roster_and_only_authorized_quarantine():
    d=json.loads((ROOT/'config/evalkit_osim_alignment_v1/andy_optical_disposition_v1.json').read_text())
    assert d['original_actors']==13 and d['original_motions']==195
    assert {r['actor_id'] for r in d['actors'] if r['excluded_actor']}=={'andy/909','andy/2193','andy/8524'}
    assert sum(len(r['retained_motions']) for r in d['actors'])==149
    a=next(r for r in d['actors'] if r['actor_id']=='andy/5319')
    assert a['quarantined_motions']==['S2T2'] and set(a['calibration_motions'])=={'S2T1','S4T1'}
    assert len(a['retained_motions'])==14 and not set(a['calibration_motions'])&set(a['quarantined_motions'])
    b=next(r for r in d['actors'] if r['actor_id']=='andy/5124')
    assert not b['excluded_actor'] and len(b['retained_motions'])==15


INDEX=ROOT/'develop_logs/test_runs/20261127_andy_optical_certificates/index.json'


@pytest.mark.skipif(not INDEX.exists(),reason='Frozen evaluation has not run yet')
def test_real_certificates_and_failed_actor_remain_distinct():
    index=json.loads(INDEX.read_text())
    assert len(index['actors'])==13
    for row in index['actors']:
        e=read(row['evaluation'])
        if row['passed']:
            c=read(row['certificate']);assert optical_certificate_issues(c['binding'],c)==[]
            assert acceptance(e['scopes'],CONTRACT)==[]
        else:
            assert row['certificate'] is None
    failed=next(r for r in index['actors'] if r['actor_id']=='andy/5124')
    assert failed['status']=='FAIL' and not read(failed['gate'])['passed']
    e=read(failed['evaluation'])
    assert set(e['failures'])=={'retained_all:rms','retained_all:p95','retained_noncalibration:rms','retained_noncalibration:p95'}
    assert e['scopes']['retained_all']['motions']==15
    assert not (INDEX.parent/'andy_5124/certificate.json').exists()


@pytest.mark.skipif(not INDEX.exists(),reason='Frozen evaluation has not run yet')
@pytest.mark.parametrize('mutation,expected',[
    ('disclosure','disclosures_changed_or_missing'),('force','unauthorized_scope:force_eligible'),
    ('scope','retained_scope_changed'),('check','mandatory_check_set_changed')])
def test_real_certificate_tampering_fails_closed(mutation,expected):
    index=json.loads(INDEX.read_text());row=next(r for r in index['actors'] if r['actor_id']=='andy/5319')
    c=read(row['certificate']);binding=copy.deepcopy(c['binding'])
    if mutation=='disclosure':c.pop('disclosures')
    elif mutation=='force':c['force_eligible']=True
    elif mutation=='scope':c['retained_motions'].append('S2T2')
    else:c['checks'].pop('approved_ROM_asset_and_observability')
    assert expected in optical_certificate_issues(binding,c)
