"""Final v2 gates, protected input identities, runtime opens and test union."""
from pathlib import Path
import json
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.core._io import asset,read,write_new,verify_asset
from motiogen.evalkit.alignment.s7_formats import arrays
from motiogen.evalkit.alignment.core.k2_fixed_actor import domain_diagnostic
from s7_preservation_audit import successful_reads,protected_path
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'

def main():
    pref=asset(CFG/'s7_k2_fixed_actor_v2.json');cfg=read(pref);out=Path(cfg['output_root']);old=Path(read(cfg['parent_protocol'])['output_root'])
    assert read(asset(out/'conversion_gate.json'))['accepted'] and read(asset(out/'fit_execution_result.json'))['all_completed']
    summary=read(asset(out/'summary/summary.json'));rows=[read(r) for r in read(asset(out/'summary/final_routes.json'))['records']]
    assert len(rows)==656 and summary['native_input_frames']==67288 and summary['evaluation_frames']==253102
    domain=read(cfg['model_contract'])['coordinates'];counts={};fkmax=0.;fullq=0;changed_node=0;violations=[]
    for r in rows:
        counts[r['arm']]=counts.get(r['arm'],0)+1
        if r['arm']=='A':continue
        fit=read(r['fit']);z=arrays(fit['trajectory']);D=arrays(fit['input']);evaluated=arrays(r['evaluation_trajectory'])
        np.testing.assert_array_equal(z['outside_musculoskeletal_domain'],domain_diagnostic(D)['outside_musculoskeletal_domain'])
        for ledger in (z,evaluated):
            for i,name in enumerate(ledger['coordinate_names']):
                spec=domain[str(name)];q=ledger['q'][:,i];lo,hi=spec['range']
                assert q.min()>=lo-1e-10 and q.max()<=hi+1e-10
                if spec['locked']:assert np.array_equal(q,np.full(len(q),spec['default_value']))
            fullq+=len(ledger['q'])
        for key in ('native_clock_readback','evaluation_clock_readback'):
            assert r[key]['domain_satisfied_fraction']==1 and not any(r[key]['locked_coordinate_movement'].values())
            fkmax=max(fkmax,r[key]['canonical_position_max_m'],r[key]['native_export_position_max_m'])
    assert counts=={'A':144,'B':256,'C':256} and fkmax<=1e-10
    # Only explicitly selected Dev assets. Do not recursively scan or hash held-out files.
    prior=read(asset(old/'preservation_and_access_final.json'));verified=[]
    for ref in prior['prior_assets']:
        assert not protected_path(Path(ref['path']).resolve());verify_asset(ref);verified.append(ref)
    old_caps=read(asset(old/'capabilities_verified.json'))['entries'];caps=read(asset(out/'capabilities.json'))['entries']
    for item in caps:
        current=read(item['capability']);previous=read(next(r['capability'] for r in old_caps if (r['actor_id'],r['arm'])==(item['actor_id'],item['arm'])))
        assert current['freeze']==previous['freeze'] and current['frozen_cache_receipt']==previous['frozen_cache_receipt']
        frozen=read(current['freeze'])
        for key in ('model','mapping','attachment'):verify_asset(frozen[key])
    reads=[];plan=read(asset(out/'fit_execution_plan.json'))
    for group in plan['groups']:
        jobs=[read(r) for r in group['jobs']];allowed={Path(j['D']['path']).resolve() for j in jobs}
        outputs={Path(j['output']).resolve()/'trajectory.npz' for j in jobs};name=group['actor_id'].replace('/','__')+'_'+group['arm']
        trace=out/'fit_logs'/(name+'.opens.log');opened=set(successful_reads(trace,out))
        bad=[str(p) for p in opened if protected_path(p) or (p.suffix in ('.npz','.npy','.c3d','.bvh','.trc','.mot','.sto') and p not in allowed|outputs)]
        assert not bad,bad
        for j in jobs:
            receipt=read(asset(Path(j['output'])/'result.json'));assert {Path(p).resolve() for p in receipt['source_files_read']}==allowed
        reads.append(dict(actor_id=group['actor_id'],arm=group['arm'],trace=asset(trace),D_arrays=len(allowed),unexpected_payload_reads=bad))
    for path in ('regression_opens.log','dependency_regression_opens.log'):
        opened=set(successful_reads(out/path,out/'joint_regression'))
        bad=[str(p) for p in opened if not p.is_relative_to(out) and protected_path(p)]
        assert not bad,bad
    states={};xmls=['joint_regression/pytest_results.xml','joint_regression/pytest_results_dependency.xml','unit_final.xml']
    for path in xmls:
        for case in ET.parse(out/path).iter('testcase'):
            states[case.get('classname'),case.get('name')]='failed' if case.find('failure') is not None or case.find('error') is not None else 'sealed' if case.find('skipped') is not None else 'passed'
    assert 'failed' not in states.values()
    sealed=[dict(module=k[0],test=k[1]) for k,v in states.items() if v=='sealed'];assert len(sealed)==3 and all(any(a in r['test'] for a in ('s003','s005','s007')) for r in sealed)
    for suffix in ('','_dependency'):
        r=read(asset(out/'joint_regression'/('regression'+suffix+'_result.json')))
        assert not r['heldout_denials'] and not r['sealed_Han_denials']
    protected=['plans','config/evalkit_osim_alignment_v1/dashboard_closure_v1.json','utils/motiogen/evalkit/alignment/dashboard_closure.py',
        'utils/motiogen/evalkit/alignment/dashboard.html','python/tests/test_alignment_dashboard_refresh.cjs','config/evalkit_osim_alignment_v1/k_actor_registry_v3_3.json',
        'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v3_3.json','utils/motiogen/evalkit/k/fitting.py','utils/motiogen/evalkit/k/k4_fitting.py']
    assert not subprocess.check_output(['git','diff','0605998f','--',*protected],cwd=ROOT)
    before=json.loads(subprocess.check_output(['git','show','0605998f:config/evalkit_osim_alignment_v1/active_architecture_v1.json'],cwd=ROOT));after=read(asset(CFG/'active_architecture_v1.json'))
    assert all(e in after['entries'] for e in before['entries'])
    write_new(out/'final_acceptance.json',dict(protocol=pref,conversion=asset(out/'conversion_gate.json'),summary=asset(out/'summary/summary.json'),
        comparison=asset(out/'summary/version_comparison.json'),authoritative_routes=asset(out/'summary/final_routes.json'),
        all_routes=counts,new_fits=296,reused_native_trajectories=216,native_FK_max_m=fkmax,all_coordinate_domain_checked_frames=fullq,
        all_coordinate_domain_violations=0,locked_movement=0,models_updated=0,prior_Dev_hashes_verified=len(verified),prior_assets=verified,
        runtime_read_audits=reads,R_or_heldout_payload_reads=0,all_3350_rehashed=False,
        pytest_unique_passed=list(states.values()).count('passed'),sealed_tests_not_rerun=sealed,pytest_xmls=[asset(out/p) for p in xmls],
        regression_isolation_note='Three global-loaded-module checks initially saw frozen display imports from dashboard concurrency collection; unchanged checks passed in a separate process. Initial failures retained.',
        node_script_tests=asset(out/'node_tests.log'),protected_git_paths_unchanged=protected,
        old_architecture_entries_preserved=len(before['entries']),new_architecture_entries=len(after['entries'])-len(before['entries']),
        native_old_alert_audit=asset(out/'v1_wrap_and_native_alert_audit.json'),native_current_alert_audit=asset(out/'v2_wrap_and_native_alert_audit.json'),
        numerical_solver_weights_changed=False,default_mode='legacy_k4',A_qualified=False,k2_0_allowed=False,inertia_verified=False,force_eligible=False))
    print('accepted: tests',list(states.values()).count('passed'),'sealed',len(sealed),'native_FK',fkmax,'fit traces',len(reads))
if __name__=='__main__':main()
