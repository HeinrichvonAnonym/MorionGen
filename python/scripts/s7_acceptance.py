"""Final S7 evidence index: exact route sets, read isolation and unique test counts."""
from pathlib import Path
import json
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.s7_formats import arrays
from motiogen.evalkit.alignment.core.k2_fixed_actor import domain_diagnostic
from s7_preservation_audit import protected_path,successful_reads
ROOT=Path(__file__).resolve().parents[2]


def main():
    cfg=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root'])
    summary=read(asset(out/'summary_reviewed/summary.json'));route_index=read(asset(out/'authoritative_routes.json'))
    records=[read(r) for r in route_index['records']];lookup={(r['arm'],r['route']):r for r in records}
    counts={a:sum(r['arm']==a for r in records) for a in ('A','B','C')}
    assert counts=={'A':144,'B':256,'C':256} and len(lookup)==656
    conversions=read(asset(out/'final_reviewed/conversion_manifest.json'));channel_rows=[]
    for ref in conversions['records']:
        row=read(ref);d=arrays(row['D']);native=arrays(row['native_features']);diagnostic=domain_diagnostic(d)
        assert np.array_equal(native['outside_musculoskeletal_domain'],diagnostic['outside_musculoskeletal_domain'])
        for arm in ('B','C'):
            result=lookup[(arm,row['route'])];fit=read(result['fit']);trajectory=arrays(fit['trajectory'])
            np.testing.assert_array_equal(trajectory['time'],d['time'])
            np.testing.assert_array_equal(trajectory['outside_musculoskeletal_domain'],diagnostic['outside_musculoskeletal_domain'])
            for clock in ('native_clock_readback','evaluation_clock_readback'):
                check=result[clock];assert check['canonical_position_max_m']<=1e-10
                assert check['domain_satisfied_fraction']==1 and not any(check['locked_coordinate_movement'].values())
        channel_rows.append(dict(route=row['route'],native_frames=len(d['time']),outside_frames=int(diagnostic['outside_musculoskeletal_domain'].sum()),
            geometric_knee_max_deg=float(np.nanmax(diagnostic['input_geometric_knee_deg'])),native_angles_clipped=False))
    assert sum(r['native_frames'] for r in channel_rows)*2==summary['native_input_frames']
    # XML test identities, never summing repeated runs as additional passes.
    suites=['joint_regression/pytest_results.xml','architecture_tests.xml','architecture_reviewed_tests.xml','final_targeted_tests.xml']
    tests={}
    for path in suites:
        for case in ET.parse(out/path).iter('testcase'):
            assert case.find('failure') is None and case.find('error') is None
            tests[(case.get('classname'),case.get('name'))]='sealed_not_rerun' if case.find('skipped') is not None else 'passed'
    skipped=[{'module':k[0],'test':k[1]} for k,v in tests.items() if v!='passed'];assert len(skipped)==3
    assert all(any(actor in r['test'] for actor in ('s003','s005','s007')) for r in skipped)
    trace=out/'joint_regression_opens.log';paths=set(successful_reads(trace,out/'joint_regression'))
    forbidden=[str(p) for p in paths if not p.is_relative_to(out) and protected_path(p)]
    assert not forbidden,forbidden
    regression=read(asset(out/'joint_regression/regression_result.json'))
    assert regression['exit_code']==0 and not regression['heldout_denials'] and not regression['sealed_Han_denials']
    preservation=read(asset(out/'preservation_and_access_final.json'));assert not preservation['unexpected_R_or_sealed_payload_reads']
    protected=['plans','config/evalkit_osim_alignment_v1/dashboard_closure_v1.json','utils/motiogen/evalkit/alignment/dashboard_closure.py',
        'dashboard.html','python/tests/test_alignment_dashboard_refresh.cjs','config/evalkit_osim_alignment_v1/k_actor_registry_v3_3.json',
        'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v3_3.json','utils/motiogen/evalkit/k/k4_fitting.py','utils/motiogen/evalkit/k/fitting.py',
        'python/scripts/evalkit_k4_run.py','python/scripts/evalkit_k.py']
    assert not subprocess.check_output(['git','diff','a0a8aba9','--',*protected],cwd=ROOT)
    catalog=read(asset(ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json'))
    prior=json.loads(subprocess.check_output(['git','show','a0a8aba9:config/evalkit_osim_alignment_v1/active_architecture_v1.json'],cwd=ROOT))
    assert all(entry in catalog['entries'] for entry in prior['entries'])
    code=[ROOT/p for p in catalog['s7_entrypoints']]+[ROOT/e['path'] for e in catalog['entries'] if '/s7_' in e['path'] or '/k2_' in e['path']]
    code += [ROOT/'utils/motiogen/evalkit/k/modes.py',ROOT/'utils/motiogen/evalkit/k/actor_prior/fixed_settings.py']
    identity=[asset(p) for p in sorted(set(code))]
    evidence={name:asset(out/path) for name,path in dict(summary='summary_reviewed/summary.json',routes='authoritative_routes.json',
        stage2_gate='stage2_gate_reviewed.json',conversion='final_reviewed/conversion_manifest.json',
        historical_common_cohort='final_reviewed/historical_matched_cohort.json',representation_and_dynamics='final_reviewed/representation_domain_and_dynamics.json',
        unresolved='summary_reviewed/unresolved_ledger.json',per_route='summary_reviewed/route_metrics.json',paired='summary_reviewed/paired_metrics.json',
        supersession='final_reviewed/supersession_ledger.json',preservation='preservation_and_access_final.json',preregistration='preregistration.json',
        node_tests='dashboard_script_tests.log').items()}
    result=dict(schema='s7-final-acceptance-v1',engineering_stage_acceptance={'S7-1':True,'S7-2':True,'S7-3':True},
        scientific_promotion=False,default_mode='legacy_k4',opt_in='k2_0_fixed_actor',routes=counts,
        pytest_unique_passed=sum(v=='passed' for v in tests.values()),sealed_tests_not_rerun=skipped,
        pytest_receipts=[asset(out/p) for p in suites],node_passed=21,node_HTTP_cases_not_run=2,
        regression_successful_open_paths=len(paths),regression_forbidden_actor_payload_reads=forbidden,
        worker_open_traces=len(preservation['fit_process_traces']),worker_R_or_sealed_payload_reads=0,
        selected_prior_hashes_verified=preservation['selected_prior_assets_verified'],all_3350_rehashed=False,
        protected_git_paths_unchanged=protected,original_architecture_entries_retained=len(prior['entries']),current_architecture_entries=len(catalog['entries']),
        current_implementation=identity,evidence=evidence,channel_rows=channel_rows,
        evaluation_status_note='2 means interpolated, never solver-converged; exact native status 0 retained; numerical states/metrics unchanged',
        metadata_correction=dict(interpolated_frames=route_index['interpolated_evaluation_frames'],exact_unresolved_frames=route_index['exact_unresolved_evaluation_frames'],
            numerical_arrays_unchanged=True,prior_metrics_code=asset(out/'runtime_metadata_snapshot/s7_metrics.py')),
        A_qualified=False,k2_0_allowed=False,inertia_verified=False,force_eligible=False,phase_X_started=False)
    write_new(out/'final_acceptance.json',result)
    print(json.dumps({k:result[k] for k in ('routes','pytest_unique_passed','node_passed','regression_forbidden_actor_payload_reads')}))
if __name__=='__main__':main()
