"""Frozen identities, all-frame constraints, actual opens and regression union."""
from pathlib import Path
import subprocess,xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS
from motiogen.evalkit.alignment.core.k2_fixed_actor import domain_diagnostic
from motiogen.evalkit.alignment.s7_formats import arrays
from s7_preservation_audit import successful_reads,protected_path,refs_in
from s8_han_prepare import ROOT,OUT,CFG,BASE

def main():
    reg=read(asset(OUT/'registration.json'));cfg=read(reg['protocol']);protected={}
    for ref in reg['s7_implementation']:verify_asset(ref)
    verify_asset(reg['source_protocol']);verify_asset(reg['protocol']);verify_asset(reg['base_model']);verify_asset(reg['model_contract'])
    for a in reg['actors']:
        assert a['actor_id'] in ACTORS
        for key in ('certificate','model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets','source_validation'):
            ref=a[key];protected[ref['path']]=ref
        for row in a['motions']:
            for ref in [row['record'],row['observability_mask'],read(row['record'])['states']]:protected[ref['path']]=ref
    for ref in protected.values():
        assert not protected_path(Path(ref['path']));verify_asset(ref)
    audits=[];total=motions=unresolved=0;max_fk=0.;allq=0
    domain=read(cfg['model_contract'])['coordinates']
    def coordinates(ledger):
        nonlocal allq
        for i,name in enumerate(ledger['coordinate_names']):
            c=domain[str(name)];q=ledger['q'][:,i]
            assert np.isfinite(q).all() and q.min()>=c['range'][0]-1e-10 and q.max()<=c['range'][1]+1e-10
            if c['locked']:assert np.array_equal(q,np.full(len(q),c['default_value']))
        allq+=len(ledger['q'])
    for a in reg['actors']:
        root=OUT/a['actor_id'].replace('/','__');r=read(asset(root/'audit/result.json'));total+=r['frames'];unresolved+=r['unresolved_count']
        freeze=read(read(asset(root/'selected_freeze.json')))
        assert set(freeze['calibration_motions'])=={m['motion_id'] for m in a['motions'] if m['role']=='calibration'}
        for ref in freeze['immutable_assets']:verify_asset(ref)
        for ref in r['records']:
            row=read(ref);coordinates(arrays(row['states']));n=row['native_audit'];assert n['constraint_satisfaction_fraction']==1 and not any(n['locked_coordinate_movement_rad'].values())
            assert row['history']['future_reads']==0 and row['history']['maximum_candidates']==1
            max_fk=max(max_fk,n['canonical_position_max_m'],n['native_export_position_max_m']);motions+=1
    assert total==936416 and motions==245 and max_fk<=1e-10
    for phase in ('calibration','solve','audit'):
        result=read(asset(OUT/(phase+'_execution.json')));assert result['passed']
        for row in result['records']:
            trace=Path(row['trace']['path']);opened=set(successful_reads(trace,OUT));bad=[str(p) for p in opened if protected_path(p)];assert not bad,bad
            if phase=='calibration':
                actor=next(a for a in reg['actors'] if a['actor_id']==row['actor_id'])
                validation={Path(read(m['record'])['states']['path']).resolve() for m in actor['motions'] if m['role']=='validation'}
                assert not opened&validation
            audits.append(dict(phase=phase,actor_id=row['actor_id'],trace=asset(trace),sealed_reads=0))
    for p in successful_reads(OUT/'export_opens.log',OUT):assert not protected_path(p),p
    gate=read(asset(OUT/'conversion_gate.json'));fitcount=0;runtime=[]
    if not gate['accepted']:
        assert len(gate['records'])==128 and len(gate['native_audits'])==128
        assert not (OUT/'fit_execution_plan.json').exists() and not (OUT/'fits').exists()
    if gate['accepted']:
        plan=read(asset(OUT/'fit_execution_plan.json'));panel=read(asset(OUT/'stress_panel.json'))
        truth={Path(w[k]['path']).resolve() for w in panel['windows'] for k in ('source','reference_k')}
        truth.update(Path(a['source_model']['path']).resolve() for a in panel['actors'])
        for g in plan['groups']:
            jobs=[read(r) for r in g['jobs']];allowed={Path(j['D']['path']).resolve() for j in jobs};outputs={Path(j['output']).resolve()/'trajectory.npz' for j in jobs}
            name=g['actor_id'].replace('/','__')+'_'+g['arm'];trace=OUT/'stress_fit_logs'/(name+'.opens.log');opened=set(successful_reads(trace,OUT))
            bad=[str(p) for p in opened if p in truth or protected_path(p) or (p.suffix in ('.npz','.npy','.c3d','.mot','.sto','.bvh','.trc') and p not in allowed|outputs)]
            assert not bad,bad
            for j in jobs:
                fit=read(asset(Path(j['output'])/'result.json'));assert {Path(p).resolve() for p in fit['source_files_read']}==allowed
                ledger=arrays(fit['trajectory']);D=arrays(j['D']);np.testing.assert_array_equal(ledger['outside_musculoskeletal_domain'],domain_diagnostic(D)['outside_musculoskeletal_domain']);coordinates(ledger)
                fitcount+=1
            runtime.append(dict(actor_id=g['actor_id'],arm=g['arm'],trace=asset(trace),D_arrays=len(allowed),R_reads=0,sealed_reads=0))
        assert fitcount==256
        for ref in read(asset(OUT/'summary/final_routes.json'))['records']:
            row=read(ref);coordinates(arrays(row['evaluation_trajectory']))
            for k in ('native_clock_readback','evaluation_clock_readback'):
                assert row[k]['domain_satisfied_fraction']==1 and not any(row[k]['locked_coordinate_movement'].values());max_fk=max(max_fk,row[k]['canonical_position_max_m'])
    tests={};testrefs=[]
    for filename in ('joint_regression/pytest_results.xml','joint_regression/pytest_results_dashboard.xml','tests/unit_pre_stress.xml','tests/unit_final.xml'):
        p=OUT/filename
        for t in ET.parse(p).iter('testcase'):
            assert t.find('error') is None and t.find('failure') is None
            tests[t.get('classname'),t.get('name')]='sealed' if t.find('skipped') is not None else 'passed'
        testrefs.append(asset(p))
    sealed=[k for k,v in tests.items() if v=='sealed'];assert len(sealed)==3 and all(any(s in k[1] for s in ('s003','s005','s007')) for k in sealed)
    for name in ('regression_opens.log','dashboard_regression_opens.log'):
        for p in successful_reads(OUT/name,OUT/'joint_regression'):
            assert p.is_relative_to(OUT) or not protected_path(p),p
    protected_git=['plans','config/evalkit_osim_alignment_v1/dashboard_closure_v1.json','utils/motiogen/evalkit/alignment/dashboard_closure.py','utils/motiogen/evalkit/alignment/dashboard.html','python/tests/test_alignment_dashboard_refresh.cjs',
        'config/evalkit_osim_alignment_v1/k_actor_registry_v3_3.json','config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v3_3.json','utils/motiogen/evalkit/k/fitting.py','utils/motiogen/evalkit/k/k4_fitting.py']
    assert not subprocess.check_output(['git','diff',BASE,'--',*protected_git],cwd=ROOT)
    import json
    catalog='config/evalkit_osim_alignment_v1/active_architecture_v1.json'
    old=json.loads(subprocess.check_output(['git','show',BASE+':'+catalog],cwd=ROOT))
    new=read(asset(ROOT/catalog));by_path={r['path']:r for r in new['entries']}
    assert all(by_path[r['path']]==r for r in old['entries'])
    write_new(OUT/'final_acceptance.json',dict(native_frames=total,motions=motions,projection_unresolved=unresolved,native_FK_max_m=max_fk,all_coordinates_checked_frames=allq,
        coordinate_domain_violations=0,locked_movement=0,prior_assets_verified=len(protected),prior_assets=list(protected.values()),source_phase_traces=audits,
        stress_conversion_passed=gate['accepted'],stress_fit_routes=fitcount,runtime_traces=runtime,S7_v2_implementation_unchanged=reg['s7_implementation'],
        pytest_passed=sum(v=='passed' for v in tests.values()),sealed_tests_not_rerun=sealed,test_xmls=testrefs,protected_git_paths=protected_git,
        no_X_execution=True,default_mode='legacy_k4',all_3350_rehashed=False,stop_for_review=True))
    print('accepted',total,'native source frames',fitcount,'stress fits',sum(v=='passed' for v in tests.values()),'tests')

if __name__=='__main__':main()
