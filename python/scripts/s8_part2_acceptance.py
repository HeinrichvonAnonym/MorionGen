"""Whole-run audit: exact reuse, D-only opens, paired clocks and native domains."""
from pathlib import Path
import json,re,subprocess,xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS,install_seal
from motiogen.evalkit.alignment.s7_formats import arrays,decode,public_mapping,native_public_readout,POSITION_METHODS
from motiogen.evalkit.alignment.core.k2_fixed_actor import domain_diagnostic
from s7_preservation_audit import successful_reads,protected_path
from s8_part2_prepare import ROOT,OUT,PRIOR,CFG


def main():
    install_seal();pre=read(asset(OUT/'preregistration.json'));cfg=read(pre['config']);reg=read(asset(OUT/'registration.json'))
    for ref in pre['preserved_assets']:verify_asset(ref)
    for ref in reg['s7_implementation']:verify_asset(ref)
    gate=read(asset(OUT/'conversion_gate.json'));assert gate['accepted'] and len(gate['records'])==128 and not gate['failures']
    caps=read(asset(OUT/'capabilities.json'));panel=read(caps['panel']);prior=read(asset(PRIOR/'capabilities.json'));oldpanel=read(prior['panel'])
    assert panel['windows']==oldpanel['windows'] and panel['actors']==oldpanel['actors'] and panel['selection']==oldpanel['selection']
    for e in caps['entries']:
        old=read(next(x['capability'] for x in prior['entries'] if (x['actor_id'],x['arm'])==(e['actor_id'],e['arm'])));new=read(e['capability'])
        old['protocol']=new['protocol'];assert old==new
    original_model_paths={Path(a['source_model']['path']).resolve() for a in panel['actors']}
    truth={Path(w[k]['path']).resolve() for w in panel['windows'] for k in ('source','reference_k')}|original_model_paths
    diagnostics={};architecture=[];total_D=0
    for ref in gate['records']:
        row=read(ref);D,meta=decode(row['method'],row['native_inputs']);diagnostic=domain_diagnostic(D);diagnostics[row['route']]=diagnostic;total_D+=len(D['time'])
        # Independent angle-threshold test from the dot product, no K values.
        P=D['frames'][...,:3,3];outside=[]
        for ids in ((9,11,13),(10,12,14)):
            u=P[:,ids[1]]-P[:,ids[0]];v=P[:,ids[2]]-P[:,ids[1]];norm=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
            valid=D['position_valid'][:,ids].all(1)&(norm>1e-24)
            outside.append(valid&(np.sum(u*v,axis=1)<np.cos(np.deg2rad(140))*norm))
        np.testing.assert_array_equal(diagnostic['outside_musculoskeletal_domain'],np.any(outside,axis=0))
        channels=native_public_readout(D,public_mapping(meta,row['method']),row['method']);saved=arrays(row['native_features'])
        for k,v in channels['features'].items():np.testing.assert_allclose(saved[k],v,atol=0,rtol=0,equal_nan=True)
        angle=diagnostic['input_geometric_knee_deg'];maximum=float(np.nanmax(angle));count=int(diagnostic['outside_musculoskeletal_domain'].sum())
        architecture.append(dict(route=row['route'],actor_id=row['actor_id'],method=row['method'],frames=len(D['time']),outside_frames=count,
            input_knee_max_deg=maximum,native_geometry_above_140_retained=int(np.sum(angle>140)),full_rotation_observations=int(D['rotation_valid'].sum()),
            native_public_knee_abs_max_deg=None if row['method'] in POSITION_METHODS else max(float(np.nanmax(abs(channels['features']['knee_'+s]))) for s in ('l','r'))))
    assert total_D==15901
    domain=read(read(caps['protocol'])['model_contract'])['coordinates'];nq=0
    def check_q(z):
        nonlocal nq
        for j,name in enumerate(z['coordinate_names']):
            c=domain[str(name)];q=z['q'][:,j];assert np.isfinite(q).all() and q.min()>=c['range'][0]-1e-10 and q.max()<=c['range'][1]+1e-10
            if c['locked']:np.testing.assert_array_equal(q,np.full(len(q),c['default_value']))
        nq+=len(z['q'])
    plan=read(asset(OUT/'fit_execution_plan.json'));traces=[];fits=0;unresolved=0;future=0
    for g in plan['groups']:
        name=g['actor_id'].replace('/','__')+'_'+g['arm'];jobs=[read(r) for r in g['jobs']];allowed={Path(j['D']['path']).resolve() for j in jobs};outputs={Path(j['output']).resolve()/'trajectory.npz' for j in jobs}
        trace=OUT/'stress_fit_logs'/(name+'.opens.log');opened=set(successful_reads(trace,OUT))
        bad=[str(p) for p in opened if p in truth or protected_path(p) or (p.suffix in ('.npz','.npy','.bvh','.trc','.c3d','.mot','.sto') and p not in allowed|outputs)];assert not bad,bad
        for j in jobs:
            r=read(asset(Path(j['output'])/'result.json'));z=arrays(r['trajectory']);check_q(z)
            assert {Path(p).resolve() for p in r['source_files_read']}==allowed
            assert r['history']['future_reads']==0 and r['history']['maximum_candidates']==1 and r['maximum_iterations']==120 and r['models_updated']==0
            np.testing.assert_array_equal(z['outside_musculoskeletal_domain'],diagnostics[j['route']]['outside_musculoskeletal_domain'])
            np.testing.assert_allclose(z['input_geometric_knee_deg'],diagnostics[j['route']]['input_geometric_knee_deg'],atol=0,rtol=0,equal_nan=True)
            fits+=1;unresolved+=r['unresolved'];future+=r['history']['future_reads']
        traces.append(dict(actor_id=g['actor_id'],arm=g['arm'],trace=asset(trace),D_arrays=len(allowed),R_reads=0,sealed_reads=0))
    assert fits==256
    audit_refs=read(asset(OUT/'summary/final_routes.json'))['records'];maxfk=0.;evaluation_frames=0
    for ref in audit_refs:
        row=read(ref);z=arrays(row['evaluation_trajectory']);check_q(z);evaluation_frames+=len(z['time'])
        for k in ('native_clock_readback','evaluation_clock_readback'):
            a=row[k];assert a['domain_satisfied_fraction']==1 and not any(a['locked_coordinate_movement'].values());maxfk=max(maxfk,a['canonical_position_max_m'],a['native_export_position_max_m'])
    assert maxfk<=1e-10 and len(audit_refs)==256
    tests={};xmls=[]
    for name in ('tests/unit_pre_stress.xml','joint_regression/pytest_results.xml','joint_regression/pytest_results_dashboard.xml'):
        path=OUT/name;xmls.append(asset(path))
        for t in ET.parse(path).iter('testcase'):
            assert t.find('error') is None and t.find('failure') is None
            # Standalone pytest from the repository uses a python.tests.
            # package prefix; the scoped runner uses the same module basename.
            # Count identical nodes once across both invocation styles.
            module=t.get('classname').removeprefix('python.tests.')
            tests[module,t.get('name')]='sealed' if t.find('skipped') is not None else 'passed'
    sealed=[k for k,v in tests.items() if v=='sealed'];assert len(sealed)==3 and all(any(s in k[1] for s in ('s003','s005','s007')) for k in sealed)
    # No payload reads from any sealed actor, and no writes to previous runs.
    alltraces=[OUT/'export_opens.log',OUT/'regression_opens.log',OUT/'dashboard_regression_opens.log',*sorted((OUT/'stress_fit_logs').glob('*.opens.log')),*sorted((OUT/'stress_audit_logs').glob('*.opens.log'))]
    writes=[]
    for trace in alltraces:
        cwd=OUT/'joint_regression' if 'regression' in trace.name else OUT
        for p in successful_reads(trace,cwd):assert p.is_relative_to(OUT) or not protected_path(p),p
        for line in trace.read_text(errors='replace').splitlines():
            if '= -1' in line or not any(k in line for k in ('O_WRONLY','O_RDWR','O_CREAT','O_TRUNC')):continue
            m=re.search(r'\b(?:openat|open)\([^\n]*?"([^"\\]*(?:\\.[^"\\]*)*)",\s*O_',line)
            if not m:continue
            p=Path(bytes(m[1],'utf8').decode('unicode_escape'));p=(p if p.is_absolute() else cwd/p).resolve()
            assert p.is_relative_to(OUT) or str(p) in ('/dev/null','/dev/tty'),p
            writes.append(str(p))
    baseline=cfg['baseline'];changed=subprocess.check_output(['git','diff',baseline,'--name-only'],cwd=ROOT,text=True).splitlines()
    assert set(changed)<={'config/evalkit_osim_alignment_v1/active_architecture_v1.json','python/tests/test_alignment_core.py'},changed
    catalog='config/evalkit_osim_alignment_v1/active_architecture_v1.json';old=json.loads(subprocess.check_output(['git','show',baseline+':'+catalog],cwd=ROOT));new=read(asset(ROOT/catalog));entries={r['path']:r for r in new['entries']}
    assert all(entries[r['path']]==r for r in old['entries'])
    architecture_receipt=dict(records=architecture,D_frames=total_D,outside_frames=sum(x['outside_frames'] for x in architecture),both_arms_flags_identical=True,native_angles_clipped=False,no_truth_used_in_flags=True)
    architecture_path=OUT/'architecture2_audit.json'
    if architecture_path.exists():assert read(asset(architecture_path))==architecture_receipt
    else:write_new(architecture_path,architecture_receipt)
    write_new(OUT/'final_acceptance.json',dict(fit_routes=fits,D_frames=total_D,native_fit_frames=total_D*2,evaluation_frames=evaluation_frames,all_coordinate_frames=nq,
        native_FK_max_m=maxfk,coordinate_domain_violations=0,locked_movement=0,unresolved_frames=unresolved,future_reads=future,
        immutable_assets_verified=len(pre['preserved_assets']),geometry_recalibrations=0,part1_projection_frames_rerun=0,window_changes=0,
        runtime_traces=traces,all_trace_count=len(alltraces),write_paths_audited=len(set(writes)),old_run_writes=0,sealed_payload_reads=0,
        pytest_passed=sum(v=='passed' for v in tests.values()),sealed_tests_not_rerun=sealed,test_xmls=xmls,default_mode='legacy_k4',X_started=False,
        all_3350_rehashed=False,all_global_qualifications=False))
    print('accepted',fits,'fits',nq,'native/evaluation coordinates',maxfk,'m',sum(v=='passed' for v in tests.values()),'pytest')

if __name__=='__main__':main()
