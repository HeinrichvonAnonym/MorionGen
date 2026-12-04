"""Cross-source boundary and behavioral regression; outputs stay in test_runs."""
import ast
import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.articulated import FixedSkeleton
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment.core import fixed_tree_solver as solver
from motiogen.evalkit.alignment.core import certification as cert
from motiogen.evalkit.alignment.core._io import asset, read, write_new

ROOT=Path(__file__).resolve().parents[2]
ALIGN=ROOT/'utils/motiogen/evalkit/alignment'
CFG=ROOT/'config/evalkit_osim_alignment_v1'


def test_catalog_covers_every_module_config_once_and_marks_generations():
    c=json.loads((CFG/'active_architecture_v1.json').read_text())
    listed=[e['path'] for e in c['entries']]
    actual={str(p.relative_to(ROOT)) for d in (ALIGN,CFG) for p in d.rglob('*') if p.suffix in ('.py','.html','.json')}
    assert set(listed)==actual and len(listed)==len(set(listed))
    by={Path(e['path']).stem:e for e in c['entries']}
    for names in c['frozen_generations'].values():
        assert all(by[n]['class']=='frozen_historical' and not by[n]['new_import_allowed'] for n in names)
    assert by['dashboard_v1']['role']=='frozen_legacy'
    assert c['dashboard']['only_active_cli']=='python/scripts/osim_alignment_dashboard_closure.py'


def test_core_import_graph_has_no_historical_or_source_adapter_dependency():
    entries=json.loads((CFG/'active_architecture_v1.json').read_text())['entries']
    classes={e['path']:e['class'] for e in entries}
    pending=list(ALIGN.joinpath('core').glob('*.py')); seen=set()
    while pending:
        p=pending.pop()
        if p in seen:continue
        seen.add(p)
        assert classes[str(p.relative_to(ROOT))]=='active_core'
        mod='motiogen.evalkit.alignment.'+'.'.join(p.relative_to(ALIGN).with_suffix('').parts)
        package=mod.rsplit('.',1)[0]
        for n in ast.walk(ast.parse(p.read_text())):
            names=[]
            if isinstance(n,ast.ImportFrom):
                name=importlib.util.resolve_name('.'*n.level+(n.module or ''),package) if n.level else n.module
                names=[name] if n.module else [name+'.'+a.name for a in n.names]
            elif isinstance(n,ast.Import):names=[a.name for a in n.names]
            for name in names:
                if name and name.startswith('motiogen.evalkit.alignment.'):
                    path=ALIGN.joinpath(*name.removeprefix('motiogen.evalkit.alignment.').split('.')).with_suffix('.py')
                    if path.exists():pending.append(path)
    assert ALIGN/'fixed_tree_ik_review.py' in seen
    assert ALIGN/'optical_long_anomalies.py' in seen


def test_source_adapters_do_not_import_historical_pipelines():
    entries=json.loads((CFG/'active_architecture_v1.json').read_text())['entries']
    classes={Path(e['path']).stem:e['class'] for e in entries if e['path'].endswith('.py')}
    for e in entries:
        if e['class']!='source_adapter' or not e['path'].endswith('.py'):continue
        for n in ast.walk(ast.parse(ROOT.joinpath(e['path']).read_text())):
            if isinstance(n,ast.ImportFrom) and n.level==1 and n.module:
                assert classes.get(n.module)!='frozen_historical',(e['path'],n.module)


def skeleton():
    return FixedSkeleton(('root_node','branch_node'),(-1,0),np.array([[0,0,0],[0,.4,0]]),('ZXY','XYZ'))


@pytest.mark.parametrize('offset_frame',['parent','child'])
def test_compiler_native_roundtrip_zero_couplers_arbitrary_tree(tmp_path,offset_frame):
    sk=skeleton()
    receipt=compiler.compile_model(sk,tmp_path/'tree.osim',actor_id='synthetic/kinematic',
        geometry_evidence={'status':'passed','reference_origin':'known_state'},world_up='Y',offset_frame=offset_frame)
    q=np.random.default_rng(19).uniform(-.6,.6,(8,2,3));r=np.arange(24).reshape(8,3)*.01
    result=compiler.check_native_fk(receipt,q,r)
    assert result['status']=='passed' and result['frames']==8
    assert result['native_FK_position_max_m']<1e-10 and compiler.audit_model(receipt)['couplers']==0
    with pytest.raises(FileExistsError):
        compiler.compile_model(sk,tmp_path/'tree.osim',actor_id='synthetic/kinematic',
            geometry_evidence={'status':'passed'},world_up='Y')


def synthetic(motion='motion',role='validation',n=24):
    sk=skeleton();owners=np.array([0,0,0,1,1,1]);sites=np.array([[.1,0,0],[0,.1,0],[0,0,.1],[.1,0,0],[0,.1,0],[0,0,.1]])
    names=tuple('point_'+str(i) for i in range(6));t=np.arange(n)*.01
    q=np.broadcast_to(np.eye(3),(n,2,3,3)).copy();q[:,1]=Rotation.from_rotvec(np.c_[t,t*.2,t*.1]).as_matrix()
    ik=solver.ReviewedFixedTreeIK(sk,owners,sites);p=ik.evaluate(q,np.c_[t*.1,t*0,t*0])
    raw=pre.RawMotion('synthetic',motion,role,names,p,t,np.zeros((n,6),np.uint8))
    return sk,owners,sites,raw


def screening(tmp_path,raw):
    _,_,_,a=synthetic('cal1','calibration');_,_,_,b=synthetic('cal2','calibration')
    group={'segment':{'markers':list(raw.names[:3]),'interpretation':'explicit surface group'}}
    return pre.scan_dataset([a,b,raw],expected=[(r.actor,r.motion,r.role) for r in (a,b,raw)],
        groups=group,bilateral={'surface_laterality':[(raw.names[0],raw.names[1]),(raw.names[3],raw.names[4])]},output=tmp_path/'screen.json')


def test_prescreen_denominator_digest_and_no_automatic_disposition(tmp_path):
    *_,raw=synthetic();ref=screening(tmp_path,raw);d=read(ref)
    assert d['complete'] and not d['automatic_disposition'] and not d['optimizer_called']
    pre.require_prescreen(ref,raw)
    changed=pre.RawMotion(raw.actor,raw.motion,raw.role,raw.names,raw.points+.01,raw.times,raw.reasons)
    with pytest.raises(ValueError,match='Unscreened'):pre.require_prescreen(ref,changed)
    with pytest.raises(ValueError,match='complete preregistered'):
        pre.scan_dataset([raw],expected=[('synthetic','different','validation')],groups={},bilateral={},output=tmp_path/'bad.json')


def test_prescreen_preserves_exposure_role_instead_of_relabelling(tmp_path):
    *_,r=synthetic()
    raw=pre.RawMotion(r.actor,r.motion,'development_validation',r.names,r.points,r.times,r.reasons)
    ref=screening(tmp_path,raw)
    assert read(ref)['records'][-1]['role']=='development_validation'


def test_solver_matches_reviewed_policy_with_generic_names_and_prescreen(tmp_path):
    sk,owners,sites,raw=synthetic();ref=screening(tmp_path,raw)
    frames=np.full((len(raw.times),2,3,3),np.nan);frames[0]=np.eye(3)
    result=solver.solve(sk,raw.names,owners,sites,raw,ref,analytic_world_rotations=frames)
    ik=solver.ReviewedFixedTreeIK(sk,owners,sites)
    q,r,seed=solver.causal_analytic_initial(ik,frames,raw.points,raw.times,.1)
    direct=solver.solve_review(ik,raw.points,q,r,raw.times,solver.DEFAULT_IK,final_gradient_check=True,
        causal_history=True,history_max_age_s=.1,block_frames=8,baseline_failures=np.zeros(len(q),bool),log_error_m=.029653552787807513)
    for key,v in zip(('local_rotations','root_translation_m','predictions_m','solver_status','solver_iterations'),direct[:5]):
        np.testing.assert_array_equal(result[key],v)
    assert result['settings']['max_iterations']==120 and result['repaired_samples_used']==0
    np.testing.assert_array_equal(result['initial_analytic_source'],seed)
    assert np.all(seed[raw.times>.1]==-1)
    h=result['initial_history_source'];ids=np.flatnonzero(h>=0)
    assert np.all(h[ids]<ids) and np.all(raw.times[ids]-raw.times[h[ids]]<=.1)


def test_solver_missing_runs_and_future_frames_never_seed_past(tmp_path):
    sk,owners,sites,r=synthetic();reasons=r.reasons.copy();reasons[8:11]=1
    raw=pre.RawMotion(r.actor,r.motion,r.role,r.names,r.points,r.times,reasons)
    ref=screening(tmp_path,raw);frames=np.full((len(r.times),2,3,3),np.nan);frames[-1]=Rotation.from_euler('X',1.).as_matrix()
    out=solver.solve(sk,raw.names,owners,sites,raw,ref,analytic_world_rotations=frames)
    assert np.all(out['solver_status'][8:11]==-1) and np.isnan(out['marker_residual_m'][8:11]).all()
    assert np.all(out['initial_analytic_source'][:-1]==-1)
    assert out['initial_history_source'][11]==-1
    with pytest.raises(ValueError,match='parent-fixed'):
        solver.solve(sk,raw.names,owners,sites,raw,ref,offset_frame='child')


def test_empty_prescreen_cannot_enable_IK(tmp_path):
    *_,r=synthetic()
    with pytest.raises(ValueError,match='empty screening'):
        pre.scan_dataset([r],expected=[(r.actor,r.motion,r.role)],groups={},bilateral={},output=tmp_path/'empty.json')


def test_mask_api_cannot_override_repair_cap():
    *_,raw=synthetic()
    with pytest.raises(ValueError,match='100 ms'):
        pre.mask_motion(raw,{'long':{'config':{'maximum_repair_endpoint_interval_s':.2}}})


def test_quality_long_episode_and_short_repair_original_only():
    _,_,_,base=synthetic(n=100)
    groups={'g':list(base.names[:3])};long_cfg=dict(relative_change_guard=.25,mad_multiplier=8.,context_s=1.,maximum_repair_endpoint_interval_s=.1)
    cal=[pre.RawMotion(base.actor,'cal'+str(i),'calibration',base.names,base.points,base.times,base.reasons) for i in (1,2)]
    detectors=pre.freeze_detectors(cal,groups,long_cfg)
    p=base.points.copy();p[30:55,0]+=[.4,.1,0];p[70:73,1]=np.nan
    reasons=base.reasons.copy();reasons[70:73,1]=1
    raw=pre.RawMotion(base.actor,base.motion,base.role,base.names,p,base.times,reasons)
    masked,details=pre.mask_motion(raw,detectors)
    assert details['added'][30:55,0].all() and not details['repair']['imputed'][30:55,0].any()
    assert np.isnan(masked.original_only()[30:55,0]).all()
    with pytest.raises(ValueError,match='protection'):pre.continuity_positions(masked)
    repaired=pre.continuity_positions(masked,long_protected=details['long_protected'])
    assert repaired['imputed'][70:73,1].all() and not repaired['imputed'][30:55,0].any()
    np.testing.assert_array_equal(masked.original_only()[masked.reasons==0],raw.points[masked.reasons==0])
    assert np.isnan(masked.original_only()[70:73,1]).all()


def test_frame_repair_is_SE3_bounded_and_never_extrapolates():
    t=np.arange(18)*.01
    frames=np.broadcast_to(np.eye(4),(18,4,4)).copy()
    frames[:, :3,:3]=Rotation.from_rotvec(np.c_[t*0,t*0,t]).as_matrix()
    frames[:,2,3]=t*.2
    reliable=np.ones(18,bool);reliable[[0,2,3,6,7,8,9,10,11,12,13,14,15,16,17]]=False
    masked=frames.copy();masked[~reliable]=np.nan
    repaired=pre.continuity_frames(masked,t,reliable)
    assert repaired['imputed'][2:4].all() and not repaired['imputed'][0] and not repaired['imputed'][6:].any()
    np.testing.assert_allclose(repaired['frames'][2:4],frames[2:4],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(repaired['frames'][reliable],frames[reliable])


def test_shared_gate_boundaries_and_disclosure_are_strict_not_max_veto():
    c=read(asset(CFG/'optical_public_binding_acceptance_v1.json'))
    s={name:{'motions':1,'frames':10,'fit_errors_m':{'n':40,'p50':.006,'rms':.01,'p95':.02,'p99':.04,'max':1.},
        'converged_fraction':.995,'regions_m':{'surface':{'p95':.03}},'repaired_samples_used':0} for name in c['optical_IK']['required_scopes']}
    assert cert.acceptance(s,c)==[] and cert.disclosure_triggers(s,c)==[]
    s['retained_all']['fit_errors_m']['p95']=np.nextafter(.02,1)
    s['retained_noncalibration']['regions_m']['surface']['p95']=np.nextafter(.03,1)
    assert cert.acceptance(s,c)==['retained_all:p95']
    assert [r['id'] for r in cert.disclosure_triggers(s,c)]==['retained_noncalibration:surface:P95']
    s['retained_all']['repaired_samples_used']=1
    assert 'retained_all:repaired_points' in cert.acceptance(s,c)


def assert_catalog_preserved(previous, current):
    """Compare entries by identity; divergent branches cannot share list prefixes."""
    if isinstance(previous, dict):
        assert isinstance(current, dict)
        for key, value in previous.items():
            assert key in current
            assert_catalog_preserved(value, current[key])
    elif isinstance(previous, list):
        assert isinstance(current, list)
        assert all(value in current for value in previous)
    else:
        assert previous == current


def test_merged_catalog_is_exact_lossless_union_of_both_reviewed_heads():
    import subprocess
    import copy
    path = 'config/evalkit_osim_alignment_v1/active_architecture_v1.json'
    parents = [json.loads(subprocess.check_output(['git', 'show', rev+':'+path], cwd=ROOT))
               for rev in ('caa0b526', 'a5364669')]
    def union(left, right):
        if left == right:
            return left
        if isinstance(left, dict) and isinstance(right, dict):
            result = copy.deepcopy(left)
            for key, value in right.items():
                result[key] = union(result[key], value) if key in result else value
            return result
        if isinstance(left, list) and isinstance(right, list):
            return left + [value for value in right if value not in left]
        raise AssertionError('Conflicting frozen catalog value')
    current = json.loads((ROOT/path).read_text())
    merged = json.loads(subprocess.check_output(['git','show','a0a8aba9:'+path],cwd=ROOT))
    assert merged == union(*parents)
    assert_catalog_preserved(merged,current)
    for previous in parents:
        assert_catalog_preserved(previous, current)
    paths = [entry['path'] for entry in current['entries']]
    assert len(paths) == len(set(paths))
    assert len(merged['entries']) == 393
    added = set(paths)-{e['path'] for e in merged['entries']}
    assert added and all('/s7_' in p or '/s8_core1_' in p or '/s8_core2a_' in p or '/s8_core2b_' in p or '/s9_' in p or '/kx1_' in p or '/kx2_' in p or '/kx2a_' in p or '/kx2b_' in p or '/dashboard_closure_v2.' in p or p.endswith(('/k2_fixed_actor.py','/k2_entry.py','/k2_position_initialization.py','/han_kxdev_access.py','/han_actor_projection.py','/han_fixed_actor.py','/han_projection_source.py','/s8_prep_han_protocol_v1.json','/s8_prep_han_stress_panel_v1.json','/han_kxdev_k_actor_registry_v1.json','/han_degradation_v1.py','/han17_auxiliary_nodes_v1.json','/s8_prep_part2_han_k2_stress_v1.json')) for p in added)
