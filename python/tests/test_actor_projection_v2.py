"""V2 channel, single-candidate, native-frame and seal regressions."""
import ast
import copy
import json
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset
from motiogen.evalkit.alignment.core.actor_projection import Projector,feature_masks
from motiogen.evalkit.alignment.core.actor_projection_v2 import ProjectorV2,calibrate_frames,geometric_channels,boundary_mask
from motiogen.evalkit.alignment.core.handoff_contract import CACHE_FIELDS,cache_key,HandoffRejected
from motiogen.evalkit.alignment.projection_sources_v2 import FrozenPilotSourceV2

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_dev_actor_projection_pilot_v2')
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')


@pytest.fixture(scope='module',params=ACTORS)
def pilot(request):
    actor=request.param;reg=read(asset(OUT/'registration_v2.json'));folder=OUT/actor.replace('/','__')
    source=FrozenPilotSourceV2(asset(OUT/'registration_v2.json'),actor,OUT/'test_source_access.jsonl')
    motion=next(r['motion_id'] for r in source.actor['motions'] if r['role']=='calibration')
    r,_=source.load(motion);n=len(r['time']);indices=np.linspace(0,n-1,3,dtype=int)
    small={k:v[indices] if isinstance(v,np.ndarray) and len(v)==n else v for k,v in r.items()}
    freeze=read(asset(folder/'selected_freeze_v2.json'))
    return source,small,ProjectorV2(freeze,reg),freeze,reg


def test_same_candidate_checkpoint_equals_original_24_step_solver(pilot):
    _,r,p,freeze,reg=pilot;cfg=copy.deepcopy(reg);cfg['solver']['maximum_iterations']=24
    reference=Projector(freeze,cfg);x,T,status,it,pg=reference.solve(r)
    result=p.solve_checkpoints(r)
    assert np.array_equal(result[24]['q'],p.fk.full_coordinates(x))
    assert np.array_equal(result[24]['target_transforms'],T)
    assert np.array_equal(result[24]['solver_status'],status)
    assert np.all(result[120]['objective']<=result[24]['objective']+1e-12)
    assert np.all(result[120]['solver_iterations']<=120)


def test_calibrated_frame_jacobian_matches_finite_difference(pilot):
    _,r,p,_,_=pilot;x=p.initialize(r);e,J=p.residual(x,r,True)
    for j in range(x.shape[1]):
        plus=x.copy();minus=x.copy();plus[:,j]+=1e-6;minus[:,j]-=1e-6
        numeric=(p.residual(plus,r)-p.residual(minus,r))/(2e-6)
        assert np.max(abs(numeric-J[:,:,j]))<2e-8


def test_native_fk_and_coordinate_constraints(pilot):
    _,r,p,_,_=pilot;states=p.solve_checkpoints(r)[120]
    x=states['q'][:,[p.fk.index[n] for n in p.fk.free]]
    q,dp,dr=p.verify_native(x);assert max(dp,dr)<=1e-10
    for side in ('l','r'):assert np.all(q[:,p.fk.index['subtalar_angle_'+side]]==p.domain['coordinates']['subtalar_angle_'+side]['default_value'])


def test_validation_cannot_be_loaded_before_v2_freeze(pilot):
    s,_,_,_,_=pilot;motion=next(r['motion_id'] for r in s.actor['motions'] if r['role']=='validation')
    with pytest.raises(PermissionError,match='validation_before_v2_freeze'):s.load(motion)


def test_geometric_channels_do_not_require_sparse_axial_rotation(pilot):
    _,r,p,_,_=pilot;r=copy.deepcopy(r);r['rotation_valid'][:]=False
    # Feature values are not needed for geometric channels and are re-evaluated
    # for strict signed channels to retain their separate provenance.
    from motiogen.evalkit.alignment.core import certification
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    view=type('Names',(),{'names':CANONICAL_BODIES})()
    values=certification.evaluate(view,r['frames'],p.mapping['public_features'])
    masks=feature_masks(r,p.mapping['public_features'],values)
    observed,g=geometric_channels(r,r['frames'],p.mapping['public_features'])
    assert not masks['knee_l'].any() and not masks['ankle_l'].any()
    assert np.isfinite(g['knee_l_geometric_bend_deg']).any()
    assert np.nanmax(abs(g['knee_l_geometric_bend_deg']))==0
    G=np.eye(4);G[:3,:3]=Rotation.from_rotvec([.2,-.4,.3]).as_matrix();G[:3,3]=[.3,.4,-.2]
    shifted=copy.deepcopy(r);shifted['frames']=G@r['frames']
    changed,_=geometric_channels(shifted,shifted['frames'],p.mapping['public_features'])
    for key in observed:
        assert np.array_equal(np.isfinite(observed[key]),np.isfinite(changed[key]))
        assert np.max(abs(observed[key]-changed[key])[np.isfinite(observed[key])],initial=0)<=1e-8
    missing=copy.deepcopy(r);missing['position_valid'][:]=False
    _,masked=geometric_channels(missing,missing['frames'],p.mapping['public_features'])
    assert all(np.isnan(v).all() for v in masked.values())
    missing=copy.deepcopy(r);missing['foot_line_valid'][:]=False
    _,masked=geometric_channels(missing,missing['frames'],p.mapping['public_features'])
    assert np.isnan(masked['ankle_l_geometric_pitch_deg']).all()
    assert np.isnan(masked['ankle_r_geometric_pitch_deg']).all()


def test_locked_coordinates_do_not_make_every_frame_bound_limited(pilot):
    _,_,p,_,_=pilot;x=((p.fk.lo+p.fk.hi)/2)[None]
    limited,hits=boundary_mask(p.fk.full_coordinates(x),p.fk)
    assert not limited.any() and not hits.any()
    x[:,p.fk.fi['knee_angle_l']]=p.fk.hi[p.fk.fi['knee_angle_l']]
    assert boundary_mask(p.fk.full_coordinates(x),p.fk)[0].all()


def test_frame_calibration_rejects_any_validation_role():
    records=[dict(motion_id='a',role='calibration'),dict(motion_id='b',role='validation')]
    with pytest.raises(PermissionError,match='validation_cannot_calibrate_frames'):calibrate_frames(records,['a','b'])


@pytest.mark.parametrize('field',CACHE_FIELDS)
def test_all_seven_hashes_and_actor_version_invalidate_cache(field):
    hashes={k:'a'*64 for k in CACHE_FIELDS};old=cache_key(actor_id='andy/2274',actor_version='v1',**hashes)
    v2=cache_key(actor_id='andy/2274',actor_version='v2',**hashes);assert old!=v2
    hashes[field]='b'*64;assert cache_key(actor_id='andy/2274',actor_version='v2',**hashes)!=v2


def test_calibration_recovers_known_local_convention_from_two_motions():
    rng=np.random.default_rng(4);C=Rotation.from_euler('xyz',[.1,-.2,.3]).as_matrix();records=[]
    for name,n in [('a',7),('b',11)]:
        A=np.tile(np.eye(4),(n,15,1,1));A[...,:3,:3]=Rotation.random(n*15,random_state=rng).as_matrix().reshape(n,15,3,3)
        A[...,:3,3]=rng.normal(size=(n,15,3));K=A.copy();K[...,:3,:3]=A[...,:3,:3]@C.T
        records.append(dict(motion_id=name,role='calibration',frames=A,v1_target=K,position_valid=np.ones((n,15),bool),rotation_valid=np.ones((n,15),bool)))
    result=calibrate_frames(records,['a','b'])
    for name,v in result['segments'].items():
        if name!='Head':assert np.max(abs(np.array(v['rotation'])-C))<1e-12


def test_v2_direct_and_transitive_dependencies_are_registered(tmp_path):
    from test_handoff_architecture import dependencies,ROOT
    catalog=json.loads((ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json').read_text())
    classes={r['path']:r['class'] for r in catalog['entries']};prefix='motiogen.evalkit.alignment.';graph={}
    for script in ('osim_actor_projection_pilot_v2.py','osim_projection_v2_reporting.py','osim_projection_v2_http_check.py','osim_projection_v2_finalize.py'):
        path=ROOT/'python/scripts'/script
        assert str(path.relative_to(ROOT)) in catalog['pilot_entrypoints']
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom) and node.module and node.module.startswith('motiogen.'):
                assert node.module.startswith(prefix+'core.') or node.module==prefix+'projection_sources_v2'
    for entry in ['core.actor_projection_v2','projection_sources_v2']:
        pending=[prefix+entry];seen=set()
        while pending:
            module=pending.pop()
            if module in seen:continue
            seen.add(module);path,imports=dependencies(module)
            if path is None:continue
            if module.startswith(prefix):
                allowed={'active_core'} if entry.startswith('core.') else {'active_core','source_adapter'}
                assert classes[str(path.relative_to(ROOT))] in allowed
            else:assert module in {'motiogen.evalkit.k.actor_prior.contract','motiogen.evalkit.rom.geometry','motiogen.evalkit.rom.sets'}
            graph[module]=imports;pending+=imports
    (tmp_path/'v2_dependencies.json').write_text(json.dumps(graph,indent=2)+'\n')
