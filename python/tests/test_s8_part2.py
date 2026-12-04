from pathlib import Path
import ast,inspect,json
import numpy as np
import pytest
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset
from motiogen.evalkit.alignment.core.han_kxdev_access import ACTORS
from motiogen.evalkit.alignment import s7_degradation as old,han_degradation_v1 as new
ROOT=Path(__file__).resolve().parents[2]
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s8_prep_part2_han_k2_stress')


def test_only_alias_branch_differs_from_frozen_build_rig():
    a=ast.parse(inspect.getsource(old.build_rig)).body[0];b=ast.parse(inspect.getsource(new._han_build_rig)).body[0];b.name=a.name
    branches=[n for n in b.body if isinstance(n,ast.If) and ast.unparse(n.test)=="family == 'han_native_17'"]
    assert len(branches)==1
    assert ast.unparse(branches[0].body[0])=='auxiliary.update(han_aliases(root))'
    b.body.remove(branches[0]);assert ast.dump(a)==ast.dump(b)

@pytest.mark.parametrize('actor',['han/s003','han/s005','han/s007','andy/541','andy/5535','andy/9266','andy/9875','bvh/Television_AssemblyPackaging/S01','andy/5124','andy/909','andy/2193','andy/8524','unknown'])
def test_alias_adapter_denies_actor_before_path_resolution(actor,monkeypatch):
    monkeypatch.setattr(Path,'resolve',lambda *a:pytest.fail('path resolved before refusal'))
    monkeypatch.setattr(new,'read',lambda *a:pytest.fail('metadata read before refusal'))
    with pytest.raises((ValueError,PermissionError)):new.build_rig({'actor_id':actor},'primal',ROOT)

@pytest.mark.parametrize('actor',ACTORS)
def test_han_auxiliary_nodes_remain_unobserved(actor):
    caps=read(asset(OUT/'capabilities.json'));panel=read(caps['panel']);a=next(a for a in panel['actors'] if a['actor_id']==actor)
    rig=new.build_rig(a,'primal',ROOT);neutral,nodes,family=old._source_rest_nodes(a)
    for name,source in [('left_collar','LShoulderGirdle'),('right_collar','RShoulderGirdle')]:
        j=rig['names'].index(name);np.testing.assert_array_equal(rig['neutral_joints'][j],nodes[source])
        assert rig['observed_nodes'][j] is False and rig['source_nodes'][j] is None
    base=old.build_rig(a,'primal',ROOT)
    for k in rig:
        if k!='neutral_joints':assert rig[k]==base[k]
    assert len([x for x in rig['observed_nodes'] if x])==15


def test_frozen_panel_geometries_and_numerical_implementation_identical():
    pre=read(asset(OUT/'preregistration.json'))
    for ref in pre['preserved_assets']:verify_asset(ref)
    cfg=read(pre['config']);oldpanel=read(cfg['source_runtime_panel']);panel=read(asset(OUT/'stress_panel.json'))
    assert panel['windows']==oldpanel['windows'] and panel['actors']==oldpanel['actors']
    a=read(cfg['source_runtime_protocol']);b=read(asset(OUT/'stress_protocol.json'))
    for key in a:
        if key not in ('output_root','version'):assert a[key]==b[key]
    assert sum(w['duration_s'] for w in panel['windows'])==pytest.approx(75.236)

@pytest.mark.parametrize('actor',list(__import__('motiogen.evalkit.alignment.core.development_projection_v3',fromlist=['DEV_ACTORS']).DEV_ACTORS))
def test_all_original_16_dev_rigs_byte_identical(actor):
    panel=read(asset(ROOT/'config/evalkit_osim_alignment_v1/s7_development_panel_v2.json'))
    a=next(a for a in panel['actors'] if a['actor_id']==actor)
    for method in ('ardy','chois','closd','dart','kimodo','primal','motionlcm','omnicontrol'):
        before,after=old.build_rig(a,method,ROOT),new.build_rig(a,method,ROOT)
        assert json.dumps(before,sort_keys=True)==json.dumps(after,sort_keys=True)
        # The unchanged serializer receives byte-identical rig data and the
        # exact same retarget function; no original motion array is opened.
        assert new.original_build_rig is old.build_rig

@pytest.mark.parametrize('arm',['B','C'])
@pytest.mark.parametrize('actor',ACTORS)
def test_reused_han_capability(actor,arm):
    from motiogen.evalkit.alignment.core.han_fixed_actor import load_capability
    caps=read(asset(OUT/'capabilities.json'));entry=next(e for e in caps['entries'] if (e['actor_id'],e['arm'])==(actor,arm));c=read(entry['capability'])
    cap=load_capability(entry['capability'],actor_id=actor,window_id=c['validation_windows'][0],method='motionlcm',protocol_ref=caps['protocol']);cap.verify()
