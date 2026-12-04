"""Native 14-body endpoint/missing-channel and original-calibration regressions."""
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment import opencap_native_tracking as adapter
from motiogen.evalkit.alignment import opencap_native_features as features
from motiogen.evalkit.alignment.core import certification as cert
from motiogen.evalkit.alignment.core import osim_compiler as compiler
from motiogen.evalkit.alignment.core import feature_geometry as math

ROOT=Path(__file__).resolve().parents[2]


def original_calibration(actor):
    cfg=adapter.profile(ROOT,'opencap')
    rows=adapter.read(ROOT/'develop_logs/test_runs/20261127_han_opencap_prescreen/run_v1/opencap/records_index.json')
    raw=[]
    for r in rows:
        if r['actor']!=actor or r['role']!='calibration':continue
        evidence=adapter.read(r['evidence'])
        raw.append(adapter.load_motion({'actor_id':actor,'motion':r['motion'],'role':r['role'],
            'prescreen_evidence':r['evidence'],'source':evidence['source_metadata']['source']},cfg))
    assert len(raw)==2
    return cfg,raw


def example():
    cfg,raw=original_calibration('opencap/subject2');sk,owners,sites,frames,seed=adapter.seed(raw,cfg)
    sites=dict(zip(cfg['markers'],sites.tolist()))
    return cfg,raw,sk,sites,seed,features.build_mapping(sk,{},sites)


@pytest.mark.parametrize('subject',[2,3,4,5,9,10,11])
def test_all_retained_original_calibrations_support_finite_14_body_geometry_and_formulas(subject):
    cfg,raw=original_calibration('opencap/subject'+str(subject))
    sk,owners,sites,frames,seed=adapter.seed(raw,cfg)
    assert len(sk.names)==14 and sites.shape==(47,3) and np.isfinite(sites).all() and np.isfinite(sk.offsets_m).all()
    assert not any('Hand' in n or n=='Head' for n in sk.names)
    assert np.array_equal(cfg['basis'],np.eye(3))
    for R in frames:
        good=np.isfinite(R).all((-1,-2));r=R[good]
        assert np.max(abs(r.swapaxes(-1,-2)@r-np.eye(3)))<1e-10
        assert np.max(abs(np.linalg.det(r)-1))<1e-10
    mapping=features.build_mapping(sk,{},dict(zip(cfg['markers'],sites.tolist())))
    probe=features.validate(sk,mapping)
    assert probe['status']=='passed' and probe['case_count']==60
    for name in ['shoulder_l','shoulder_r','hip_l','hip_r']:
        cases=[c for c in probe['cases'] if c['feature']==name]
        assert all(any(np.allclose(c['expected_deg'],target,rtol=0,atol=1e-12) for c in cases)
                   for target in [[70.001,40,25],[70,40.001,25],[70,40,25.001]])
    if subject==11:assert {r.motion for r in raw}=={'walking2','squats1'}


def test_actual_native_14_body_osim_known_states_and_endpoint_precision(tmp_path):
    cfg,raw,sk,sites,seed,mapping=example()
    landmarks={b:{n:v for n,v in sites.items() if cfg['markers'][n]['body']==b} for b in sk.names}
    receipt=compiler.compile_model(sk,tmp_path/'native14.osim',actor_id='test/opencap14',
        geometry_evidence={'status':'passed','reference_origin':'known_state','repaired_points_used':0},
        world_up='Y',landmarks=landmarks,offset_frame='parent')
    mapping=features.build_mapping(sk,receipt['model'],sites)
    p=features.validate(sk,mapping,receipt)
    assert p['status']=='passed' and p['formula_max_error_deg']<=1e-8
    assert p['native_FK_position_max_m']<=1e-10 and p['virtual_head_or_hand_bodies']==0


def test_surface_endpoint_is_not_extra_body_or_observation_and_missing_channels_are_absent():
    cfg,raw,sk,sites,seed,mapping=example()
    assert len(cfg['markers'])==47
    assert not any('HJC' in n for n in cfg['markers'])
    assert not set(cfg['markers'])&{'r_mknee','r_mankle','L_mknee','L_mankle'}
    assert mapping['family']=='opencap_native_14' and mapping['endpoint_weight_in_marker_scoring']==0
    old=adapter.read(ROOT/'config/evalkit_osim_alignment_v1/fixed_skeleton_public_features_v1.json')
    assert {k for k,v in mapping['features'].items() if v['approved_range']}==set(old['approved_range_bindings'])
    assert set(mapping['missing_channels'])=={'head_thorax','wrist_l','wrist_r'}
    for s in ['L','R']:
        endpoint=mapping['features']['shoulder_'+s.lower()]['endpoint']
        assert endpoint['body']==s+'Forearm'
        assert np.array_equal(endpoint['local_m'],(np.array(sites[s+'_wrist_radius'])+sites[s+'_wrist_ulna'])/2)
    local,cases=features.prescribed_states(sk,mapping);R,O=math.forward(sk,local,np.zeros((len(local),3)))
    T=np.broadcast_to(np.eye(4),(len(local),14,4,4)).copy();T[...,:3,:3]=R;T[...,:3,3]=O
    result=features.evaluate(sk,T,mapping)
    assert set(result)==set(mapping['features']) and not set(result)&set(mapping['missing_channels'])


def test_near_extension_twist_remains_undefined_with_forearm_endpoint():
    cfg,raw,sk,sites,seed,mapping=example();ids={n:i for i,n in enumerate(sk.names)}
    world=np.broadcast_to(np.eye(3),(1,14,3,3)).copy()
    s=mapping['features']['shoulder_l'];anchor=np.array(s['endpoint']['local_m'])
    world[0,ids['LForearm']]=features.align(anchor,sk.offsets_m[ids['LForearm']])
    R,O=math.forward(sk,math.local_rotations(sk,world),np.zeros((1,3)))
    T=np.broadcast_to(np.eye(4),(1,14,4,4)).copy();T[...,:3,:3]=R;T[...,:3,3]=O
    assert np.isnan(features.evaluate(sk,T,mapping)['shoulder_l'][0,2])
