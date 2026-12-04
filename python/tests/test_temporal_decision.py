"""Production choice and release readiness are distinct fail-closed decisions."""
import copy
import importlib.util
import json
import numpy as np
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('temporal_reporting',ROOT/'python/scripts/osim_temporal_reporting.py')
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
CONFIG=json.loads((ROOT/'config/evalkit_osim_alignment_v1/causal_temporal_pilot_v1.json').read_text())


def evidence():
    geometry={k:{'p95':10.} for k in report.GEOMETRY}
    geometry.update({s+'_sole_proxy_height_mm':{'rms':5.} for s in ('LFoot','RFoot')})
    scope=dict(all=dict(frames=100,geometry=geometry,convergence_fraction=1.),
               subtalar={s:dict(lower_fraction=0.,upper_fraction=0.) for s in ('l','r')},
               standing_shank={s:dict(frames=30,p50_mm=10.) for s in ('l','r')})
    d=dict(ID_linear_peak_N=100.,ID_rotation_peak_Nm=50.,
           movement={s:dict(subtalar_over_5deg_pairs=0,worst_motion_fixed_pair_foot_step_p95_deg=2.) for s in ('l','r')},
           lag_by_motion={'motion':{'channel':dict(frames=90,evidenced_lag_ms=0,best_lag_ms=0)}})
    actors={a:{m:dict(scopes={r:copy.deepcopy(scope) for r in report.ROLES},diagnostics={'all':copy.deepcopy(d)}) for m in report.METHODS} for a in report.ACTORS}
    for methods in actors.values():
        for m in ('c9_locked','c9_unlocked'):
            methods[m]['diagnostics']['all']['ID_linear_peak_N']=10000.
            methods[m]['diagnostics']['all']['ID_rotation_peak_Nm']=5000.
    for side in ('l','r'):actors['andy/2274'][report.G3]['scopes']['validation']['standing_shank'][side]['p50_mm']=8.
    return actors


def test_all_preregistered_requirements_are_needed_for_g3():
    result=report.decide(evidence(),CONFIG,True)
    assert result['recommended_production_default']==report.G3 and result['S6_ready']
    assert all(r['passed'] for r in result['g3_gates'])


def test_g3_saturation_failure_selects_locked_default():
    actors=evidence();actors['andy/2274'][report.G3]['scopes']['calibration']['subtalar']['r']['upper_fraction']=.011
    result=report.decide(actors,CONFIG,True)
    assert result['recommended_production_default']==report.G1 and not result['g3_eligible']
    assert result['S6_ready'] and not result['production_family_promoted']


def test_chosen_default_does_not_imply_release_ready():
    actors=evidence();actors['bvh/AirplaneRiveting/S01'][report.G3]['scopes']['validation']['all']['geometry']['RFoot_sole_proxy_height_mm']['rms']=20.
    actors['andy/2274'][report.G1]['diagnostics']['all']['ID_linear_peak_N']=2000.
    result=report.decide(actors,CONFIG,True)
    assert result['recommended_production_default']==report.G1 and not result['S6_ready']
    assert any(not g['passed'] and g['name'].endswith('reduction_factor') for g in result['release_gates'])


def test_missing_lag_or_integrity_never_passes():
    actors=evidence();actors['andy/2274'][report.G3]['diagnostics']['all']['lag_by_motion']['motion']['channel']['evidenced_lag_ms']=None
    result=report.decide(actors,CONFIG,True);assert not result['g3_eligible']
    result=report.decide(evidence(),CONFIG,False)
    assert result['recommended_production_default']==report.G1 and not result['S6_ready']


def test_rotation_jump_accounting_does_not_wrap_or_count_translation():
    q=np.array([[0.,np.deg2rad(179)],[1.,np.deg2rad(-179)]])
    d=report.coordinate_diagnostics(q,np.array([0.,.01]),['pelvis_tx','pelvis_rotation'])
    assert d['any_rotation_over_5deg_pairs']==1
    assert list(d['per_coordinate'])==['pelvis_rotation']
    assert abs(d['per_coordinate']['pelvis_rotation']['velocity_abs_max_deg_s']-35800)<1e-8
