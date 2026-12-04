"""Native mechanical operator checks and independent warning detection."""
import copy
import numpy as np
import pytest
from test_subtalar_experiment import OUT,ACTORS
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset
from motiogen.evalkit.alignment.core.subtalar_experiment import VARIANTS,load_experiment
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe,continuity_metrics


@pytest.fixture(scope='module',params=ACTORS)
def probes(request):
    reg=read(asset(OUT/'registration.json'));pairs=[]
    for variant in VARIANTS:
        f=read(asset(OUT/request.param.replace('/','__')/('selected_'+variant+'.json')))
        local=copy.deepcopy(reg);local['model_contract']=reg['variants'][variant]
        p=load_experiment(f,local,read(reg['model_contract']));pairs.append((p,NativeDynamicsProbe(p.freeze['model'],p.fk.names)))
    return pairs


def test_native_operator_unchanged_at_zero_and_positive_mass(probes):
    results=[]
    for p,n in probes:
        x=np.array([p.fk.defaults[p.fk.index[k]] for k in p.fk.free]);q=p.fk.full_coordinates(x[None])[0];m=n.mass_probe(q)
        assert np.isfinite(m['matrix']).all() and m['condition']<1e12
        assert m['relative_symmetry_error']<1e-10 and m['min_symmetric_eigenvalue']>0
        assert len(n.disabled)==97
        verify_asset(p.freeze['model']);results.append(m)
    assert np.array_equal(results[0]['matrix'],results[1]['matrix'])
    assert np.array_equal(results[0]['gravity_residual'],results[1]['gravity_residual'])


def test_native_paths_at_original_extremes_remain_finite(probes):
    p,n=probes[1]
    for degrees in (-35,0,35):
        x=np.array([p.fk.defaults[p.fk.index[k]] for k in p.fk.free])
        for side in ('l','r'):x[p.fk.fi['subtalar_angle_'+side]]=np.deg2rad(degrees)
        q=p.fk.full_coordinates(x[None])[0]
        assert n.coordinate_speed_identity_error(q)<=1e-12
        for side in ('l','r'):
            g=n.geometry(q,side);assert np.isfinite(g['moment_arm_m']).all() and np.all(g['length_m']>0)
            assert len(g['names'])>=7
        assert np.isfinite(n.inverse_dynamics(q)).all()
    q[p.fk.index['subtalar_angle_l']]=np.deg2rad(36)
    with pytest.raises(ValueError,match='original coordinate domain'):n.inverse_dynamics(q)


def test_continuity_detects_jumps_and_retains_derivative_warnings():
    limits=dict(length_derivative_tolerance_m=1e-4,adjacent_length_jump_m=.001,adjacent_moment_arm_jump_m=.005)
    L=np.ones((5,2));R=np.zeros((5,2,2));D=np.zeros_like(R)
    L[2:,0]+=.002;R[4,1,0]=.006;D[1,1,0]=.0002
    s=continuity_metrics(L,R,D,limits)
    assert s['suspect_intervals']==[1,3] and s['derivative_warning_samples']==1
    assert s['finite'] and not s['force_eligible'] and not s['mesh_collision_absence_proved']
    D[0,0,0]=np.nan;assert not continuity_metrics(L,R,D,limits)['finite']
