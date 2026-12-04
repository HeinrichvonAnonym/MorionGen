"""Explicit opt-in, untouched legacy routing, and actual fixed entry execution."""
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.k import modes
from motiogen.evalkit.alignment.core._io import asset,read
from test_s7_fixed_actor import cap,synthetic,OUT,PROTOCOL,CAPS


def test_default_is_exact_legacy_dispatch(monkeypatch):
    calls=[]
    def old(*args,**kwargs):calls.append((args,kwargs));return 'legacy'
    monkeypatch.setitem(sys.modules,'motiogen.evalkit.k.fitting',SimpleNamespace(fit=old))
    assert modes.DEFAULT_MODE=='legacy_k4'
    assert modes.fit('input','work',75.,0.,config={'existing':True})=='legacy'
    assert calls==[(('input','work',75.,0.),{'config':{'existing':True}})]


def test_unknown_or_invalid_fixed_mode_never_falls_back(monkeypatch):
    monkeypatch.setitem(sys.modules,'motiogen.evalkit.k.fitting',SimpleNamespace(fit=lambda *a,**k:pytest.fail('silent fallback')))
    with pytest.raises(ValueError):modes.fit(mode='k2_typo')
    with pytest.raises(TypeError):modes.fit('legacy_input',mode='k2_0_fixed_actor')
    with pytest.raises(TypeError):modes.fit(mode='k2_0_fixed_actor',reference='truth')


def test_explicit_fixed_entry_is_D_only_and_emits_two_channels(tmp_path):
    from motiogen.evalkit.alignment.core.k2_fixed_actor import FixedActorSolver
    c,w=cap();s=FixedActorSolver(c,'motionlcm');r=synthetic(s.projector);r['rotation_valid'][:]=False
    source=tmp_path/'D.npz';np.savez_compressed(source,**r)
    capref=next(x['capability'] for x in CAPS if x['actor_id']==c.actor_id and x['arm']=='C')
    # Test-only output-root rebinding keeps prior runs read-only. Solver/model
    # contracts and all assertions remain exactly the same.
    from motiogen.evalkit.alignment.core._io import write_new
    test_protocol=write_new(tmp_path/'protocol.json',dict(read(PROTOCOL),output_root=str(tmp_path)))
    capref=write_new(tmp_path/'capability.json',dict(read(capref),protocol=test_protocol))
    result=modes.fit(mode='k2_0_fixed_actor',D=asset(source),capability=capref,protocol=test_protocol,
        actor_id=c.actor_id,window_id=w,method='motionlcm',output=str(tmp_path/'entry'))
    assert not result['fallback_to_legacy'] and result['reference_reads']==0
    assert result['native_readback']['canonical_position_max_m']<=1e-10
    assert result['read_allowlist']==[str(source)]
    assert not result['k2_0_allowed'] and not result['force_eligible']
    with np.load(result['native_kinematics']['path']) as z:
        assert 'input_geometric_knee_deg' in z and 'head_thorax' not in z


def test_native_signed_knee_channel_not_clipped_by_mechanical_domain():
    from motiogen.evalkit.alignment.s7_formats import native_public_readout
    T=np.tile(np.eye(4),(1,15,1,1));T[0,9,:3,3]=[0,1,0];T[0,11,:3,3]=[0,0,0];T[0,13,:3,3]=[.5,np.sqrt(3)/2,0]
    d=dict(time=np.array([0.]),frames=T,position_valid=np.ones((1,15),bool),rotation_valid=np.ones((1,15),bool))
    mapping=dict(features={'knee_l':dict(kind='signed_hinge',centres=['LThigh','LShank','LFoot'],proximal='LThigh',basis=np.eye(3).tolist(),sign=-1)})
    native=native_public_readout(d,mapping,'ardy')
    assert abs(float(np.asarray(native['features']['knee_l']).ravel()[0]))==pytest.approx(150)
    assert native['geometry']['outside_musculoskeletal_domain'][0]
