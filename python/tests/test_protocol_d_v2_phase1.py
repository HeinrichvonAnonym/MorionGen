"""Phase 1 authorization and batched-stream equivalence; synthetic poses only."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
from motiogen.evalkit.alignment.protocol_d_v2.access import OUT,dev_actors,require_actor
from motiogen.evalkit.alignment.protocol_d_v2_phase1.models import context
from motiogen.evalkit.alignment.protocol_d_v2_phase1.kinematics import capability,solve_routes
from motiogen.evalkit.alignment.protocol_d_v2_phase1 import read,asset
from motiogen.evalkit.alignment.protocol_d_v2.capability import AnatomicalFixedActorSolver

RUN=Path(os.environ['PDV2_RUN'])


@pytest.mark.parametrize('line,expected',[
    ('123 execve("/synthetic/python", ["python", "-c", "os.open(p,os.O_WRONLY|os.O_CREAT)"], []) = 0',False),
    ('123 openat(AT_FDCWD, "/synthetic/file", O_WRONLY|O_CREAT, 0600) = -1 EACCES',True),
    ('123 openat(AT_FDCWD, "/synthetic/file", O_RDONLY) = 4',False),
    ('123 open("/synthetic/file", O_RDWR <unfinished ...>',True),
])
def test_syscall_write_classification_excludes_execve_program_text(line,expected):
    from motiogen.evalkit.alignment.protocol_d_v2_phase1.report import write_open_syscall
    assert write_open_syscall(line)==expected


def test_exact_Dev_scope():
    allowed=dev_actors()
    assert len(allowed)==20 and len(set(allowed))==20
    assert {a for a in allowed if a.startswith('han/')}=={'han/s001','han/s002','han/s004','han/s006'}
    for actor in ('han/s003','han/s005','han/s007','andy/541','grouvel/example','laas/example'):
        with pytest.raises(PermissionError):require_actor(actor,phase='dev')


@pytest.mark.parametrize('lengths',[(4,2),(2,4)])
def test_stream_batch_preserves_independent_causal_state(tmp_path,lengths):
    actor='han/s006';reg,row,dest=context(RUN,actor)
    cal=read(asset(dest/'calibration_result.json'))
    cap,_=capability(RUN,row,cal,['synthetic_a','synthetic_b'],tmp_path/'capability.json')
    p=AnatomicalFixedActorSolver(cap,'ardy').projector
    x=np.tile([p.fk.defaults[p.fk.index[n]] for n in p.fk.free],(4,1))
    x[:,p.fk.fi['pelvis_tx']]+=np.arange(4)*.001
    R,P=p.canonical(x,np.broadcast_to(np.eye(3),(4,3,3)))
    T=np.broadcast_to(np.eye(4),(4,15,4,4)).copy();T[...,:3,:3]=R;T[...,:3,3]=P
    records=[]
    for i,length in enumerate(lengths):
        tr=T[:length].copy();tr[...,:3,3]+=np.array([i*.2,0,0])
        pv=np.ones((length,15),bool);rv=pv.copy()
        pv[-1,3]=False;rv[1,6]=False
        records.append(dict(time=np.arange(length)*.01,frames=tr,position_valid=pv,rotation_valid=rv))
    # The shorter stream disappears from the active batch; partial masks and
    # its final state must not change the remaining stream's causal history.
    batch=solve_routes(AnatomicalFixedActorSolver(cap,'ardy'),records,['synthetic_a','synthetic_b'])
    for i,name in enumerate(('synthetic_a','synthetic_b')):
        serial=solve_routes(AnatomicalFixedActorSolver(cap,'ardy'),[records[i]],[name])[0]
        for key in serial:
            np.testing.assert_allclose(batch[i][key],serial[key],atol=1e-12,rtol=0,equal_nan=True)


def test_phase1_rejects_legacy_freeze(tmp_path):
    actor='han/s006';reg,row,dest=context(RUN,actor)
    with pytest.raises((ValueError,KeyError)):
        capability(RUN,row,dict(freeze=row['old_freeze']),['synthetic'],tmp_path/'bad_capability.json')


def test_optical_template_calculation_matches_historical_policy(tmp_path,monkeypatch):
    import s8_core1_audit as historical
    from motiogen.evalkit.alignment.protocol_d_v2_phase1 import forces
    rows=[]
    for name,action in [('a_idling','idling'),('z_static','static')]:
        path=tmp_path/(name+'.synthetic');path.write_text(name)
        rows.append(dict(motion_id=name,action=action,source=asset(path)))
    calls=[]
    def synthetic_optics(path):
        calls.append(Path(path).stem)
        if Path(path).stem=='z_static':raise ValueError('synthetic_no_usable_static')
        return dict(feet={'l':[0.,0.,0.],'r':[.2,0.,0.]})
    # Isolate the historical numerical helper from its historical writer only
    # inside this synthetic equivalence test; production code is untouched.
    monkeypatch.setattr(historical,'template_from_optics',synthetic_optics)
    monkeypatch.setattr(historical,'write',lambda path,value:None)
    expected=historical.template('han/s001',rows,tmp_path/'historical')
    assert calls==['z_static','a_idling']
    calls.clear();monkeypatch.setattr(forces,'template_from_optics',synthetic_optics)
    actual=forces.optical_template('han/s001',rows,tmp_path/'current')
    assert actual==expected and calls==['z_static','a_idling']


def test_qualified_five_branch_closure_matches_frozen_X3(tmp_path,monkeypatch):
    import s8_core1_closure as historical
    from motiogen.evalkit.alignment.protocol_d_v2_phase1.closure import close_record
    from motiogen.evalkit.alignment.protocol_d_v2_phase1.forces import save_arrays
    from motiogen.evalkit.alignment.protocol_d_v2_phase1 import write_new
    from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
    from motiogen.evalkit.alignment.core.s8_core1_native import NativeClosure
    _,row,dest=context(RUN,'han/s006');cal=read(asset(dest/'calibration_result.json'))
    model=dict(read(cal['mx']),height_m=1.53)
    fk=TargetFK(model['model'],read(read(row['registration'])['model_contract']))
    # Each valid segment must exceed both the FIR and matched-filter context
    # margins, so parity includes real native inverse-dynamics evaluations.
    n=240;t=np.arange(n)*.004;x=np.tile([fk.defaults[fk.index[k]] for k in fk.free],(n,1))
    x[:,fk.fi['pelvis_tx']]+=.01*np.sin(4*np.pi*t)+.002*np.sin(24*np.pi*t)
    q=fk.full_coordinates(x);eligible=np.ones(n,bool);eligible[:2]=False;eligible[110:114]=False
    analog_t=np.arange(n*8)*.0005
    w=np.zeros((n*8,2,6));w[:,:,1]=(model['target_mass_kg']*9.80665/2*(1+.03*np.sin(24*np.pi*analog_t)))[:,None]
    states=save_arrays(tmp_path/'states.npz',q=q,time=t)
    evidence=save_arrays(tmp_path/'evidence.npz',native_foot_wrench=w,eligible=eligible,time=t)
    source=write_new(tmp_path/'synthetic_source.json',dict(synthetic=True))
    record=dict(actor_id='han/s006',motion_id='synthetic',family='static',action='synthetic',states=states,arrays=evidence,source=source)
    audit=write_new(tmp_path/'audit.json',record)
    monkeypatch.setattr(historical,'OUT',tmp_path/'historical')
    monkeypatch.setattr(historical,'write',write_new)
    old=historical.run_record(record,model,NativeClosure(model['model']['path'],fk.names),fk)
    target=tmp_path/'current';target.mkdir()
    now=read(close_record(audit,model,fk,NativeClosure(model['model']['path'],fk.names),1.53,target))
    assert set(now['branches'])==set(old['branches']) and len(now['branches'])==5
    for name,b in old['branches'].items():
        c=now['branches'][name]
        assert c['valid_frames']>=100 and c['native_failure_frames']==0
        assert c['metrics']==b['own_support_metrics'] and c['paired_metrics']==b['paired_metrics']
        with np.load(b['arrays']['path']) as a,np.load(c['arrays']['path']) as z:
            for ka,kb in [('q','q'),('qd','qd'),('qdd','qdd'),('linear_residual_N','F'),('angular_residual_Nm','M'),('status','status')]:
                np.testing.assert_allclose(a[ka],z[kb],atol=1e-12,rtol=0,equal_nan=True)
