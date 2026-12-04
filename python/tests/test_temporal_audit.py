import copy
import numpy as np
import pytest
from motiogen.evalkit.alignment.core.temporal_audit import lag_audit,grid_warning_occupancy,audit_history
from test_causal_projection import CONFIG,record,LinearProjector
from motiogen.evalkit.alignment.core.causal_projection import CausalProjector
from motiogen.evalkit.alignment.core._io import read


def test_offline_lag_sign_and_fixed_denominator():
    t=np.arange(501)*.01;r=record(t);r['frames'][:,0,0,3]=np.sin(2*np.pi*2*t)
    T=r['frames'].copy();T[:,0,0,3]=np.sin(2*np.pi*2*(t-.02));ledger=dict(time=t,target_transforms=T)
    result=lag_audit(ledger,r,read(CONFIG)['audit']['lag'])['pelvis_root_xyz']
    assert result['best_lag_ms']==20 and result['evidenced_lag_ms']==20
    assert result['frames']==491 and len(result['costs'])==11 and not result['main_scores_shifted']
    missing=copy.deepcopy(r);missing['position_valid'][200:210,0]=False
    observed=lag_audit(ledger,missing,read(CONFIG)['audit']['lag'])['pelvis_root_xyz']
    assert observed['frames']<result['frames']
    changed=copy.deepcopy(ledger);changed['time']=t+.1
    with pytest.raises(ValueError,match='clock'):lag_audit(changed,r,read(CONFIG)['audit']['lag'])


def test_empty_lag_channel_is_missing_not_zero():
    r=record(np.arange(30)*.01);r['position_valid'][:]=False
    s=lag_audit(dict(time=r['time'],target_transforms=r['frames']),r,read(CONFIG)['audit']['lag'])
    assert all(v['frames']==0 and v['best_lag_ms'] is None and all(x is None for x in v['costs']) for v in s.values())


def grid():
    curves=[]
    for side in ('l','r'):
        for knee in (0,60,120):
            for ankle in (-25,0,25):
                warnings=np.zeros(281,bool)
                if knee==0 and ankle==0:warnings[140]=True
                curves.append(dict(side=side,knee_deg=knee,ankle_deg=ankle,warnings=warnings))
    return curves


def test_warning_membership_reports_unsupported_coarse_cells():
    names=[p+s for s in ('l','r') for p in ('knee_angle_','ankle_angle_','subtalar_angle_')]
    q=np.zeros((3,6));q[1,0]=np.deg2rad(20);q[2,0]=np.deg2rad(60)
    r=grid_warning_occupancy(q,names,grid(),read(CONFIG)['audit']['local_warning_support'])['l']
    assert r['frames']==3 and r['nearest_cell_warning_frames']==2 and r['local_warning_frames']==1
    assert r['unsupported_frames']==1 and r['local_warning_fraction_all_frames']==1/3
    assert not r['actual_all_frame_derivative_failure_rate_proved']
    with pytest.raises(ValueError,match='Incomplete'):grid_warning_occupancy(q,names,grid()[:-1],read(CONFIG)['audit']['local_warning_support'])
    q[0,2]=np.deg2rad(36)
    with pytest.raises(ValueError,match='out-of-domain'):grid_warning_occupancy(q,names,grid(),read(CONFIG)['audit']['local_warning_support'])


def test_history_audit_rejects_future_or_fabricated_eligibility():
    r=record([0,.01,.2]);s=CausalProjector(LinearProjector(),CONFIG,'g2_unlocked_causal');parts=[s.step(['x'],s.subset(r,[i])) for i in range(3)]
    ledger={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};ledger['time']=r['time']
    result=audit_history(ledger,read(CONFIG));assert result['warm_frames']==1 and result['clock_gap_fallback']==1
    bad=copy.deepcopy(ledger);bad['previous_time'][1]=.2
    with pytest.raises(ValueError,match='predecessor'):audit_history(bad,read(CONFIG))
    bad=copy.deepcopy(ledger);bad['warm_start'][2]=True
    with pytest.raises(ValueError,match='eligibility'):audit_history(bad,read(CONFIG))
