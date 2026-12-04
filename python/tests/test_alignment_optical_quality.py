import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.optical_quality import (
    initial_reasons,calibrate_detector,quality_mask,repair_positions,repair_frames,
    se3_interpolate,MISSING,COINCIDENT,JUMP)


def source():
    t=np.arange(300)/120.;local=np.array([[0,0,0],[.1,0,0],[0,.15,0],[.1,.15,.02]])
    p=local[None]+np.stack([t*.04,t*0,t*.01],-1)[:,None]
    names=['a','b','c','d'];groups={'body':names}
    detector=calibrate_detector([{'id':'cal1','points':p[:140],'times':t[:140]},
                                {'id':'cal2','points':p[140:],'times':t[140:]}],names,groups)
    return t,p,names,detector


def test_missing_duplicates_and_origin_are_distinguished():
    _,p,_,_=source();p=p.copy();p[3,2]=p[3,1];p[4,0]=np.nan
    r=initial_reasons(p)
    assert r[3,1]==COINCIDENT and r[3,2]==COINCIDENT
    assert r[4,0]==MISSING and r[0,0]==0


def test_single_and_multiframe_jumps_use_same_source_peers():
    t,p,names,detector=source();bad=p.copy();bad[20,0]+=[.04,.05,.03];bad[60:64,1]+=[.07,.05,.02]
    r=quality_mask(bad,t,names,detector)
    assert r[20,0]&JUMP and np.all(r[60:64,1]&JUMP)
    assert not np.any(r[:,2:])
    output=repair_positions(bad,t,r)
    np.testing.assert_allclose(output['points'],p,atol=1e-14)
    np.testing.assert_array_equal(output['points'][r==0],bad[r==0])
    assert output['imputed'].sum()==5 and not output['observed'][20,0]


def test_fast_coherent_motion_is_not_a_marker_jump():
    t,p,names,detector=source();p=p.copy();p[40:44]+=[.5,.3,.1]
    assert not quality_mask(p,t,names,detector).any()


def test_separate_articulated_parts_are_not_forced_to_share_rigid_peers():
    t,p,names,old=source()
    groups={'spine_a':[names[0]],'spine_b':[names[1]],'sternum':names[2:]}
    detector=calibrate_detector([{'id':'cal1','points':p[:140],'times':t[:140]},
                                {'id':'cal2','points':p[140:],'times':t[140:]}],names,groups)
    moved=p.copy();moved[40:44,0]+=[.05,.03,.02]
    # Without independent same-body peers the cause is unidentifiable. Keep
    # the original observation; do not classify it using a rigid torso prior.
    assert quality_mask(moved,t,names,old)[40:44,0].any()
    assert not quality_mask(moved,t,names,detector).any()


def test_real_rigid_rotation_about_stationary_peers_is_not_a_jump():
    t=np.arange(120)/120.;names=['moving','axis_a','axis_b','axis_c']
    local=np.array([[.1,0,0],[0,0,0],[0,0,.2],[0,0,.4]])
    p=np.broadcast_to(local,(len(t),4,3)).copy()
    detector=calibrate_detector([{'id':'cal1','points':p[:60],'times':t[:60]},
                                {'id':'cal2','points':p[60:],'times':t[60:]}],names,{'body':names})
    rotation=Rotation.from_euler('Z',np.array([.3,.6,.6,.3])[:,None]).as_matrix()
    p[40:44]=np.einsum('tij,mj->tmi',rotation,local)
    assert not quality_mask(p,t,names,detector).any()


def test_only_bounded_interior_short_gaps_are_filled():
    t,p,_,_=source();bad=p.copy();bad[:2,0]=np.nan;bad[-2:,0]=np.nan;bad[30:46,1]=np.nan;bad[80:85,2]=np.nan
    out=repair_positions(bad,t,initial_reasons(bad))
    assert np.isnan(out['points'][:2,0]).all() and np.isnan(out['points'][-2:,0]).all()
    assert not out['imputed'][30:46,1].any() and out['imputed'][80:85,2].all()
    np.testing.assert_array_equal(out['points'][out['observed']],bad[out['observed']])


def test_lie_interpolation_preserves_endpoints_and_both_frame_changes():
    a=np.eye(4);b=np.eye(4);b[:3,:3]=Rotation.from_rotvec([.5,-.2,.4]).as_matrix();b[:3,3]=[.3,-.4,.2]
    s=np.linspace(0,1,13);curve=se3_interpolate(a,b,s)
    np.testing.assert_allclose(curve[0],a,atol=1e-15);np.testing.assert_allclose(curve[-1],b,atol=1e-15)
    left=np.eye(4);left[:3,:3]=Rotation.from_rotvec([.2,.3,-.4]).as_matrix();left[:3,3]=[1,2,3]
    right=np.eye(4);right[:3,:3]=Rotation.from_rotvec([.1,-.7,.3]).as_matrix();right[:3,3]=[.2,.1,-.1]
    np.testing.assert_allclose(se3_interpolate(left@a@right,left@b@right,s),left@curve@right,atol=2e-15)
    valid=np.ones(13,bool);valid[3:7]=False;t=np.arange(13)/120.
    repaired=repair_frames(curve,t,valid)
    np.testing.assert_allclose(repaired['frames'],curve,atol=1e-15)
    np.testing.assert_array_equal(repaired['frames'][valid],curve[valid])
    assert not repaired['observed'][3:7].any() and repaired['imputed'][3:7].all()
