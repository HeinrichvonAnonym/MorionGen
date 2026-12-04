import json
from pathlib import Path
import numpy as np
import pytest
osim=pytest.importorskip('opensim')
from motiogen.evalkit.alignment import optical_articulated_model as native
from motiogen.evalkit.alignment.optical_articulated import geometry_step
from motiogen.evalkit.k.constraints import couplers,synchronize


def prior(tmp_path):
    root=Path(__file__).resolve().parents[2]
    cfg=json.loads((root/'config/evalkit_osim_alignment_v1/andy_optical_articulated_v2.json').read_text())
    template,height=native.prepare(cfg['template'],tmp_path/'prior',cfg)
    return cfg,template,height


def synthetic(model,names,poses):
    s=model.initSystem();coords=model.getCoordinateSet();bindings=couplers(model,s)
    result=[];labels=[coords.get(i).getName() for i in range(coords.getSize())];qs=[]
    for pose in poses:
        for n,v in pose.items():coords.get(n).setValue(s,v,False)
        synchronize(s,bindings);model.realizePosition(s)
        result.append([native.vector(model.getMarkerSet().get(n).getLocationInGround(s)) for n in names])
        qs.append([coords.get(n).getValue(s) for n in labels])
    return np.asarray(result),labels,np.asarray(qs)


def test_native_whole_chain_missing_markers_and_export_roundtrip(tmp_path):
    cfg,template,_=prior(tmp_path);names=list(cfg['markers']);m=osim.Model(str(template))
    assert m.getJointSet().getSize()==34 and m.getConstraintSet().getSize()==30
    points,_,_=synthetic(m,names,[{'pelvis_ty':1.3,'elbow_flex_r':v,'hip_flexion_r':.2,'knee_angle_r':-.3} for v in (.3,.4,.5)])
    points[1,names.index('RUPA')]=np.nan
    model=osim.Model(str(template));cfg['ik_accuracy']=1e-9
    labels,q,pred,check=native.solve(model,points,np.array([0,.01,.02]),names,tmp_path/'solve',cfg)
    error=np.linalg.norm(pred-points,axis=-1)
    assert np.nanmax(error)<1e-4
    assert check['native_clamped_range_violation_frames']==0
    bodies=list(dict.fromkeys(cfg['markers'][n]['body'] for n in names))
    R,o=native.body_frames(osim.Model(str(template)),labels,q,bodies)
    for j,n in enumerate(names):
        b=bodies.index(cfg['markers'][n]['body']);local=native.vector(model.getMarkerSet().get(n).get_location())
        replay=np.einsum('tij,j->ti',R[:,b],local)+o[:,b]
        assert np.max(np.abs(replay-pred[:,j]))<2e-6
    # Hinge perturbations must move descendants through the whole native chain.
    baseline,_,_=synthetic(osim.Model(str(template)),names,[{'elbow_flex_r':0.},{'elbow_flex_r':.4}])
    assert np.linalg.norm(baseline[1,names.index('RFIN')]-baseline[0,names.index('RFIN')])>.05
    np.testing.assert_allclose(baseline[1,names.index('LASI')],baseline[0,names.index('LASI')],atol=1e-12)


def test_joint_scale_attachment_calibration_uses_all_markers_without_four_point_gate(tmp_path):
    cfg,template,_=prior(tmp_path);names=list(cfg['markers']);factors=np.ones(len(cfg['scale_groups']))
    model=native.scaled(template,cfg['scale_groups'],factors,70.)
    local={n:native.vector(model.getMarkerSet().get(n).get_location()) for n in names}
    points,labels,q=synthetic(model,names,[{'pelvis_ty':1.3,'elbow_flex_r':v} for v in (.2,.6)])
    scales,sites,status=geometry_step(template,cfg,factors,factors,local,70.,labels,q,points,np.array([.5,.5]),names)
    np.testing.assert_allclose(scales,factors,atol=1e-7)
    for n in names:np.testing.assert_allclose(sites[n],local[n],atol=1e-7)
    assert status['native_connected_tree_used'] and len(sites)==43
    assert sum(v['region']=='R_hand' for v in cfg['markers'].values())==1


def test_coupled_native_jacobian_matches_perturbation_of_entire_chain(tmp_path):
    from motiogen.evalkit.alignment.articulated_ik import ArticulatedIK
    cfg,template,_=prior(tmp_path);ik=ArticulatedIK(osim.Model(str(template)),list(cfg['markers']))
    x=np.array([c.getValue(ik.state) for c in ik.free])
    for j,c in enumerate(ik.free):
        if c.getName() in ('arm_flex_r','pitch2','pitch1','spine_tilt','knee_angle_l'):x[j]=-.15 if c.getName()=='knee_angle_l' else .15
    J=ik.evaluate(x,True).copy();step=1e-6
    for j in range(len(x)):
        a=x.copy();b=x.copy();a[j]+=step;b[j]-=step
        finite=(ik.evaluate(a)-ik.evaluate(b)).ravel()/(2*step)
        np.testing.assert_allclose(J[:,j],finite,atol=2e-7,rtol=2e-6,err_msg=ik.free[j].getName())


def test_wrong_mtp_range_sign_is_rejected_before_data_fitting(tmp_path):
    from copy import deepcopy
    from motiogen.evalkit.alignment.optical_rom_binding import check
    cfg,template,_=prior(tmp_path);wrong=deepcopy(cfg)
    wrong['coordinate_ranges_deg']['mtp_angle_r']=sorted(-v for v in wrong['coordinate_ranges_deg']['mtp_angle_r'])
    with pytest.raises(ValueError,match='range was not transported'):check(template,wrong)
