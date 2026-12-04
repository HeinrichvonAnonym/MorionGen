import json
from pathlib import Path
import numpy as np
import pytest
osim=pytest.importorskip('opensim')
from motiogen.evalkit.alignment import optical_articulated_model as native
from motiogen.evalkit.alignment.articulated_ik import ArticulatedIK
from motiogen.evalkit.k.constraints import couplers,synchronize


def test_composed_prior_preserves_native_chains_and_approved_deep_knee(tmp_path):
    root=Path(__file__).resolve().parents[2];cfg=json.loads((root/'config/evalkit_osim_alignment_v1/andy_optical_articulated_v3.json').read_text())
    template,_=native.prepare(cfg['template'],tmp_path/'prior',cfg);m=osim.Model(str(template));s=m.initSystem()
    assert m.getBodySet().getSize()==36 and len(couplers(m,s))==32
    names=list(cfg['markers']);points=[];c=m.updCoordinateSet()
    for angle in np.linspace(0,130,14):
        c.get('pelvis_ty').setValue(s,1.3,False);c.get('knee_angle_r').setValue(s,np.radians(angle),False)
        c.get('hip_flexion_r').setValue(s,np.radians(angle/2),False)
        synchronize(s,couplers(m,s));m.realizePosition(s)
        points.append([native.vector(m.getMarkerSet().get(n).getLocationInGround(s)) for n in names])
    cfg['ik_accuracy']=1e-9;cfg['ik_max_evaluations']=100
    labels,q,pred,checks=native.solve(osim.Model(str(template)),np.asarray(points),np.arange(14)*.01,names,tmp_path/'solve',cfg)
    assert np.max(np.linalg.norm(pred-points,axis=-1))<1e-4
    assert q[-1,labels.index('knee_angle_r')]>np.radians(129.9)
    assert checks['native_clamped_range_violation_frames']==0
    ik=ArticulatedIK(osim.Model(str(template)),names);x=np.array([q[-1,labels.index(c.getName())] for c in ik.free])
    J=ik.evaluate(x,True).copy()
    for j,c in enumerate(ik.free):
        a=x.copy();b=x.copy();a[j]+=1e-6;b[j]-=1e-6
        finite=(ik.evaluate(a)-ik.evaluate(b)).ravel()/2e-6
        np.testing.assert_allclose(J[:,j],finite,atol=3e-7,rtol=3e-6,err_msg=c.getName())
