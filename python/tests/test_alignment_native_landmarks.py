import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.articulated import FixedSkeleton,compile_osim


def test_declared_shared_labels_stay_on_their_distinct_osim_bodies(tmp_path):
    import opensim as osim
    skeleton=FixedSkeleton(('thorax','neck'),(-1,0),np.array([[0.,0,0],[0,1.,0]]),('XYZ','XYZ'))
    path=tmp_path/'source.osim'
    receipt=compile_osim(skeleton,path,actor_id='source/actor',
        geometry_evidence={'status':'passed','reference_origin':'independent_test_definition'},world_up='Y',
        landmarks={'thorax':{'shared':[1.,0,0]},'neck':{'shared':[1.,0,0]}})
    assert set(receipt['landmarks'])=={'thorax__shared','neck__shared'}
    model=osim.Model(str(path));state=model.initSystem();cs=model.getCoordinateSet()
    cs.get('thorax_r2').setValue(state,np.pi/2,False)
    cs.get('neck_r2').setValue(state,-np.pi/2,False)
    model.realizePosition(state)
    def point(name):
        v=model.getMarkerSet().get(name).getLocationInGround(state)
        return np.array([v.get(i) for i in range(3)])
    np.testing.assert_allclose(point('thorax__shared'),[0,1,0],atol=1e-15)
    np.testing.assert_allclose(point('neck__shared'),[0,0,0],atol=1e-15)
    assert receipt['K_allowed'] is False
