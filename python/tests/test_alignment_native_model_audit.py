from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.articulated import FixedSkeleton,compile_osim
from motiogen.evalkit.alignment.native_model_audit import source_components,known_pose_audit,inject_fault
from motiogen.evalkit.alignment.artifacts import asset
from motiogen.evalkit.alignment.transforms import numerical_precision


def test_wrong_local_geometry_cannot_hide_behind_body_pose_replay(tmp_path):
    import opensim as osim
    skeleton=FixedSkeleton(('pelvis','head'),(-1,0),np.array([[0.,0,0],[0,1.,0]]),('XYZ','XYZ'))
    points={'pelvis':{'a':[.1,0,0]},'head':{'top':[.2,.3,0]}}
    receipt=compile_osim(skeleton,tmp_path/'actor.osim',actor_id='fixture',world_up='Z',
        geometry_evidence={'status':'passed','reference_origin':'independent test definition'},landmarks=points)
    definition={'tree':{'names':['pelvis','head'],'parents':[-1,0],
         'parent_connector_m':[[0.,0,0],[0,1.,0]],'child_connector_m':[[0.,0,0],[0,0,0]]},
        'segments':[{'name':body,'points':{name:{'pos_b_m':point}for name,point in markers.items()}}
                    for body,markers in points.items()]}
    report=known_pose_audit(receipt,definition,numerical_precision(dtype='float64',operations=128,coordinate_scale_m=10.),
        seed=1,random_states=4,step_rad=.0001,step_m=.0001)
    assert report['status']=='passed'
    model=osim.Model(receipt['model']['path']);model.initSystem()
    model.updMarkerSet().get('head__top').set_location(osim.Vec3(.21,.3,0))
    assert 'landmark:head__top' in source_components(model,definition)['issues']
    wrong=dict(definition,segments=[definition['segments'][0],{'name':'head','points':{'top':{'pos_b_m':[.23,.3,0]}}}])
    assert source_components(model,wrong)['status']=='failed'
    for kind in ('wrong_neck_rotation_axis','wrong_neck_zero_translation','wrong_head_landmark_geometry'):
        copy=osim.Model(receipt['model']['path']);copy.initSystem()
        inject_fault(copy,kind,joint_name='joint_head',marker_name='head__top',displacement_m=.01)
        target=tmp_path/(kind+'.osim');copy.printToXML(str(target))
        altered=dict(receipt,model=asset(target))
        negative=known_pose_audit(altered,definition,numerical_precision(dtype='float64',operations=128,coordinate_scale_m=10.),
            seed=1,random_states=4,step_rad=.0001,step_m=.0001)
        assert negative['status']=='failed'


def test_same_named_point_on_wrong_body_fails_exact_mapping(tmp_path):
    import opensim as osim
    skeleton=FixedSkeleton(('a','b'),(-1,0),np.array([[0.,0,0],[0,1.,0]]),('XYZ','XYZ'))
    receipt=compile_osim(skeleton,tmp_path/'actor.osim',actor_id='fixture',world_up='Z',
        geometry_evidence={'status':'passed','reference_origin':'test'},landmarks={'a':{'p':[1,0,0]},'b':{'p':[1,0,0]}})
    d={'tree':{'names':['a','b'],'parents':[-1,0],'parent_connector_m':[[0,0,0],[0,1,0]],'child_connector_m':[[0,0,0],[0,0,0]]},
       'segments':[{'name':n,'points':{'p':{'pos_b_m':[1,0,0]}}}for n in ['a','b']]}
    m=osim.Model(receipt['model']['path']);m.initSystem()
    m.updMarkerSet().get('a__p').setParentFrame(m.getBodySet().get('b'))
    assert source_components(m,d)['status']=='failed'
