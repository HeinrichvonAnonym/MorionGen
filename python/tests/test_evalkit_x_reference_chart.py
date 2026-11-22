from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.reference_chart import rechart


def test_pin_chart_is_continuous_and_original_model_root_is_unchanged(tmp_path,monkeypatch):
    import opensim as o
    from test_evalkit_x_reference_ik import known_model
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();path=tmp_path/'model.osim';known_model(path);m=o.Model(str(path));m.initSystem();labels=[m.getCoordinateSet().get(i).getName()for i in range(m.getCoordinateSet().getSize())];q=np.zeros((5,len(labels)));q[:,labels.index('back_angle')]=[3.1,-3.13,-3.09,-3.05,-3.01];q[:,labels.index('pelvis_rotation')]=.7
    result,audit=rechart(path,labels,q)
    assert np.max(abs(np.diff(result[:,labels.index('back_angle')])))<.06
    np.testing.assert_array_equal(result[:,labels.index('pelvis_rotation')],q[:,labels.index('pelvis_rotation')]);assert audit['all_body_rotation_and_origin_FK_verified']


@pytest.mark.parametrize('axis_sign',[1,-1])
def test_custom_Tait_Bryan_mirror_is_verified_in_the_original_model(tmp_path,monkeypatch,axis_sign):
    import opensim as o
    import xml.etree.ElementTree as E
    import copy
    from test_evalkit_x_reference_ik import known_model
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();path=tmp_path/'model.osim';known_model(path)
    # Use the serialized model format, avoiding a native CustomJoint constructor
    # ownership crash in this Python runtime; the production path loads XML too.
    tree=E.parse(path);joint=tree.find('.//JointSet/objects/PinJoint');joint.tag='CustomJoint';coordinates=joint.find('coordinates');template=copy.deepcopy(coordinates[0]);coordinates.clear()
    for name in ['a','b','c']:
        coordinate=copy.deepcopy(template);coordinate.set('name',name);coordinates.append(coordinate)
    st=E.SubElement(joint,'SpatialTransform');axes=[[0,0,1],[axis_sign,0,0],[0,axis_sign,0],[1,0,0],[0,1,0],[0,0,1]]
    for i,axis in enumerate(axes):
        transform=E.SubElement(st,'TransformAxis',name=('rotation'if i<3 else 'translation')+str(i%3+1));E.SubElement(transform,'coordinates').text=['a','b','c'][i]if i<3 else '';E.SubElement(transform,'axis').text=' '.join(map(str,axis));function=E.SubElement(transform,'LinearFunction'if i<3 else 'Constant');E.SubElement(function,'coefficients'if i<3 else 'value').text='1 0'if i<3 else '0'
    tree.write(path);m=o.Model(str(path));m.initSystem();labels=[m.getCoordinateSet().get(i).getName()for i in range(m.getCoordinateSet().getSize())]
    actual=np.array([[.1,1.54,.2],[.11,1.56,.21],[.12,1.58,.22],[.13,1.60,.23],[.14,1.62,.24]]);values=actual.copy();values[2:]+=np.array([np.pi,0,np.pi]);values[2:,1]=np.pi-actual[2:,1];q=np.zeros((5,len(labels)));q[:,[labels.index(n)for n in ['a','b','c']]]=values
    result,audit=rechart(path,labels,q);assert np.max(abs(np.diff(result,axis=0)))<.04;assert audit['changed_rows']==[2,3,4]


def test_nonperiodic_coupler_cannot_be_hidden_by_individual_unwrap(tmp_path,monkeypatch):
    import opensim as o
    from test_evalkit_x_reference_ik import known_model
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();path=tmp_path/'model.osim';known_model(path);m=o.Model(str(path));child=o.Body('child',1.,o.Vec3(0),o.Inertia(1));j=o.PinJoint('dependent',m.updBodySet().get('torso'),o.Vec3(0),o.Vec3(0),child,o.Vec3(0),o.Vec3(0));j.upd_coordinates(0).setName('child_angle');m.addBody(child);m.addJoint(j);constraint=o.CoordinateCouplerConstraint();constraint.setName('half');names=o.ArrayStr();names.append('back_angle');constraint.setIndependentCoordinateNames(names);constraint.setDependentCoordinateName('child_angle');constraint.setFunction(o.LinearFunction(.5,0));m.addConstraint(constraint);m.finalizeConnections();m.initSystem();m.printToXML(str(path));labels=[m.getCoordinateSet().get(i).getName()for i in range(m.getCoordinateSet().getSize())];q=np.zeros((5,len(labels)));q[:,labels.index('back_angle')]=[3.1,-3.13,-3.09,-3.05,-3.01]
    with pytest.raises(ValueError,match='not FK-equivalent'):rechart(path,labels,q)


def test_continuous_pin_chart_roundtrips_through_ID_with_original_clamp(tmp_path,monkeypatch):
    import opensim as o
    from motiogen.evalkit.x.storage import write_motion
    from motiogen.evalkit.x.opensim_io import inverse_dynamics
    monkeypatch.chdir(tmp_path);o.Logger.removeFileSink();m=o.Model();m.setGravity(o.Vec3(0));body=o.Body('rotor',1.,o.Vec3(0),o.Inertia(1));joint=o.PinJoint('pin',m.getGround(),o.Vec3(0),o.Vec3(0),body,o.Vec3(0),o.Vec3(0));joint.upd_coordinates(0).setName('theta');joint.upd_coordinates(0).setRangeMin(-np.pi);joint.upd_coordinates(0).setRangeMax(np.pi);joint.upd_coordinates(0).setDefaultClamped(True);m.addBody(body);m.addJoint(joint);m.finalizeConnections();m.initSystem();path=tmp_path/'source.osim';m.printToXML(str(path))
    times=np.arange(31)*.01;actual=3.1+.5*times;raw=(actual+np.pi)%(2*np.pi)-np.pi;charted,_=rechart(path,['theta'],raw[:,None]);np.testing.assert_allclose(charted[:,0],actual,atol=1e-14)
    motion=tmp_path/'continuous.mot';write_motion(motion,times,['theta'],charted);_,labels,torque=inverse_dynamics(path,motion,None,tmp_path/'id',[times[0],times[-1]])
    assert 'theta_moment'in labels
    assert np.max(abs(torque))<1e-5
