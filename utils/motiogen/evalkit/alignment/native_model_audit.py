"""Independent source-definition checks on serialized OpenSim components."""
from __future__ import annotations
import numpy as np
from .articulated import NativeOSIM
from .declared_validation import known_states, source_fk, compare_frames


def vector(v):
    return np.array([v.get(i) for i in range(3)])


def inject_fault(model, kind, *, joint_name, marker_name, displacement_m):
    """Change only an experiment-owned model copy for negative validation."""
    import opensim as osim
    if kind=='wrong_neck_rotation_axis':
        joint=osim.CustomJoint.safeDownCast(model.updJointSet().get(joint_name))
        joint.updSpatialTransform().updTransformAxis(0).setAxis(osim.Vec3(-1,0,0))
    elif kind=='wrong_neck_zero_translation':
        joint=model.updJointSet().get(joint_name)
        offset=osim.PhysicalOffsetFrame.safeDownCast(joint.getParentFrame())
        value=vector(offset.get_translation());value[0]+=displacement_m
        offset.set_translation(osim.Vec3(*value))
    elif kind=='wrong_head_landmark_geometry':
        marker=model.updMarkerSet().get(marker_name)
        value=vector(marker.get_location());value[2]+=displacement_m
        marker.set_location(osim.Vec3(*value))
    else:raise ValueError('Unregistered negative control')


def source_components(model, definition):
    """Compare decoded numeric values exactly; no residual-based geometry slack."""
    import opensim as osim
    tree=definition['tree'];issues=[]
    bodies=model.getBodySet();names=[bodies.get(i).getName() for i in range(bodies.getSize())]
    if names!=tree['names']:issues.append('body_names_or_order')
    expected={s['name']+'__'+name:(s['name'], np.asarray(point['pos_b_m']))
              for s in definition['segments'] for name,point in s['points'].items()}
    markers=model.getMarkerSet();observed={};points=[]
    for i in range(markers.getSize()):
        marker=markers.get(i);name=marker.getName();body=marker.getParentFrame().getName();local=vector(marker.get_location())
        observed[name]=(body,local)
        valid=name in expected and body==expected[name][0] and np.array_equal(local,expected[name][1])
        points.append({'name':name,'body':body,'literal_source_equal':bool(valid)})
        if not valid:issues.append('landmark:'+name)
    for name in set(expected)-set(observed):issues.append('missing_landmark:'+name)
    joints=model.getJointSet()
    if joints.getSize()!=len(tree['names']):issues.append('joint_count')
    else:
        for i,name in enumerate(tree['names']):
            joint=joints.get(i);parent=osim.PhysicalOffsetFrame.safeDownCast(joint.getParentFrame())
            child=osim.PhysicalOffsetFrame.safeDownCast(joint.getChildFrame())
            expected_parent='ground' if tree['parents'][i]<0 else tree['names'][tree['parents'][i]]
            valid=(parent is not None and child is not None
                and parent.getParentFrame().getName()==expected_parent and child.getParentFrame().getName()==name
                and np.array_equal(vector(parent.get_translation()),tree['parent_connector_m'][i])
                and np.array_equal(vector(child.get_translation()),tree['child_connector_m'][i])
                and np.array_equal(vector(parent.get_orientation()),np.zeros(3))
                and np.array_equal(vector(child.get_orientation()),np.zeros(3)))
            if not valid:issues.append('joint_frame:'+name)
    return {'status':'passed' if not issues else 'failed','issues':issues,
            'bodies':len(names),'landmarks':points,'point_count':len(expected),
            'comparison':'exact decoded float equality with independent original source definition; no fitted tolerance',
            'K_used':False}


def known_pose_audit(receipt,definition,precision,*,seed,random_states,step_rad,step_m):
    native=NativeOSIM(receipt);geometry=source_components(native.model,definition)
    tree=definition['tree'];q,root=known_states(len(tree['names']),seed,random_states,step_rad,step_m)
    reference=source_fk(tree['names'],tree['parents'],['XYZ']*len(tree['names']),
                        np.asarray(tree['parent_connector_m']),q,root)
    actual=native.evaluate(q,root);kinematics=compare_frames(actual,reference,tree['parents'],precision)
    markers=native.model.getMarkerSet();ordered=[]
    for segment in definition['segments']:
        for name,point in segment['points'].items():
            ordered.append((segment['name'],name,np.asarray(point['pos_b_m'])))
    point_actual=np.empty((len(q),len(ordered),3));point_expected=np.empty_like(point_actual)
    for t in range(len(q)):
        native.evaluate(q[t:t+1],root[t:t+1])
        for k,(body,name,local) in enumerate(ordered):
            point_actual[t,k]=vector(markers.get(body+'__'+name).getLocationInGround(native.state))
            f=reference[t,tree['names'].index(body)]
            point_expected[t,k]=f[:3,:3]@local+f[:3,3]
    errors=np.linalg.norm(point_actual-point_expected,axis=-1)
    responses=np.linalg.norm((point_actual[random_states:]-point_actual[0])
                             -(point_expected[random_states:]-point_expected[0]),axis=-1)
    maximum=float(errors.max());response=float(responses.max())
    return {'status':'passed' if geometry['status']=='passed' and kinematics['status']=='passed'
            and maximum<=precision.translation_m and response<=2*precision.translation_m else 'failed',
            'source_components':geometry,'known_kinematics':kinematics,'known_states':len(q),
            'point_checks':int(errors.size),'point_position_max_m':maximum,'point_response_max_m':response,
            'per_body_point_max_m':{body:float(errors[:,[k for k,x in enumerate(ordered) if x[0]==body]].max())
                                    for body in tree['names']},
            'precision':vars(precision),'K_used':False,'A_qualified':False}
