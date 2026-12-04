"""Approved scalar ROM semantics from original model geometry, without K.

The knee anatomical angle is a signed projected angle of three model-declared
joint centres; it is not generally the coordinate value. Foot features use
the approved anatomical sign of the original pin axis. Source functions and
both fixed joint frames remain explicit. No motion extrema define a limit.
"""
from __future__ import annotations
import xml.etree.ElementTree as ET
import numpy as np
from ..alignment.provided_joint import DependentJoint, SourcePinJoint, offset_frame


def original_joint_nodes(path):
    return {node.get('name'):node for node in ET.parse(path).getroot().findall('.//JointSet/objects/*')}


def frame_for(node,side):
    frames={f.get('name'):f for f in node.findall('frames/PhysicalOffsetFrame')}
    return frames[node.findtext('socket_'+side+'_frame')]


class SourceKnee:
    def __init__(self,path,spec,side):
        nodes=original_joint_nodes(path);s=spec['sides'][side]
        self.driver=s['knee_coordinate'];self.joint=DependentJoint(nodes[s['knee']])
        hip=frame_for(nodes[s['hip']],'child');ankle=frame_for(nodes[s['ankle']],'parent')
        self.hip_offset,_=offset_frame(hip);self.ankle_offset,_=offset_frame(ankle)
        if (hip.findtext('socket_parent').rsplit('/',1)[-1]!=self.joint.parent
                or ankle.findtext('socket_parent').rsplit('/',1)[-1]!=self.joint.child
                or {a[2] for a in self.joint.axes if a[2]}!={self.driver}):
            raise ValueError('One independently driven, source-connected knee required')
        # Match the already approved positive-flexion convention using its
        # prescribed coordinate, never an observed motion or fitted output.
        self.sign=1.
        known=float(np.radians(s['flexed_deg']['hip']))
        angle=float(self.angle(known))
        if angle==0:raise ValueError('Approved flexed pose cannot determine sign')
        self.sign=float(np.sign(angle))

    def centres(self,q):
        t=self.joint.relative({self.driver:np.asarray(q,float)})
        a=np.broadcast_to(self.hip_offset,t.shape[:-2]+(3,))
        b=t[...,:3,3]+t[...,:3,:3]@self.joint.child_offset
        c=t[...,:3,3]+t[...,:3,:3]@self.ankle_offset
        return a,b,c

    def angle(self,q):
        a,b,c=self.centres(q);u=b-a;v=c-b
        if np.any(np.linalg.norm(u[...,:2],axis=-1)==0) or np.any(np.linalg.norm(v[...,:2],axis=-1)==0):
            raise ValueError('Projected knee angle is unidentifiable')
        return self.sign*np.arctan2(u[...,0]*v[...,1]-u[...,1]*v[...,0],
                                   u[...,0]*v[...,0]+u[...,1]*v[...,1])


class SourceFootPin:
    def __init__(self,path,feature,side):
        if feature not in ('ankle','subtalar','mtp') or side not in ('r','l'):
            raise ValueError('Approved named scalar feature and side required')
        self.joint=SourcePinJoint(original_joint_nodes(path)[feature+'_'+side])
        # An angular axis is an axial vector: under left-right reflection M,
        # use det(M) M a, not the polar-vector reflection M a.
        axis=self.joint.parent_rotation[:,2]
        if side=='l':axis=np.diag([-1.,-1.,1.])@axis
        component=axis[0 if feature=='subtalar' else 2]
        if component==0:raise ValueError('Source axis has no approved anatomical sign')
        self.sign=float(np.sign(component));self.axis_after_side_convention=axis

    def angle(self,q):
        q=np.asarray(q,float)
        if not np.isfinite(q).all():raise ValueError('Finite original pin coordinate required')
        return self.sign*q


def interval_verdict(angle_rad,interval_rad,error_rad):
    """Any bounded uncertainty overlaps the boundary -> unknown, never outside."""
    a=np.asarray(angle_rad,float);bounds=np.asarray(interval_rad,float)
    if (bounds.shape!=(2,) or bounds[0]>=bounds[1] or not np.isfinite(bounds).all()
            or not np.isfinite(a).all() or not np.isfinite(error_rad) or error_rad<0):
        raise ValueError('Finite ordered approved interval and nonnegative numerical bound required')
    low=np.nextafter(a-error_rad,-np.inf);high=np.nextafter(a+error_rad,np.inf)
    inside=(low>=bounds[0])&(high<=bounds[1]);outside=(high<bounds[0])|(low>bounds[1])
    return np.where(outside,'outside',np.where(inside,'inside','unknown'))
