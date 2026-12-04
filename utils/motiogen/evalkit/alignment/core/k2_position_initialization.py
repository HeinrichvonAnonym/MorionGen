"""Deterministic position-only seed from current D and frozen target geometry.

These are numerical seeds, not independent SO(3) observations. No reference,
lookahead, pose candidates or fitting objective changes are introduced.
"""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from .continuity_projection_v3_1 import MaskSafeProjector,safe_observation


def triad(up,right):
    up=np.asarray(up);right=np.asarray(right)
    y=up/np.maximum(np.linalg.norm(up,axis=-1,keepdims=True),1e-12)
    z=right-y*np.sum(y*right,axis=-1,keepdims=True)
    valid=(np.linalg.norm(up,axis=-1)>1e-10)&(np.linalg.norm(z,axis=-1)>1e-10)
    z=z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
    return np.stack([np.cross(y,z),y,z],axis=-1),valid


def swing(rotation,vector,direction):
    a=rotation@vector;a/=np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
    b=direction/np.maximum(np.linalg.norm(direction,axis=-1,keepdims=True),1e-12)
    cross=np.cross(a,b);sin=np.linalg.norm(cross,axis=-1);cos=np.clip(np.sum(a*b,axis=-1),-1,1)
    axis=cross/np.maximum(sin[:,None],1e-12)
    for i in np.flatnonzero((sin<1e-12)&(cos<0)):
        v=np.cross(a[i],np.eye(3)[np.argmin(abs(a[i]))]);axis[i]=v/np.linalg.norm(v)
    return Rotation.from_rotvec(axis*np.arctan2(sin,cos)[:,None]).as_matrix()@rotation


class PositionGeometrySeed(MaskSafeProjector):
    def __init__(self,projector):
        super().__init__(projector)
        x=np.array([[self.fk.defaults[self.fk.index[n]] for n in self.fk.free]])
        _,self.neutral=self.p.canonical(x,np.eye(3)[None]);self.neutral=self.neutral[0]
        self.body_R,self.body_P=self.fk.forward(x)
        self.joints={j['name']:j for j in self.fk.joints}

    def initialize(self,record):
        r=safe_observation(record);x=super().initialize(r);P=r['frames'][...,:3,3];pv=r['position_valid']
        only_positions=~r['rotation_valid'].any(1);fk=self.fk;n=len(P)
        pelvis=np.broadcast_to(np.eye(3),(n,3,3)).copy();thorax=pelvis.copy()
        def angles(matrix):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',UserWarning);return Rotation.from_matrix(matrix).as_euler('ZXY')
        def put(names,values,valid):
            for k,name in enumerate(names):x[valid,fk.fi[name]]=values[valid,k]
        def orientation(ids,up,right):
            observed,ok=triad(P[:,up[1]]-P[:,up[0]],P[:,right[1]]-P[:,right[0]])
            neutral,rest_ok=triad(self.neutral[up[1]]-self.neutral[up[0]],self.neutral[right[1]]-self.neutral[right[0]])
            valid=only_positions&pv[:,ids].all(1)&ok&rest_ok
            result=np.broadcast_to(np.eye(3),(n,3,3)).copy();result[valid]=observed[valid]@neutral.T
            return result,valid
        pelvis,pelvis_valid=orientation([0,1,9,10],(0,1),(9,10))
        thorax,thorax_valid=orientation([0,1,3,4],(0,1),(3,4))
        put(['pelvis_tilt','pelvis_list','pelvis_rotation'],angles(pelvis),pelvis_valid)
        put(['lumbar_extension','lumbar_bending','lumbar_rotation'],angles(pelvis.transpose(0,2,1)@thorax),pelvis_valid&thorax_valid)
        for side,label in [('l',0),('r',1)]:
            for prefix,joint,parent,valid,prox,dist,names in [
                ('hip','hip_'+side,pelvis,pelvis_valid,9+label,11+label,['flexion','adduction','rotation']),
                ('arm','acromial_'+side,thorax,thorax_valid,3+label,5+label,['flex','add','rot'])]:
                j=self.joints[joint];rp0=self.body_R[j['parent']][0];rc0=self.body_R[j['child']][0]
                bone=rc0.T@(self.neutral[dist]-self.neutral[prox]);direction=P[:,dist]-P[:,prox]
                ok=valid&pv[:,[prox,dist]].all(1)&(np.linalg.norm(direction,axis=-1)>1e-10)
                # One minimal-swing numerical gauge; no axial observation bit.
                desired=swing(parent@rp0.T@rc0,bone,direction)
                relative=j['rp'].T@parent.transpose(0,2,1)@desired@j['rc']
                e=angles(relative)
                if side=='l':e[:,1:]*=-1
                put([prefix+'_'+name+'_'+side for name in names],e,ok)
        return np.clip(x,fk.lo,fk.hi)
