"""All source bodies, including declared dependent bodies omitted by Nimble."""
from __future__ import annotations
import xml.etree.ElementTree as ET
import numpy as np
from .provided_motion import source_affine_couplers
from .provided_joint import dependent_source_joints


class NativeProvidedModel:
    def __init__(self,model_path,skeleton):
        self.skeleton=skeleton;self.coordinates=[d.getName() for d in skeleton.getDofs()]
        self.bodies=[b.get('name') for b in ET.parse(model_path).getroot().find('Model/BodySet/objects')]
        self.native_bodies=[skeleton.getBodyNode(i).getName() for i in range(skeleton.getNumBodyNodes())]
        self.missing=sorted(set(self.bodies)-set(self.native_bodies))
        if set(self.native_bodies)-set(self.bodies) or set(self.missing)-{'patella_r','patella_l'}:
            raise ValueError('Unverified source/native body correspondence')
        self.couplers=source_affine_couplers(model_path)
        self.dependent=dependent_source_joints(model_path,self.missing) if self.missing else []

    def evaluate(self,poses):
        poses=np.asarray(poses,float)
        if poses.ndim!=2 or poses.shape[1]!=len(self.coordinates) or not np.isfinite(poses).all():
            raise ValueError('Finite full native source coordinates required')
        frames=np.empty((len(poses),len(self.bodies),4,4))
        body_indices=[self.bodies.index(n) for n in self.native_bodies]
        bodies=[self.skeleton.getBodyNode(n) for n in self.native_bodies]
        for i,q in enumerate(poses):
            self.skeleton.setPositions(q)
            if not np.array_equal(np.asarray(self.skeleton.getPositions()),q):
                raise ValueError('Native engine changed original source coordinates')
            frames[i,body_indices]=np.stack([b.getWorldTransform().matrix() for b in bodies])
        coordinates={n:poses[:,i] for i,n in enumerate(self.coordinates)}
        for dependent,driver,slope,intercept in self.couplers:
            coordinates[dependent]=slope*coordinates[driver]+intercept
        for joint in self.dependent:
            frames[:,self.bodies.index(joint.child)]=(frames[:,self.bodies.index(joint.parent)]
                                                      @joint.relative(coordinates))
        return frames
