"""Explicit world conventions independent of anatomical/local frame choices."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class WorldMapping:
    source_up: str
    target_up: str
    basis: np.ndarray

    def __post_init__(self):
        b=np.array(self.basis,float,copy=True)
        if self.source_up not in 'XYZ' or self.target_up not in 'XYZ' or len(self.source_up)!=1 or len(self.target_up)!=1:
            raise ValueError('Explicit positive world up axis required')
        # Current sources use signed permutations. Keeping this exact excludes
        # empirical scene alignment, reflection and accidental scale fitting.
        if b.shape!=(3,3) or not np.isin(b,[-1,0,1]).all() or not np.array_equal(b.T@b,np.eye(3)) or np.linalg.det(b)!=1:
            raise ValueError('World basis must be an exact proper signed permutation')
        if not np.array_equal(b@np.eye(3)['XYZ'.index(self.source_up)],np.eye(3)['XYZ'.index(self.target_up)]):
            raise ValueError('Basis disagrees with the declared world up axes')
        b.flags.writeable=False;object.__setattr__(self,'basis',b)

    def points(self, points):
        value=np.asarray(points)
        if value.shape[-1:]!=(3,):raise ValueError('Three-dimensional points required')
        return value@self.basis.T

    def frames(self, frames):
        result=np.array(frames,float,copy=True)
        if result.shape[-2:]!=(4,4):raise ValueError('SE3 frame layout required')
        result[...,:3,:3]=self.basis@result[...,:3,:3]
        result[...,:3,3]=self.points(result[...,:3,3])
        return result

    def coordinates(self, angles_rad, root_m, root_order):
        q=np.array(angles_rad,float,copy=True);p=np.asarray(root_m,float)
        if q.ndim!=3 or q.shape[-1]!=3 or p.shape!=(len(q),3) or not np.isfinite(q).all() or not np.isfinite(p).all():
            raise ValueError('Finite paired native coordinates required')
        root_rotation=Rotation.from_euler(root_order,q[:,0]).as_matrix()
        q[:,0]=Rotation.from_matrix(self.basis@root_rotation).as_euler(root_order)
        return q,self.points(p)

    def as_dict(self):
        return {'source_up':self.source_up,'OSIM_up':self.target_up,'world_basis_change':self.basis.tolist(),
                'local_joint_frames':'unchanged; only the root/global frames are left multiplied',
                'estimated_from_motion':False}
