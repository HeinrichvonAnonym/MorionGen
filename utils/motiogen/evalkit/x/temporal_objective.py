"""Sparse full-marker and physical rotation-error-rate trajectory objective."""
import numpy as np
from scipy import sparse

from .solver import quadrature
from .wrench import clock


class OpticalTrajectoryObjective:
    def __init__(self,model,observed,times,optical_rotations,rotation_valid,angle_sigma,marker_sigma,static_rate,weight=1.,increment_scales=False):
        self.model=model;self.times=clock(times);self.observed=np.asarray(observed,float)
        self.rotation_valid=np.asarray(rotation_valid,bool);self.optical_rotations=np.asarray(optical_rotations,float)
        self.n=len(times);self.q=len(model.active);self.lower=model.lower;self.upper=model.upper;self.mask=np.isfinite(self.observed)
        self.nm=self.observed.shape[1];self.nb=self.optical_rotations.shape[1]
        if self.observed.shape!=(self.n,self.nm,3) or self.optical_rotations.shape!=(self.n,self.nb,3,3) or self.rotation_valid.shape!=(self.n,self.nb):raise ValueError('Matching source optical observations required')
        if not np.isfinite(self.optical_rotations[self.rotation_valid]).all() or np.any(np.asarray(angle_sigma)<=0) or min(marker_sigma,static_rate)<=0 or weight<0:raise ValueError('Positive optical scales and valid declared rotations required')
        self.safe_rotations=np.where(self.rotation_valid[:,:,None,None],self.optical_rotations,np.eye(3))
        duration=self.times[-1]-self.times[0];weights=quadrature(self.times)/duration
        self.position_weight=np.sqrt(weights)[:,None,None]*self.mask
        dt=np.diff(times);pair=self.rotation_valid[1:]&self.rotation_valid[:-1]
        denominator=np.sqrt(2) if increment_scales else 2.
        scale=marker_sigma/(denominator*np.asarray(angle_sigma)*static_rate)
        pair_weight=np.sqrt(dt/duration)[:,None]*pair*scale[None,:]*np.sqrt(weight)
        derivative=sparse.diags([-1/dt,1/dt],[0,1],shape=(self.n-1,self.n),format='csr')
        self.transport=sparse.diags(np.repeat(pair_weight,9,axis=1).ravel())@sparse.kron(derivative,sparse.eye(9*self.nb),format='csr')
        self.cached_x=None;self.cached_values=None

    def values(self,x):
        x=np.asarray(x).reshape(self.n,self.q)
        if self.cached_x is None or not np.array_equal(self.cached_x,x):
            values=[self.model.values(i,row)for i,row in enumerate(x)]
            p=np.array([v[0]for v in values]);r=np.array([v[1]for v in values]);error=np.swapaxes(self.safe_rotations,-1,-2)@r
            self.cached_x=x.copy();self.cached_values=(p,error)
        return self.cached_values

    def residual(self,x):
        positions,rotation_error=self.values(x)
        return np.r_[(np.where(self.mask,positions-self.observed,0.)*self.position_weight).ravel(),self.transport@rotation_error.ravel()]

    def jacobian(self,x):
        point_blocks=[];rotation_blocks=[]
        for i,row in enumerate(np.asarray(x).reshape(self.n,self.q)):
            p,r=self.model.jacobians(i,row)
            e=np.einsum('bij,bjkl->bikl',np.swapaxes(self.safe_rotations[i],-1,-2),r)
            point_blocks.append(p.reshape(3*self.nm,self.q));rotation_blocks.append(e.reshape(9*self.nb,self.q))
        point=sparse.diags(self.position_weight.ravel())@sparse.block_diag(point_blocks,format='csr')
        return sparse.vstack([point,self.transport@sparse.block_diag(rotation_blocks,format='csr')],format='csr')

    def costs(self,x):
        p,e=self.values(x);a=(np.where(self.mask,p-self.observed,0.)*self.position_weight).ravel();b=self.transport@e.ravel()
        return dict(marker_position_cost_m2=float(a@a),rotation_error_rate_cost_m2=float(b@b),total_cost_m2=float(a@a+b@b))
