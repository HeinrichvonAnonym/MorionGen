"""Fixed-reference conditional load estimation; GT is not an estimator input."""
from dataclasses import dataclass
import time

import cvxpy as cp
import numpy as np
from scipy import sparse

from .wrench import WrenchSeries, clock
from .common import protocol


@dataclass
class Contact:
    description: dict
    active: np.ndarray
    reference: np.ndarray             # T,3 fixed support reference, not a predicted COP
    basis: np.ndarray                 # T,3,3; local z is outward support normal
    vertices: np.ndarray | None = None  # T,V,3 world sole/support intersection vertices
    friction: float = .8
    max_force_N: float | None = None
    max_moment_Nm: float | None = None


def cross_matrix(vector):
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def quadrature(times):
    dt = np.diff(times)
    return np.r_[dt[0]/2, (dt[:-1]+dt[1:])/2, dt[-1]/2]


def cross_expression(points,vectors):
    return cp.hstack([cp.reshape(cp.multiply(points[:,i],vectors[:,j])-cp.multiply(points[:,j],vectors[:,i]),(-1,1),order='C')
                      for i,j in ((1,2),(2,0),(0,1))])


def vertex_wrench_maps(vertices,reference,basis):
    """Sparse linear maps from local vertex forces to world contact wrenches."""
    count,nv,_=vertices.shape
    ti,vi,wi,li=np.indices((count,nv,3,3))
    rows=(3*ti+wi).ravel();columns=(3*(nv*ti+vi)+li).ravel()
    forces=np.broadcast_to(basis[:,None],(count,nv,3,3))
    offsets=vertices-reference[:,None]
    skew=np.zeros((count,nv,3,3))
    skew[:,:,0,1]=-offsets[:,:,2];skew[:,:,0,2]=offsets[:,:,1]
    skew[:,:,1,0]=offsets[:,:,2];skew[:,:,1,2]=-offsets[:,:,0]
    skew[:,:,2,0]=-offsets[:,:,1];skew[:,:,2,1]=offsets[:,:,0]
    moments=skew@basis[:,None]
    shape=(3*count,3*count*nv)
    return (sparse.coo_matrix((forces.ravel(),(rows,columns)),shape=shape).tocsr(),
            sparse.coo_matrix((moments.ravel(),(rows,columns)),shape=shape).tocsr())


def rotate_rows(basis,values):
    return cp.hstack([cp.reshape(cp.sum(cp.multiply(basis[:,i,:],values),axis=1),(-1,1),order='C') for i in range(3)])


def solve(times, required_force, required_moment, com, contacts, bw, height,
          candidate='physics', weight=0., joint_map=None, joint_offset=None):
    """SOCP with exact Coulomb cones at support vertices and explicit grasp wrenches.

    Joint prior uses p(q,qd,qdd, X) = joint_offset + joint_map @ X, with X the
    flattened per-contact [F/BW, M_reference/(BW*h)]. Map and offset must be
    built independently from the fixed reference/model in the user-registered
    three-dimensional subtree moment convention, not fitted to GT.
    """
    times = clock(times); count = len(times); nc = len(contacts)
    if nc < 1 or bw <= 0 or height <= 0:
        raise ValueError('Explicit contacts and positive physical normalizers required')
    force_target, moment_target, com = map(np.asarray, (required_force, required_moment, com))
    if any(a.shape != (count, 3) or not np.isfinite(a).all() for a in (force_target, moment_target, com)):
        raise ValueError('Invalid reference dynamics')
    families = {'physics', 'minimum_contact_wrench', 'minimum_contact_wrench_temporal',
                'minimum_joint_moment', 'minimum_joint_moment_temporal'}
    if candidate not in families or weight < 0 or (candidate == 'physics' and weight != 0):
        raise ValueError('Invalid registered candidate or prior weight')
    if candidate.startswith('minimum_joint') and (joint_map is None or joint_offset is None):
        raise ValueError('Joint moment prior requires a fixed-reference physical 3D moment map')
    constraints = []; forces = []; moments = []
    for contact in contacts:
        active = np.asarray(contact.active, bool)
        if active.shape != (count,) or contact.reference.shape != (count, 3) or contact.basis.shape != (count, 3, 3):
            raise ValueError('Contact geometry/state must be supplied at every reference time')
        if not np.isfinite(contact.reference).all() or not np.isfinite(contact.basis).all():
            raise ValueError('Missing support geometry is not a zero region')
        if not np.allclose(np.swapaxes(contact.basis, -1, -2) @ contact.basis, np.eye(3), atol=1e-7) or not np.allclose(np.linalg.det(contact.basis), 1):
            raise ValueError('Contact basis must be right-handed orthonormal')
        contact_type = contact.description.get('contact_type')
        if contact_type == 'unilateral_region':
            if contact.vertices is None or contact.vertices.shape[0] != count or contact.vertices.shape[2] != 3 or contact.friction <= 0:
                raise ValueError('Foot requires an explicit allowed support region and positive friction')
            if not np.isfinite(contact.vertices).all():raise ValueError('Missing support vertices')
            nv=contact.vertices.shape[1];local=cp.Variable((count*nv,3))
            constraints += [local[:,2]>=0,cp.norm(local[:,:2],axis=1)<=contact.friction*local[:,2]]
            inactive=np.repeat(~active,nv)
            if inactive.any():constraints.append(local[inactive]==0)
            af,am=vertex_wrench_maps(contact.vertices,contact.reference,contact.basis)
            # Dimensionless internal force variables avoid a frame-count/BW
            # conditioning problem. The represented physical wrench is unchanged.
            force=bw*cp.reshape(af@cp.vec(local,order='C'),(count,3),order='C')
            moment=bw*cp.reshape(am@cp.vec(local,order='C'),(count,3),order='C')
        elif contact.description['kind'] == 'hand' and contact_type == 'grasp':
            local_force = cp.Variable((count, 3)); local_moment = cp.Variable((count, 3))
            if (~active).any():constraints += [local_force[~active]==0,local_moment[~active]==0]
            if contact.max_force_N is not None:constraints.append(cp.norm(local_force,axis=1)<=contact.max_force_N/bw)
            if contact.max_moment_Nm is not None:constraints.append(cp.norm(local_moment,axis=1)<=contact.max_moment_Nm/(bw*height))
            force=bw*rotate_rows(contact.basis,local_force);moment=bw*height*rotate_rows(contact.basis,local_moment)
        else:
            raise ValueError('Explicit contact_type required: unilateral_region or hand grasp')
        forces.append(force); moments.append(moment)
    net_force = sum(forces)
    net_moment = sum(moments[c]+cross_expression(contacts[c].reference-com,forces[c]) for c in range(nc))
    duration_weights = quadrature(times) / (times[-1]-times[0])
    balance = cp.sum(cp.multiply(duration_weights[:, None], cp.square((net_force-force_target)/bw)))
    balance += cp.sum(cp.multiply(duration_weights[:, None], cp.square((net_moment-moment_target)/(bw*height))))
    x = cp.hstack([v for pair in zip([f/bw for f in forces], [m/(bw*height) for m in moments]) for v in pair])
    prior = 0.
    if candidate.startswith('minimum_contact'):
        physical = x
    elif candidate.startswith('minimum_joint'):
        # Matrices map normalized spatial loads to normalized net joint moments.
        if joint_map.shape[0] != count or joint_map.shape[2] != 6*nc or joint_offset.shape != joint_map.shape[:2]:
            raise ValueError('Fixed joint map dimensions mismatch')
        mapping=sparse.block_diag(joint_map,format='csr')
        physical=joint_offset+cp.reshape(mapping@cp.vec(x,order='C'),joint_offset.shape,order='C')
    else:
        physical = None
    if physical is not None:
        prior = cp.sum(cp.multiply(duration_weights[:, None], cp.square(physical)))
        if candidate.endswith('_temporal'):
            # Integral of (d physical/dt)^2, divided by duration, using SI seconds.
            prior += cp.sum(cp.multiply(1/(np.diff(times)*(times[-1]-times[0]))[:, None],
                                        cp.square(physical[1:]-physical[:-1])))
    problem = cp.Problem(cp.Minimize(balance + weight*prior), constraints)
    started = time.monotonic()
    tolerance=protocol()['engineering_defaults'].get('conic_solver_tolerance',1e-10)
    problem.solve(solver='CLARABEL',tol_gap_abs=tolerance,tol_gap_rel=tolerance,tol_feas=tolerance,max_iter=200)
    if problem.status not in ('optimal', 'optimal_inaccurate') or any(f.value is None for f in forces):
        raise RuntimeError('Contact solve failed: ' + str(problem.status))
    f = np.stack([v.value for v in forces], axis=1); m = np.stack([v.value for v in moments], axis=1)
    reference = np.stack([c.reference for c in contacts], axis=1)
    result = WrenchSeries(times, f, m, reference, np.ones((count, nc), bool), np.ones((count, nc), bool),
        [c.description for c in contacts], dict(candidate=candidate, prior_weight=weight, solver=problem.status,
        elapsed_s=time.monotonic()-started, balance_cost=float(balance.value),solver_tolerance=tolerance,
        internal_variable_scaling='F/BW and grasp M/(BW*height); SI outputs',
        grasp_capacity_verified=False, unbounded_grasps=[c.description['id'] for c in contacts
            if c.description['kind'] == 'hand' and (c.max_force_N is None or c.max_moment_Nm is None)])).validate()
    residual_force = force_target - f.sum(axis=1)
    residual_moment = moment_target - result.about(com[:, None]).sum(axis=1)
    return result, residual_force, residual_moment
