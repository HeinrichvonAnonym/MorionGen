"""Same registered SOCP, with supplied inactive contact variables eliminated.

Original solver remains available unchanged for all previous receipts. This
parameterization removes exact known zeros, not physical constraints or priors.
"""
import time
import cvxpy as cp
import numpy as np
from scipy import sparse

from .common import protocol
from .solver import cross_expression,quadrature,rotate_rows,vertex_wrench_maps
from .wrench import WrenchSeries,clock


def solve(times,required_force,required_moment,com,contacts,bw,height,candidate='physics',weight=0.,joint_map=None,joint_offset=None):
    times=clock(times);n=len(times);nc=len(contacts);f_target,m_target,com=map(np.asarray,(required_force,required_moment,com))
    if not nc or min(bw,height)<=0 or any(a.shape!=(n,3) or not np.isfinite(a).all() for a in [f_target,m_target,com]):raise ValueError('Fixed finite reference dynamics and explicit contacts required')
    families={'physics','minimum_contact_wrench','minimum_contact_wrench_temporal','minimum_joint_moment','minimum_joint_moment_temporal'}
    if candidate not in families or weight<0 or candidate=='physics' and weight!=0:raise ValueError('Unregistered objective')
    constraints=[];forces=[];moments=[];eliminated=0;variables=[]
    for c in contacts:
        active=np.asarray(c.active,bool)
        if active.shape!=(n,) or c.reference.shape!=(n,3) or c.basis.shape!=(n,3,3) or not np.isfinite(c.reference).all() or not np.isfinite(c.basis).all():raise ValueError('Incomplete contact geometry/state')
        if not np.allclose(np.swapaxes(c.basis,-1,-2)@c.basis,np.eye(3),atol=1e-7) or not np.allclose(np.linalg.det(c.basis),1.):raise ValueError('Contact frame must be right-handed orthonormal')
        if c.description.get('contact_type')=='unilateral_region':
            if c.vertices is None or c.vertices.shape[0]!=n or c.vertices.shape[2]!=3 or not np.isfinite(c.vertices).all() or c.friction<=0:raise ValueError('Explicit finite unilateral support region required')
            nv=c.vertices.shape[1];eliminated+=int((~active).sum())*nv*3
            if active.any():
                local=cp.Variable((int(active.sum())*nv,3));variables.append(local)
                constraints.extend([local[:,2]>=0,cp.norm(local[:,:2],axis=1)<=c.friction*local[:,2]])
                columns=np.flatnonzero(np.repeat(active,nv*3));af,am=vertex_wrench_maps(c.vertices,c.reference,c.basis)
                force=bw*cp.reshape(af[:,columns]@cp.vec(local,order='C'),(n,3),order='C')
                moment=bw*cp.reshape(am[:,columns]@cp.vec(local,order='C'),(n,3),order='C')
            else:force=cp.Constant(np.zeros((n,3)));moment=cp.Constant(np.zeros((n,3)))
        elif c.description['kind']=='hand' and c.description.get('contact_type')=='grasp':
            eliminated+=int((~active).sum())*6
            if active.any():
                lf=cp.Variable((int(active.sum()),3));lm=cp.Variable((int(active.sum()),3));variables.extend([lf,lm])
                if c.max_force_N is not None:constraints.append(cp.norm(lf,axis=1)<=c.max_force_N/bw)
                if c.max_moment_Nm is not None:constraints.append(cp.norm(lm,axis=1)<=c.max_moment_Nm/(bw*height))
                scatter=sparse.coo_matrix((np.ones(int(active.sum())),(np.flatnonzero(active),np.arange(int(active.sum())))),shape=(n,int(active.sum()))).tocsr()
                force=bw*(scatter@rotate_rows(c.basis[active],lf));moment=bw*height*(scatter@rotate_rows(c.basis[active],lm))
            else:force=cp.Constant(np.zeros((n,3)));moment=cp.Constant(np.zeros((n,3)))
        else:raise ValueError('Declare unilateral region or hand grasp')
        forces.append(force);moments.append(moment)
    total_f=sum(forces);total_m=sum(moments[i]+cross_expression(c.reference-com,forces[i]) for i,c in enumerate(contacts))
    duration=times[-1]-times[0];weights=quadrature(times)/duration
    balance=cp.sum(cp.multiply(weights[:,None],cp.square((total_f-f_target)/bw)))+cp.sum(cp.multiply(weights[:,None],cp.square((total_m-m_target)/(bw*height))))
    x=cp.hstack([v for f,m in zip(forces,moments) for v in [f/bw,m/(bw*height)]])
    if candidate.startswith('minimum_contact'):physical=x
    elif candidate.startswith('minimum_joint'):
        if joint_map is None or joint_offset is None or joint_map.shape[0]!=n or joint_map.shape[2]!=6*nc or joint_offset.shape!=joint_map.shape[:2]:raise ValueError('Physical fixed-reference joint map required')
        physical=joint_offset+cp.reshape(sparse.block_diag(joint_map,format='csr')@cp.vec(x,order='C'),joint_offset.shape,order='C')
    else:physical=None
    prior=0.
    if physical is not None:
        prior=cp.sum(cp.multiply(weights[:,None],cp.square(physical)))
        if candidate.endswith('_temporal'):prior+=cp.sum(cp.multiply(1/(np.diff(times)*duration)[:,None],cp.square(physical[1:]-physical[:-1])))
    problem=cp.Problem(cp.Minimize(balance+weight*prior),constraints);tolerance=protocol()['engineering_defaults']['conic_solver_tolerance'];tick=time.monotonic()
    problem.solve(solver='CLARABEL',tol_gap_abs=tolerance,tol_gap_rel=tolerance,tol_feas=tolerance,max_iter=200)
    if problem.status not in ('optimal','optimal_inaccurate') or any(f.value is None for f in forces):raise RuntimeError('Active-variable solve failed: '+str(problem.status))
    violation=max((float(np.max(c.violation())) for c in constraints),default=0.)
    if violation>1e-8:raise RuntimeError('Active-variable primal feasibility failed')
    f=np.stack([v.value for v in forces],axis=1);m=np.stack([v.value for v in moments],axis=1)
    result=WrenchSeries(times,f,m,np.stack([c.reference for c in contacts],axis=1),np.ones((n,nc),bool),np.ones((n,nc),bool),[c.description for c in contacts],
        dict(candidate=candidate,prior_weight=weight,solver=problem.status,implementation='same_SOCP_active_variable_elimination_v1',
            eliminated_exact_zero_scalar_variables=eliminated,balance_cost=float(balance.value),objective_cost=float(problem.value),
            maximum_normalized_constraint_violation=violation,solver_tolerance=tolerance,elapsed_s=time.monotonic()-tick,
            objective_and_physical_constraints_unchanged=True,grasp_capacity_verified=False,
            nonunique_solution_caveat='Identical objective/feasible set does not guarantee identical contact loads when the optimum is nonunique; no GT-based tie selection')).validate()
    return result,f_target-f.sum(axis=1),m_target-result.about(com[:,None]).sum(axis=1)
