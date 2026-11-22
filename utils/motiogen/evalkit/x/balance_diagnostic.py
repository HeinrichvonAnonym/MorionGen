"""Exact time-separable foot equilibrium and registered physical priors.

These registered objectives have no temporal term. Positive quadrature
weights do not change its per-frame minimizers. Inactive contacts introduce no
variables or zero-radius SOCs. This is a numerical factorization, not a new
behavior prior or a candidate selected by GT.
"""
from collections import Counter
import time

import cvxpy as cp
import numpy as np

from .common import protocol
from .solver import vertex_wrench_maps,quadrature
from .wrench import WrenchSeries,clock


def solve(times,required_force,required_moment,com,contacts,bw,height,candidate='physics',weight=0.,joint_map=None,joint_offset=None,*,learned_mean=None,learned_whitener=None,pelvis_rotation=None,balance_weight=1.):
    times=clock(times);count=len(times);nc=len(contacts);cache={};statuses=Counter();started=time.monotonic();cold_retries=[]
    if bw<=0 or height<=0 or not contacts:raise ValueError('Independent normalizers and explicit contacts required')
    if candidate not in ('physics','minimum_contact_wrench','minimum_joint_moment','learned_wrench')or weight<0 or candidate=='physics'and weight!=0:
        raise ValueError('Only time-separable registered objectives can use this factorization')
    learned=candidate=='learned_wrench'
    if learned:
        if nc!=2 or learned_mean is None or learned_whitener is None or pelvis_rotation is None or learned_mean.shape!=(count,12) or learned_whitener.shape!=(12,12) or pelvis_rotation.shape!=(count,3,3) or balance_weight not in (0.,1.) or weight<=0:
            raise ValueError('Complete learned physical-wrench prior and registered balance mode required')
        if not all(np.isfinite(a).all() for a in (learned_mean,learned_whitener,pelvis_rotation)) or not np.allclose(pelvis_rotation.swapaxes(-1,-2)@pelvis_rotation,np.eye(3),atol=1e-7) or not np.allclose(np.linalg.det(pelvis_rotation),1.):raise ValueError('Invalid learned prior or pelvis frame')
    elif balance_weight!=1. or any(a is not None for a in (learned_mean,learned_whitener,pelvis_rotation)):
        raise ValueError('Learned options cannot alter registered original physical objectives')
    if candidate=='minimum_joint_moment'and(joint_map is None or joint_offset is None or joint_map.shape[0]!=count or joint_map.shape[2]!=6*nc or joint_offset.shape!=joint_map.shape[:2]):
        raise ValueError('Complete physical fixed-reference joint map required')
    force=np.zeros((count,nc,3));moment=np.zeros_like(force);references=np.stack([c.reference for c in contacts],axis=1)
    for c in contacts:
        if c.description['kind']!='foot' or c.description.get('contact_type')!='unilateral_region':raise ValueError('This exact factorization currently certifies foot regions only')
        if c.vertices.shape[0]!=count or c.active.shape!=(count,) or c.friction<=0:raise ValueError('Incomplete foot geometry/contact input')
        if not np.isfinite(c.vertices).all() or not np.allclose(np.swapaxes(c.basis,-1,-2)@c.basis,np.eye(3),atol=1e-7) or not np.allclose(np.linalg.det(c.basis),1.):raise ValueError('Invalid declared foot frame')
    tolerance=protocol()['engineering_defaults']['conic_solver_tolerance'];maximum_violation=0.
    for t in range(count):
        active=tuple(i for i,c in enumerate(contacts) if c.active[t])
        if not active:statuses['analytical_zero_no_contact']+=1;continue
        counts=[contacts[i].vertices.shape[1] for i in active];nv=sum(counts)
        if active not in cache:
            local=cp.Variable((nv,3));matrix=cp.Parameter((6,3*nv));target=cp.Parameter(6)
            mu=np.concatenate([np.full(n,contacts[i].friction) for i,n in zip(active,counts)])
            constraints=[local[:,2]>=0,cp.norm(local[:,:2],axis=1)<=cp.multiply(mu,local[:,2])]
            objective=cp.sum_squares(matrix@cp.vec(local,order='C')-target)
            prior_matrix=prior_offset=None
            if candidate!='physics':
                dim=6*nc if candidate in ('minimum_contact_wrench','learned_wrench')else joint_map.shape[1]
                prior_matrix=cp.Parameter((dim,3*nv));prior_offset=cp.Parameter(dim)
                objective+=weight*cp.sum_squares(prior_matrix@cp.vec(local,order='C')+prior_offset)
            cache[active]=(cp.Problem(cp.Minimize(objective),constraints),local,matrix,target,constraints,prior_matrix,prior_offset)
        problem,local,matrix,target,constraints,prior_matrix,prior_offset=cache[active];blocks=[];maps=[]
        for i in active:
            c=contacts[i]
            af,am=vertex_wrench_maps(c.vertices[t:t+1],com[t:t+1],c.basis[t:t+1]);blocks.append(np.vstack([af.toarray(),am.toarray()/height]))
            maps.append(vertex_wrench_maps(c.vertices[t:t+1],c.reference[t:t+1],c.basis[t:t+1]))
        matrix.value=np.sqrt(balance_weight)*np.hstack(blocks);target.value=np.sqrt(balance_weight)*np.r_[required_force[t]/bw,required_moment[t]/(bw*height)]
        if prior_matrix is not None:
            # This maps the same local vertex forces to physical F/BW and
            # fixed-contact-reference M/(BW*height), including inactive zeros.
            load_map=np.zeros((6*nc,3*nv));column=0
            for i,n,(af,am)in zip(active,counts,maps):
                load_map[6*i:6*i+6,column:column+3*n]=np.vstack([af.toarray(),am.toarray()/height]);column+=3*n
            if learned:
                axes=np.zeros((12,12))
                for j in range(4):axes[3*j:3*j+3,3*j:3*j+3]=pelvis_rotation[t].T
                prior_matrix.value=learned_whitener@axes@load_map;prior_offset.value=-learned_whitener@learned_mean[t]
            elif candidate=='minimum_contact_wrench':prior_matrix.value=load_map;prior_offset.value=np.zeros(6*nc)
            else:prior_matrix.value=joint_map[t]@load_map;prior_offset.value=joint_offset[t]
        problem.solve(solver='CLARABEL',tol_gap_abs=tolerance,tol_gap_rel=tolerance,tol_feas=tolerance,max_iter=200,warm_start=True)
        usable=problem.status in ('optimal','optimal_inaccurate')and local.value is not None
        violation=max(float(np.max(c.violation()))for c in constraints)if usable else float('inf')
        if not usable or violation>1e-8:
            retry=dict(frame=t,time_s=float(times[t]),warm_status=problem.status,warm_violation=violation if np.isfinite(violation)else None)
            # Parameter-update warm starts can be numerically fragile on cone
            # boundaries. A fresh numerical solve retains the exact same
            # objective, limits, constraints, 200-iteration budget and tolerance.
            # Retry solely on mathematical validity, never measurement error.
            problem.solve(solver='CLARABEL',tol_gap_abs=tolerance,tol_gap_rel=tolerance,tol_feas=tolerance,max_iter=200,warm_start=False)
            usable=problem.status in ('optimal','optimal_inaccurate')and local.value is not None
            violation=max(float(np.max(c.violation()))for c in constraints)if usable else float('inf')
            retry.update(cold_status=problem.status,cold_violation=violation if np.isfinite(violation)else None);cold_retries.append(retry)
        if not usable:raise RuntimeError('Per-frame contact solve failed at source index '+str(t)+': '+str(problem.status))
        maximum_violation=max(maximum_violation,violation)
        if violation>1e-8:raise RuntimeError(f'Per-frame contact primal feasibility failed at {t}: violation {violation:.12g}; strict limit 1e-8; cold retry retained')
        start=0
        for i,n,(af,am) in zip(active,counts,maps):
            x=local.value[start:start+n].ravel();force[t,i]=bw*(af@x);moment[t,i]=bw*(am@x);start+=n
        statuses[problem.status]+=1
    normalized_loads=np.concatenate([np.c_[force[:,i]/bw,moment[:,i]/(bw*height)]for i in range(nc)],axis=1)
    weighted=quadrature(times)/(times[-1]-times[0])
    balance_rows=np.sum(((required_force-force.sum(axis=1))/bw)**2,axis=1)
    moment_sum=sum(moment[:,i]+np.cross(references[:,i]-com,force[:,i])for i in range(nc))
    balance_rows+=np.sum(((required_moment-moment_sum)/(bw*height))**2,axis=1)
    physical=normalized_loads if candidate=='minimum_contact_wrench'else joint_offset+np.einsum('tij,tj->ti',joint_map,normalized_loads)if candidate=='minimum_joint_moment'else None
    if learned:
        loads=normalized_loads.reshape(count,4,3)
        local=np.einsum('tji,tcj->tci',pelvis_rotation,loads).reshape(count,12)
        physical=(local-learned_mean)@learned_whitener.T
    prior_cost=float(weighted@np.sum(physical**2,axis=1))if physical is not None else 0.
    balance_cost=float(weighted@balance_rows)
    result=WrenchSeries(times,force,moment,references,np.ones((count,nc),bool),np.ones((count,nc),bool),[c.description for c in contacts],
        dict(candidate=candidate,prior_weight=weight,implementation='exact_time_separable_active_variable_elimination_v3',
            no_behavior_prior=candidate=='physics',contact_constraints_unchanged=True,tolerance=tolerance,solver_status_counts=dict(statuses),
            cold_start_retries=cold_retries,cold_start_retry_policy='One same-objective cold retry only after unusable status or strict primal failure; no GT/error-based solver selection',
            balance_cost=balance_cost,balance_weight=balance_weight,physical_prior_cost=prior_cost,objective_cost=balance_weight*balance_cost+weight*prior_cost,
            maximum_normalized_constraint_violation=maximum_violation,elapsed_s=time.monotonic()-started,
            meaning='Exact factorization for a time-local registered objective; per-contact solution need not match another optimizer when the minimizer is nonunique',
            positive_quadrature_weights_do_not_change_per_frame_minimizers=True)).validate()
    return result,required_force-force.sum(axis=1),required_moment-result.about(com[:,None]).sum(axis=1)
