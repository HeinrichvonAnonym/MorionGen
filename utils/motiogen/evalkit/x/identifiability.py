"""Physical contact-wrench span diagnostic, not vertex-coefficient nullity."""
import numpy as np

from .solver import cross_matrix


def balance_spans(contacts,com,height):
    ranks=[];nullities=[];contact_ranks=[]
    for t,center in enumerate(com):
        blocks=[];local_ranks=[]
        for contact in contacts:
            if not contact.active[t]:local_ranks.append(0);continue
            if contact.description['contact_type']=='grasp':
                span=np.eye(6)
            else:
                # Remove internal vertex discretization redundancies before
                # asking whether *physical contact wrenches* are observable.
                a=np.hstack([np.vstack([np.eye(3),cross_matrix(p-contact.reference[t])/height]) for p in contact.vertices[t]])
                u,s,_=np.linalg.svd(a,full_matrices=False)
                rank=int(np.sum(s>max(a.shape)*np.finfo(float).eps*s[0]));span=u[:,:rank]
            local_ranks.append(span.shape[1])
            mapping=np.block([[np.eye(3),np.zeros((3,3))],[cross_matrix(contact.reference[t]-center)/height,np.eye(3)]])
            blocks.append(mapping@span)
        a=np.hstack(blocks) if blocks else np.zeros((6,0))
        rank=int(np.linalg.matrix_rank(a)) if blocks else 0
        ranks.append(rank);nullities.append(sum(local_ranks)-rank);contact_ranks.append(local_ranks)
    return dict(balance_rank=ranks,physical_contact_wrench_nullity=nullities,contact_span_ranks=contact_ranks,
        interpretation='Linear contact-wrench span only. Unilateral/friction bounds can reduce feasible directions at cone boundaries. Positive nullity is an identifiability warning, not proof that any arbitrary alternative is feasible.',
        no_vertex_coefficient_effort_interpretation=True)


def fixed_force_cop_ranges(contacts,force,moment,com,bw,frame):
    """Feasible COP ranges while every contact force and net moment stay fixed.

    Diagnostic only: the held forces/moments come from a feasible physics-only
    solution, never from GT. Bounds use the same vertex friction cones. Other
    contacts' COP/free moments can compensate, so bounds are marginal ranges,
    not one simultaneously achievable box or a confidence interval.
    """
    import cvxpy as cp
    variables=[];forces=[];moments=[];constraints=[]
    for c,contact in enumerate(contacts):
        if contact.description['contact_type']!='unilateral_region':raise ValueError('COP ranges apply to foot regions only')
        vertices=contact.vertices[frame];basis=contact.basis[frame]
        local=cp.Variable((len(vertices),3));world=local@basis.T
        constraints.extend([local[:,2]>=0,cp.norm(local[:,:2],axis=1)<=contact.friction*local[:,2]])
        if not contact.active[frame]:constraints.append(local==0)
        forces.append(cp.sum(world,axis=0));variables.append(local)
        offsets=vertices-com[frame]
        moments.append(cp.hstack([cp.sum(cp.multiply(offsets[:,i],world[:,j])-cp.multiply(offsets[:,j],world[:,i])) for i,j in [(1,2),(2,0),(0,1)]]))
        # Explicit numerical equality tolerance in normalized units; no physical
        # residual budget is introduced or estimated from measurement errors.
        constraints.append(cp.abs(forces[-1]-force[frame,c]/bw)<=1e-9)
    net_moment=np.sum(moment[frame]+np.cross(np.stack([c.reference[frame] for c in contacts])-com[frame],force[frame]),axis=0)/bw
    constraints.append(cp.abs(sum(moments)-net_moment)<=1e-9)
    output=[]
    for c,contact in enumerate(contacts):
        normal=np.asarray(contact.description['plane_normal']);plane=np.asarray(contact.description['plane_point_m'])
        if not np.allclose(normal,[0,1,0]) or not np.allclose(plane,0):raise ValueError('This diagnostic uses the registered world-Y-zero floor')
        fn=force[frame,c,1]/bw
        if not contact.active[frame] or fn<.05:
            output.append(dict(contact=contact.description['id'],status='not_loaded'));continue
        origin_moment=moments[c]+np.cross(com[frame],force[frame,c]/bw)
        bounds=[];solver_statuses=[];maximum_violation=0.
        for coordinate in (origin_moment[2]/fn,-origin_moment[0]/fn):
            ends=[]
            for sign in (1.,-1.):
                problem=cp.Problem(cp.Minimize(sign*coordinate),constraints)
                problem.solve(solver='CLARABEL',tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10,max_iter=200)
                if problem.status not in ('optimal','optimal_inaccurate'):raise RuntimeError('COP range diagnostic '+problem.status)
                violation=max(float(np.max(constraint.violation())) for constraint in constraints)
                maximum_violation=max(maximum_violation,violation);solver_statuses.append(problem.status)
                if violation>2e-8:raise RuntimeError('COP range diagnostic numerical feasibility check failed')
                ends.append(float(coordinate.value))
            bounds.append(ends)
        output.append(dict(contact=contact.description['id'],status='bounded',cop_x_bounds_m=bounds[0],cop_z_bounds_m=bounds[1],
                           numerical_equality_tolerance_normalized=1e-9,endpoint_solver_statuses=solver_statuses,
                           maximum_constraint_violation_normalized=maximum_violation))
    return output
