"""Contact-constrained predictors. No measured-force input is accepted here."""
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull,QhullError

FAMILIES=('legacy','minimum_contact_wrench','minimum_contact_wrench_temporal',
          'minimum_joint_moment','minimum_joint_moment_temporal')
GRID=[('legacy',0.)]+[(f,w) for f in FAMILIES[1:] for w in (.01,.1,1.)]


def skew(p):
    x,y,z=p
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def active_precision(covariance,active):
    """Marginalize inactive contacts BEFORE inversion; never condition on zeros."""
    ids=np.flatnonzero(active)
    return np.linalg.inv(covariance[np.ix_(ids,ids)])


def polygon_distance(poly,point):
    """Pure planar distance; identical geometry rule to the X3 source audit."""
    if not np.isfinite(poly).all() or not np.isfinite(point).all():return np.nan
    try:h=ConvexHull(poly)
    except QhullError:return np.nan
    if np.max(h.equations[:,:2]@point+h.equations[:,2])<=1e-10:return 0.
    a=poly[h.vertices];v=np.roll(a,-1,axis=0)-a
    u=np.clip(np.sum((point-a)*v,axis=1)/np.sum(v*v,axis=1),0,1)
    return float(np.linalg.norm(point-(a+u[:,None]*v),axis=1).min())


def contact_cone(polygons,active,height,mu=.8,rays=8):
    """Finite inner Coulomb cone at convex-hull vertices, ground plane Y=0.

    Nonnegative pressure rays imply Fn>=0, circular friction, polygon COP,
    and bounded yaw/free moment through distributed friction. No free couple.
    Output maps nonnegative ray strengths/BW to two world-origin wrenches.
    """
    blocks=[]
    angles=np.arange(rays)*2*np.pi/rays
    directions=np.column_stack((mu*np.cos(angles),np.ones(rays),mu*np.sin(angles)))
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    for foot in range(2):
        if not active[foot]:continue
        xy=polygons[foot][:,[0,2]]; hull=ConvexHull(xy)
        p=np.zeros((len(hull.vertices),3));p[:,[0,2]]=xy[hull.vertices]
        p=np.repeat(p,rays,axis=0);f=np.tile(directions,(len(hull.vertices),1))
        block=np.zeros((12,len(p)))
        block[foot*6:foot*6+6]=np.column_stack((f,np.cross(p,f)/height)).T
        blocks.append(block)
    return np.concatenate(blocks,axis=1) if blocks else np.zeros((12,0))


def solve(required,com,polygons,active,joint_moments,joint_points,foot_subtree,
          mass,height,family='physics',weight=0.,mu=.8,previous=None,dt=None):
    bw=mass*9.80665;scale=np.r_[np.full(3,bw),np.full(3,bw*height)]
    rays=4 if family=='legacy' else 8
    C=contact_cone(polygons,active,height,mu,rays)
    if not C.shape[1]:return np.zeros((2,6)),dict(kkt=0.,columns=0)
    S=np.column_stack((np.eye(6),np.eye(6)))
    shift=np.eye(6);shift[3:,:3]=-skew(com)/height
    B=shift@S;target=shift@(required/scale)
    if family=='legacy':
        B[3:]*=10*height;target[3:]*=10*height
        A=np.vstack((B@C,np.sqrt(1e-4)*np.eye(C.shape[1])))
        rhs=np.r_[target,np.zeros(C.shape[1])]
    else:
        objective=[B];rhs_parts=[target]
        if family.startswith('minimum_contact_wrench'):
            P=np.eye(12)
            for f in range(2):P[6*f+3:6*f+6,6*f:6*f+3]=-skew(np.mean(polygons[f],axis=0)*[1,0,1])/height
            objective.append(np.sqrt(weight)*P);rhs_parts.append(np.zeros(12))
        elif family.startswith('minimum_joint_moment'):
            J=np.zeros((len(joint_points)*3,12))
            for k,p in enumerate(joint_points):
                for foot in range(2):
                    if foot_subtree[k,foot]:J[3*k:3*k+3,6*foot:6*foot+6]=np.column_stack((-skew(p)/height,np.eye(3)))
            objective.append(np.sqrt(weight)*J)
            rhs_parts.append(np.sqrt(weight)*joint_moments.ravel()/(bw*height))
        if family.endswith('_temporal') and previous is not None:
            if dt is None or dt<=0:raise ValueError('positive_physical_dt_required')
            # Causal one-step objective; reset across unknown/contact changes.
            # Duration-normalized integral with registered 1-second time scale.
            objective.append(np.sqrt(weight)/dt*np.eye(12))
            rhs_parts.append(np.sqrt(weight)/dt*(previous/scale).ravel())
        O=np.vstack(objective);rhs=np.concatenate(rhs_parts);A=O@C
        # Orthogonal compression changes neither objective nor NNLS solution.
        # At most twelve physical degrees of freedom, regardless of ray count.
        if len(A)>12:
            Q,R=np.linalg.qr(O,mode='reduced');A=R@C;rhs=Q.T@rhs
    coeff,_=nnls(A,rhs,maxiter=max(1000,10*C.shape[1]))
    gradient=A.T@(A@coeff-rhs)
    kkt=float(max(np.max(np.abs(gradient[coeff>1e-10]),initial=0.),
                  np.max(-gradient[coeff<=1e-10],initial=0.)))
    w=(C@coeff).reshape(2,6)*scale
    return w,dict(kkt=kkt,columns=C.shape[1])


def constraint_metrics(w,polygons,active,mu):
    from .s8_core2a_math import wrench_components
    f,cop,free=wrench_components(w)
    out=[]
    for side in range(2):
        normal=f[side,1]
        radius=np.max(np.linalg.norm(polygons[side][:,[0,2]]-cop[side,[0,2]],axis=1)) if normal>1e-10 else 0.
        out.append(dict(normal_violation=max(0.,-normal),friction_violation=max(0.,np.linalg.norm(f[side,[0,2]])-mu*normal),
            cop_outside_m=polygon_distance(polygons[side][:,[0,2]],cop[side,[0,2]]) if normal>1e-10 else 0.,
            free_moment_bound_violation=max(0.,abs(free[side,1])-mu*radius*normal) if normal>1e-10 else 0.,
            inactive_nonzero=float(np.max(abs(w[side]))) if not active[side] else 0.))
    return out
