"""Legal-coordinate defects; source fitting and frozen predictor are never modified."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

CASES=[('control','control',0.)]+[('ankle_forward_'+str(d),'ankle_forward',float(d)) for d in (10,15,20)]+[('ankle_lateral_'+str(d),'ankle_lateral',float(d)) for d in (10,15)]+[('lumbar_forward_'+str(d),'lumbar_forward',float(d)) for d in (20,35,45)]+[('lumbar_lateral_'+str(d),'lumbar_lateral',float(d)) for d in (15,25,35)]+[('compression_'+str(v),'compression',v) for v in (1.5,2.)]

def signed_distance(points,point):
    """Euclidean distance to convex boundary; positive outside, negative inside."""
    points=np.asarray(points);h=ConvexHull(points);v=points[h.vertices];b=np.roll(v,-1,axis=0);e=b-v
    u=np.clip(np.sum((point-v)*e,axis=1)/np.sum(e*e,axis=1),0,1)
    distance=float(np.linalg.norm(point-(v+u[:,None]*e),axis=1).min())
    inside=np.all(h.equations[:,:2]@point+h.equations[:,2]<=1e-12)
    return -distance if inside else distance

def ankle_inject(fk,q,direction,degrees,factors=(1.,.75,.5,.25,0.)):
    """Foot-locked legal articulation, with achieved COM-axis lean as endpoint.

    The optimizer uses the twenty-body analytic COM proxy (two patellae are
    excluded ONLY from the IK objective). Final COM and tilt use all 22 native
    bodies. This never modifies masses, source fitting, or the predictor.
    """
    import xml.etree.ElementTree as ET
    x0=q[:,[fk.index[n] for n in fk.free]];R0,P0=fk.forward(x0);n=len(q)
    names=['pelvis_tilt','pelvis_list','pelvis_rotation','pelvis_tx','pelvis_ty','pelvis_tz']+[k+'_'+s for s in ('r','l') for k in ('hip_flexion','hip_adduction','hip_rotation','knee_angle','ankle_angle')]+['lumbar_extension','lumbar_bending']
    ids=[fk.fi[k] for k in names];foot=('calcn_l','calcn_r')
    bodies=[(b.get('name'),float(b.findtext('mass')),np.fromstring(b.findtext('mass_center'),sep=' ')) for b in ET.parse(fk.ref['path']).getroot().findall('.//BodySet/objects/Body') if b.get('name') in R0]
    mass=sum(m for b,m,c in bodies)
    def center(R,P,W=None,J=None):
        c=sum(m*(P[b]+np.einsum('nij,j->ni',R[b],p)) for b,m,p in bodies)/mass
        if W is None:return c
        jac=sum(m*(J[b]+np.cross(W[b],np.einsum('nij,j->ni',R[b],p)[:,None])) for b,m,p in bodies)/mass
        return c,jac[:,ids]
    c0=center(R0,P0);pivot=(P0['calcn_l']+P0['calcn_r'])/2
    forward=R0['pelvis'][:,:,0]*[1,0,1];forward/=np.linalg.norm(forward,axis=1)[:,None]
    axis=np.cross(np.broadcast_to([0.,1,0],forward.shape),forward) if direction=='forward' else forward
    lean=np.cross(axis,np.broadcast_to([0.,1,0],axis.shape));v0=c0-pivot
    phi0=np.arctan2(np.sum(v0*lean,axis=1),v0[:,1]);attempts=[]
    for factor in factors:
        if factor==0:return q.copy(),dict(actual_deg=0.,requested_deg=degrees,attempts=attempts,target_reached=False,reason='no_nonzero_routewide_legal_closed_chain_solution')
        x=x0.copy()
        for stage in range(1,5):
            angle=np.deg2rad(degrees*factor*stage/4);delta=Rotation.from_rotvec(axis*angle).as_matrix();target=delta@R0['pelvis']
            for iteration in range(50):
                R,P,W,J=fk.forward(x,True);com,CJ=center(R,P,W,J);errors=[];jac=[]
                for b in foot:
                    errors.extend((P[b]-P0[b],Rotation.from_matrix(R[b]@R0[b].transpose(0,2,1)).as_rotvec()))
                    jac.extend((J[b][:,ids].transpose(0,2,1),W[b][:,ids].transpose(0,2,1)))
                v=com-pivot;h=np.sum(v*lean,axis=1);y=v[:,1];phi=np.arctan2(h,y)
                errors.append((phi-phi0-angle)[:,None]);jac.append(((y[:,None]*np.einsum('nki,ni->nk',CJ,lean)-h[:,None]*CJ[:,:,1])/(h*h+y*y)[:,None])[:,None,:])
                # Equality: both complete foot poses and COM-axis tilt.
                errors.append(Rotation.from_matrix(R['pelvis']@target.transpose(0,2,1)).as_rotvec());jac.append(W['pelvis'][:,ids].transpose(0,2,1))
                errors.append(.001*(x[:,ids]-x0[:,ids]));jac.append(np.broadcast_to(.001*np.eye(len(ids)),(n,len(ids),len(ids))))
                e=np.concatenate(errors,axis=1);A=np.concatenate(jac,axis=1)
                available=np.ones((n,len(ids)),bool)
                for _ in range(6):
                    E=A[:,:13]*available[:,None,:];B=A[:,13:]*available[:,None,:]
                    inverse=np.linalg.pinv(E,rcond=1e-9);N=np.eye(len(ids))-inverse@E
                    correction=(-inverse@e[:,:13,None])[:,:,0]
                    H=B.transpose(0,2,1)@B;gradient=(B.transpose(0,2,1)@e[:,13:,None])[:,:,0]
                    rhs=-(N@(gradient+(H@correction[:,:,None])[:,:,0])[:,:,None])
                    step=correction+(N@np.linalg.solve(N@H@N+1e-3*np.eye(len(ids)),rhs))[:,:,0]
                    outward=((x[:,ids]<=fk.lo[ids]+1e-8)&(step<0))|((x[:,ids]>=fk.hi[ids]-1e-8)&(step>0))
                    if not (outward&available).any():break
                    available&=~outward
                step/=np.maximum(1.,np.max(abs(step),axis=1)/.06)[:,None]
                x[:,ids]=np.clip(x[:,ids]+step,fk.lo[ids],fk.hi[ids])
        R,P=fk.forward(x);pos=max(float(np.max(np.linalg.norm(P[b]-P0[b],axis=1))) for b in foot)
        rot=max(float(np.max(Rotation.from_matrix(R[b]@R0[b].transpose(0,2,1)).magnitude())) for b in foot)
        v=center(R,P)-pivot;signed=(np.arctan2(np.sum(v*lean,axis=1),v[:,1])-phi0)*180/np.pi
        attempts.append(dict(factor=factor,foot_position_max_m=pos,foot_rotation_max_rad=rot,tilt_error_deg=float(np.max(abs(signed-degrees*factor))),bound_coordinates=int(np.sum((x[:,ids]<=fk.lo[ids]+1e-7)|(x[:,ids]>=fk.hi[ids]-1e-7)))))
        if max(pos,rot)<1e-7 and np.max(abs(signed-degrees*factor))<.05:
            # Remove equality roundoff without moving toward a different endpoint.
            for _ in range(12):
                R,P,W,J=fk.forward(x,True);com,CJ=center(R,P,W,J);v=com-pivot;h=np.sum(v*lean,axis=1);y=v[:,1]
                e=np.concatenate([a for b in foot for a in (P[b]-P0[b],Rotation.from_matrix(R[b]@R0[b].transpose(0,2,1)).as_rotvec())]+[(np.arctan2(h,y)-phi0-np.deg2rad(degrees*factor))[:,None]],axis=1)
                if np.max(abs(e))<1e-12:break
                A=np.concatenate([a for b in foot for a in (J[b][:,ids].transpose(0,2,1),W[b][:,ids].transpose(0,2,1))]+[(((y[:,None]*np.einsum('nki,ni->nk',CJ,lean)-h[:,None]*CJ[:,:,1])/(h*h+y*y)[:,None]))[:,None,:]],axis=1)
                x[:,ids]=np.clip(x[:,ids]-(np.linalg.pinv(A,rcond=1e-9)@e[:,:,None])[:,:,0],fk.lo[ids],fk.hi[ids])
            R,P=fk.forward(x)
            if max(float(np.max(np.linalg.norm(P[b]-P0[b],axis=1))) for b in foot)>1e-10:continue
            return fk.full_coordinates(x),dict(actual_deg=float(np.median(signed)),actual_deg_min=float(signed.min()),actual_deg_max=float(signed.max()),requested_deg=degrees,attempts=attempts,target_reached=bool(np.min(signed)>=degrees-.5),reason=None if np.min(signed)>=degrees-.5 else 'legal_foot_priority_reachable_COM_axis_tilt')
    raise AssertionError('zero_fallback_required')

def inject(fk,q,kind,value):
    if kind.startswith('ankle_'):return ankle_inject(fk,q,kind.split('_')[1],value)
    result=q.copy();actual=0.
    if kind.startswith('lumbar_'):
        name='lumbar_extension' if kind=='lumbar_forward' else 'lumbar_bending';i=fk.index[name];sign=-1 if kind=='lumbar_forward' else 1
        j=fk.fi[name];space=np.min(q[:,i]-fk.lo[j]) if sign<0 else np.min(fk.hi[j]-q[:,i]);delta=min(np.deg2rad(value),max(0.,space));result[:,i]+=sign*delta;actual=float(np.rad2deg(delta))
    return result,dict(actual_deg=actual,requested_deg=value if kind!='compression' else 0.,target_reached=kind in ('control','compression') or actual>=value-1e-7,reason=None if kind in ('control','compression') or actual>=value-1e-7 else 'routewide_XML_bound_cap',attempts=[])

def residuals(required,predicted,com,mass,height):
    diff=required-predicted.sum(1);f=diff[:,:3]/(mass*9.80665)
    world=diff[:,3:]/(mass*9.80665*height);moment=(diff[:,3:]-np.cross(com,diff[:,:3]))/(mass*9.80665*height)
    force=np.linalg.norm(f,axis=1);cm=np.linalg.norm(moment,axis=1)
    return dict(force=force,moment_com=cm,moment_world=np.linalg.norm(world,axis=1),joint6=np.sqrt(force**2+cm**2))
