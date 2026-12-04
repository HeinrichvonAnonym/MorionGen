"""Continuous reference-ROM rotation membership, without sampled envelopes.

This module does not fit motion or calibrate an actor. It reduces the approved
reference model's rotational chain algebraically, then inverts that fixed map.
A successful in-range forward witness proves membership. An outside verdict
requires that all analytic branches miss the coordinate domain even after the
declared numerical error is propagated. Singular or unsupported cases stay
unknown. Actor-to-anatomical-frame qualification remains a separate obligation.
"""
from __future__ import annotations
from itertools import product
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def _floats(text):
    return np.array([float(x) for x in text.split()])


def reduce_chain(path, proximal, distal, drivers, overrides=None):
    """Read source XML, accepting only exactly reducible affine rotations.

    Two-knot SimmSpline is affine, including extrapolation. No sampled function,
    fitted polynomial, or tolerance-based cancellation is accepted here.
    """
    root = ET.parse(path).getroot().find('Model');n = len(drivers)
    expressions = {name:np.r_[np.eye(n)[i],0.] for i,name in enumerate(drivers)}
    coords = {c.get('name'):c for c in root.findall('.//Coordinate')}
    bounds = np.array([_floats(coords[c].findtext('range')) for c in drivers])
    for i,name in enumerate(drivers):
        if coords[name].findtext('locked','false') == 'true':raise ValueError('ROM driver is locked')
        if overrides and name in overrides:bounds[i] = np.radians(overrides[name])
    couplings = {c.findtext('dependent_coordinate_name'):c for c in root.findall('ConstraintSet/objects/CoordinateCouplerConstraint') if c.findtext('isEnforced','true')=='true'}
    visiting = set()

    def expression(name):
        if name in expressions:return expressions[name]
        if name in visiting:raise ValueError('Cyclic coordinate coupling')
        visiting.add(name)
        if name in couplings:
            c = couplings[name];names = c.findtext('independent_coordinate_names').split()
            if len(names)!=1 or float(c.findtext('scale_factor','1'))!=1:raise ValueError('Unsupported coupling')
            f = list(c.find('coupled_coordinates_function'))[0]
            if f.tag!='SimmSpline':raise ValueError('Only declared two-knot affine couplers supported')
            x,y = _floats(f.findtext('x')),_floats(f.findtext('y'))
            if len(x)!=2 or len(y)!=2 or x[1]<=x[0]:raise ValueError('Non-affine coupling')
            slope=(y[1]-y[0])/(x[1]-x[0]);v=expression(names[0])*slope;v=v.copy();v[-1]+=y[0]-slope*x[0]
        else:
            c=coords[name]
            if c.findtext('locked','false')!='true':raise ValueError('Unregistered independent coordinate on ROM chain: '+name)
            v=np.r_[np.zeros(n),float(c.findtext('default_value','0'))]
        visiting.remove(name);expressions[name]=v;return v

    by_child={}
    for j in root.findall('JointSet/objects/*'):
        frames={f.get('name'):f for f in j.findall('frames/PhysicalOffsetFrame')}
        p,c = (frames.get(j.findtext('socket_'+side+'_frame')) for side in ('parent','child'))
        if p is not None and c is not None:
            child=c.findtext('socket_parent').rsplit('/',1)[-1]
            by_child[child]=(j,p,c)
    chain=[];current=distal
    while current!=proximal:
        j,p,c=by_child[current];chain.append((j,p,c));current=p.findtext('socket_parent').rsplit('/',1)[-1]
        if len(chain)>len(by_child):raise ValueError('Invalid reference body chain')
    factors=[];trace=[]
    for j,p,c in reversed(chain):
        if np.any(_floats(p.findtext('orientation'))!=0) or np.any(_floats(c.findtext('orientation'))!=0):
            raise ValueError('Nonzero fixed frame orientations need a separately derived reduction')
        if j.tag!='CustomJoint':raise ValueError('Only explicit custom rotational transforms supported')
        for axis in j.findall('SpatialTransform/TransformAxis')[:3]:
            f=list(axis)[-1];names=axis.findtext('coordinates','').split()
            if f.tag=='Constant':v=np.r_[np.zeros(n),float(f.findtext('value'))]
            elif f.tag=='LinearFunction' and len(names)==1:
                slope,intercept=_floats(f.findtext('coefficients'));v=expression(names[0])*slope;v=v.copy();v[-1]+=intercept
            else:raise ValueError('Unsupported rotational function')
            if not np.any(v):continue
            a=_floats(axis.findtext('axis'));a=a/np.linalg.norm(a)
            trace.append({'joint':j.get('name'),'axis':a.tolist(),'affine':v.tolist()})
            if factors and np.array_equal(a,factors[-1][0]):
                factors[-1]=(a,factors[-1][1]+v)
                if not np.any(factors[-1][1]):factors.pop()
            else:factors.append((a,v))
    return {'drivers':list(drivers),'bounds_rad':bounds.tolist(),'proximal':proximal,'distal':distal,
            'original_factors':trace,'factors':[{'axis':a.tolist(),'affine':v.tolist()} for a,v in factors],
            'reduction':'Only adjacent identical-axis affine rotations combined; exactly opposite expressions cancel.',
            'source_model':str(path),'coordinate_count':n}


def forward(definition, coordinates):
    q=np.asarray(coordinates,float)
    if q.shape[-1]!=len(definition['drivers']) or not np.isfinite(q).all():raise ValueError('Finite reference coordinates required')
    shape=q.shape[:-1];flat=q.reshape(-1,q.shape[-1]);r=np.tile(np.eye(3),(len(flat),1,1))
    for factor in definition['factors']:
        v=np.asarray(factor['affine']);angle=flat@v[:-1]+v[-1]
        r=r@Rotation.from_rotvec(angle[:,None]*factor['axis']).as_matrix()
    return r.reshape(shape+(3,3))


def distance(a,b):
    d=np.asarray(a).swapaxes(-1,-2)@b
    skew=np.stack([d[...,2,1]-d[...,1,2],d[...,0,2]-d[...,2,0],d[...,1,0]-d[...,0,1]],-1)
    return np.arctan2(np.linalg.norm(skew,axis=-1)/2,np.clip((np.trace(d,axis1=-2,axis2=-1)-1)/2,-1,1))


def segment_basis(segment, distal):
    """Proper basis carrying the same swing/twist as the approved ball features.

    Inputs must already be expressed in the proximal semantic frame and have
    the approved side mirroring applied. Bone lengths and hinge flexion itself
    do not enter the basis. A straight distal segment cannot identify twist.
    """
    u,v=np.asarray(segment,float),np.asarray(distal,float)
    if u.shape!=v.shape or u.shape[-1:]!=(3,) or not np.isfinite([u,v]).all():raise ValueError('Finite paired limb directions required')
    nu,nv=np.linalg.norm(u,axis=-1),np.linalg.norm(v,axis=-1)
    if np.any(nu==0) or np.any(nv==0):raise ValueError('Zero length limb direction')
    u=u/nu[...,None];v=v/nv[...,None]
    perp=v-np.sum(u*v,axis=-1,keepdims=True)*u;size=np.linalg.norm(perp,axis=-1)
    if np.any(size<=np.sin(np.radians(20.))):raise ValueError('Twist unavailable under the approved ball-feature observation rule')
    v=perp/size[...,None]
    return np.stack([u,v,np.cross(u,v)],axis=-1)


def feature_rotation(definition, segment, distal):
    """Convert the approved feature orientation using a frozen gold-model zero.

    This is not an actor calibration: the caller must separately qualify its
    limb centres and proximal anatomical frame before using it for admission.
    """
    r=segment_basis(segment,distal)@np.asarray(definition['feature_basis_at_zero']).T
    if definition['feature_side']=='l':
        mirror=np.diag([1.,1.,-1.]);r=mirror@r@mirror
    return r


def _angle_about(r,axis):
    v=np.eye(3)[np.argmin(abs(axis))];v=v-axis*(v@axis);v/=np.linalg.norm(v)
    w=r@v
    return np.arctan2(axis@np.cross(v,w),v@w)


def membership(definition, rotation, numerical_error_rad):
    """Return inside/outside/unknown; never interpret search failure as outside.

    The numeric error must be a preregistered deterministic bound for the two
    rotation paths. Measurement uncertainty cannot be passed as extra ROM.
    """
    r=np.asarray(rotation,float);eps=float(numerical_error_rad)
    if r.shape!=(3,3) or not np.isfinite(r).all() or not 0<eps<.01:raise ValueError('Proper rotation and a small numerical bound required')
    if np.linalg.norm(r.T@r-np.eye(3))>8*eps or abs(np.linalg.det(r)-1)>8*eps:raise ValueError('Not a rotation; do not project malformed observations')
    f=definition['factors'];bounds=np.asarray(definition['bounds_rad'])
    if len(f)!=3 or len(bounds)!=3:raise ValueError('A verified three-factor chain is required')
    axes=np.asarray([x['axis'] for x in f]);affine=np.asarray([x['affine'] for x in f])
    mat=affine[:,:3];offset=affine[:,3]
    if np.any(offset) or np.any(bounds[:,0]<-np.pi) or np.any(bounds[:,1]>np.pi+1e-8):
        raise ValueError('Unsupported coordinate chart or fixed rotation offset')
    candidates=[];angular_uncertainty=None;singular=False
    if np.array_equal(axes[0],axes[2]):
        if not np.array_equal(mat,[[1,0,0],[0,1,0],[-1,0,1]]) or bounds[1,0]!=0 or bounds[1,1]>np.pi:
            raise ValueError('Only the verified MoBL shoulder coordinate reduction is supported')
        a,b=axes[:2];d=float(a@b);den=1-d*d
        if den<.5:raise ValueError('Unregistered ill-conditioned proper-Euler axes')
        cosine=float((a@r@a-d*d)/den)
        if cosine < -1-4*eps/den or cosine > 1+4*eps/den:
            return {'status':'outside','reason':'rotation beyond all elevations of the reference axes','numerical_error_rad':eps}
        middle=float(np.arccos(np.clip(cosine,-1,1)))
        # Near an endpoint, acos loses the small elevation through cancellation.
        # The perpendicular component retains it. Rationalize 1-sqrt(1-l^2)
        # before removing the known nonorthogonality of the declared axes.
        if abs(cosine)>.99:
            t=r@a;perp=t-a*(a@t);l2=float(perp@perp)
            small=l2/(1+np.sqrt(max(0.,1-l2)))
            gap=(small-2*d*d)/den if cosine<0 else small/den
            endpoint=2*np.arcsin(np.sqrt(np.clip(gap/2,0,1)))
            middle=float(np.pi-endpoint if cosine<0 else endpoint)
        db=max(abs(np.arccos(np.clip(cosine+s*4*eps/den,-1,1))-middle) for s in (-1,1))
        for sign in (1,-1):
            beta=sign*middle;rb=Rotation.from_rotvec(b*beta).as_matrix();w=rb@a;t=r@a
            wp=w-a*(w@a);tp=t-a*(t@a);length=float(np.linalg.norm(wp))
            if length<=8*(eps+db):singular=True
            if length<=16*eps:
                singular=True
                # At zero elevation, the outer angles combine. Try a legal
                # reference coordinate; only its forward witness may pass.
                if middle<=db+8*eps:
                    q=bounds.mean(1);q[1]=0
                    q[2]=_angle_about(r,a)
                    candidates.append(q)
                continue
            alpha=np.arctan2(a@np.cross(wp,tp),wp@tp)
            pre=Rotation.from_rotvec(a*alpha).as_matrix()@rb
            gamma=_angle_about(pre.T@r,a)
            if length>8*(eps+db):
                da=4*(eps+db)/(length-2*(eps+db))
                uncertainty=np.array([da,db,4*eps+da+db])
                propagated=abs(np.linalg.inv(mat))@uncertainty
                angular_uncertainty=propagated if angular_uncertainty is None else np.maximum(angular_uncertainty,propagated)
            for shifts in product((-1,0,1),repeat=3):
                candidates.append(np.linalg.solve(mat,np.array([alpha,beta,gamma])+2*np.pi*np.array(shifts)-offset))
    else:
        # Hip axes are signed coordinate axes; the approved middle interval is
        # strictly inside the singular +/-90 degree boundaries.
        if not np.array_equal(abs(mat),np.eye(3)):raise ValueError('Only signed independent hip drivers supported')
        indices=np.argmax(abs(axes),axis=1)
        if len(set(indices))!=3 or not np.array_equal(abs(axes),np.eye(3)[indices]):raise ValueError('Unsupported Tait-Bryan axes')
        signs=axes[np.arange(3),indices];order=''.join('XYZ'[i] for i in indices)
        angles=Rotation.from_matrix(r).as_euler(order)
        conditioning=abs(np.cos(angles[1]))
        if conditioning<=16*np.sqrt(eps):singular=True
        else:angular_uncertainty=abs(np.linalg.inv(mat))@np.full(3,16*eps/conditioning)
        alternate=np.array([angles[0]+np.pi,np.pi-angles[1],angles[2]+np.pi])
        for values in (angles,alternate):
            for shifts in product((-1,0,1),repeat=3):
                candidates.append(np.linalg.solve(mat,(values+2*np.pi*np.array(shifts))*signs-offset))
    # At intersections of domain boundaries, inverse conditioning can move a
    # recovered coordinate across more than one face. Exact domain vertices
    # are valid forward witnesses too; testing them changes no outside proof.
    if singular:candidates.extend(np.array(list(product(*bounds))))
    for q in candidates:
        clipped=np.clip(q,bounds[:,0],bounds[:,1])
        # Clipping is only a proposed witness at the existing exact bound.
        # It never widens that bound and must reproduce the supplied rotation.
        err=float(distance(forward(definition,clipped),r))
        if err<=eps:
            return {'status':'inside','coordinates_rad':clipped.tolist(),'forward_error_rad':err,'numerical_error_rad':eps}
    if singular or angular_uncertainty is None:
        return {'status':'unknown','reason':'analytic inverse is singular within the numerical bound','numerical_error_rad':eps}
    possible=[q for q in candidates if np.all(q+angular_uncertainty>=bounds[:,0]) and np.all(q-angular_uncertainty<=bounds[:,1])]
    return {'status':'unknown' if possible else 'outside',
            'reason':'numerical boundary ambiguity' if possible else 'all analytic branches outside the frozen coordinate domain',
            'coordinate_uncertainty_rad':angular_uncertainty.tolist(),'numerical_error_rad':eps}
