"""X5 source-only foot/support observation and clock-preserving force transport."""
from pathlib import Path
import copy
import numpy as np
from scipy.spatial import ConvexHull,QhullError
from .s9_load_access import OUT,read,verify
from .grand_challenge_tracking import load_motion
from .core.s8_core2a_math import interpolate_segments,runs
from .core.s9_load_metrics import numeric_csv

B=np.array([[1.,0,0],[0,0,1],[0,-1,0]])


def original_motion(row,cfg):
    aliases={x['original']['path']:x['replacement'] for x in read(OUT/'gc/restored_aliases.json')}
    r=copy.deepcopy(row)
    for key in ('source','decoded'):
        if key in r and r[key]['path'] in aliases:
            ref=aliases[r[key]['path']]
            if ref['sha256']!=r[key]['sha256']:raise ValueError('source_alias_SHA')
            r[key]=ref
    return load_motion(r,cfg)


def foot_points(raw):
    names=raw.names;ix=[[names.index(s+n) for n in ('heel','midfootsuperior','midfootlateral','toe')] for s in ('l','r')]
    p=raw.original_only()[:,ix]
    return p


def plate_wrenches(ref,competition):
    verify(ref);names,v=numeric_csv(Path(ref['path']).read_bytes())
    plates=sorted({int(n[2:]) for n in names if n.startswith('Fx')});out=[];cops=[]
    for k in plates:
        f=v[:,[names.index(s+str(k)) for s in ('Fx','Fy','Fz')]]@B.T
        p=v[:,[names.index(s+str(k)) for s in ('COPx','COPy','COPz')]]*.001@B.T
        label=('Mz' if str(competition)=='1' else 'Tz')+str(k)
        # C1 .forces preserves Nmm; later synchronized Tz is Nm, checked
        # against original Nmm device moments + moment transfer in unit audit.
        torque=np.zeros_like(f);torque[:,1]=v[:,names.index(label)]*(.001 if str(competition)=='1' else 1.)
        out.append(np.c_[f,torque+np.cross(p,f)]);cops.append(p)
    return v[:,0],np.stack(out,1),np.stack(cops,1)


def contains(poly,point,margin=0.):
    if not np.isfinite(poly).all() or not np.isfinite(point).all():return False
    try:h=ConvexHull(poly)
    except QhullError:return False
    return bool(np.all(h.equations[:,:2]@point+h.equations[:,2]<=margin))


def observe(t,foot,standing_y,plate,cop,*,plate_corners=None):
    """Never nearest-COP assignment: require unique containment and complete feet.

    With registered plate corners all original shoe markers must lie on exactly
    one platform. Without corners, COP containment is only a CONDITIONAL source
    diagnostic; it cannot certify strict complete-support eligibility.
    """
    n=len(t);valid=np.isfinite(foot).all((2,3));clear=np.min(foot[:,:,:,1]-standing_y,axis=2)
    air=clear>.02
    for f in range(2):
        for lo,hi in runs(air[:,f]):
            if t[hi-1]-t[lo]<.03:air[lo:hi,f]=False
    code=np.full((n,2),-1,np.int8);w=np.full((n,2,6),np.nan);owners=np.full(plate.shape[:2],-1,np.int8)
    shared=np.zeros(n,bool);ambiguous=np.zeros(n,bool);unassigned=np.zeros(n,bool)
    for i in range(n):
        loaded=np.flatnonzero(plate[i,:,1]>20)
        for k in loaded:
            if plate_corners is None and len(loaded)==1 and valid[i].all() and air[i].sum()==1:
                # Independent swing-foot clearance rules out that foot; the
                # sole remaining foot is the only possible foot-plate owner.
                candidates=np.flatnonzero(~air[i]).tolist()
            elif plate_corners is None:
                candidates=[f for f in range(2) if valid[i,f] and not air[i,f] and contains(foot[i,f][:,[0,2]],cop[i,k,[0,2]])]
            else:
                candidates=[f for f in range(2) if valid[i,f] and not air[i,f] and all(contains(plate_corners[k][:,[0,2]],x[[0,2]]) for x in foot[i,f])]
            if len(candidates)==1:owners[i,k]=candidates[0]
            else:shared[i]|=len(candidates)>1;unassigned[i]|=len(candidates)==0
        for f in range(2):
            ids=np.flatnonzero(owners[i]==f)
            if len(ids)==1:code[i,f]=1;w[i,f]=plate[i,ids[0]]
            elif len(ids)>1:ambiguous[i]=True
            elif valid[i,f] and air[i,f] and not unassigned[i]:code[i,f]=0;w[i,f]=0
    complete=(code>=0).all(1)&~shared&~ambiguous&~unassigned&np.isfinite(w).all((1,2))
    return dict(time=t,foot=foot,optical_valid=valid.all(1),optical_contact=clear<=.02,clearance=clear,contact_code=code,gold=w,plate_owners=owners,complete=complete,strict_complete=complete if plate_corners is not None else complete&air.any(1)&((plate[:,:,1]>20).sum(1)<=1),shared_plate=shared,cross_plate=ambiguous,unassigned_plate=unassigned)
