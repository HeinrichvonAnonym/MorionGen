"""Read-only lower-limb source evidence; no tree solver or source repair."""
import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from . import grand_challenge_prescreen as source

BODIES=('Pelvis','LThigh','LShank','LFoot','RThigh','RShank','RFoot')
PARENTS=(-1,0,1,2,0,4,5)
Z_TO_Y=np.array([[1.,0,0],[0,0,1],[0,-1,0]])


def core_groups(collection):
    groups={'Pelvis':['rasis','lasis','sacral'] if str(collection) in ('1','2') else ['rasis','lasis','rpsis','lpsis']}
    for side in ('l','r'):
        groups[side.upper()+'Thigh']=[side+'thigh'+n for n in ('superior','inferior','lateral')]
        groups[side.upper()+'Shank']=[side+'shank'+n for n in ('superior','inferior','lateral')]
        groups[side.upper()+'Foot']=[side+n for n in ('heel','midfootsuperior','midfootlateral','toe')]
    return {b:groups[b] for b in BODIES}


def normalized(name):
    return ''.join(c for c in name.split(':')[-1].casefold() if c.isalnum())


def trc_structure(path):
    """Inspect literal cells, never pad shifted rows into marker observations."""
    lines=list(csv.reader(Path(path).read_text(errors='strict').splitlines(),delimiter='\t'))
    meta=dict(zip(lines[1],lines[2]));count=int(meta['NumMarkers']);width=2+3*count
    rows=[r for r in lines[5:] if any(v.strip() for v in r)]
    labels=[v.strip() for v in lines[3][2:] if v.strip()]
    expected=[a+str(i) for i in range(1,count+1) for a in 'XYZ']
    widths=[];triplets=[]
    for r in rows:
        # Only remove surplus trailing delimiters, never missing coordinate cells.
        while len(r)>width and not r[-1].strip():r=r[:-1]
        widths.append(len(r));v=np.array([float(x) if x.strip() else np.nan for x in r[2:]])
        triplets.append(v.reshape(-1,3) if len(v)%3==0 else None)
    return dict(metadata=meta,labels=labels,normalized_labels=[normalized(n) for n in labels],
        label_count_matches=len(labels)==count,XYZ_axis_row_matches=lines[4][2:width]==expected,
        expected_width=width,row_width_histogram=dict(Counter(widths)),
        malformed_rows=[i for i,n in enumerate(widths) if n!=width],
        missing_triplets_by_row=[(width-n)//3 if (width-n)%3==0 else None for n in widths],
        original_rows=len(rows),original_source_qualified=False),triplets


def signatures(points,names,markers):
    """All named pairs; report missingness without fabricating coordinates."""
    result={}
    for n,m in combinations(markers,2):
        if n not in names or m not in names:
            result[n+'/'+m]=dict(frames=0,median_m=None);continue
        x=points[:,names.index(n)];y=points[:,names.index(m)]
        good=np.isfinite(x).all(1)&np.isfinite(y).all(1)&~np.all(x==0,1)&~np.all(y==0,1)
        d=np.linalg.norm(x[good]-y[good],axis=1);med=float(np.median(d)) if len(d) else None
        result[n+'/'+m]=dict(frames=len(d),median_m=med,p05_m=float(np.percentile(d,5)) if len(d) else None,
            p95_m=float(np.percentile(d,95)) if len(d) else None,
            deviation_p95_m=float(np.percentile(abs(d-med),95)) if len(d) else None,
            minimum_m=float(d.min()) if len(d) else None,maximum_m=float(d.max()) if len(d) else None)
    return result


def cluster(vectors,threshold_m):
    """Complete-link pair-distance RMS clustering; diagnostic, never disposal."""
    x=np.asarray(vectors,float)
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Complete pair signatures required')
    if len(x)==1:return np.ones(1,int)
    Z=linkage(x,method='complete',metric=lambda a,b:float(np.sqrt(np.mean((a-b)**2))))
    return fcluster(Z,threshold_m,criterion='distance')


def global_basis(points,names):
    """Publisher axis fields are metadata witnesses, never surface markers."""
    required=['oglobal','xglobal','yglobal','zglobal']
    if not all(n in names for n in required):return dict(status='absent')
    p=points[:,[names.index(n) for n in required]];good=np.isfinite(p).all((1,2))
    if not good.any():return dict(status='missing')
    v=np.transpose(p[good,1:]-p[good,:1],(0,2,1));length=np.linalg.norm(v,axis=1)
    valid=(length>0).all(1);v=v[valid];length=length[valid]
    if not len(v):return dict(status='degenerate')
    v=v/length[:,None,:]
    errors=np.max(abs(np.swapaxes(v,1,2)@v-np.eye(3)),axis=(1,2));det=np.linalg.det(v)
    stable=(errors<1e-5)&(abs(det-1)<1e-5)
    if not stable.all():return dict(status='corrupt_or_mixed',valid_frames=int(stable.sum()),frames=len(p),orthogonality_error_max=float(errors.max()))
    candidates={'Z_up':np.eye(3),'Y_up':Z_TO_Y}
    error={k:float(np.max(abs(v-R))) for k,R in candidates.items()};key=min(error,key=error.get)
    if error[key]>1e-5:return dict(status='unregistered_basis',basis_median=np.median(v,axis=0).tolist())
    return dict(status='qualified_axis_field',source_basis=key,matrix=np.median(v,axis=0).tolist(),
        axis_length_m_median=np.median(length,axis=0).tolist(),frames=len(p),error_max=error[key])


def to_y_up(points,basis):
    if basis not in ('Y_up','Z_up'):raise ValueError('Explicit qualified source basis required')
    R=np.eye(3) if basis=='Y_up' else Z_TO_Y
    assert np.allclose(R.T@R,np.eye(3)) and np.linalg.det(R)==1
    return np.asarray(points)@R.T


def conflict(left,right):
    """Frozen 25% / 8 robust-scale broad bands, not an IK acceptance gate."""
    def band(pair):return max(.25*pair['median_m'],8*pair['robust_sigma_m'])
    return abs(left['median_m']-right['median_m'])>band(left)+band(right)
