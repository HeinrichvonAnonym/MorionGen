"""Modern, read-only Grand Challenge source adapter. No historical runner imports.

All coordinate changes below are analysis views, never modifications of source
arrays. A fixed-template Procrustes optimum is conditional on that template;
its residual is not an unconditional hardware or anatomical accuracy bound.
"""
from itertools import combinations, permutations
import re
import numpy as np
from .core import optical_prescreen as pre

SOURCE_MISSING=np.uint8(16)
ZERO_UNQUALIFIED=np.uint8(32)
SCENE_OUTLIER=np.uint8(64)
STRUCTURAL_MISSING=np.uint8(128)
EXPECTED={'1':60,'2':74,'3':196,'4':600,'5':107,'6':122}
CODES={'1':'JW','2':'DM','3':'SC','4':'JW','5':'PS','6':'DM'}


def category(competition,name):
    if name.startswith('auxiliary/') or 'pole' in name or 'cable' in name:return 'equipment'
    if name in ('oglobal','xglobal','yglobal','zglobal'):return 'global_axis'
    if name.endswith('center') or name in ('lhjc','rhjc','lkjc','rkjc','lajc','rajc'):return 'provider_virtual'
    if name=='sacral':return 'surface' if competition in ('1','2') else 'provider_virtual'
    axial={'back','neck','sternum','xiphoid','thoracic','lumbar'}
    suffixes={'asis','psis','shoulder','elbow','elbowmedial','wrist','radius','ulna',
              'thighsuperior','thighinferior','thighlateral','kneelateral','kneemedial','patella',
              'shanksuperior','shankinferior','shanklateral','anklelateral','anklemedial',
              'heel','midfootsuperior','midfootlateral','toe','toemedial','toelateral'}
    if name in axial or name[:1] in ('l','r') and name[1:] in suffixes:return 'surface'
    # Do not infer measured-surface status from a plausible anatomical name.
    return 'undocumented_field_not_admitted'


def body(name):
    if name in ('rasis','lasis','rpsis','lpsis','sacral'):return 'Pelvis'
    if name in ('back','neck','sternum','xiphoid','thoracic'):return 'Thorax'
    if name=='lumbar':return 'LumbarMonitor'
    side=name[0].upper();part=name[1:]
    if part=='shoulder':return side+'ShoulderGirdle'
    if part.startswith('elbow'):return side+'UpperArm'
    if part in ('wrist','radius','ulna'):return side+'ForearmDistal'
    if part.startswith(('thigh','knee')):return side+'Thigh'
    if part.startswith(('shank','ankle')):return side+'Shank'
    if part=='patella':return side+'PatellaMonitor'
    if part in ('heel','midfootsuperior','midfootlateral','toe','toemedial','toelateral'):return side+'Foot'
    raise ValueError('No qualified surface binding: '+name)


def roster(rows):
    from collections import Counter
    if dict(Counter(r['competition'] for r in rows))!=EXPECTED:raise ValueError('Original 1159 member denominator changed')
    keys=[(r['competition'],r['source']['path']) for r in rows]
    if len(keys)!=len(set(keys)) or len({r['source']['sha256'] for r in rows})!=917:raise ValueError('Duplicate/omitted original member or content')
    if any(r['actor_binding']['source_actor_code']!=CODES[r['competition']] for r in rows):raise ValueError('Declared identity changed')
    if sum(r['status']!='decoded' for r in rows)!=21:raise ValueError('Unparsed source denominator changed')


def groups(comp,names):
    quality={}
    for n in names:quality.setdefault(body(n),[]).append(n)
    diagnostics={k:list(v) for k,v in quality.items()}
    for side in ('l','r'):
        S=side.upper()
        diagnostics[S+'ThighCore']=[side+x for x in ('thighsuperior','thighinferior','thighlateral')]
        diagnostics[S+'ThighWithPatella']=diagnostics[S+'ThighCore']+[side+'patella']
        diagnostics[S+'ShankCore']=[side+x for x in ('shanksuperior','shankinferior','shanklateral')]
        diagnostics[S+'FootCore']=[side+x for x in ('heel','midfootsuperior','midfootlateral','toe')]
        diagnostics[S+'ForearmSpan']=[side+x for x in ('elbow','wrist','radius','ulna') if side+x in names]
    if 'lumbar' in names:diagnostics['PelvisWithLumbar']=quality['Pelvis']+['lumbar']
    diagnostics['ThoraxWithShoulders']=quality['Thorax']+['lshoulder','rshoulder']
    diagnostics={k:[n for n in v if n in names] for k,v in diagnostics.items() if v}
    return quality,diagnostics


def bilateral(names):
    pairs={}
    if {'rasis','lasis','rpsis','lpsis'}<=set(names):pairs['pelvis_front_vs_back']=(('rasis','lasis'),('rpsis','lpsis'))
    if {'rasis','lasis','rshoulder','lshoulder'}<=set(names):pairs['pelvis_vs_shoulders']=(('rasis','lasis'),('rshoulder','lshoulder'))
    for limb in ('thighsuperior','shanksuperior','heel'):
        if {'r'+limb,'l'+limb,'rasis','lasis'}<=set(names):pairs['pelvis_vs_'+limb]=(('rasis','lasis'),('r'+limb,'l'+limb))
    return pairs


def load(row,names,*,calibration=False):
    with np.load(row['decoded']['path']) as z:
        native_names=z['names'].tolist();points=z['points'].copy();times=z['times'].copy();valid=z['valid'].copy()
        assert native_names==row['marker_names'] and np.array_equal(points,z['source_values']*.001,equal_nan=True)
        assert np.array_equal(times,z['source_times']) and np.array_equal(valid,np.isfinite(points).all(-1))
    x=np.full((len(times),len(names),3),np.nan);reasons=np.full(x.shape[:2],STRUCTURAL_MISSING,np.uint8)
    native_slots=len(times)*len(native_names);surface_slots=0
    for j,n in enumerate(names):
        if n not in native_names:continue
        p=points[:,native_names.index(n)];x[:,j]=p;surface_slots+=len(times)
        reasons[:,j]=np.where(np.isfinite(p).all(-1),0,SOURCE_MISSING)
        reasons[np.all(p==0,axis=-1),j]|=ZERO_UNQUALIFIED
        reasons[np.any(abs(p)>100.,axis=-1),j]|=SCENE_OUTLIER
    digest=row['source']['sha256'];comp=row['competition']
    raw=pre.RawMotion('grand_challenge/'+CODES[comp]+'/collection_'+comp,digest,'calibration' if calibration else 'validation',tuple(names),x,times,reasons,
        dict(competition=comp,natural_code=CODES[comp],natural_identity_qualified=comp!='6',trial=row['trial'],source=row['source'],
             preprocessing=row['preprocessing'],format=row['format'],absolute_capture_clock_qualified=False,collection_not_new_person=True))
    finite=np.isfinite(points).all(-1);zero=np.all(points==0,axis=-1);far=np.any(abs(points)>100.,axis=-1)
    facts=dict(native_slots=native_slots,surface_native_slots=surface_slots,finite_native_observations=int(finite.sum()),
        zero_native_observations=int(zero.sum()),scene_native_observations=int(far.sum()),max_abs_coordinate_m=float(np.nanmax(abs(points))),
        entire_zero_channels=[n for j,n in enumerate(native_names) if zero[:,j].all()],
        entire_missing_channels=[n for j,n in enumerate(native_names) if not finite[:,j].any()],
        zero_counts={n:int(zero[:,j].sum()) for j,n in enumerate(native_names) if zero[:,j].any()},
        scene_counts={n:int(far[:,j].sum()) for j,n in enumerate(native_names) if far[:,j].any()},
        scene_surface_observations=int(((reasons&SCENE_OUTLIER)!=0).sum()),original_surface_finite=int(np.isfinite(x).all(-1).sum()),source_qualified_surface=int((reasons==0).sum()),
        per_surface_qualified={n:int((reasons[:,j]==0).sum()) for j,n in enumerate(names) if n in native_names},
        structural_missing_fields=sorted(set(names)-set(native_names)),original_clock_start_s=float(times[0]),original_clock_end_s=float(times[-1]),frames=len(times))
    return raw,facts


def distribution(x):
    x=np.asarray(x);v=x[np.isfinite(x)]
    return dict(n=int(len(v)),p50_m=float(np.median(v)) if len(v) else None,rms_m=float(np.sqrt(np.mean(v*v))) if len(v) else None,
        p95_m=float(np.percentile(v,95)) if len(v) else None,max_m=float(v.max()) if len(v) else None)


def fit(template,points):
    """Batched proper rotation, template row-vectors to observed row-vectors."""
    X=template-template.mean(0);centres=points.mean(1);Y=points-centres[:,None]
    U,s,Vh=np.linalg.svd(np.einsum('mi,nmj->nij',X,Y));sign=np.linalg.det(U@Vh)
    correction=np.broadcast_to(np.eye(3),U.shape).copy();correction[:,2,2]=sign
    R=U@correction@Vh;pred=X[None]@R+centres[:,None]
    return np.linalg.norm(pred-points,axis=-1),R,centres


def template_fit(points,*,iterations=20):
    """Per-record numerical oracle, not a fitted actor or certified global optimum."""
    good=np.isfinite(points).all((1,2));p=points[good]
    if len(p)<3 or p.shape[1]<3:return None
    rank=np.linalg.svd(p-p.mean(1)[:,None],compute_uv=False)[:,1]>1e-10
    p=p[rank]
    if not len(p):return None
    template=p[0]-p[0].mean(0);change=None
    for k in range(iterations):
        e,R,c=fit(template,p);local=np.einsum('nmi,nji->nmj',p-c[:,None],R)
        updated=local.mean(0);change=float(np.linalg.norm(updated-template,axis=-1).max());template=updated
        if change<=1e-7:break
    e,R,c=fit(template,p)
    pairs=list(combinations(range(p.shape[1]),2));dist=np.stack([np.linalg.norm(p[:,a]-p[:,b],axis=-1) for a,b in pairs],axis=1)
    relaxed=float(np.sqrt(np.sum((dist-dist.mean(0))**2)/(len(p)*p.shape[1]**2)))
    return dict(template=template,residual=e,valid_indices=np.flatnonzero(good)[rank],complete_frames=int(len(p)),iterations=k+1,last_change_m=change,
                converged=change<=1e-7,relaxed_pair_RMS_lower_bound_m=relaxed)


def permutation_probe(pair_medians,reference,labels):
    """Exhaust all assignments for <=6 points; no labels or decisions changed."""
    if not 3<=len(labels)<=6:return dict(status='not_checked_size')
    pairs=list(combinations(range(len(labels)),2));D=np.full((len(labels),len(labels)),np.nan)
    def get(mapping,a,b):return mapping.get(a+'/'+b,mapping.get(b+'/'+a))
    ref=np.array([get(reference,labels[i],labels[j]) for i,j in pairs],float)
    for i,j in pairs:D[i,j]=D[j,i]=get(pair_medians,labels[i],labels[j])
    if not np.isfinite(ref).all() or not np.isfinite(D[np.triu_indices(len(labels),1)]).all():return dict(status='unobservable_missing_pairs')
    scores=[]
    for perm in permutations(range(len(labels))):
        score=float(np.sqrt(np.mean([(D[perm[i],perm[j]]-ref[k])**2 for k,(i,j) in enumerate(pairs)])))
        scores.append((score,perm))
    base=scores[0][0];scores.sort();best,runner=scores[:2];perm=best[1]
    parity=sum(perm[i]>perm[j] for i in range(len(perm)) for j in range(i+1,len(perm)))%2
    return dict(status='checked',assignments=len(scores),identity_RMS_m=base,best_RMS_m=best[0],runner_up_RMS_m=runner[0],
        best_permutation=[labels[i] for i in perm],parity='even' if parity==0 else 'odd',
        candidate=bool(perm!=tuple(range(len(labels))) and base>.005 and best[0]*2<base),
        unique_label_swap_proven=False,rotation_or_symmetric_layout_can_be_ambiguous=True)


def gaps(reasons,times):
    counts=dict(short_intervals=0,long_or_edge_intervals=0,short_points=0,long_or_edge_points=0)
    for column in reasons.T:
        edges=np.flatnonzero(np.diff(np.r_[False,column!=0,False].astype(int)))
        for a,b in edges.reshape(-1,2):
            short=a>0 and b<len(times) and times[b]-times[a-1]<=.1+1e-12
            key='short' if short else 'long_or_edge';counts[key+'_intervals']+=1;counts[key+'_points']+=int(b-a)
    return counts


def disposition(status,facts=None):
    if status!='decoded':return 'unparsed','original_TRC_header_column_or_axis_conflict'
    if facts['scene_surface_observations']:return 'excluded','original_scene_coordinate_exceeds_100m_representation_only'
    if not facts['source_qualified_surface']:return 'excluded','no_qualified_original_surface_observations'
    return 'retained','source_observations_retained_pending_layout_and_topology_review'
