"""Initialize one fixed tree from all available original calibration evidence.

A missing marker in one action is not grounds to discard that action, actor,
or the other action's evidence. Parameter-specific support is recorded. No
point is interpolated and the subsequent joint objective retains both actions.
"""
import numpy as np
from .articulated import FixedSkeleton


def available_seed_geometry(records,config):
    names,parents=config['names'],config['parents'];markers=list(config['markers'])
    owners=np.array([names.index(config['markers'][n]['body']) for n in markers])
    offsets=[];sites=[];coverage=[];offset_coverage=[]
    for points,frames,anchors in records:
        off=np.full((len(names),3),np.nan);off[0]=0;counts={}
        for j,parent in enumerate(parents[1:],1):
            v=np.einsum('tji,tj->ti',frames[:,parent],anchors[:,j]-anchors[:,parent])
            good=np.isfinite(v).all(1);counts[names[j]]=int(good.sum())
            if good.any():off[j]=np.mean(v[good],axis=0)
        v=np.einsum('tmji,tmj->tmi',frames[:,owners],points-anchors[:,owners])
        good=np.isfinite(v).all(2);site=np.full((len(markers),3),np.nan)
        for j in range(len(markers)):
            if good[:,j].any():site[j]=np.mean(v[good[:,j],j],axis=0)
        offsets.append(off);sites.append(site);coverage.append(dict(zip(markers,good.sum(0).tolist())));offset_coverage.append(counts)
    off=np.asarray(offsets);site=np.asarray(sites)
    if not np.isfinite(off).all(-1).any(0).all() or not np.isfinite(site).all(-1).any(0).all():
        raise ValueError('Both calibration actions lack evidence for a fixed parameter; no invented seed')
    sk=FixedSkeleton(tuple(names),tuple(parents),np.nanmean(off,0),tuple(config['intrinsic_orders']))
    provenance={'markers_per_action':coverage,'offsets_per_action':offset_coverage,
        'single_action_seeded_markers':[n for j,n in enumerate(markers) if np.isfinite(site[:,j]).all(1).sum()==1],
        'single_action_seeded_offsets':[n for j,n in enumerate(names) if np.isfinite(off[:,j]).all(1).sum()==1],
        'weighting':'equal action means where observable; absent parameter evidence is missing, not zero',
        'both_actions_retained_in_joint_calibration':True,'imputed_points':0}
    return sk,owners,np.nanmean(site,0),provenance
