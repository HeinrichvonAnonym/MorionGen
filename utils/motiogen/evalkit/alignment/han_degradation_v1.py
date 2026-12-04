"""Versioned Han auxiliary aliases. S7-v2 exporter and all old rigs stay frozen."""
from pathlib import Path
import numpy as np
from .core._io import read,asset
from .core.handoff_contract import CANONICAL_BODIES
from .core.han_kxdev_access import ACTORS,require_actor
from .core.k2_fixed_actor import require_development
from .s7_formats import SEGMENTS,public_names
from .s7_degradation import _source_rest_nodes,build_rig as original_build_rig


def han_aliases(root):
    cfg=read(asset(Path(root)/'config/evalkit_osim_alignment_v1/han17_auxiliary_nodes_v1.json'))
    expected={'left_collar':'LShoulderGirdle','right_collar':'RShoulderGirdle','LeftShoulder':'LShoulderGirdle','RightShoulder':'RShoulderGirdle'}
    if cfg['schema']!='han17-auxiliary-node-aliases-v1' or cfg['family']!='han_native_17' or cfg['aliases']!=expected or cfg['independent_observations'] is not False:
        raise PermissionError('unregistered_Han_auxiliary_aliases')
    return cfg['aliases']


def build_rig(actor,method,root):
    actor_id=actor['actor_id']
    if actor_id.startswith('han/'):
        require_actor(actor_id)  # reject sealed subjects before resolving a path
        return _han_build_rig(actor,method,root)
    require_development(actor_id)
    return original_build_rig(actor,method,root)


def _han_build_rig(actor,method,root):
    template_method='primal' if method in ('chois','motionlcm','omnicontrol') else method
    ref=asset(Path(root)/'config/evalkit_k_calibration'/f'{template_method}.json');template=read(ref)
    count=22 if method in ('chois','dart','primal','motionlcm','omnicontrol') else len(template['names'])
    names=template['names'][:count];parents=template['parents'][:count];old=np.array(template['neutral_joints'][:count])
    neutral,nodes,family=_source_rest_nodes(actor);B=np.eye(3);aliases=public_names(names)
    known={aliases.index(SEGMENTS[body]):i for i,body in enumerate(CANONICAL_BODIES)}
    rest=np.zeros_like(old)
    auxiliary={'spine1':'Spine1','spine2':'Spine2','Spine':'Spine','neck':'Neck','Neck2':'Neck',
        'left_collar':'LeftShoulder','right_collar':'RightShoulder','LeftShoulder':'LeftShoulder','RightShoulder':'RightShoulder'}
    if family=='pig17':
        auxiliary={k:v for k,v in auxiliary.items() if k not in ('spine1','spine2','Spine','neck','Neck2')}
        auxiliary.update(left_collar='LClavicle',right_collar='RClavicle',LeftShoulder='LClavicle',RightShoulder='RClavicle')
    if family=='han_native_17':
        auxiliary.update(han_aliases(root))
    for j,p in enumerate(parents):
        if j in known:rest[j]=neutral[known[j]];continue
        if auxiliary.get(names[j]) in nodes:
            rest[j]=nodes[auxiliary[names[j]]];continue
        descendants=[]
        for k in known:
            chain=[];q=k
            while q>=0 and q!=j:chain.append(q);q=parents[q]
            if q==j:descendants.append((len(chain),k))
        if descendants and p>=0:
            _,k=min(descendants);chain=[];q=k
            while q!=p:chain.append(q);q=parents[q]
            total=sum(np.linalg.norm(old[n]-old[parents[n]]) for n in chain)
            weight=np.linalg.norm(old[j]-old[p])/total if total>1e-12 else 1/len(chain)
            rest[j]=rest[p]+weight*(neutral[known[k]]-rest[p])
        else:rest[j]=rest[p]+old[j]-old[p] if p>=0 else np.zeros(3)
    for j,i in known.items():
        if aliases[j]!=SEGMENTS[CANONICAL_BODIES[i]]:raise ValueError('Canonical segment semantic identity mismatch')
    return dict(version='source-rest-rig-3',units='m',axes='right-handed Y-up',names=names,parents=parents,
        neutral_joints=rest.tolist(),geometry_policy='fixed_for_actor_across_all_windows',stock_mesh_fk_compatible=False,
        observed_nodes=[j in known for j in range(count)],source_nodes=[CANONICAL_BODIES[known[j]] if j in known else None for j in range(count)],
        segment_frame_basis=np.tile(np.eye(3),(count,1,1)).tolist(),decoded_native_right_basis=np.eye(3).tolist(),
        source_canonical_basis=B.tolist(),canonical_basis=np.eye(3).tolist(),rotation_gauge='frozen canonical chart; no hub direction transport; missing twist numerical gauge never observed',
        source_static_geometry=actor['source_model'],template_topology=ref,window_geometry_updates=0)
