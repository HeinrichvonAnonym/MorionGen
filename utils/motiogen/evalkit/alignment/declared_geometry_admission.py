"""Source-declared fixed geometry admission, never a fitted-pose accuracy test."""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .artifacts import asset,verify_asset
from .source_catalog import ExcludedSource


def native_local_lengths(definition):
    """All within-body landmark distances; invariant to local origin/frame choice.

    MVNX source declarations only. No agent-generated model, fitted joint centre,
    moving cross-body distance, or measured residual enters source admission.
    """
    from itertools import combinations
    result={}
    for segment in definition['segments']:
        points=segment['points']
        for left,right in combinations(sorted(points),2):
            delta=np.asarray(points[left]['pos_b_m'])-np.asarray(points[right]['pos_b_m'])
            result[segment['name']+'/'+left+':'+right]=float(np.linalg.norm(delta))
    if not result or not all(np.isfinite(v) for v in result.values()):
        raise ValueError('Incomplete original native local geometry')
    return result


def maximal_cliques(neighbours):
    """Exact compatible sets; no central exemplar can hide pairwise conflicts."""
    def visit(chosen,candidates,previous):
        if not candidates and not previous:
            yield chosen;return
        pivot=max(candidates|previous,key=lambda v:len(candidates&neighbours[v]))
        for v in sorted(candidates-neighbours[pivot]):
            yield from visit(chosen|{v},candidates&neighbours[v],previous&neighbours[v])
            candidates.remove(v);previous.add(v)
    yield from visit(set(),set(range(len(neighbours))),set())


def admit_fixed_geometry(records,limit_m,maximum_tail_fraction):
    """Keep a mutually compatible dominant core of original motion families.

    Features must be independently declared, pose-invariant geometric lengths.
    Observed skin-marker residuals and moving multi-segment distances are not
    valid inputs. Optional geometry_bounds retain the full observed range of
    each fixed length; a stable median cannot hide within-motion shape changes.
    Multiple fragments/exports never increase a motion's weight.
    """
    if not np.isfinite(limit_m) or limit_m<=0 or not 0<=maximum_tail_fraction<.5:
        raise ValueError('Positive source quality limit and frozen tail policy required')
    if not records or len({r['source_id'] for r in records})!=len(records):raise ValueError('Nonempty unique original source roster required')
    groups=defaultdict(list)
    for row in records:
        if not row['actor_id']:raise ValueError('Explicit actor identity required')
        groups[row['actor_id']].append(row)
    actors=[];sources=[];motions=[]
    for actor,original in sorted(groups.items()):
        available=sorted([r for r in original if r['geometry'] is not None],key=lambda r:r['source_id'])
        owners=defaultdict(set);bounds=[];internally_compatible=set()
        for i,row in enumerate(available):
            if not row['geometry'] or not row['motion_families']:raise ValueError('Available geometry requires features and original motion identities')
            if not all(np.isfinite(v) and v>=0 for v in row['geometry'].values()):raise ValueError('Invalid declared geometry')
            interval=row.get('geometry_bounds',{k:(v,v) for k,v in row['geometry'].items()})
            if interval.keys()!=row['geometry'].keys() or any(
                len(v)!=2 or not np.isfinite(v).all() or not 0<=v[0]<=row['geometry'][k]<=v[1]
                for k,v in interval.items()):raise ValueError('Invalid fixed geometry bounds')
            bounds.append(interval)
            rounding=32*np.finfo(float).eps*max(1.,*(v[1] for v in interval.values()))
            if max(v[1]-v[0] for v in interval.values())<=limit_m+rounding:internally_compatible.add(i)
            for m in row['motion_families']:owners[m].add(i)
        neighbours=[set() for _ in available];pairs=[]
        for i,a in enumerate(available):
            for j in range(i+1,len(available)):
                b=available[j];same=a['geometry'].keys()==b['geometry'].keys();difference=None;worst=None
                if same:
                    keys=sorted(a['geometry']);d=np.array([
                        max(abs(bounds[i][k][0]-bounds[j][k][1]),abs(bounds[i][k][1]-bounds[j][k][0])) for k in keys])
                    index=int(d.argmax());difference=float(d[index]);worst=keys[index]
                    # Norm/subtraction roundoff only; not a biological allowance.
                    rounding=float(32*np.finfo(float).eps*max(1.,*(v[1] for v in bounds[i].values()),*(v[1] for v in bounds[j].values())))
                    compatible=bool(i in internally_compatible and j in internally_compatible and difference<=limit_m+rounding)
                else:compatible=False;rounding=None
                if compatible:neighbours[i].add(j);neighbours[j].add(i)
                pairs.append({'left':a['source_id'],'right':b['source_id'],'compatible':compatible,
                              'maximum_fixed_length_difference_m':difference,'worst_feature':worst,
                              'same_declared_semantics':same,'arithmetic_allowance_m':rounding})
        def supported(clique):return {m for m,ids in owners.items() if ids<=clique}
        cliques=[c for c in maximal_cliques(neighbours) if c<=internally_compatible] if available else []
        if not cliques:cliques=[set()]
        # Lexical ordering is deterministic and independent of downstream K/R.
        best=sorted(cliques,key=lambda c:(-len(supported(c)),-len(c),tuple(available[i]['source_id'] for i in sorted(c))))[0]
        accepted=supported(best);bad=len(owners)-len(accepted)
        bad_fraction=bad/len(owners) if owners else None
        exclude=not owners or bad_fraction>maximum_tail_fraction
        reason='no_available_motion_geometry' if not owners else 'widespread_fixed_geometry_difference' if exclude else 'dominant_fixed_geometry_with_tail_exclusions'
        actors.append({'actor_id':actor,'decision':'exclude' if exclude else 'admit','reason':reason,
            'original_source_files':len(original),'available_source_models':len(available),
            'unavailable_source_files':[r['source_id'] for r in original if r['geometry'] is None],
            'internally_inconsistent_source_files':[r['source_id'] for i,r in enumerate(available) if i not in internally_compatible],
            'known_original_motion_families':len(owners),'largest_compatible_motion_core':len(accepted),
            'inconsistent_motion_families':bad,'inconsistent_motion_fraction':bad_fraction,
            'compatible_source_core':[available[i]['source_id'] for i in sorted(best)],'pairs':pairs})
        for m,ids in sorted(owners.items()):
            keep=not exclude and m in accepted
            motions.append({'actor_id':actor,'motion_family':m,'source_ids':[available[i]['source_id'] for i in sorted(ids)],
                            'decision':'admit' if keep else 'exclude','reason':reason if exclude else 'compatible_geometry' if keep else 'tail_geometry_conflict'})
        for row in original:
            keep=not exclude and row['geometry'] is not None and all(m in accepted for m in row['motion_families'])
            sources.append({k:row[k] for k in ('source_id','actor_id','source','motion_families')} |
                {'decision':'admit' if keep else 'exclude','reason':reason if exclude else 'unavailable_source' if row['geometry'] is None else 'compatible_geometry' if keep else 'contains_excluded_motion'})
    return {'actors':actors,'sources':sources,'motions':motions,'limit_m':limit_m,
        'maximum_tail_fraction':maximum_tail_fraction,'qualification':'source_eligibility_only',
        'A_passed':False,'k2_0_allowed':False}


class DeclaredGeometryAdmission:
    def __init__(self,pointer):
        self.reference=asset(pointer);p=json.loads(Path(pointer).read_text())
        if p.get('schema')!='active-declared-geometry-admission-v1':raise ValueError('Unknown declared geometry admission')
        self.references=[self.reference,p['admission'],p['registration']]
        for ref in self.references:verify_asset(ref)
        self.document=json.loads(Path(p['admission']['path']).read_text())
        if self.document['registration']!=p['registration']:raise ValueError('Admission belongs to another frozen policy')
        self.rows={r['source_id']:r for r in self.document['sources']}
        if len(self.rows)!=len(self.document['sources']) or not self.rows:raise ValueError('Empty/duplicate declared sources')
        self.motions={(r['actor_id'],r['motion_family']):r for r in self.document['motions']}

    def resolve_for_alignment(self,source,actor_id,motion_family):
        for ref in self.references:verify_asset(ref)
        key=str(Path(source).resolve());row=self.rows.get(key)
        if row is None or row['actor_id']!=actor_id:raise ValueError('Unregistered source or wrong source actor')
        verify_asset(row['source'])
        if motion_family not in row['motion_families']:raise ValueError('Motion not supplied by this source')
        motion=self.motions.get((actor_id,motion_family))
        if row['decision']!='admit' or motion is None or motion['decision']!='admit':
            raise ExcludedSource(row['reason']+': '+actor_id)
        return {'source':dict(row['source']),'actor_id':actor_id,'motion_family':motion_family,
                'A_qualified':False,'k2_0_allowed':False}
