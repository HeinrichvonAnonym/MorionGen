#!/usr/bin/env python
"""Source/header/layout preparation only. No source IK or certificate calls."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import argparse, csv, json, sys
import numpy as np
import osim_optical_pilot_support as u
from motiogen.evalkit.alignment import grand_challenge_prescreen as a
from motiogen.evalkit.alignment import grand_challenge_lowerlimb as ll
from motiogen.evalkit.alignment.c3d_points import IntelFloatPoints
from motiogen.evalkit.alignment.core import optical_prescreen as pre

BASE='1bdc4c3aba6e0ac7668cc05fe19804ee4636cc71'
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_grand_challenge_lowerlimb_prep_v1')
PREV=OUT.parent/'20261128_grand_challenge_prescreen_v1'
DENIALS=dict(u.DENIALS,IK_called=False,certificate_issued=False,coordinate_repairs=0,label_changes=0)
TARGETS={'3':['sc_chairrise2','sc_mtpgait5'],'4':['jw_staticmaxiso1','jw_staticmaxiso2','jw_unloadlegext1']}


def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    return v


def write(path,value,compact=False):
    path=Path(path)
    assert path.is_relative_to(OUT) or path.is_relative_to(u.CFG) or path.parent==u.ROOT/'develop_logs/notes'
    data=json.dumps(clean(value),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
    if not path.is_relative_to(OUT) or compact:assert len(data.encode())<500000
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as f:f.write(data)
    return u.asset(path)


def inputs():
    reg=u.read(PREV/'registration.json');a.roster(reg['rows'])
    return reg,u.read(PREV/'capture_ledger.json')['rows'],u.read(PREV/'member_ledger.json')['rows']


def native(row):
    assert u.sha(row['source']['path'])==row['source']['sha256']
    assert u.sha(row['decoded']['path'])==row['decoded']['sha256']
    with np.load(row['decoded']['path']) as z:
        return dict(points=z['points'].copy(),names=z['names'].tolist(),times=z['times'].copy())


def family(trial):
    s=trial.split('_',1)[1]
    for k in ('static','2legsquat','calfrise','ngait_og','ngait_tm','ngait','chairrise','wpgait','mtpgait','medthrust','mildcrouch','moderatecrouch','crouch','bouncy','smooth'):
        if s.startswith(k):return k
    return s.rstrip('0123456789')


def resolve_world(row,data):
    x=data['points'];ns=data['names'];witness=ll.global_basis(x,ns)
    if witness['status']=='qualified_axis_field':return witness['source_basis'],witness
    # Early files contain no axis glyphs; standing/gait heights establish +Z.
    if row['competition'] in ('1','2'):
        return 'Z_up',dict(witness,qualification='collection1_2_original_standing_and_gait_height_evidence')
    high=[ns.index(n) for n in ('rasis','lasis','rpsis','lpsis') if n in ns]
    low=[ns.index(n) for n in ('rheel','lheel','rtoe','ltoe') if n in ns]
    if len(high)>=2 and len(low)>=2:
        v=x[:,high+low];good=np.isfinite(v).all((1,2))&~np.any(np.all(v==0,axis=2),axis=1)
        if good.any():
            delta=np.median(v[good,:len(high)].mean(1)-v[good,len(high):].mean(1),axis=0)
            axis=int(np.argmax(delta));other=np.delete(abs(delta),axis)
            if axis in (1,2) and delta[axis]>.4 and delta[axis]>2*other.max():
                return ('Y_up' if axis==1 else 'Z_up'),dict(witness,qualification='original_pelvis_foot_height_crosscheck',median_height_vector_m=delta)
    return None,dict(witness,qualification='unqualified_no_independent_world_witness')


def bounds(points,names,c):
    result={}
    for body,markers in ll.core_groups(c).items():
        missing=sorted(set(markers)-set(names))
        if missing:result[body]=dict(structurally_missing=missing,complete_frames=0);continue
        x=points[:,[names.index(n) for n in markers]];f=a.template_fit(x)
        result[body]=dict(markers=markers,complete_frames=int(np.isfinite(x).all((1,2)).sum()),
            oracle=None if f is None else a.distribution(f['residual']),
            pair_RMS_lower_bound_m=None if f is None else f['relaxed_pair_RMS_lower_bound_m'])
    return result


def source_rows():
    reg,caps,_=inputs();byhash={r['source']['sha256']:r for r in reg['rows']};records=[];world=[]
    for cap in caps:
        if cap['decision']!='retained':continue
        row=byhash[cap['chosen_sha256']];data=native(row);c=row['competition'];x=data['points'];ns=data['names']
        signatures={b:ll.signatures(x,ns,ms) for b,ms in ll.core_groups(c).items()}
        expected,basis=resolve_world(row,data)
        normals=[];height=[]
        if all(n in ns for n in ['rasis','lasis','rheel','lheel']):
            values=x[:,[ns.index(n) for n in ['rasis','lasis','rheel','lheel']]]
            good=np.isfinite(values).all((1,2))&~np.any(np.all(values==0,axis=2),axis=1)
            if good.any() and expected:
                y=ll.to_y_up(values[good],expected);height=np.median((y[:,:2].mean(1)-y[:,2:].mean(1)),axis=0).tolist()
        core_names=[n for v in ll.core_groups(c).values() for n in v]
        counts={n:0 if n not in ns else int((np.isfinite(x[:,ns.index(n)]).all(1)&~np.all(x[:,ns.index(n)]==0,axis=1)).sum()) for n in core_names}
        rec=u.read(cap['chosen_analysis'])
        records.append(dict(competition=c,trial=row['trial'],source=row['source'],decoded=row['decoded'],
            frames=len(x),names=ns,family=family(row['trial']),preprocessing=row['preprocessing'],format=row['format'],
            core_pairs=signatures,core_coverage=counts,previous_source_mask=rec['arrays'],source_evidence=cap['chosen_analysis'],
            world_basis=expected,world_axis_witness=basis,median_pelvis_minus_heels_target_m=height))
    # Inspect EVERY readable representation's coordinate metadata, not just the chosen one.
    unique={r['source']['sha256']:r for r in reg['rows'] if r['status']=='decoded'}
    for row in unique.values():
        d=native(row);c=row['competition'];expected,b=resolve_world(row,d)
        world.append(dict(competition=c,trial=row['trial'],source=row['source'],preprocessing=row['preprocessing'],format=row['format'],expected_basis=expected,witness=b))
    write(OUT/'source_core_records.json',dict(rows=records,**DENIALS));write(OUT/'world_basis_audit.json',dict(rows=world,**DENIALS))
    return records


def header_and_c3d():
    reg,_,_=inputs();cor=u.read(OUT/'corroboration_manifest.json')['sources'];records=[]
    for row in reg['rows']:
        if row['status']=='decoded':continue
        structure,literal=ll.trc_structure(row['source']['path']);c=row['competition'];trial=row['trial']
        others=list({r['source']['sha256']:r for r in reg['rows'] if r['competition']==c and r['trial']==trial and r['status']=='decoded'}.values())
        diagnostics=[]
        for other in others:
            data=native(other);x=data['points'];errors=[];tail=[];bad=structure['malformed_rows']
            if len(x)!=len(literal):continue
            for i,v in enumerate(literal):
                if v is None:continue
                # Audit only: raw 3/4 TRC is already Y-up; sync returns to Z-up.
                transformed=v@ll.Z_TO_Y if c in ('3','4') else v
                n=min(len(v),x.shape[1]);errors.extend(abs(transformed[:n]*.001-x[i,:n]).ravel())
                tail.append(bool(np.all(x[i,n:]==0)) if n<x.shape[1] else None)
            diagnostics.append(dict(source=other['source'],same_rows=True,ordinal_coordinate_max_difference_m=float(np.nanmax(errors)) if errors else None,
                malformed_rows=len(bad),zero_padded_tail_rows=sum(v is True for v in tail),
                wrong_label_semantics_not_repaired=True,rigid_bounds=bounds(x,data['names'],c)))
        cd=next((v for v in cor if Path(v['member']).stem.casefold()==trial),None)
        c3d=None
        if cd:
            assert u.sha(cd['path'])==cd['sha256'];d=IntelFloatPoints(Path(cd['path']).read_bytes());ns=[ll.normalized(n) for n in d.names]
            x=d.points.copy();x[~d.valid]=np.nan
            # The named native channel order is independent of the broken TRC ordinal order.
            missing={n:int((~d.valid[:,ns.index(n)]).sum()) for n in structure['normalized_labels'] if n in ns and not d.valid[:,ns.index(n)].all()}
            c3d=dict(source={k:cd[k] for k in ('path','sha256')},archive=cd['archive'],nested_chain=cd['nested_chain'],member=cd['member'],
                names=ns,frames=d.frames,first_time_s=float(d.times[0]),last_time_s=float(d.times[-1]),
                actual_missing_named_channels=sorted(set(structure['normalized_labels'])-set(ns)),native_invalid_frames=missing,
                world_basis=ll.global_basis(x,ns),rigid_bounds=bounds(x,ns,c),coordinates_repaired=False)
            # Compare every declared, present, valid named C3D point with published sync values.
            matches={}
            for other in others:
                data=native(other)
                if len(data['points'])!=len(x):continue
                detail={}
                for n in ll.core_groups(c):
                    vals=[];good_ct=0
                    for marker in ll.core_groups(c)[n]:
                        if marker not in ns or marker not in data['names']:continue
                        valid=d.valid[:,ns.index(marker)];e=np.linalg.norm(x[:,ns.index(marker)]-data['points'][:,data['names'].index(marker)],axis=1)
                        vals.extend(e[valid]);good_ct+=int(valid.sum())
                    detail[n]=a.distribution(vals)
                matches[other['source']['sha256']]=detail
            c3d['sync_named_coordinate_comparison']=matches
        records.append(dict(competition=c,trial=trial,raw_source=row['source'],prior_error=row['error'],structure=structure,
            published_sync_comparisons=diagnostics,C3D_corroboration=c3d))
    return write(OUT/'header_forensics.json',dict(rows=records,raw_TRC_unparsed_status_preserved=True,**DENIALS))


def layout_audit(records):
    pairs=u.read(PREV/'pairing_v2/trial_pairing.json')['rows'];knee={}
    for r in pairs:
        knee[(r['competition'],r['trial'])]=any(x['kind']=='measured_implant_load' and x['publisher_shared_clock_candidate']
            and x['match_basis'] in ('exact_normalized_source_trial_name','same_subject_action_index_separator_alias') and x.get('overlap_s',0)>0 for x in r['clock_comparisons'])
    assert sum(knee.values())==264
    results={}
    for c,bs in [('4',['LFoot','RFoot']),('6',['RThigh']),('5',['LFoot','RFoot']),('2',['LThigh'])]:
        included=[];vectors=[];missing=[]
        for r in records:
            if r['competition']!=c:continue
            vec=[v['median_m'] for b in bs for _,v in sorted(r['core_pairs'][b].items())]
            if any(x is None for x in vec):missing.append(r['trial']);continue
            included.append(r);vectors.append(vec)
        x=np.array(vectors);cuts={}
        for threshold in (.005,.010,.020):
            labels=ll.cluster(x,threshold);groups=[]
            for label in sorted(set(labels)):
                ids=np.flatnonzero(labels==label);members=[included[i] for i in ids];centroid=np.median(x[ids],axis=0)
                groups.append(dict(diagnostic_label=int(label),trials=[r['trial'] for r in members],count=len(members),
                    centre_pair_distances_m=centroid,pair_RMS_diameter_m=float(max((np.sqrt(np.mean((x[i]-x[j])**2)) for i,j in combinations(ids,2)),default=0)),
                    action_families=dict(Counter(r['family'] for r in members)),knee_positive_overlap=sum(knee[(c,r['trial'])] for r in members),
                    source_paths=[r['source']['path'] for r in members]))
            cuts[str(threshold)]=groups
        results[c]=dict(bodies=bs,complete_pair_signature_trials=len(included),missing_signature_trials=missing,
            trials=[r['trial'] for r in included],vectors_m=x,diagnostic_cuts=cuts,
            threshold_is_not_disposition_rule=True,physical_shoe_change_or_session_time_not_proven=True)
    return write(OUT/'layout_clusters.json',dict(collections=results,original_knee_positive_overlap=264,**DENIALS))


def targeted(records):
    reg,_,_=inputs();byhash={r['source']['sha256']:r for r in reg['rows']};results={}
    for c,body,extra in [('2','LThigh',['lpatella']),('5','RFoot',['rtoemedial','rtoelateral']),('6','RThigh',['rpatella'])]:
        rr=[]
        for rec in records:
            if rec['competition']!=c:continue
            row=byhash[rec['source']['sha256']];d=native(row);markers=ll.core_groups(c)[body]+extra
            ps=ll.signatures(d['points'],d['names'],markers)
            detail=dict(trial=row['trial'],source=row['source'],pairs=ps)
            if c=='2':
                ns=d['names'];x=d['points'];ms=['lthighinferior','lthighlateral','lpatella']
                if set(ms)<=set(ns):
                    v=x[:,[ns.index(n) for n in ms]];g=np.isfinite(v).all((1,2))&~np.any(np.all(v==0,2),1)
                    ds=np.linalg.norm(v[g,0]-v[g,2],axis=1)-np.linalg.norm(v[g,1]-v[g,2],axis=1)
                    detail['inferior_minus_lateral_distance_to_patella_m']=dict(frames=len(ds),percentiles=np.percentile(ds,[5,50,95]) if len(ds) else [],
                        inferior_closer_frames=int((ds<0).sum()),patella_not_used_in_core_fit=True)
            if c=='6' and row['trial']=='dm_hip_rstar1':detail['rigid_bounds']=bounds(d['points'],d['names'],c)
            rr.append(detail)
        results[c]=rr
    return write(OUT/'targeted_point_pairs.json',dict(collections=results,**DENIALS))


def inspect():
    u.environment();deps=u.dependencies(__file__)
    write(OUT/'analysis_registration.json',dict(baseline=BASE,environment=u.environment(),implementation=deps,
        prior_deliveries=u.asset(PREV/'delivery_manifest.json'),
        diagnostic_cluster_cuts_m=[.005,.010,.020],cluster_metric='complete-link RMS of all within-body named pair medians; no source deletion based on cluster label',
        calibration_selection='lexical source action names within qualified attachment layout and source support; no IK or oracle residual used',
        legacy_mask_policy='Original two-action source detector remains distinct from later four-family geometry calibration',**DENIALS))
    records=source_rows();refs=dict(headers=header_and_c3d(),layouts=layout_audit(records),targeted=targeted(records))
    write(OUT/'inspection_index.json',dict(artifacts=refs,source_core_records=u.asset(OUT/'source_core_records.json'),world_basis=u.asset(OUT/'world_basis_audit.json'),**DENIALS))
    print(json.dumps(refs),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['inspect']);args=parser.parse_args()
    if args.mode=='inspect':inspect()
