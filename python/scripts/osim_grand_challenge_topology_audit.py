#!/usr/bin/env python
"""Review-only rigid bounds on the unchanged modern source masks; no tree IK."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import multiprocessing,json
import numpy as np
import osim_grand_challenge_prescreen as p
u=p.u;a=p.a;OUT=p.OUT


def masked(row,spec):
    raw,facts=a.load(row,spec['names'],calibration=row['source']['sha256'] in spec['calibration_hashes'])
    path=OUT/'collections'/row['competition']/'records'/row['source']['sha256']/'arrays.npz'
    with np.load(path) as z:reasons=z['reasons'].copy()
    return p.pre.RawMotion(raw.actor,raw.motion,raw.role,raw.names,raw.points,raw.times,reasons,raw.metadata),facts


def collection(c):
    reg=p.reg();spec=reg['collections'][c];folder=OUT/'reliable_topology'/c;folder.mkdir(parents=True,exist_ok=False)
    rows=[r for r in reg['rows'] if r['competition']==c];byhash={r['source']['sha256']:r for r in rows}
    calraw=[masked(byhash[h],spec)[0] for h in spec['calibration_hashes']];templates={};tempmeta={}
    for b,ns in spec['diagnostic_groups'].items():
        ps=[]
        for raw in calraw:
            ids=np.unique(np.minimum(np.searchsorted(raw.times,np.arange(raw.times[0],raw.times[-1]+1e-12,.1)),len(raw.times)-1));ps.append(raw.original_only()[ids][:,[raw.names.index(n) for n in ns]])
        fit=a.template_fit(np.concatenate(ps))
        if fit is not None:templates[b]=fit['template'];tempmeta[b]={k:v for k,v in fit.items() if k not in ('residual','valid_indices')}
    tempref=p.write(folder/'reference_templates.json',dict(templates=tempmeta,original_calibrations=spec['calibration_hashes'],original_modern_masks=True,production_calibration=False))
    captures=u.read(OUT/'capture_ledger.json')['rows'];refs=[];pool=defaultdict(list);frames=defaultdict(Counter);lower=defaultdict(lambda:[0.,0]);zeros=[]
    for cap in captures:
        if cap['competition']!=c or cap['decision']!='retained':continue
        row=byhash[cap['chosen_sha256']];raw,facts=masked(row,spec);bounds,arrays=p.record_bounds(raw,raw,spec['diagnostic_groups'],templates)
        dest=folder/'records'/row['source']['sha256'];dest.mkdir(parents=True);np.savez_compressed(dest/'residuals.npz',**arrays)
        result=p.write(dest/'result.json',dict(trial=row['trial'],source=row['source'],original_prescreen=cap['chosen_analysis'],
            rigid_bounds=bounds,residuals=u.asset(dest/'residuals.npz'),repaired_points_used=0,template_domain='unchanged screened source observations',**p.DENIALS));refs.append(result)
        for b,v in bounds.items():
            frames[b]['total']+=len(raw.times);frames[b]['rank2_complete']+=v['source_rank2_frames']
            for key in ('fixed_source','motion_oracle'):
                field=b+'_'+key+'_m'
                if field in arrays:pool[(b,key)].append(arrays[field].ravel())
            if 'relaxed_pair_RMS_lower_bound_m' in v:
                weight=v['source_rank2_frames']*len(v['markers']);lower[b][0]+=weight*v['relaxed_pair_RMS_lower_bound_m']**2;lower[b][1]+=weight
        zero=np.all(raw.points==0,axis=-1)
        for j,n in enumerate(raw.names):
            z=zero[:,j]
            if not z.any():continue
            edges=np.flatnonzero(np.diff(np.r_[False,z,False].astype(int)));spans=[(int(x),int(y)) for x,y in edges.reshape(-1,2)]
            pattern='entire_channel' if z.all() else 'edges_only' if all(x==0 or y==len(z) for x,y in spans) else 'interior_or_intermittent'
            zeros.append(dict(trial=row['trial'],marker=n,zero_frames=int(z.sum()),frames=len(z),pattern=pattern,static_name='static' in row['trial'],spans_half_open=spans))
    summary={b:dict(markers=ns,frames=dict(frames[b]),
        fixed_reference=a.distribution(np.concatenate(pool[(b,'fixed_source')]) if pool[(b,'fixed_source')] else []),
        motion_oracle=a.distribution(np.concatenate(pool[(b,'motion_oracle')]) if pool[(b,'motion_oracle')] else []),
        relaxed_pair_RMS_lower_bound_m=float(np.sqrt(lower[b][0]/lower[b][1])) if lower[b][1] else None) for b,ns in spec['diagnostic_groups'].items()}
    zero_ref=p.write(folder/'zero_patterns.json',dict(records=zeros,counts=dict(Counter(x['pattern'] for x in zeros))))
    return p.write(folder/'summary.json',dict(competition=c,records=refs,bounds=summary,zero_patterns=zero_ref,reference_templates=tempref,**p.DENIALS))


def representations_and_review():
    reg=p.reg();caps=u.read(OUT/'capture_ledger.json')['rows'];rows=reg['rows'];comparisons=[];semantics={};candidates=[];calibrations={}
    for c,spec in reg['collections'].items():
        cr=list({r['source']['sha256']:r for r in rows if r['competition']==c and r['status']=='decoded'}.values());sacral=[];unknown=defaultdict(Counter)
        for row in cr:
            with np.load(row['decoded']['path']) as z:
                ns=z['names'].tolist();x=z['points']
                if {'sacral','rpsis','lpsis'}<=set(ns):
                    ix=[ns.index(n) for n in ['sacral','rpsis','lpsis']];v=x[:,ix];good=np.isfinite(v).all((1,2))&~np.any(np.all(v==0,axis=-1),axis=1)
                    sacral.extend(np.linalg.norm(v[good,0]-(v[good,1]+v[good,2])/2,axis=1))
                for j,n in enumerate(ns):
                    if a.category(c,n)=='undocumented_field_not_admitted':unknown[n]['native_frames']+=len(x);unknown[n]['finite_nonzero_frames']+=int((np.isfinite(x[:,j]).all(-1)&~np.all(x[:,j]==0,axis=-1)).sum())
        semantics[c]=dict(sacral_to_PSIS_midpoint=a.distribution(sacral),undocumented_observations={k:dict(v) for k,v in unknown.items()},
            fields=spec['fields'],shared_names_are_not_anatomical_identity_proof=True)
        receipt=u.read(OUT/'collections'/c/'source_prescreen.json');actor=next(iter(receipt['actors'].values()));det=u.read(OUT/'collections'/c/'detectors.json')
        pair_diffs=[]
        for pair in det['long']['pairs']:
            if not pair['qualified']:continue
            x,y=pair['calibration_actions'];pair_diffs.append(dict(body=pair['body'],markers=pair['markers'],difference_m=abs(x['median_m']-y['median_m']),
                action0_m=x['median_m'],action1_m=y['median_m'],broad_bands_disjoint=abs(x['median_m']-y['median_m'])>max(.25*x['median_m'],8*x['robust_sigma_m'])+max(.25*y['median_m'],8*y['robust_sigma_m'])))
        candidate_rows=[]
        for row in cr:
            if any(k in row['trial'] for k in ('static','2legsquat','calfrise','gait')):
                rec=u.read(OUT/'collections'/c/'records'/row['source']['sha256']/'result.json')
                candidate_rows.append(dict(trial=row['trial'],format=row['format'],preprocessing=row['preprocessing'],source=row['source'],
                    draft_decision=rec['draft_decision'],layout_conflict_pairs=len(rec['layout_conflicts']),
                    permutation_groups=[k for k,v in rec['permutation_diagnostics'].items() if v.get('candidate')],
                    per_surface_qualified=rec['stats']['per_surface_qualified'],structural_missing=rec['stats']['structural_missing_fields']))
        calibrations[c]=dict(unchanged_detector_calibrations=spec['calibration_hashes'],pair_differences=pair_diffs,
            unqualified_pairs=[v for v in det['long']['pairs'] if not v['qualified']],candidate_records=candidate_rows,
            group_pair_RMS={g:v['calibration_pairwise_RMS_m'] for g,v in actor['groups'].items()},formal_production_calibration_selected=False)
        for row in cr:
            rec=u.read(OUT/'collections'/c/'records'/row['source']['sha256']/'result.json')
            for body,probe in rec['permutation_diagnostics'].items():
                if probe.get('candidate'):candidates.append(dict(competition=c,trial=row['trial'],format=row['format'],preprocessing=row['preprocessing'],body=body,
                    labels=spec['diagnostic_groups'][body],probe=probe,directed_volume=rec['directed_volume'].get(body),source=row['source'],source_evidence=u.asset(OUT/'collections'/c/'records'/row['source']['sha256']/'result.json')))
    for cap in caps:
        rr=list({r['source']['sha256']:r for r in rows if r['competition']==cap['competition'] and r['trial']==cap['trial'] and r['status']=='decoded'}.values())
        for left,right in combinations(rr,2):
            with np.load(left['decoded']['path']) as l,np.load(right['decoded']['path']) as r:
                ln=l['names'].tolist();rn=r['names'].tolist();same=set(ln)==set(rn);same_time=np.array_equal(l['times'],r['times']);equal=False;maxdiff=None
                if same and l['points'].shape==r['points'].shape:
                    x=l['points'];y=r['points'][:,[rn.index(n) for n in ln]];equal=np.array_equal(x,y,equal_nan=True)
                    if np.array_equal(np.isfinite(x),np.isfinite(y)):maxdiff=float(np.nanmax(abs(x-y)))
                comparisons.append(dict(competition=cap['competition'],trial=cap['trial'],first=left['source'],second=right['source'],
                    first_kind=left['preprocessing']+'/'+left['format'],second_kind=right['preprocessing']+'/'+right['format'],
                    same_native_marker_set=same,same_numeric_clock=same_time,same_coordinate_arrays=equal,coordinate_max_difference_m=maxdiff,
                    independent_capture=False,not_compared_by_residual=True))
    refs=dict(representations=p.write(OUT/'representation_numeric_comparison.json',dict(rows=comparisons,**p.DENIALS)),
        semantics=p.write(OUT/'marker_semantics_review.json',dict(collections=semantics,**p.DENIALS)),
        calibration=p.write(OUT/'calibration_support_review.json',dict(collections=calibrations,**p.DENIALS)),
        label_candidates=p.write(OUT/'label_candidates.json',dict(rows=candidates,no_automatic_relabeling=True,**p.DENIALS)))
    return refs


if __name__=='__main__':
    u.environment();p.write(OUT/'topology_registration.json',dict(implementation=u.dependencies(__file__),unchanged_source_masks=True,**p.DENIALS))
    with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context('spawn')) as pool:
        refs=list(pool.map(collection,list(a.EXPECTED)))
    review=representations_and_review();p.write(OUT/'topology_review.json',dict(collections=refs,review=review,**p.DENIALS))
