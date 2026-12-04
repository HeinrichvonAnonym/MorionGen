#!/usr/bin/env python
"""Full source-only Grand Challenge audit: modern masks, no IK or certificates."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import argparse,copy,csv,gzip,json,multiprocessing,shutil,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import osim_optical_pilot_support as u
from motiogen.evalkit.alignment.core import optical_prescreen as pre
from motiogen.evalkit.alignment import grand_challenge_prescreen as a

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_grand_challenge_prescreen_v1')
OLD=u.ROOT/'develop_logs/test_runs/20261125_osim_grand_challenge'
BASE='181e1adb941b55309016edc5e0b74fe18870a12d'
CONFIG=u.CFG/'grand_challenge_prescreen_v1.json'
DENIALS=dict(u.DENIALS,tree_or_IK_optimizer_called=False,IK_called=False,certificate_issued=False,source_coordinate_repair=False,automatic_disposition=False)


def clean(v):
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    return v


def write(path,value):
    path=Path(path);assert path.is_relative_to(OUT);path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x') as h:json.dump(clean(value),h,ensure_ascii=False,allow_nan=False,separators=(',',':'));h.write('\n')
    return u.asset(path)


def reg():
    r=u.read(OUT/'registration.json')
    for v in r['implementation']:assert u.sha(v['path'])==v['sha256'],v['path']
    return r


def register():
    assert u.read(OUT/'protection_before.json')['baseline']==BASE
    rows=u.read(OLD/'decoded_v5/index.json')['rows'];a.roster(rows);old=u.read(OLD/'alignment_registration_v5.json')
    for r in rows:
        assert u.sha(r['source']['path'])==r['source']['sha256']
    decoded={r['decoded']['path']:r['decoded'] for r in rows if r['status']=='decoded'}
    for ref in decoded.values():assert u.sha(ref['path'])==ref['sha256']
    prepared=u.read(OLD/'prepared_v1/index.json');archives={v['archive']['path']:v['archive'] for v in prepared['archive_inventories']}
    for ref in archives.values():assert u.sha(ref['path'])==ref['sha256']
    definitions=[r['extracted'] for r in prepared['rows'] if r['category']=='source_definition']
    for ref in definitions:assert u.sha(ref['path'])==ref['sha256']
    deps=u.dependencies(__file__);impl=[*deps['static_graph'],u.asset(CONFIG),u.asset(u.CFG/'active_architecture_v1.json')]
    comps={}
    for c in a.EXPECTED:
        cr=[r for r in rows if r['competition']==c];unique=list({r['source']['sha256']:r for r in cr}.values())
        fields=sorted({n for r in cr for n in r.get('marker_names',[])})
        names=[n for n in fields if a.category(c,n)=='surface'];q,d=a.groups(c,names)
        cals=[ref['sha256'] for ref in old['calibrations'][c]]
        assert len(cals)==2 and all(any(r['source']['sha256']==h and r['status']=='decoded' for r in cr) for h in cals)
        candidates={}
        for kind in ('static','2legsquat','calfrise','gait'):
            matches=sorted({r['trial'] for r in cr if kind in r['trial']})
            candidates[kind]=matches[0] if matches else None
        comps[c]=dict(names=names,quality_groups=q,diagnostic_groups=d,bilateral=a.bilateral(names),calibration_hashes=cals,
            original_member_count=len(cr),unique_contents=len(unique),source_trial_ids=len({r['trial'] for r in cr}),
            fields={n:dict(category=a.category(c,n),body=a.body(n) if a.category(c,n)=='surface' else None,
                original_spellings=sorted({o for r in cr for n1,o in zip(r.get('marker_names',[]),r.get('original_marker_names',[])) if n1==n})) for n in fields},
            name_only_calibration_candidates=candidates,identity=old['config']['source_bindings'][c])
    for ref in deps['static_graph']:
        p=Path(ref['path']);dest=OUT/'implementation'/p.relative_to(u.ROOT);dest.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(p,dest)
    write(OUT/'registration.json',dict(baseline=BASE,config=u.read(CONFIG),collections=comps,rows=rows,
        frozen_source_index=u.asset(OLD/'decoded_v5/index.json'),prepared_index=u.asset(OLD/'prepared_v1/index.json'),
        original_alignment_registration=u.asset(OLD/'alignment_registration_v5.json'),source_archives=list(archives.values()),
        source_definitions=definitions,source_and_decoded_hashes_verified=True,implementation=impl,dependency_audit=deps,
        environment=u.environment(),original_members=1159,unique_contents=917,unparsed_members=21,**DENIALS))


def layouts(raw,groups):
    spec={b:dict(markers=ns,interpretation='Source-only diagnostic cluster; not an approved rigid binding') for b,ns in groups.items()}
    return pre.inspect_motion(raw,spec,a.bilateral(raw.names))


def record_bounds(raw,screened,groups,templates):
    out={};arrays={};original=raw.original_only();reliable=screened.original_only()
    for body,ns in groups.items():
        ix=[raw.names.index(n) for n in ns];p=original[:,ix];good=np.isfinite(p).all((1,2))
        valid_rank=np.zeros(len(p),bool)
        if len(ns)>=3 and good.any():valid_rank[good]=np.linalg.svd(p[good]-p[good].mean(1)[:,None],compute_uv=False)[:,1]>1e-10
        result=dict(markers=ns,source_complete_frames=int(good.sum()),source_rank2_frames=int(valid_rank.sum()),total_frames=len(p),
                    rank2_observation_required=True,unobserved_frames_not_normal=int((~valid_rank).sum()))
        if body in templates and valid_rank.any():
            ids=np.flatnonzero(valid_rank);e,_,_=a.fit(templates[body],p[ids]);full=np.full((len(p),len(ns)),np.nan);full[ids]=e
            result['fixed_reference_source']=a.distribution(e);arrays[body+'_fixed_source_m']=full
            screened_ok=np.isfinite(reliable[:,ix]).all((1,2))&valid_rank
            result['fixed_reference_screened']=a.distribution(full[screened_ok])
        else:result['fixed_reference_unobservable_reason']='No >=3 noncollinear complete source markers or no calibration template'
        oracle=a.template_fit(p)
        if oracle is not None:
            result['motion_oracle']=a.distribution(oracle['residual']);result['oracle_iterations']=oracle['iterations'];result['oracle_converged']=oracle['converged']
            result['relaxed_pair_RMS_lower_bound_m']=oracle['relaxed_pair_RMS_lower_bound_m']
            full=np.full((len(p),len(ns)),np.nan);full[oracle['valid_indices']]=oracle['residual'];arrays[body+'_motion_oracle_m']=full
        out[body]=result
    return out,arrays


def screen_collection(c):
    r=reg();spec=r['collections'][c];names=spec['names'];rows=[row for row in r['rows'] if row['competition']==c]
    unique=list({row['source']['sha256']:row for row in rows}.values());readable=[row for row in unique if row['status']=='decoded']
    folder=OUT/'collections'/c;folder.mkdir(exist_ok=False,parents=True)
    cals=[a.load(next(row for row in readable if row['source']['sha256']==h),names,calibration=True)[0] for h in spec['calibration_hashes']]
    detectors=pre.freeze_detectors(cals,spec['quality_groups'],r['config']['long_detector'])
    detector_ref=write(folder/'detectors.json',detectors)
    templates={};template_meta={}
    for body,ns in spec['diagnostic_groups'].items():
        if len(ns)<3:continue
        # Equal-action deterministic clock quadrature, not residual-selected frames.
        sampled=[]
        for raw in cals:
            ids=np.unique(np.minimum(np.searchsorted(raw.times,np.arange(raw.times[0],raw.times[-1]+1e-12,.1)),len(raw.times)-1))
            p=raw.original_only()[ids][:,[names.index(n) for n in ns]];sampled.append(p)
        # Retain both action provenance; this is a geometric reference, no production calibration.
        fit=a.template_fit(np.concatenate(sampled))
        if fit is not None:templates[body]=fit['template'];template_meta[body]={k:v for k,v in fit.items() if k not in ('residual','valid_indices')}
    write(folder/'reference_templates.json',dict(templates=template_meta,calibration=spec['calibration_hashes'],
        independent_tree_free=True,production_calibration=False,no_anatomical_centres_fitted=True,**DENIALS))
    calibration_layouts=[layouts(rc,spec['diagnostic_groups']) for rc in cals]
    output=[];group_spec={b:dict(markers=ns,interpretation='Diagnostic surface cluster; proposed bindings separately enumerated') for b,ns in spec['diagnostic_groups'].items()}
    for j,row in enumerate(readable):
        h=row['source']['sha256'];dest=folder/'records'/h;raw,facts=a.load(row,names,calibration=h in spec['calibration_hashes'])
        screened,long=pre.mask_motion(raw,detectors)
        source_layout=layouts(raw,spec['diagnostic_groups']);reliable_layout=layouts(screened,spec['diagnostic_groups'])
        conflicts=[]
        for pair in detectors['long']['pairs']:
            if not pair['qualified']:continue
            x,y=pair['markers'];values=np.linalg.norm(raw.original_only()[:,names.index(x)]-raw.original_only()[:,names.index(y)],axis=-1);values=values[np.isfinite(values)]
            if len(values) and abs(float(np.median(values))-pair['median_m'])>pair['absolute_deviation_bound_m']:
                conflicts.append(dict(body=pair['body'],markers=pair['markers'],motion_median_m=float(np.median(values)),calibration_median_m=pair['median_m'],bound_m=pair['absolute_deviation_bound_m']))
        permutations={};directed={}
        for body,ns in spec['diagnostic_groups'].items():
            cal_pairs=[lc['groups'][body]['pairs'] for lc in calibration_layouts]
            ref={key:float(np.mean([v[key]['median_m'] for v in cal_pairs])) if all(v[key]['median_m'] is not None for v in cal_pairs) else None for key in cal_pairs[0]}
            med={key:v['median_m'] for key,v in source_layout['groups'][body]['pairs'].items()}
            pp=a.permutation_probe(med,ref,ns)
            if pp.get('candidate'):
                p=raw.original_only()[:,[names.index(n) for n in ns]];per=[ns.index(n) for n in pp['best_permutation']];pairs=list(combinations(range(len(ns)),2))
                target=np.array([ref.get(ns[i]+'/'+ns[j],ref.get(ns[j]+'/'+ns[i])) for i,j in pairs],float)
                identity=np.stack([np.linalg.norm(p[:,i]-p[:,j],axis=-1) for i,j in pairs],axis=1)
                alternative=np.stack([np.linalg.norm(p[:,per[i]]-p[:,per[j]],axis=-1) for i,j in pairs],axis=1)
                good=np.isfinite(identity).all(1);e0=np.sqrt(np.mean((identity[good]-target)**2,axis=1));e1=np.sqrt(np.mean((alternative[good]-target)**2,axis=1))
                pp.update(complete_frames=int(good.sum()),better_frames=int((e1<e0).sum()),twofold_better_frames=int((2*e1<e0).sum()),identity_frame_RMS=a.distribution(e0),alternative_frame_RMS=a.distribution(e1))
            permutations[body]=pp
            if len(ns)==4:
                def volumes(rr):
                    p=rr.original_only()[:,[names.index(n) for n in ns]]
                    return np.einsum('ni,ni->n',np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),p[:,3]-p[:,0])
                calvol=np.concatenate([volumes(rc) for rc in cals]);fv=calvol[np.isfinite(calvol)];refvol=float(np.median(fv)) if len(fv) else 0.
                v=volumes(raw);valid=np.isfinite(v)&(abs(v)>1e-8)
                directed[body]=dict(reference_signed_volume_m3=refvol,valid_nondegenerate_frames=int(valid.sum()),
                    opposite_to_calibration_frames=int((v[valid]*refvol<0).sum()) if abs(refvol)>1e-8 else None,
                    calibration_degenerate=abs(refvol)<=1e-8,proof_of_label_swap=False)
        bounds,arrays=record_bounds(raw,screened,spec['diagnostic_groups'],templates)
        dest.mkdir(parents=True)
        np.savez_compressed(dest/'arrays.npz',times=raw.times,names=np.array(names),source_reasons=raw.reasons,reasons=screened.reasons,
            long_protected=long['long_protected'],**arrays)
        decision,reason=a.disposition('decoded',facts)
        stats=dict(facts,source_qualified_surface=int((raw.reasons==0).sum()),screened_reliable_surface=int((screened.reasons==0).sum()),
            long_added_points=int(long['added'].sum()),long_protected_points=int(long['long_protected'].sum()),
            coincident_points=int(((screened.reasons&2)!=0).sum()),short_jump_points=int(((screened.reasons&4)!=0).sum()),
            gaps=a.gaps(screened.reasons,raw.times),repaired_points_used=0,
            continuity_only_repairable_points=int(long['repair']['imputed'].sum()),source_slots_with_structural_padding=int(raw.reasons.size))
        record=dict(competition=c,source=row['source'],decoded=row['decoded'],trial=row['trial'],format=row['format'],preprocessing=row['preprocessing'],
            role=raw.role,stats=stats,source_layout=source_layout,screened_layout=reliable_layout,layout_conflicts=conflicts,
            permutation_diagnostics=permutations,directed_volume=directed,rigid_bounds=bounds,arrays=u.asset(dest/'arrays.npz'),
            draft_decision=decision,draft_reason=reason,independent_capture_score=False,**DENIALS)
        output.append(write(dest/'result.json',record))
        print(json.dumps(dict(collection=c,done=j+1,total=len(readable),trial=row['trial'])),flush=True)
    # Both receipts retain all readable unique contents, including proposed exclusions.
    expected=[(cals[0].actor,row['source']['sha256'],'calibration' if row['source']['sha256'] in spec['calibration_hashes'] else 'validation') for row in readable]
    def stream(masked):
        for row in readable:
            raw,_=a.load(row,names,calibration=row['source']['sha256'] in spec['calibration_hashes'])
            if not masked:yield raw;continue
            with np.load(folder/'records'/row['source']['sha256']/'arrays.npz') as z:reasons=z['reasons'].copy()
            yield pre.RawMotion(raw.actor,raw.motion,raw.role,raw.names,raw.points,raw.times,reasons,raw.metadata)
    source=pre.scan_dataset(stream(False),expected=expected,groups=group_spec,bilateral=spec['bilateral'],output=folder/'source_prescreen.json')
    reliable=pre.scan_dataset(stream(True),expected=expected,groups=group_spec,bilateral=spec['bilateral'],output=folder/'screened_prescreen.json')
    return write(folder/'index.json',dict(competition=c,records=output,detectors=detector_ref,source_receipt=source,screened_receipt=reliable,
        core_sort_order_is_not_capture_chronology=True,zero_repair_points_in_analysis=True,**DENIALS))


def screen():
    reg()
    with ProcessPoolExecutor(3,mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(screen_collection,list(a.EXPECTED)):print(json.dumps(result),flush=True)


def summarize():
    r=reg();indices={c:u.read(OUT/'collections'/c/'index.json') for c in a.EXPECTED}
    records={ref['path'].split('/records/')[1].split('/')[0]:u.read(ref) for index in indices.values() for ref in index['records']}
    member_ledger=[];captures=defaultdict(list);collections={}
    for n,row in enumerate(r['rows']):
        h=row['source']['sha256'];rr=records.get(h);decision,reason=a.disposition(row['status'],rr['stats'] if rr else None)
        item=dict(member_id=n,competition=row['competition'],trial=row['trial'],sha256=h,source=row['source'],format=row['format'],preprocessing=row['preprocessing'],
            decoded_status=row['status'],decision=decision,reason=reason,error=row.get('error'),
            analysis=u.asset(OUT/'collections'/row['competition']/'records'/h/'result.json') if rr else None)
        member_ledger.append(item);captures[(row['competition'],row['trial'])].append(item)
    memberref=write(OUT/'member_ledger.json',dict(rows=member_ledger,original_members=1159,unique_contents=917,**DENIALS))
    caprows=[]
    for (c,trial),items in sorted(captures.items()):
        unique={x['sha256']:x for x in items}
        ranked=sorted(unique.values(),key=lambda x:(x['decision']!='retained',x['decoded_status']!='decoded',x['preprocessing']!='raw',x['format']!='trc',x['source']['path']))
        selected=ranked[0];selected_ref=selected['analysis'] if selected['decision']=='retained' else None
        rr=records.get(selected['sha256']);caprows.append(dict(competition=c,trial=trial,original_members=[x['member_id'] for x in items],
            distinct_contents=len(unique),exact_byte_aliases=len(items)-len(unique),chosen_sha256=selected['sha256'],chosen_analysis=selected_ref,
            decision=selected['decision'],representation_rank_rule=r['config']['representation_rank_rule'],
            preprocessing=selected['preprocessing'],format=selected['format'],layout_candidate=bool(rr and rr['layout_conflicts']),
            permutations_candidate=bool(rr and any(v.get('candidate') for v in rr['permutation_diagnostics'].values())),
            trial_identity_basis='publisher collection + normalized filename; no assertion of independent repeat capture across unknown sessions'))
    capref=write(OUT/'capture_ledger.json',dict(rows=caprows,one_representative_per_trial=True,all_original_members_preserved=True,**DENIALS))
    for c,spec in r['collections'].items():
        cr=[x for x in caprows if x['competition']==c];mr=[x for x in member_ledger if x['competition']==c];reps=[records[x['chosen_sha256']] for x in cr if x['decision']=='retained']
        allrep=[x for x in records.values() if x['competition']==c];bounds={}
        for body in spec['diagnostic_groups']:
            pooled={};frames=Counter();relaxed_sse=relaxed_n=0
            for key in ('fixed_source','motion_oracle'):
                values=[]
                for row in reps:
                    b=row['rigid_bounds'][body];frames['total']=sum(v['stats']['frames'] for v in reps)
                    with np.load(row['arrays']['path']) as z:
                        field=body+'_'+key+'_m'
                        if field in z:values.append(z[field].ravel())
                    if key=='fixed_source':
                        frames['rank2_complete']+=b['source_rank2_frames']
                        if 'relaxed_pair_RMS_lower_bound_m' in b:
                            weight=b['source_rank2_frames']*len(b['markers']);relaxed_sse+=b['relaxed_pair_RMS_lower_bound_m']**2*weight;relaxed_n+=weight
                pooled[key]=a.distribution(np.concatenate(values) if values else [])
            bounds[body]=dict(pooled,frames=dict(frames),markers=spec['diagnostic_groups'][body],
                relaxed_pair_RMS_lower_bound_m=float(np.sqrt(relaxed_sse/relaxed_n)) if relaxed_n else None)
        unparsed=[x for x in mr if x['decision']=='unparsed'];excluded=[x for x in mr if x['decision']=='excluded']
        collections[c]=dict(identity=spec['identity'],member_decisions=dict(Counter(x['decision'] for x in mr)),source_trial_ids=len(cr),
            unique_contents=spec['unique_contents'],distinct_decoded_contents=len(allrep),decoded_unique_frames=sum(x['stats']['frames'] for x in allrep),
            capture_decisions=dict(Counter(x['decision'] for x in cr)),canonical_frames=sum(x['stats']['frames'] for x in reps),
            candidate_capture_count=sum(x['layout_candidate'] for x in cr),permutation_candidate_capture_count=sum(x['permutations_candidate'] for x in cr),
            surface_names=spec['names'],fields_by_category={k:sorted(n for n,v in spec['fields'].items() if v['category']==k) for k in sorted({v['category'] for v in spec['fields'].values()})},
            raw_representation_stats={k:sum(x['stats'][k] for x in allrep) for k in ['native_slots','surface_native_slots','original_surface_finite','source_qualified_surface','screened_reliable_surface','zero_native_observations','scene_native_observations','long_added_points']},
            calibration_hashes=spec['calibration_hashes'],calibration_candidates=spec['name_only_calibration_candidates'],rigid_bounds=bounds,
            excluded_member_ids=[x['member_id'] for x in excluded],unparsed_member_ids=[x['member_id'] for x in unparsed])
    source=write(OUT/'screen_summary.json',dict(collections=collections,member_ledger=memberref,capture_ledger=capref,original_members=1159,
        unique_contents=917,source_trial_ids=len(caprows),draft_only=True,**DENIALS))
    print(json.dumps(dict(summary=source,collections={c:{k:v[k] for k in ['member_decisions','capture_decisions','candidate_capture_count']} for c,v in collections.items()})),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','screen','summarize']);args=p.parse_args()
    u.environment();globals()[args.phase]()
