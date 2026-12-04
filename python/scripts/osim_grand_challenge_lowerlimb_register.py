#!/usr/bin/env python
"""Deterministic source-only registration. Never optimize a tree or inspect IK."""
from pathlib import Path
from collections import Counter,defaultdict
from itertools import combinations
import argparse,copy,json,sys
import numpy as np
import osim_grand_challenge_lowerlimb_prep as p
u=p.u; a=p.a; ll=p.ll; pre=p.pre; OUT=p.OUT; PREV=p.PREV


def key(r):return r['competition'],r['trial']


def native_data(row):
    if row.get('native_C3D'):
        assert u.sha(row['source']['path'])==row['source']['sha256']
        d=p.IntelFloatPoints(Path(row['source']['path']).read_bytes())
        x=d.points.copy();x[~d.valid]=np.nan
        return dict(points=x,names=[ll.normalized(n) for n in d.names],times=d.times)
    return p.native(row)


def pair_stats(data,c):
    out={}
    for b,ms in ll.core_groups(c).items():
        out[b]={}
        for n,m in combinations(ms,2):
            if not {n,m}<=set(data['names']):continue
            x=data['points'][:,[data['names'].index(n),data['names'].index(m)]]
            good=np.isfinite(x).all((1,2))&~np.any(np.all(x==0,2),1)
            v=np.linalg.norm(x[good,0]-x[good,1],axis=1)
            if not len(v):continue
            med=float(np.median(v));out[b][n+'/'+m]=dict(frames=len(v),median_m=med,robust_sigma_m=float(1.4826*np.median(abs(v-med))))
    return out


def conflicts(x,y):
    return [dict(body=b,pair=n,left=v,right=y[b][n]) for b in ll.BODIES for n,v in x[b].items()
            if n in y[b] and ll.conflict(v,y[b][n])]


def eligible(r):
    # Only source availability/layout/world evidence; no fit errors or IK input.
    return r['world_basis'] is not None and not r['missing_core_channels'] and all(v>=3 for v in r['body_complete_frames'].values())


def choose_calibrations(records):
    """Preregister names, not an error-ranked search. Failure blocks this unit."""
    def rank_static(r):
        s=r['trial'].split('_',1)[1]
        rank=0 if s.startswith('staticfor') else 1 if s.startswith('static_overground') else 2 if s.startswith('static_lasttrial') else 3
        return rank,r['trial']
    predicates=[('static',lambda r:r['family']=='static' and 'sit' not in r['trial'] and 'elbow' not in r['trial'],rank_static),
        ('squat',lambda r:r['family']=='2legsquat',lambda r:r['trial']),
        ('calf_raise',lambda r:r['family']=='calfrise',lambda r:r['trial']),
        ('normal_gait',lambda r:r['family'].startswith('ngait'),lambda r:(r['family']=='ngait_tm',r['trial']))]
    chosen={};missing=[]
    for family,predicate,rank in predicates:
        candidates=sorted([r for r in records if eligible(r) and predicate(r)],key=rank)
        if candidates:chosen[family]=candidates[0]['trial']
        else:missing.append(family)
    return chosen,missing


def assemble():
    reg,caps,members=p.inputs(); prior=u.read(u.CFG/'grand_challenge_optical_disposition_v1.json')
    before=u.read(OUT/'source_core_records.json')['rows']; byhash={r['source']['sha256']:r for r in reg['rows']}
    native={key(r):r for r in u.read(OUT/'native_c3d_index.json')['sources']}
    headers={key(r):r for r in u.read(OUT/'header_forensics.json')['rows']}
    bad_sync={s['source']['sha256'] for h in headers.values() if h['structure']['malformed_rows']
        for s in h['published_sync_comparisons'] if s['ordinal_coordinate_max_difference_m'] is not None
        and s['ordinal_coordinate_max_difference_m']<1e-6}
    layouts=u.read(OUT/'layout_clusters.json')['collections'];unit_map={}
    for c in ('4','6'):
        for group in layouts[c]['diagnostic_cuts']['0.01']:
            for t in group['trials']:unit_map[(c,t)]=f'collection_{c}_layout_{group["diagnostic_label"]}'
    decisions=defaultdict(list);exceptions=[]
    for m in members:
        decision=m['decision'];reason=m['reason']
        if m['sha256'] in bad_sync and decision=='retained':
            decision='quarantined';reason='published_synchronized_stream_copies_short_TRC_rows_by_ordinal_then_zero_pads_tail'
        decisions[decision].append(m['member_id'])
        if decision!='retained':exceptions.append(dict(member_id=m['member_id'],competition=m['competition'],trial=m['trial'],sha256=m['sha256'],decision=decision,reason=reason))
    assert sorted(i for ids in decisions.values() for i in ids)==list(range(1159))
    # Freeze the deterministic selection rule before creating any calibration evidence.
    p.write(OUT/'selection_registration.json',dict(baseline=p.BASE,selection='Four distinct families: static (staticfor, static_overground, static_lasttrial, then lexical standing static), lexical 2legsquat, lexical calfrise, lexical ngait preferring non-treadmill. Eligible means all core fields, >=3 complete source frames/body, explicit world basis, same attachment unit. Choose first once; any pair conflict blocks the whole unit, no residual-ranked replacement.',
        approved_layout_split=True,layout_partition_evidence=u.asset(OUT/'layout_clusters.json'),
        diagnostic_pair_RMS_cut_m=.010,cut_is_not_acceptance_or_exclusion_threshold=True,**p.DENIALS))
    records=[];stats={};cal_arrays={}
    for original in before:
        r=copy.deepcopy(original);c,t=key(r);raw=byhash[r['source']['sha256']];nd=native.get((c,t))
        # All 20 unreadable c3/c4 exports have independent named native C3D.
        switch=(c,t) in headers and c in ('3','4') and nd is not None
        if switch:
            r['replaced_representation']=dict(source=r['source'],reason='unparsed_original_TRC; independent_native_C3D_not_a_label_or_coordinate_repair')
            r['source']=nd['source'];r['native_C3D']=True;r['format']='c3d';r['preprocessing']='raw';r.pop('decoded',None)
            r['native_source_provenance']={k:nd[k] for k in ('archive','nested_chain','member')}
            r['world_basis']='Z_up';r['world_axis_witness']=dict(nd['basis_witness'],qualification='native_C3D_axis_fields_or_same_collection_force_platform_floor_plane')
            raw=r
        elif r['world_basis'] is None and nd:
            match=[v for v in nd['raw_TRC_comparison'] if v['raw_source']['sha256']==r['source']['sha256']
                and v['comparison'][v['selected_basis']]['max_m'] is not None and v['comparison'][v['selected_basis']]['max_m']<1e-4]
            if match:
                r['world_basis']=match[0]['selected_basis'];r['world_axis_witness']=dict(qualification='named_native_C3D_crosscheck_with_TRC_decimal_rounding',evidence=match[0],native_C3D=nd['source'])
        data=native_data(raw);x=data['points'];ns=data['names'];core=ll.core_groups(c)
        valid=np.isfinite(x).all(2)&~np.all(x==0,2)&~np.any(abs(x)>100,2)
        r['missing_core_channels']=[n for ms in core.values() for n in ms if n not in ns or not valid[:,ns.index(n)].any()]
        r['body_complete_frames']={b:0 if not set(ms)<=set(ns) else int(valid[:,[ns.index(n) for n in ms]].all(1).sum()) for b,ms in core.items()}
        r['frames']=len(x);r['names']=ns;r['time_start_s']=float(data['times'][0]);r['time_end_s']=float(data['times'][-1]);r['calibration_eligible']=eligible(r)
        r['attachment_unit']=unit_map.get((c,t),f'collection_{c}_layout_unassigned' if c in ('4','6') else f'collection_{c}_layout_1')
        r['core_pairs']={b:ll.signatures(x,ns,ms) for b,ms in core.items()}
        stats[c,t]=pair_stats(data,c)
        if r['family'] in ('static','2legsquat','calfrise') or r['family'].startswith('ngait'):cal_arrays[c,t]=data
        if switch:
            names=reg['collections'][c]['names'];xx=np.full((len(x),len(names),3),np.nan);reasons=np.full(xx.shape[:2],a.STRUCTURAL_MISSING,np.uint8)
            for j,n in enumerate(names):
                if n not in ns:continue
                k=ns.index(n);xx[:,j]=x[:,k];reasons[:,j]=np.where(valid[:,k],0,a.SOURCE_MISSING)
                reasons[np.all(x[:,k]==0,1),j]|=a.ZERO_UNQUALIFIED
                reasons[np.any(abs(x[:,k])>100,1),j]|=a.SCENE_OUTLIER
            rm=pre.RawMotion('grand_challenge/'+a.CODES[c]+'/collection_'+c,r['source']['sha256'],'validation',tuple(names),xx,data['times'],reasons,{})
            detector=u.read(PREV/'collections'/c/'detectors.json');masked,long=pre.mask_motion(rm,detector)
            folder=OUT/'native_source_masks'/c;folder.mkdir(parents=True,exist_ok=True);dest=folder/(t+'.npz')
            with dest.open('xb') as h:np.savez_compressed(h,names=names,source_reasons=reasons,reasons=masked.reasons,times=data['times'])
            r['source_mask']=u.asset(dest);r['mask_detectors']=u.asset(PREV/'collections'/c/'detectors.json')
            r['native_source_valid_surface_observations']=int((reasons==0).sum());r['reliable_surface_observations']=int((masked.reasons==0).sum());r['repaired_points_used']=0
            old_times=p.native(byhash[original['source']['sha256']])['times']
            r['native_minus_previously_selected_clock_s']=dict(a.distribution(data['times']-old_times),note='Original native clock retained; no offset correction. Positive overlap alone does not verify knee-load latency.') if len(old_times)==len(data['times']) else None
        else:r['source_mask']=r['previous_source_mask']
        records.append(r)
    # Label units remain based on published raw point-distance evidence. Native fixes
    # cannot silently move a capture to a more convenient calibration layout.
    units=[];cal_audit=[]
    for unit in sorted({r['attachment_unit'] for r in records}):
        rows=[r for r in records if r['attachment_unit']==unit];c=rows[0]['competition']
        chosen,missing=choose_calibrations(rows);pairs=[]
        for left,right in combinations(chosen.values(),2):
            found=conflicts(stats[c,left],stats[c,right]);pairs.append(dict(left=left,right=right,conflicts=found))
        conflict_count=sum(len(x['conflicts']) for x in pairs)
        ready=not missing and not conflict_count and not unit.endswith('unassigned')
        units.append(dict(id=unit,competition=c,natural_code=a.CODES[c],natural_identity_link='unqualified' if c=='6' else 'publisher_documented',
            trials=[r['trial'] for r in rows],candidate_calibration=chosen,missing_calibration_families=missing,calibration_conflict_pairs=conflict_count,
            status='preregistered_pending_model_and_IK' if ready else 'deferred_missing_calibration_or_layout_evidence',
            formal_calibration=list(chosen.values()) if ready else [],
            production_trials=[r['trial'] for r in rows if eligible(r)] if ready else [],
            incomplete_or_unqualified_trials=[r['trial'] for r in rows if not eligible(r)]))
        cal_audit.append(dict(unit=unit,selected=chosen,pairwise=pairs,no_residual_selection=True))
    for r in records:
        unit=next(v for v in units if v['id']==r['attachment_unit'])
        r['production_status']='preregistered' if r['trial'] in unit['production_trials'] else 'deferred'
        r['production_reasons']=[] if r['production_status']=='preregistered' else ([unit['status']] if not unit['formal_calibration'] else [])+(['missing_core_channels'] if r['missing_core_channels'] else [])+(['unqualified_world_basis'] if r['world_basis'] is None else [])
    p.write(OUT/'effective_capture_ledger.json',dict(rows=records,original_capture_keys=356,source_retained_capture_keys=355,no_eligible_representation=['1/jw_staticfor_1'],**p.DENIALS))
    p.write(OUT/'calibration_conflict_audit.json',dict(rows=cal_audit,**p.DENIALS))
    # Core four-point feet vs original two detector calibrations, all c5 motions.
    cal5=[byhash[h] for h in reg['collections']['5']['calibration_hashes']]
    feet=[]
    for r in records:
        if r['competition']!='5':continue
        findings=[]
        for ref in cal5:
            findings.extend([dict(reference=ref['trial'],**v) for v in conflicts(stats['5',r['trial']],stats['5',ref['trial']]) if v['body'] in ('LFoot','RFoot')])
        feet.append(dict(trial=r['trial'],core4_conflicts=findings))
    p.write(OUT/'collection5_core_foot_conflicts.json',dict(rows=feet,original_calibrations=[r['trial'] for r in cal5],**p.DENIALS))
    # Capture-level coverage is distinct from confirmed synchronization of the selected representation.
    pair=u.read(PREV/'pairing_v2/trial_pairing.json')['rows'];coverage=[]
    for c in '123456':
        rr=[r for r in records if r['competition']==c];positive=[];safe=[];candidate=[]
        for r in rr:
            pr=next(x for x in pair if key(x)==key(r));cs=[x for x in pr['clock_comparisons'] if x['kind']=='measured_implant_load' and x['publisher_shared_clock_candidate'] and x['match_basis'] in ('exact_normalized_source_trial_name','same_subject_action_index_separator_alias') and x.get('overlap_s',0)>0]
            if cs:positive.append(r['trial'])
            if any(x['optical_source']['sha256'] not in bad_sync for x in cs):safe.append(r['trial'])
            if cs and r.get('native_C3D'):candidate.append(r['trial'])
        production=[r['trial'] for r in rr if r['production_status']=='preregistered']
        original_positive=sum(any(x['kind']=='measured_implant_load' and x['publisher_shared_clock_candidate'] and x['match_basis'] in ('exact_normalized_source_trial_name','same_subject_action_index_separator_alias') and x.get('overlap_s',0)>0 for x in pr['clock_comparisons']) for pr in pair if pr['competition']==c)
        coverage.append(dict(competition=c,retained_captures=len(rr),baseline_positive_overlap=original_positive,retained_positive_capture_overlap=len(positive),retained_positive_overlap_trials=positive,
            clean_publisher_sync_overlap=len(safe),clean_publisher_sync_overlap_trials=safe,native_replacement_pairing_pending_clock_validation=candidate,
            production_registered=len(production),production_positive_capture_overlap=len(set(production)&set(positive)),
            production_clean_publisher_sync_overlap=len(set(production)&set(safe)),production_trials=production,
            positive_overlap_is_not_force_eligibility=True))
    assert sum(x['baseline_positive_overlap'] for x in coverage)==264
    p.write(OUT/'load_coverage.json',dict(collections=coverage,baseline_positive_overlap=264,**p.DENIALS))
    evidence={n:u.asset(OUT/(n+'.json')) for n in ['inspection_index','native_c3d_index','effective_capture_ledger','calibration_conflict_audit','collection5_core_foot_conflicts','load_coverage','selection_registration']}
    disposition=dict(schema='grand-challenge-optical-disposition-v2',status='frozen_source_disposition_pending_production_review',baseline=p.BASE,
        prior_disposition=u.asset(u.CFG/'grand_challenge_optical_disposition_v1.json'),original_denominator=prior['original_denominator'],source_decisions=dict(decisions),
        member_id_definition=prior['member_id_definition'],exceptions=exceptions,
        rules=dict(IK_or_Procrustes_residual_used_for_disposition=False,original_TRC_unparsed_preserved=21,original_scene_CSV_excluded_preserved=3,
            native_C3D_switch='Independent original named channel source, not repaired TRC/CSV; same capture, no denominator expansion',
            layout_split='User approved same natural person, separate attachment model scope; insufficient calibration deferred, never silently normal',
            zero_triplets_or_native_invalid='Not reliable original observations; no interpolation',
            residual_candidates='dm_ngait_12 retained: Patella distance contradicts inferior/lateral exchange; dm_hip_rstar1 unresolved within-trial lateral-point motion, deferred unit, not excluded by rigid residual'),
        source_retained_capture_keys=355,original_capture_keys=356,representation_switches=[dict(competition=r['competition'],trial=r['trial'],source=r['source']) for r in records if r.get('native_C3D')],
        attachment_units=units,evidence=evidence,**p.DENIALS)
    p.write(u.CFG/'grand_challenge_optical_disposition_v2.json',disposition)
    contract=u.asset(u.CFG/'optical_public_binding_acceptance_v1.json')
    protocol=dict(schema='grand-challenge-lowerlimb-protocol-v1',status='source_and_scope_preregistered_no_model_or_IK',baseline=p.BASE,
        disposition=u.asset(u.CFG/'grand_challenge_optical_disposition_v2.json'),acceptance_contract=contract,
        bodies=list(ll.BODIES),parents=list(ll.PARENTS),joint_semantics='fixed offset in parent frame; child_frame_offset exactly zero; body ZXY rotations',
        child_frame_offset=[0,0,0],couplers=0,core_markers={c:ll.core_groups(c) for c in '123456'},
        excluded_core_roles=['virtual joint centres','global axis glyphs','equipment','static medial/lateral knee ankle toe markers','Patella','head or hand invented points'],
        auxiliary_policy='Preserve native fields/validity; auxiliary points not counted as dynamic core. Neck is C7 surface, no head cluster. Thorax optional separate diagnostic only.',
        world=dict(target_up='+Y',gravity_direction=[0,-1,0],Z_up_to_Y_up=ll.Z_TO_Y.tolist(),Y_up_to_Y_up=np.eye(3).tolist(),
            horizontal_axis='publisher lab +X, not actor forward',per_capture_basis=u.asset(OUT/'effective_capture_ledger.json'),
            policy='Never assume one raw-TRC basis per collection: c4 includes Y-up and Z-up. Missing/contradictory evidence blocks production. Native C3D +Z supported by axis fields/floor metadata; TRC crosschecks preserve original decimals.'),
        calibration_rule=u.read(OUT/'selection_registration.json')['selection'],attachment_units=units,
        source_masks=dict(policy='Reuse prior frozen source detector and original-only masks; native C3D replacements run same two-action detector on native validity. Never use repaired observations.',
            detector_inputs={c:reg['collections'][c]['calibration_hashes'] for c in '123456'},
            detector_geometry_calibration_separate=True,repair_points_used=0,layout_deferred_units_not_scored_under_other_layout_detector=True),
        acceptance=u.read(contract),numerical=dict(causal_initialization_s=.1,IK_max_iterations=120,final_gradient_recheck=True,repaired_calibration_points=0,repaired_scoring_points=0),
        public_feature_scope=dict(hip='pelvis/thigh tracking frames',knee='thigh/shank tracking frames',ankle='single-foot compound ankle',
            shoulder='unobservable',head_thorax='unobservable',wrist='unobservable',independent_subtalar=False,independent_MTP=False,
            ROM='Reuse approved public ROM contract; known-state/perturbation mapping and numerical fixed offsets not performed in this preparation'),
        identity_caveats=['JW collections1/4 same documented person; collection1 supplied bone geometry is not JW anatomical truth','collection6 DM vs collection2 identity link unqualified'],
        no_model_fitted=True,evidence=evidence,**p.DENIALS)
    p.write(u.CFG/'grand_challenge_lowerlimb_protocol_v1.json',protocol)
    p.write(OUT/'registration_summary.json',dict(member_counts={k:len(v) for k,v in decisions.items()},units=units,load_coverage=coverage,
        native_C3D_switches=sum(bool(r.get('native_C3D')) for r in records),collection5_core_foot_conflict_trials=[r['trial'] for r in feet if r['core4_conflicts']],evidence=evidence,**p.DENIALS))
    print(json.dumps(dict(member_counts={k:len(v) for k,v in decisions.items()},units=[(r['id'],len(r['trials']),r['candidate_calibration'],r['calibration_conflict_pairs'],len(r['production_trials'])) for r in units],load_coverage=[{k:v for k,v in r.items() if not isinstance(v,list)} for r in coverage])),flush=True)


def audit_registered_support():
    records=u.read(OUT/'effective_capture_ledger.json')['rows'];rows=[];changes=[]
    original={(r['competition'],r['trial']):r for r in u.read(OUT/'source_core_records.json')['rows']}
    for r in records:
        data=native_data(r);names=data['names'];x=data['points'];bodies={}
        assert len(names)==len(set(names))
        assert u.sha(r['source_mask']['path'])==r['source_mask']['sha256']
        with np.load(r['source_mask']['path']) as z:
            mask=z['reasons'];mn=z['names'].tolist();assert np.array_equal(z['times'],data['times'])
        for body,ms in ll.core_groups(r['competition']).items():
            if not set(ms)<=set(names):bodies[body]=dict(reliable_rank2_frames=0);continue
            points=x[:,[names.index(n) for n in ms]]
            good=np.isfinite(points).all((1,2)) & (mask[:,[mn.index(n) for n in ms]]==0).all(1)
            q=points[good];sv=np.linalg.svd(q-q.mean(1)[:,None],compute_uv=False)
            bodies[body]=dict(reliable_complete_frames=int(good.sum()),reliable_rank2_frames=int((sv[:,1]>1e-10).sum()),
                second_singular_value_min_m=None if not len(q) else float(sv[:,1].min()))
        if r['production_status']=='preregistered':assert all(b['reliable_rank2_frames']>=3 for b in bodies.values()),r['trial']
        rows.append(dict(competition=r['competition'],trial=r['trial'],production_status=r['production_status'],bodies=bodies))
        if r.get('native_C3D') and r['competition']=='4' and not r['attachment_unit'].endswith('unassigned'):
            old=original[key(r)];diff=[]
            for b in ('LFoot','RFoot'):
                for k,v in r['core_pairs'][b].items():
                    if v['median_m'] is not None and old['core_pairs'][b][k]['median_m'] is not None:diff.append(v['median_m']-old['core_pairs'][b][k]['median_m'])
            changes.append(dict(trial=r['trial'],layout_pair_median_change=a.distribution(diff),unit=r['attachment_unit']))
    p.write(OUT/'registered_support_audit.json',dict(rows=rows,all_registered_bodies_have_source_reliable_rank2_support=True,native_switch_layout_sensitivity=changes,**p.DENIALS))


def deliver():
    reg=u.read(PREV/'registration.json')
    for ref in reg['source_archives']:assert u.sha(ref['path'])==ref['sha256']
    protection=u.read(OUT/'protection_after.json');external=u.read(OUT/'external_preservation.json')
    assert protection['old_frozen_assets_unchanged']==3350 and protection['main_inventory_unchanged'] and external['passed']
    files=['python/scripts/osim_grand_challenge_lowerlimb_prep.py','python/scripts/osim_grand_challenge_lowerlimb_freeze.py',
        'python/scripts/osim_grand_challenge_lowerlimb_register.py','utils/motiogen/evalkit/alignment/grand_challenge_lowerlimb.py',
        'python/tests/test_grand_challenge_lowerlimb.py','python/tests/test_grand_challenge_prescreen.py',
        'config/evalkit_osim_alignment_v1/grand_challenge_optical_disposition_v2.json',
        'config/evalkit_osim_alignment_v1/grand_challenge_lowerlimb_protocol_v1.json',
        'config/evalkit_osim_alignment_v1/active_architecture_v1.json',
        'develop_logs/notes/20261128_grand_challenge_lowerlimb_prep_v1.md']
    snapshots=[]
    for f in files:
        src=u.ROOT/f;dest=OUT/'implementation'/f;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as h:h.write(src.read_bytes())
        snapshots.append(dict(repository=u.asset(src),snapshot=u.asset(dest)))
    p.write(OUT/'final_implementation_registration.json',dict(environment=u.environment(),dependencies=u.dependencies(__file__),
        original_archives_verified=reg['source_archives'],snapshots=snapshots,**p.DENIALS))
    manifest=p.write(OUT/'delivery_manifest.json',dict(artifacts=[u.asset(path) for path in sorted(OUT.rglob('*')) if path.is_file()],**p.DENIALS))
    result=u.read(OUT/'registration_summary.json');result.update(external_directory=str(OUT),external_manifest=manifest,
        protocol=u.asset(u.CFG/'grand_challenge_lowerlimb_protocol_v1.json'),disposition=u.asset(u.CFG/'grand_challenge_optical_disposition_v2.json'),
        implementation=u.asset(OUT/'final_implementation_registration.json'),tests=u.asset(OUT/'pytest_final.log'),
        source_rank_audit=u.asset(OUT/'registered_support_audit.json'),native_clock_audit=u.asset(OUT/'native_knee_clock_overlap.json'),
        protection=u.asset(OUT/'protection_after.json'),external_preservation=u.asset(OUT/'external_preservation.json'))
    p.write(u.ROOT/'develop_logs/notes/20261128_grand_challenge_lowerlimb_prep_v1_summary.json',result,compact=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',nargs='?',default='assemble',choices=['assemble','audit','deliver']);args=parser.parse_args()
    u.environment();u.dependencies(__file__)
    if args.mode=='assemble':assemble()
    elif args.mode=='audit':audit_registered_support()
    else:deliver()
