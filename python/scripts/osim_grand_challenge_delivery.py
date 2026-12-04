#!/usr/bin/env python
"""Build a compact review draft from immutable source-only audit receipts."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import osim_grand_challenge_prescreen as p

u=p.u; a=p.a; OUT=p.OUT


def compact(path, value):
    data=json.dumps(p.clean(value),ensure_ascii=False,separators=(',',':'))+'\n'
    assert len(data.encode())<500_000
    with Path(path).open('x') as f:f.write(data)


def double_swap(labels, permutation):
    ix=[labels.index(n) for n in permutation]
    return len(ix)==4 and all(j!=i and ix[j]==i for i,j in enumerate(ix))


def collect():
    reg=p.reg();screen=u.read(OUT/'screen_summary.json');caps=u.read(OUT/'capture_ledger.json')['rows']
    members=u.read(OUT/'member_ledger.json')['rows'];pair=u.read(OUT/'pairing_v2/trial_pairing.json')
    label=u.read(OUT/'label_candidates.json')['rows'];cal=u.read(OUT/'calibration_support_review.json')['collections']
    allrecords=[];collections={};bilateral=[];gap_details=[];cal_details={}
    for c,spec in reg['collections'].items():
        records=[u.read(v) for v in u.read(OUT/'collections'/c/'index.json')['records']];allrecords.extend(records)
        counts=Counter();gapcounts=Counter();native_missing=[]
        for r in records:
            st=r['stats']
            for key in ('native_slots','surface_native_slots','finite_native_observations','original_surface_finite',
                        'zero_native_observations','scene_native_observations','source_qualified_surface',
                        'screened_reliable_surface','long_added_points','long_protected_points',
                        'coincident_points','short_jump_points','continuity_only_repairable_points'):
                counts[key]+=st[key]
            with np.load(r['arrays']['path']) as z:
                native=~np.all((z['source_reasons']&a.STRUCTURAL_MISSING)!=0,axis=0)
                sr=z['source_reasons'][:,native];rr=z['reasons'][:,native]
                for name,bit in [('source_missing',16),('zero_surface',32),('scene_surface',64)]:
                    counts[name]+=int(((sr&bit)!=0).sum())
                gaps=a.gaps(rr,z['times']);gapcounts.update(gaps)
                gap_details.append(dict(competition=c,trial=r['trial'],source=r['source'],native_only_gaps=gaps))
                counts['native_surface_masked_union']+=int((rr!=0).sum())
                counts['structural_padding_slots']+=int((~native).sum()*len(rr))
            if st['entire_missing_channels'] or st['entire_zero_channels']:
                native_missing.append(dict(trial=r['trial'],source=r['source'],entire_missing=st['entire_missing_channels'],entire_zero=st['entire_zero_channels']))
            for name,v in r['source_layout']['bilateral'].items():
                if v['negative_frames']:
                    bilateral.append(dict(competition=c,trial=r['trial'],source=r['source'],check=name,**v))
        lc=[v for v in label if v['competition']==c];cc=[v for v in caps if v['competition']==c]
        reliable=u.read(OUT/'reliable_topology'/c/'summary.json')
        clock_counts={}
        for kind in ('measured_implant_load','EMG'):
            prs=[r for r in pair['rows'] if r['competition']==c]
            def qualified(x):
                exact=x['match_basis'] in ('exact_normalized_source_trial_name','same_subject_action_index_separator_alias')
                return exact and x['kind']==kind and x['publisher_shared_clock_candidate'] and x.get('overlap_s',0)>0
            clock_counts[kind]=dict(named_sync_with_positive_numeric_overlap=sum(any(qualified(x) for x in r['clock_comparisons']) for r in prs),
                named_sync_with_equal_numeric_grid=sum(any(qualified(x) and x.get('equal_grid') for x in r['clock_comparisons']) for r in prs),
                independently_verified_absolute_time=False)
        excluded=[r for r in members if r['competition']==c and r['decision']=='excluded']
        calinfo=cal[c];cd=[]
        for h in spec['calibration_hashes']:
            rec=next(r for r in records if r['source']['sha256']==h)
            cd.append(dict(trial=rec['trial'],source=rec['source'],layout_conflict_pairs=len(rec['layout_conflicts']),
                permutation_candidate_groups=[b for b,v in rec['permutation_diagnostics'].items() if v.get('candidate')],
                source_qualified_surface=rec['stats']['source_qualified_surface'],screened_reliable_surface=rec['stats']['screened_reliable_surface']))
        cal_details[c]=cd
        collections[c]=dict(original_members=spec['original_member_count'],unique_contents=spec['unique_contents'],
            readable_unique_contents=len(records),decoded_unique_frames=sum(r['stats']['frames'] for r in records),
            trial_keys=len(cc),canonical_frames=screen['collections'][c]['canonical_frames'],
            member_decisions=screen['collections'][c]['member_decisions'],capture_decisions=screen['collections'][c]['capture_decisions'],
            layout_candidate_trials=sum(x['layout_candidate'] for x in cc),permutation_candidate_trials=sum(x['permutations_candidate'] for x in cc),
            all_representation_permutation_trial_keys=len({r['trial'] for r in lc}),
            four_point_double_swap_trial_keys=sorted({r['trial'] for r in lc if double_swap(r['labels'],r['probe']['best_permutation'])}),
            surface_fields=len(spec['names']),source_counts=dict(counts),native_surface_gaps=dict(gapcounts),
            zero_pattern_counts=u.read(reliable['zero_patterns'])['counts'],missing_channel_records=len(native_missing),
            reliable_rigid_bounds=reliable['bounds'],original_detector_calibrations=cd,
            calibration_pair_count=len(calinfo['pair_differences']),unqualified_calibration_pair_count=len(calinfo['unqualified_pairs']),
            calibration_disjoint_broad_band_pairs=[v for v in calinfo['pair_differences'] if v['broad_bands_disjoint']],
            pairings=pair['collections'][c],clock_feasibility=clock_counts,
            excluded_representations=[dict(member_id=r['member_id'],trial=r['trial'],reason=r['reason'],source=r['source'],
                max_abs_coordinate_m=next(v['stats']['max_abs_coordinate_m'] for v in records if v['source']['sha256']==r['sha256'])) for r in excluded])
        p.write(OUT/'delivery_details'/('missing_channels_'+c+'.json'),dict(records=native_missing))
    p.write(OUT/'delivery_details/bilateral_candidates.json',dict(records=bilateral,negative_is_not_swap_proof=True))
    p.write(OUT/'delivery_details/native_gap_counts.json',dict(records=gap_details,structural_padding_excluded=True))
    semantics=u.read(OUT/'marker_semantics_review.json')['collections']
    shared=sorted(set.intersection(*(set(v['names']) for v in reg['collections'].values())))
    topology={}
    for c,spec in reg['collections'].items():
        lower={b:spec['diagnostic_groups'][b] for b in ['Pelvis','LThighCore','RThighCore','LShankCore','RShankCore','LFootCore','RFootCore']}
        topology[c]=dict(identity=spec['identity'],surface_fields=spec['fields'],quality_groups=spec['quality_groups'],
            minimal_observed_lower_body=lower,thorax_markers=spec['quality_groups']['Thorax'],
            minimum_observed_bodies=7 if c in ('1','2') else 8,
            standard14_fully_observable=False,head_markers=[],hand_qualified=False,
            pending_semantics=semantics[c]['undocumented_observations'])
    original=dict(archives=6,members=1159,unique_contents=917,decoded_members=1138,decoded_unique_contents=896,
                  unparsed_original_TRC_members=21,natural_source_codes=['JW','DM','SC','PS'],source_trial_keys=356)
    review_refs={name:u.asset(OUT/name) for name in ['registration.json','screen_summary.json','member_ledger.json',
        'capture_ledger.json','topology_review.json','marker_semantics_review.json','representation_numeric_comparison.json',
        'label_candidates.json','calibration_support_review.json','pairing_v2/trial_pairing.json','pairing_v2/load_emg_streams.json']}
    implementations=[u.asset(u.ROOT/'python/scripts'/name) for name in ['osim_grand_challenge_prescreen.py',
        'osim_grand_challenge_pairing_audit.py','osim_grand_challenge_topology_audit.py','osim_grand_challenge_delivery.py']]
    disposition=dict(schema='grand-challenge-optical-disposition-v1',status='draft_awaiting_user_review',baseline=p.BASE,
        original_denominator=original,source_decisions={k:[r['member_id'] for r in members if r['decision']==k] for k in ('retained','excluded','unparsed')},
        member_id_definition='Zero-based row of hash-bound member_ledger.json; no original member removed',
        decision_meaning=dict(retained='Source observations retained; not optical qualification and not permission to run IK',
            excluded='Only three damaged synchronized CSV representations; source members remain in denominator',
            unparsed='Original TRC parse conflict preserved; decoded synchronized fallback does not repair or qualify the original'),
        rejected_or_unparsed_members=[r for r in members if r['decision']!='retained'],
        layout_candidates_policy='Retained pending source/label/topology review; no automatic relabeling, actor removal, or geometric-residual selection',
        source_rules=dict(scene_m=100,scene_metric='any absolute native qualified-surface coordinate component',
            zeros='Unqualified observation, not automatically proven missing; values unchanged',
            IK_or_Procrustes_residual_used_for_disposition=False,original_clock_and_native_slot_denominators_preserved=True),
        representative_policy=reg['config']['representation_rank_rule'],
        formal_calibration_registered=False,unchanged_detector_calibrations=cal_details,
        source_layout_and_binding=topology,shared_admitted_surface_names=shared,
        topology_semantics=dict(couplers=0,child_frame_offset=[0,0,0],offset_frame='parent',numeric_model_created=False,
            upper_body='Shoulder acromion one point; upper arm lateral elbow one/two static points: rotation unobservable. Distal wrist/radius/ulna location is not a qualified forearm or hand frame.',
            spine='Neck is C7, no head cluster; Lumbar one point cannot define an independent lumbar rigid body.',
            monitors=['patella','lumbar'],foot_risk='Toe crosses forefoot/MTP; heel/midfoot triad and 4-point foot must be reviewed.',
            gravity='Original XYZ preserved; no independent up-axis qualification in this audit',
            identity='JW collections1/4 one person; collection1 released bones not JW; collection6 DM cross-collection link unqualified'),
        evidence=review_refs,implementations=implementations,**p.DENIALS)
    summary=dict(schema='grand-challenge-prescreen-review-summary-v1',baseline=p.BASE,original_denominator=original,
        denominator_scope='Quality counts: each of 896 readable unique byte contents once, including processed representations; rigid metrics: 355 retained source trial representatives only.',
        counts_are_not_independent_capture_counts=True,collections=collections,
        admitted_surface_intersection=shared,diagnostic_rigid_limits='Fixed template is conditional; per-motion oracle is numerical, not proven global minimum. Only pair-distance RMS relaxation is a rigorous lower bound on the measured complete frames. None is an anatomical accuracy or hardware-only bound.',
        evidence=review_refs,**p.DENIALS)
    p.write(OUT/'delivery_details/summary.json',summary)
    compact(u.CFG/'grand_challenge_optical_disposition_v1.json',disposition)
    compact(u.ROOT/'develop_logs/notes/20261128_grand_challenge_prescreen_v1_summary.json',summary)
    print(json.dumps(dict(disposition_bytes=(u.CFG/'grand_challenge_optical_disposition_v1.json').stat().st_size,
        collections={c:dict(source_counts=v['source_counts'],native_surface_gaps=v['native_surface_gaps'],
            double_swaps=v['four_point_double_swap_trial_keys'],clock=v['clock_feasibility']) for c,v in collections.items()})),flush=True)


if __name__=='__main__':
    u.environment();u.dependencies(__file__);collect()
