"""Offline exhaustive denominators and equal-actor S7-comparable summaries."""
from collections import defaultdict
import numpy as np
from motiogen.evalkit.alignment.kx2a_access import ROOT,OUT,ACTORS,read,write,asset
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.s7_formats import arrays
from s7_summarize import metrics,family


def max_or_none(values):
    values=[v for v in values if v is not None]
    return max(values) if values else None


def s6_summary(ledger_name='S6_full_record_ledger.json'):
    actors=[];records=[]
    reg=read(OUT/'registration.json')
    for actor in ACTORS:
        parent=OUT/actor.replace('/','__');a=next(a for a in reg['actors'] if a['actor_id']==actor)
        expected=sum(m['expected_frames'] for m in a['motions']);ref=asset(parent/'audit/result.json');result=read(ref)
        rows=[read(r) for r in result['records']];records.extend(result['records'])
        good=[r for r in rows if r['native_audit']['status']=='passed']
        s=result['scopes']['all'];converged=sum(r['converged'] for r in rows);unresolved=sum(r['unconverged'] for r in rows)
        noobs=sum(r['no_observation'] for r in rows);dyn=[r['dynamics'] for r in rows]
        actors.append(dict(actor_id=actor,source='Andy' if actor.startswith('andy/') else 'BVH',motions=len(rows),expected_motions=len(a['motions']),frames=result['frames'],expected_frames=expected,
            converged_frames=converged,unresolved_frames=unresolved,no_observation_frames=noobs,convergence_fraction_all=converged/expected,
            convergence_fraction_observed=converged/(converged+unresolved) if converged+unresolved else None,
            metrics={k:s[k] for k in ('position_mm','relative_rotation_deg','pooled_position_mm','pooled_relative_rotation_deg','boundary_frames','target_met_frames','target_not_met_frames')},
            native_FK_frames=sum(r['native_audit']['frames'] for r in good),native_FK_failed_motions=len(rows)-len(good),
            native_FK_max_m=max_or_none([r['native_audit'][k] for r in good for k in ('canonical_position_max_m','native_export_position_max_m')]),
            over_140deg_frames=sum(r['over_140deg_frames'] for r in rows),source_breaks=sum(r['source_breaks'] for r in rows),
            source_break_reasons={k:sum(r['source_break_reasons'].get(k,0) for r in rows) for k in rows[0]['source_break_reasons']},
            ID=dict(frames=sum(d['total_frames'] for d in dyn),defined_frames=sum(d['defined_frames'] for d in dyn),sampled_frames=sum(d['native_ID_frames'] for d in dyn),
                undefined_frames=sum(d['undefined_frames'] for d in dyn),numerical_failures=sum(d['failed_frames'] for d in dyn),alarm_frames=sum(d['alarm_frames'] for d in dyn),
                alarm_motions=sum(d['alarm_10kN'] for d in dyn),peak_N=max_or_none([d['root_force_peak_N'] for d in dyn])),evidence=ref))
    if ledger_name not in ('S6_full_record_ledger.json','S6_preK2_record_ledger.json'):raise ValueError('S6_ledger_name')
    write(OUT/'summary'/ledger_name,dict(records=records))
    return actors


def k2_summary():
    denominator=read(OUT/'K2_denominator_ledger.json')
    rows=[];missing=[]
    for actor in ACTORS:
        for arm in ('B','C'):
            p=OUT/'evaluation_groups'/f'{actor.replace("/","__")}_{arm}.json'
            if not p.exists():missing.append(dict(actor_id=actor,arm=arm,expected_routes=16));continue
            for ref in read(p)['records']:
                row=read(ref);row['evidence']=ref;rows.append(row)
    buffers=defaultdict(lambda:defaultdict(list));route_rows=[];tail=[]
    for row in rows:
        z=arrays(row['paired_errors']);fit=read(row['fit']);trajectory=arrays(fit['trajectory'])
        for fam in (family(row['method']),'all8'):
            for refname in ('R_A','R_K'):
                for key,values in metrics(z,refname).items():buffers[(row['actor_id'],row['arm'],fam)][(refname,key)].append(values)
        item=dict(actor_id=row['actor_id'],arm=row['arm'],method=row['method'],route=row['route'],native_frames=row['native_frames'],evaluation_frames=row['evaluation_frames'],
            converged=fit['converged'],unresolved=row['unresolved_count'],no_observation=row['no_observation_frames'],domain_warning_frames=row['domain_warning_frames'],
            outside_common_time_support_original_frames=row['outside_common_time_support_original_frames'],evidence=row['evidence'])
        for clock in ('native','evaluation'):
            d=row[clock+'_clock_dynamics'];zid=arrays(d['arrays']);lin=[i for i,n in enumerate(trajectory['coordinate_names']) if n in ('pelvis_tx','pelvis_ty','pelvis_tz')]
            alarm=np.any(abs(zid['forces'][:,lin])>=10000,axis=1)
            item[clock+'_ID']=dict(total_frames=d['frames'],defined_frames=d['defined_frames'],undefined_frames=d['undefined_frames'],ID_samples=d['ID_samples'],
                peak_N=d['root_force_peak_N'],alarm_route=bool(d['alarm_10kN']),alarm_sample_frames=int(alarm.sum()),
                alarm_indices=zid['indices'][alarm].tolist(),max_jump_deg=d['max_jump_deg'],over5_pairs=d['over_5deg_pairs'])
            item[clock+'_native_FK_max_m']=max(row[clock+'_clock_readback'][k] for k in ('canonical_position_max_m','native_export_position_max_m'))
        knee=[i for i,n in enumerate(trajectory['coordinate_names']) if n in ('knee_angle_l','knee_angle_r')]
        item['q_over_140_frames']=int(np.any(trajectory['q'][:,knee]>np.deg2rad(140)+1e-12,axis=1).sum())
        tail.append(dict(actor_id=row['actor_id'],arm=row['arm'],route=row['route'],unresolved_indices=row['unresolved_frames'],
            input_over_140_indices=np.flatnonzero(trajectory['outside_musculoskeletal_domain']).tolist(),
            q_over_140_indices=np.flatnonzero(np.any(trajectory['q'][:,knee]>np.deg2rad(140)+1e-12,axis=1)).tolist()))
        route_rows.append(item)
    actors=[]
    for (actor,arm,fam),items in buffers.items():
        values={l:{} for l in ('R_A','R_K')}
        for (l,k),chunks in items.items():values[l][k]=distribution(np.concatenate(chunks))
        actors.append(dict(actor_id=actor,arm=arm,family=fam,metrics=values))
    clusters=[]
    for source in ('all9','BVH5','Andy4'):
        source_actors=[a for a in ACTORS if source=='all9' or a.startswith('bvh/' if source=='BVH5' else 'andy/')]
        for arm in ('B','C'):
            for fam in ('all8','rotation6','position2'):
                selected=[a for a in actors if a['actor_id'] in source_actors and a['arm']==arm and a['family']==fam]
                rr=[r for r in route_rows if r['actor_id'] in source_actors and r['arm']==arm and (fam=='all8' or family(r['method'])==fam)]
                med={l:{} for l in ('R_A','R_K')}
                if selected:
                    for l in med:
                        for k in selected[0]['metrics'][l]:
                            v=[a['metrics'][l][k] for a in selected if a['metrics'][l][k]['n']]
                            med[l][k]={s:float(np.median([x[s] for x in v])) if v else None for s in ('rms','p50','p95','max')}
                            med[l][k].update(actors_with_observations=len(v),valid_values=sum(x['n'] for x in v))
                item=dict(source=source,arm=arm,family=fam,actors=len(selected),expected_actors=len(source_actors),routes=len(rr),actor_median_metrics=med,
                    expected_routes=len(source_actors)*2*dict(all8=8,rotation6=6,position2=2)[fam],
                    failed_export_routes=sum(e['actor_id'] in source_actors and e['arm']==arm and (fam=='all8' or family(e['method'])==fam) for e in denominator['excluded_routes']),
                    native_frames=sum(r['native_frames'] for r in rr),evaluation_frames=sum(r['evaluation_frames'] for r in rr),converged=sum(r['converged'] for r in rr),
                    unresolved=sum(r['unresolved'] for r in rr),no_observation=sum(r['no_observation'] for r in rr),input_domain_warnings=sum(r['domain_warning_frames'] for r in rr),
                    q_over_140_frames=sum(r['q_over_140_frames'] for r in rr))
                for clock in ('native','evaluation'):
                    dd=[r[clock+'_ID'] for r in rr]
                    item[clock+'_ID']={k:sum(d[k] for d in dd) for k in ('total_frames','defined_frames','undefined_frames','ID_samples','alarm_sample_frames')}
                    item[clock+'_ID'].update(peak_N=max_or_none([d['peak_N'] for d in dd]),alarm_routes=sum(d['alarm_route'] for d in dd))
                    item[clock+'_native_FK_max_m']=max_or_none([r[clock+'_native_FK_max_m'] for r in rr])
                clusters.append(item)
    write(OUT/'summary/K2_route_ledger.json',dict(records=route_rows,expected=288,missing_groups=missing,failed_exports=denominator['excluded_routes']))
    write(OUT/'summary/K2_tail_frames.json',dict(records=tail,failed_exports=denominator['excluded_routes'],no_clipping=True))
    return dict(expected_routes=288,executable_routes=denominator['executable_routes'],completed_routes=len(rows),failed_export_routes=denominator['excluded_routes'],
        route_exception_authorization=denominator['authorization'],missing_groups=missing,actors=actors,clusters=clusters,
        route_ledger=asset(OUT/'summary/K2_route_ledger.json'),tail_ledger=asset(OUT/'summary/K2_tail_frames.json'))


def conversion_summary():
    gate=read(OUT/'conversion_gate.json');conversions=[read(r) for r in gate['records']];table=[]
    for m in read(OUT/'runtime_protocol.json')['methods']:
        rows=[r for r in conversions if r['method']==m];v=[r['D_minus_R_A']['position_mm'] for r in rows]
        table.append(dict(method=m,routes=len(rows),expected_routes=18,frames=sum(r['frames'] for r in rows),
            native_duration_range_s=[min(r['native_duration_s'] for r in rows),max(r['native_duration_s'] for r in rows)] if rows else None,
            route_RMS_median_mm=float(np.median([r['rms'] for r in v])) if v else None,route_RMS_max_mm=max_or_none([r['rms'] for r in v]),
            point_error_max_mm=max_or_none([r['max'] for r in v]),codec_position_max_m=max_or_none([r['encoding_roundtrip']['position_max_m'] for r in rows])))
    return gate,table


def main():
    gate,table=conversion_summary()
    result=dict(schema='kx2a-blind-science-summary-v1',sources=read(OUT/'registration.json')['source_denominators'],S6=s6_summary(),
        conversions=table,conversion_gate_accepted=gate['accepted'],conversion_failures=gate['failures'],K2=k2_summary(),force_eligible=False,X_qualified=False,
        heldout_feedback_parameter_updates=0,window_replacements=0,source_truth_available_inside_fitter=False,
        aggregation='S7-compatible median of per-actor statistics; pooled frames are not substituted for actors',
        foot_height='Fixed tracking sole proxy F−R_A, internal Y-up equals lab Z-up; no actual pressure/contact truth',
        residual_scope='No measured external forces for this K-only audit. S6 all source-defined frames; S7 unchanged 21 uniform plus 10 largest scaled acceleration samples per route, both clocks. Unsampled S7 frames are not asserted spike-free.')
    write(OUT/'summary/science.json',result)
    print('Science summary complete',len(result['S6']),result['K2']['completed_routes'],flush=True)


if __name__=='__main__':main()
