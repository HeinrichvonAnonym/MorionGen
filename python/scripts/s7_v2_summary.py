"""Paired v1/v2 accounting, exact historical cohort, full actor and alert tables."""
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.core._io import asset,read,write_new
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.s7_formats import arrays
from s7_summarize import summarize_records,metrics,family
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def common_cohort(rows,out):
    lookup={(r['arm'],r['route']):r for r in rows};buffers={};clocks=[]
    for row in rows:
        if row['arm']!='A':continue
        zs={arm:arrays(lookup[(arm,row['route'])]['paired_errors']) for arm in ('A','B','C')};indices={a:[] for a in zs}
        for t in zs['A']['time']:
            ix={a:int(np.argmin(abs(z['time']-t))) for a,z in zs.items()}
            if all(abs(zs[a]['time'][i]-t)<1e-9 for a,i in ix.items()):
                for a,i in ix.items():indices[a].append(i)
        assert indices['A'];zs={a:{k:v[indices[a]] for k,v in z.items()} for a,z in zs.items()}
        clocks.append(dict(route=row['route'],actor_id=row['actor_id'],frames=len(indices['A'])))
        for ledger in ('R_A','R_K'):
            values={a:metrics(z,ledger) for a,z in zs.items()}
            for key in values['A']:
                valid=np.logical_and.reduce([np.isfinite(values[a][key]) for a in zs])
                for a in zs:buffers.setdefault((a,family(row['method']),row['actor_id'],ledger,key),[]).append(values[a][key][valid])
    actor={key:distribution(np.concatenate(chunks)) for key,chunks in buffers.items()};records=[]
    metric_names=tuple(metrics(arrays(rows[0]['paired_errors']),'R_A'))
    for arm in ('A','B','C'):
        for fam in ('rotation6','position2'):
            r={l:{} for l in ('R_A','R_K')}
            for ledger in r:
                for metric in metric_names:
                    selected=[v for (a,f,_,l,m),v in actor.items() if a==arm and f==fam and l==ledger and m==metric and v['n']]
                    r[ledger][metric]=dict(actors_with_observations=len(selected),common_values=sum(v['n'] for v in selected),
                        **{k:float(np.median([v[k] for v in selected])) if selected else None for k in ('p50','rms','p95','max')})
            records.append(dict(arm=arm,family=fam,actor_medians=r))
    return write_new(out/'historical_matched_cohort.json',dict(rows=records,routes=144,windows=18,actors=10,route_clock_denominators=clocks))


def main():
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v2.json'));out=Path(cfg['output_root']);old=Path(read(cfg['parent_protocol'])['output_root']);dest=out/'summary';dest.mkdir()
    rows=[]
    for arm in ('B','C'):
        for actor in cfg['actors']:
            for ref in read(asset(out/'all_routes/evaluation_groups'/f'{actor.replace("/","__")}_{arm}.json'))['records']:
                r=read(ref);r['evidence']=ref;rows.append(r)
    for ref in read(asset(old/'authoritative_routes.json'))['records']:
        r=read(ref)
        if r['arm']=='A':r['evidence']=ref;rows.append(r)
    assert len(rows)==656
    conversions=[read(r) for r in read(asset(out/'conversion_gate.json'))['records']]
    summarize_records(rows,conversions,dest,out/'stage2_gate.json');cohort=common_cohort(rows,dest)
    oldrows={(r['arm'],r['route']):r for r in [read(x) for x in read(asset(old/'authoritative_routes.json'))['records']]}
    route_changes=[];dynamics=[];alerts=[]
    for r in rows:
        previous=oldrows[(r['arm'],r['route'])]
        if r['arm']=='A':continue
        assert r['native_frames']==previous['native_frames'] and r['evaluation_frames']==previous['evaluation_frames']
        route_changes.append(dict(route=r['route'],arm=r['arm'],actor_id=r['actor_id'],method=r['method'],v1=previous['fit'],v2=r['fit'],
            unresolved_v1=previous['unresolved_count'],unresolved_v2=r['unresolved_count'],
            native_force_v1_N=previous['native_clock_dynamics']['root_force_peak_N'],native_force_v2_N=r['native_clock_dynamics']['root_force_peak_N'],
            evaluation_force_v1_N=previous['evaluation_clock_dynamics']['root_force_peak_N'],evaluation_force_v2_N=r['evaluation_clock_dynamics']['root_force_peak_N']))
    # Both full-16 and strict 10-actor historical cohorts, clock-specific counts.
    overlaps={r['route'] for r in rows if r['arm']=='A'}
    for version,records in [('v1',list(oldrows.values())),('v2',rows)]:
        for cohort_name in ('full16','historical10'):
            for arm in ('A','B','C'):
                for fam in ('rotation6','position2'):
                    rr=[r for r in records if r['arm']==arm and family(r['method'])==fam and (cohort_name=='full16' or r['route'] in overlaps)]
                    if arm=='A' and cohort_name=='full16':continue
                    item=dict(version=version,cohort=cohort_name,arm=arm,family=fam,routes=len(rr),unresolved_frames=sum(r['unresolved_count'] for r in rr) if arm!='A' else None)
                    for clock in ('native_clock_dynamics','evaluation_clock_dynamics'):
                        ds=[r[clock] for r in rr if clock in r]
                        item[clock]=dict(peak_N=max(d['root_force_peak_N'] for d in ds),peak_Nm=max(d['rotation_force_peak_Nm'] for d in ds),
                            alarm_routes=sum(bool(d['alarm_10kN']) for d in ds),undefined_frames=sum(d['undefined_frames'] for d in ds),
                            over5_pairs=sum(d['over_5deg_pairs'] for d in ds),max_jump_deg=max(d['max_jump_deg'] for d in ds)) if ds else None
                        if version=='v2' and cohort_name=='full16':
                            for r in rr:
                                if clock in r and r[clock]['alarm_10kN']:alerts.append(dict(arm=arm,route=r['route'],actor_id=r['actor_id'],clock=clock,**r[clock]))
                    dynamics.append(item)
    write_new(dest/'version_comparison.json',dict(v1_summary=asset(old/'summary_reviewed/summary.json'),v2_summary=asset(dest/'summary.json'),
        v1_historical=asset(old/'final_reviewed/historical_matched_cohort.json'),v2_historical=cohort,route_changes=route_changes,
        dynamics=dynamics,remaining_alerts=alerts,parameters_tuned=False))
if __name__=='__main__':main()
