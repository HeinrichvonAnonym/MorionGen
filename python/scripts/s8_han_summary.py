"""Equal-actor stress ledgers and original action-family strata, without tuning."""
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS
from motiogen.evalkit.alignment.s7_formats import arrays
from s7_summarize import family,metrics
from s8_han_prepare import OUT

def main():
    reg=read(asset(OUT/'registration.json'));part1=[]
    for a in reg['actors']:
        ref=asset(OUT/a['actor_id'].replace('/','__')/'audit/result.json');r=read(ref);records=[read(x) for x in r['records']];scopes={}
        for role,s in r['scopes'].items():
            all=s['all'];scopes[role]=dict(frames=all['frames'],position=all['pooled_position_mm'],per_segment=all['position_mm'],relative_rotation=all['pooled_relative_rotation_deg'],
                unresolved=all['fit_unresolved_frames'],unobserved=all['no_observation_frames'],
                domain={k:dict(frames=v['frames'],position=v['pooled_position_mm']) for k,v in s['domain'].items()},
                standing={side:dict(frames=v['frames'],foot_height=v['geometry'][('L' if side=='l' else 'R')+'Foot_sole_proxy_height_mm']) for side,v in s['standing'].items()})
        dynamics=[x['dynamics'] for x in records];part1.append(dict(actor_id=a['actor_id'],evidence=ref,scopes=scopes,frames=r['frames'],unresolved=r['unresolved_count'],
            source_breaks=sum(x['source_audit']['source_breaks'] for x in records),ID_peak_N=max(d['root_force_peak_N'] or 0 for d in dynamics),ID_alarms=sum(bool(d['alarm_10kN']) for d in dynamics),
            undefined_frames=sum(d['undefined_frames'] for d in dynamics),native_max_m=max(x['native_audit']['canonical_position_max_m'] for x in records)))
    dest=OUT/'summary';dest.mkdir(exist_ok=False);write_new(dest/'projection_summary.json',dict(actors=part1,total_frames=sum(a['frames'] for a in part1),motions=245,**FLAGS))
    gate=read(asset(OUT/'conversion_gate.json'))
    if not gate['accepted']:
        write_new(dest/'stress_summary.json',dict(stage='conversion_gate_failed',fit_routes=0,failures=gate['failures'],gate=asset(OUT/'conversion_gate.json'),**FLAGS));return
    assert read(asset(OUT/'stress_audit_execution.json'))['all_completed']
    caps=read(asset(OUT/'capabilities.json'));panel=read(caps['panel']);windows={w['window_id']:w for w in panel['windows']};rows=[];buffers={};actor_data={};unresolved=[]
    for a in reg['actors']:
        for arm in ('B','C'):
            group=read(asset(OUT/'evaluation_groups'/f'{a["actor_id"].replace("/","__")}_{arm}.json'))
            for ref in group['records']:
                row=read(ref);row['evidence']=ref;rows.append(row);z=arrays(row['paired_errors']);buffers[arm,row['route']]=z
                fam=family(row['method']);action=windows[row['window_id']]['family']
                for scope in ('all',action):
                    key=(arm,fam,scope,row['actor_id']);actor_data.setdefault(key,{})
                    for ledger in ('R_A','R_K'):
                        for metric,values in metrics(z,ledger).items():actor_data[key].setdefault((ledger,metric),[]).append(values)
                if row['unresolved_count']:unresolved.append(dict(actor_id=row['actor_id'],route=row['route'],arm=arm,frames=row['unresolved_frames'],evidence=row['fit']))
    assert len(rows)==256
    actor_rows=[]
    for (arm,fam,scope,actor),values in actor_data.items():
        result={l:{} for l in ('R_A','R_K')}
        for (ledger,metric),chunks in values.items():result[ledger][metric]=distribution(np.concatenate(chunks))
        actor_rows.append(dict(actor_id=actor,arm=arm,family=fam,action_family=scope,metrics=result))
    clusters=[]
    for arm in ('B','C'):
        for fam in ('rotation6','position2'):
            for scope in ('all',*read(reg['protocol'])['panel_rule']['classes']):
                selected=[r for r in actor_rows if (r['arm'],r['family'],r['action_family'])==(arm,fam,scope)];assert len(selected)==4
                result={l:{} for l in ('R_A','R_K')}
                for ledger in result:
                    for metric in selected[0]['metrics'][ledger]:
                        scores=[s['metrics'][ledger][metric] for s in selected];valid=[s for s in scores if s['n']]
                        result[ledger][metric]={stat:float(np.median([s[stat] for s in valid])) if valid else None for stat in ('p50','rms','p95','max')}
                        result[ledger][metric].update(actors_with_observations=len(valid),valid_values=sum(s['n'] for s in scores))
                subset=[r for r in rows if r['arm']==arm and family(r['method'])==fam and (scope=='all' or windows[r['window_id']]['family']==scope)]
                clocks={}
                for clock in ('native','evaluation'):
                    ds=[r[clock+'_clock_dynamics'] for r in subset]
                    clocks[clock]=dict(root_peak_N=max(d['root_force_peak_N'] or 0 for d in ds),rotation_peak_Nm=max(d['rotation_force_peak_Nm'] or 0 for d in ds),
                        alarms=sum(bool(d['alarm_10kN']) for d in ds),undefined_frames=sum(d['undefined_frames'] for d in ds),max_jump_deg=max(d['max_jump_deg'] or 0 for d in ds),
                        over5_pairs=sum(d['over_5deg_pairs'] for d in ds))
                clusters.append(dict(arm=arm,family=fam,action_family=scope,actors=4,routes=len(subset),metrics=result,clocks=clocks,unresolved=sum(r['unresolved_count'] for r in subset)))
    pairs=[]
    for route in sorted(r for a,r in buffers if a=='B'):
        B,C=buffers['B',route],buffers['C',route];np.testing.assert_array_equal(B['time'],C['time']);result={}
        for ledger in ('R_A','R_K'):
            result[ledger]={};b,c=metrics(B,ledger),metrics(C,ledger)
            for k in b:
                good=np.isfinite(b[k])&np.isfinite(c[k]);result[ledger][k]=dict(n=int(good.sum()),B=distribution(b[k][good]),C=distribution(c[k][good]),paired_change=distribution(c[k][good]-b[k][good]))
        pairs.append(dict(route=route,metrics=result))
    write_new(dest/'paired_metrics.json',dict(records=pairs));write_new(dest/'unresolved_ledger.json',dict(records=unresolved));write_new(dest/'final_routes.json',dict(records=[r['evidence'] for r in rows]))
    write_new(dest/'stress_summary.json',dict(actors=4,windows=16,D_routes=128,fit_routes=256,actor_rows=actor_rows,clusters=clusters,
        native_frames=sum(r['native_frames'] for r in rows),evaluation_frames=sum(r['evaluation_frames'] for r in rows),unresolved_frames=sum(r['unresolved_count'] for r in rows),
        native_FK_max_m=max(r[k]['canonical_position_max_m'] for r in rows for k in ('native_clock_readback','evaluation_clock_readback')),
        outside_domain_frames=sum(read(r)['outside_musculoskeletal_domain_frames'] for r in gate['records']),raw_D_frames=sum(read(r)['frames'] for r in gate['records']),
        no_tuning=True,all_routes_retained=True,**FLAGS))

if __name__=='__main__':main()
