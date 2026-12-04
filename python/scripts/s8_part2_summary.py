"""Equal-actor stress ledgers and original action-family strata, without tuning."""
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS
from motiogen.evalkit.alignment.s7_formats import arrays
from s7_summarize import family,metrics
from s8_part2_prepare import OUT

def main():
    reg=read(asset(OUT/'registration.json'));dest=OUT/'summary';dest.mkdir(exist_ok=False)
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
    actor_clocks=[];route_metrics=[];jump_diagnostics=[];alerts=[]
    for row in rows:
        route_metrics.append(dict(actor_id=row['actor_id'],arm=row['arm'],route=row['route'],method=row['method'],action_family=windows[row['window_id']]['family'],
            native_clock=row['native_clock_dynamics'],evaluation_clock=row['evaluation_clock_dynamics'],unresolved=row['unresolved_count'],evidence=row['evidence']))
        for clock in ('native','evaluation'):
            if row[clock+'_clock_dynamics']['alarm_10kN']:alerts.append(dict(actor_id=row['actor_id'],arm=row['arm'],route=row['route'],clock=clock,**row[clock+'_clock_dynamics']))
        if row['native_clock_dynamics']['max_jump_deg']>30:
            fit=read(row['fit']);z=arrays(fit['trajectory']);names=z['coordinate_names'].tolist();ids=[i for i,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')]
            steps=abs(np.degrees(np.diff(z['q'][:,ids],axis=0)));valid=z['observed'][:-1]&z['observed'][1:]&~z['source_break'][1:];steps[~valid]=np.nan
            i,j=np.unravel_index(np.nanargmax(steps),steps.shape);n=ids[j]
            jump_diagnostics.append(dict(actor_id=row['actor_id'],arm=row['arm'],route=row['route'],frame=int(i+1),time=float(z['time'][i+1]),coordinate=names[n],
                step_deg=float(steps[i,j]),from_deg=float(np.degrees(z['q'][i,n])),to_deg=float(np.degrees(z['q'][i+1,n])),
                status_before=int(z['solver_status'][i]),status_after=int(z['solver_status'][i+1]),source_break=False,fit=row['fit']))
    for a in reg['actors']:
        for arm in ('B','C'):
            for fam in ('rotation6','position2'):
                subset=[r for r in route_metrics if (r['actor_id'],r['arm'],family(r['method']))==(a['actor_id'],arm,fam)];clocks={}
                for clock in ('native','evaluation'):
                    ds=[r[clock+'_clock'] for r in subset]
                    clocks[clock]=dict(root_peak_N=max(d['root_force_peak_N'] for d in ds),rotation_peak_Nm=max(d['rotation_force_peak_Nm'] for d in ds),
                        alarms=sum(bool(d['alarm_10kN']) for d in ds),undefined_frames=sum(d['undefined_frames'] for d in ds),max_jump_deg=max(d['max_jump_deg'] for d in ds))
                actor_clocks.append(dict(actor_id=a['actor_id'],arm=arm,family=fam,clocks=clocks,unresolved=sum(r['unresolved'] for r in subset)))
    write_new(dest/'route_diagnostics.json',dict(actor_clocks=actor_clocks,routes=route_metrics,residual_alerts=alerts,jumps_above_30deg=jump_diagnostics))
    write_new(dest/'stress_summary.json',dict(actors=4,windows=16,D_routes=128,fit_routes=256,actor_rows=actor_rows,clusters=clusters,
        native_frames=sum(r['native_frames'] for r in rows),evaluation_frames=sum(r['evaluation_frames'] for r in rows),unresolved_frames=sum(r['unresolved_count'] for r in rows),
        native_FK_max_m=max(r[k]['canonical_position_max_m'] for r in rows for k in ('native_clock_readback','evaluation_clock_readback')),
        outside_domain_frames=sum(read(r)['outside_musculoskeletal_domain_frames'] for r in gate['records']),raw_D_frames=sum(read(r)['frames'] for r in gate['records']),
        no_tuning=True,all_routes_retained=True,**FLAGS))

if __name__=='__main__':main()
