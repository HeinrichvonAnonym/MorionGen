"""S7 paired ledgers, equal actor aggregation, retained failure/unresolved rows."""
from pathlib import Path
import argparse
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.s7_formats import arrays
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def family(method):return 'position2' if method in ('motionlcm','omnicontrol') else 'rotation6'
def metrics(z,ledger):
    p=z[ledger+'__position_mm'];r=z[ledger+'__relative_rotation_deg']
    feet=np.concatenate([z[ledger+'__sole_'+s+'_height_signed_mm'][z['standing_'+s]] for s in ('l','r')])
    horizontal=np.concatenate([z[ledger+'__sole_'+s+'_horizontal_mm'][z['standing_'+s]] for s in ('l','r')])
    return dict(position_mm=p.ravel(),root_mm=p[:,0],ankle_mm=p[:,13:15].ravel(),lowerlimb_mm=p[:,9:15].ravel(),
        rotation_deg=r.ravel(),standing_foot_height_mm=abs(feet),standing_foot_horizontal_mm=horizontal,
        knee_below_140_position_mm=p[z['knee_below_140']].ravel(),knee_at_140_position_mm=p[z['knee_at_140']].ravel())

def main(final=False,reviewed=False):
    if reviewed:final=True
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);dest=out/('summary_reviewed' if reviewed else 'summary_final' if final else 'summary');dest.mkdir(exist_ok=False)
    converted=read(asset(out/('rig_correction' if final else 'format_completion')/'conversion_acceptance.json'));changed=set(converted['changed_routes'])
    rows=[]
    for arm,base in [('B',out/'verified_B'),('C',out)]:
        for actor in cfg['actors']:
            old=read(asset(base/'evaluation_groups'/f'{actor.replace("/","__")}_{arm}.json'))
            replacements=out/('rig_fits' if final else 'codec_fits')/'evaluation_groups'/f'{actor.replace("/","__")}_{arm}.json'
            newer={} if not replacements.exists() else {read(r)['route']:r for r in read(asset(replacements))['records']}
            for ref in old['records']:
                row=read(ref)
                if row['route'] in changed:ref=newer[row['route']];row=read(ref)
                row['evidence']=ref;rows.append(row)
        assert sum(r['arm']==arm for r in rows)==256
    for ref in read(asset(out/('historical_A_evaluation_verified.json' if reviewed else 'historical_A_evaluation.json')))['records']:
        row=read(ref);row['evidence']=ref;rows.append(row)
    assert len(rows)==656
    gate_path=out/('stage2_gate_reviewed.json' if reviewed else 'stage2_gate_final.json' if final else 'stage2_gate.json')
    return summarize_records(rows,[read(r) for r in converted['records']],dest,gate_path)


def summarize_records(rows,conversion,dest,gate_path):
    actor_data={};route_metrics=[];buffers={};unresolved=[];finalrefs=[]
    for row in rows:
        z=arrays(row['paired_errors']);key=(row['arm'],family(row['method']),row['actor_id'])
        buffers[(row['arm'],row['route'])]=z;actor_data.setdefault(key,{})
        value={}
        for ledger in ('R_A','R_K'):
            value[ledger]={}
            for metric,values in metrics(z,ledger).items():
                value[ledger][metric]=distribution(values)
                actor_data[key].setdefault((ledger,metric),[]).append(values)
        route_metrics.append(dict(route=row['route'],actor_id=row['actor_id'],arm=row['arm'],method=row['method'],metrics=value,
            unresolved=row.get('unresolved_count'),domain_warning_frames=row.get('domain_warning_frames'),
            native_ID=row['native_clock_dynamics'],evaluation_ID=row.get('evaluation_clock_dynamics'),evidence=row['evidence']))
        if row['arm']!='A':
            assert row['native_clock_readback']['canonical_position_max_m']<=1e-10 and row['evaluation_clock_readback']['canonical_position_max_m']<=1e-10
            assert row['native_clock_readback']['domain_satisfied_fraction']==1 and not any(row['native_clock_readback']['locked_coordinate_movement'].values())
            if row['unresolved_count']:unresolved.append(dict(route=row['route'],arm=row['arm'],actor_id=row['actor_id'],frames=row['unresolved_frames'],evidence=row['fit']))
        finalrefs.append(row['evidence'])
    actor_rows=[]
    for (arm,fam,actor),items in actor_data.items():
        values={ledger:{} for ledger in ('R_A','R_K')}
        for (ledger,metric),chunks in items.items():values[ledger][metric]=distribution(np.concatenate(chunks))
        actor_rows.append(dict(arm=arm,family=fam,actor_id=actor,metrics=values))
    clusters=[]
    for arm in ('A','B','C'):
        for fam in ('rotation6','position2'):
            selected=[r for r in actor_rows if r['arm']==arm and r['family']==fam];summary={}
            for ledger in ('R_A','R_K'):
                summary[ledger]={}
                for metric in selected[0]['metrics'][ledger]:
                    scores=[r['metrics'][ledger][metric] for r in selected]
                    summary[ledger][metric]={stat:float(np.median([s[stat] for s in scores if s['n']])) if any(s['n'] for s in scores) else None for stat in ('p50','rms','p95','max')}
                    summary[ledger][metric].update(actors_with_observations=sum(s['n']>0 for s in scores),valid_values=sum(s['n'] for s in scores))
            subset=[r for r in rows if r['arm']==arm and family(r['method'])==fam]
            defined=[r for r in subset if r['native_clock_dynamics'].get('root_force_peak_N') is not None]
            peak=max(r['native_clock_dynamics']['root_force_peak_N'] for r in defined) if defined else None
            clusters.append(dict(arm=arm,family=fam,actors=len(selected),routes=len(subset),actor_median_metrics=summary,
                unresolved_frames=sum(r.get('unresolved_count',0) for r in subset) if arm!='A' else None,native_ID_peak_N=peak,
                ID_unavailable_routes=len(subset)-len(defined),historical_unresolved_status_available=arm!='A',
                residual_alarm_routes=sum(bool(r['native_clock_dynamics'].get('alarm_10kN')) for r in subset),
                jump_over5_pairs=sum(r['native_clock_dynamics'].get('over_5deg_pairs',0) for r in subset),
                max_jump_deg=max((r['native_clock_dynamics'].get('max_jump_deg',0) or 0) for r in subset)))
    pairs=[]
    for left,right in [('B','C'),('A','B'),('A','C')]:
        common=sorted({r for a,r in buffers if a==left}&{r for a,r in buffers if a==right})
        for route in common:
            za,zb=buffers[(left,route)],buffers[(right,route)];ta,tb=za['time'],zb['time']
            ia=[];ib=[]
            for i,t in enumerate(ta):
                j=int(np.argmin(abs(tb-t)))
                if abs(tb[j]-t)<1e-9:ia.append(i);ib.append(j)
            assert ia,(left,right,route)
            za={k:v[ia] for k,v in za.items()};zb={k:v[ib] for k,v in zb.items()}
            values={}
            for ledger in ('R_A','R_K'):
                ma,mb=metrics(za,ledger),metrics(zb,ledger);values[ledger]={}
                for k in ma:
                    assert ma[k].shape==mb[k].shape
                    valid=np.isfinite(ma[k])&np.isfinite(mb[k])
                    values[ledger][k]=dict(common_n=int(valid.sum()),left=distribution(ma[k][valid]),right=distribution(mb[k][valid]),
                        paired_absolute_error_change=distribution(mb[k][valid]-ma[k][valid]))
            pairs.append(dict(left=left,right=right,route=route,frames=len(ia),metrics=values))
    native=[r for r in rows if r['arm']!='A']
    summary=dict(schema='s7-stage2-summary-v1',actors=16,windows=32,routes_per_B_C=256,A_overlap_routes=144,
        all_656_routes_retained=True,actor_clusters=clusters,actor_rows=actor_rows,
        native_readback_max_m=max(r[k]['canonical_position_max_m'] for r in native for k in ('native_clock_readback','evaluation_clock_readback')),
        native_input_frames=sum(r['native_frames'] for r in native),evaluation_frames=sum(r['evaluation_frames'] for r in native),
        unresolved_frames=sum(r['unresolved_count'] for r in native),unresolved_routes=len(unresolved),
        outside_domain_frames=sum(r['outside_musculoskeletal_domain_frames'] for r in conversion),
        missing_observation_frames=sum(r['no_observation_frames'] for r in native),
        comparison_scope='Actor medians of per-actor statistics; not pooled subjects. Paired per-value differences, never subtraction of quantiles as contribution.',
        all_original_frame_and_failed_trial_denominators_preserved=True,**FLAGS)
    write_new(dest/'final_routes.json',dict(records=finalrefs));write_new(dest/'route_metrics.json',dict(records=route_metrics))
    write_new(dest/'paired_metrics.json',dict(records=pairs));write_new(dest/'unresolved_ledger.json',dict(records=unresolved))
    write_new(dest/'summary.json',summary)
    write_new(gate_path,dict(stage='S7-2',accepted=True,summary=asset(dest/'summary.json'),routes=asset(dest/'final_routes.json'),
        scientific_success_claim=False,all_expected_routes_accounted=True,negative_results_retained=True,
        parameters_tuned_after_results=False,unresolved=asset(dest/'unresolved_ledger.json')))
    print({k:summary[k] for k in ('native_readback_max_m','native_input_frames','unresolved_frames','outside_domain_frames')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');p.add_argument('--reviewed',action='store_true');a=p.parse_args();main(a.final,a.reviewed)
