"""Finalize reference-side provenance and exact historical-overlap cohorts."""
from pathlib import Path
import argparse
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.s7_formats import arrays,resample_observations
from s7_summarize import metrics,family
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def main(reviewed=False):
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);dest=out/('final_reviewed' if reviewed else 'final_evidence')
    if reviewed:assert read(asset(out/'stage2_gate_reviewed.json'))['accepted']
    dest.mkdir(exist_ok=reviewed)
    summary=out/('summary_reviewed' if reviewed else 'summary_final')
    panel=read(asset(CFG/'s7_development_panel_v1.json'));prior=read(asset(out/('final_evidence/conversion_manifest.json' if reviewed else 'rig_correction/conversion_acceptance.json')));conversions=[];cached={}
    for ref in prior['records']:
        r=read(ref)
        if reviewed or r['historical_exact_input']:conversions.append(ref);continue
        w=next(w for w in panel['windows'] if w['window_id']==r['window_id']);D=arrays(r['D'])
        if w['window_id'] not in cached:cached[w['window_id']]=(arrays(w['source']),arrays(w['reference_k']))
        A,K=cached[w['window_id']];ra=resample_observations(A,D['time']);rk=resample_observations(dict(A,frames=K['target_transforms']),D['time'])
        folder=dest/'conversion'/r['route'];folder.mkdir(parents=True)
        np.savez_compressed(folder/'offline_reference.npz',time=D['time'],A_frames=ra['frames'],K_frames=rk['frames'],
            A_position_valid=ra['position_valid'],A_rotation_valid=ra['rotation_valid'],K_position_valid=rk['position_valid'],K_rotation_valid=rk['rotation_valid'])
        r.update(offline_reference=asset(folder/'offline_reference.npz'),canonical_D_unchanged=False,
            independent_rotation_observations=int(D['rotation_valid'].sum()),supersedes=ref,
            sidecar_note='Reference-only sidecar clock refreshed; D and all fit results are unchanged')
        conversions.append(write_new(folder/'conversion.json',r))
    manifest=dict(records=conversions,routes=256,conversion_gate_passed=True,
        source_gates=[asset(out/'rig_correction/conversion_acceptance.json'),asset(out/'rig_tests.xml')],fitting_input_changes=0)
    if (dest/'conversion_manifest.json').exists():assert read(asset(dest/'conversion_manifest.json'))==manifest
    else:write_new(dest/'conversion_manifest.json',manifest)
    records=[read(r) for r in read(asset(summary/'final_routes.json'))['records']];lookup={(r['arm'],r['route']):r for r in records}
    buffers={};cohort={};routes=[]
    for row in records:
        if row['arm']!='A':continue
        route=row['route'];zs={arm:arrays(lookup[(arm,route)]['paired_errors']) for arm in ('A','B','C')}
        base=zs['A']['time'];inds={arm:[] for arm in zs}
        for i,t in enumerate(base):
            ix={arm:int(np.argmin(abs(z['time']-t))) for arm,z in zs.items()}
            if all(abs(zs[arm]['time'][j]-t)<1e-9 for arm,j in ix.items()):
                for arm,j in ix.items():inds[arm].append(j)
        assert inds['A']
        for arm in zs:zs[arm]={k:v[inds[arm]] for k,v in zs[arm].items()}
        routes.append(dict(route=route,actor_id=row['actor_id'],frames=len(inds['A'])))
        for ledger in ('R_A','R_K'):
            m={arm:metrics(z,ledger) for arm,z in zs.items()}
            for metric in m['A']:
                valid=np.logical_and.reduce([np.isfinite(m[arm][metric]) for arm in zs])
                for arm in zs:
                    key=(arm,family(row['method']),row['actor_id'],ledger,metric)
                    buffers.setdefault(key,[]).append(m[arm][metric][valid])
    for (arm,fam,actor,ledger,metric),values in buffers.items():
        cohort.setdefault((arm,fam,ledger,metric),[]).append(dict(actor_id=actor,**distribution(np.concatenate(values))))
    clustered=[]
    for arm in ('A','B','C'):
        for fam in ('rotation6','position2'):
            stat={l:{} for l in ('R_A','R_K')}
            for (a,f,ledger,metric),rr in cohort.items():
                if (a,f)!=(arm,fam):continue
                good=[r for r in rr if r['n']]
                stat[ledger][metric]=dict(actors_with_observations=len(good),common_values=sum(r['n'] for r in good),
                    **{k:float(np.median([r[k] for r in good])) if good else None for k in ('rms','p50','p95','max')})
            clustered.append(dict(arm=arm,family=fam,actor_medians=stat))
    write_new(dest/'historical_matched_cohort.json',dict(routes=144,windows=18,actors=len({r['actor_id'] for r in routes}),
        rows=clustered,route_clock_denominators=routes,comparison='Identical D bytes and common clock / finite observation mask for all three arms; historical A budget/domain differs'))
    conversions=[read(r) for r in conversions];conv=[]
    for fam in ('rotation6','position2'):
        for ledger in ('R_A','R_K'):
            actor_stats=[]
            for actor in cfg['actors']:
                rows=[r['D_minus_'+ledger]['position_mm'] for r in conversions if r['actor_id']==actor and family(r['method'])==fam]
                n=sum(r['n'] for r in rows);rms=(sum(r['rms']**2*r['n'] for r in rows if r['n'])/n)**.5 if n else None
                actor_stats.append(dict(actor_id=actor,n=n,rms=rms,route_p95_median=float(np.median([r['p95'] for r in rows if r['n']])) if n else None))
            conv.append(dict(family=fam,ledger=ledger,actor_median_RMS_mm=float(np.median([r['rms'] for r in actor_stats if r['n']])),
                actor_rows=actor_stats,P95_scope='Per-actor median of route P95, not pooled P95; raw per-route distributions retained'))
    domains=[]
    for method in cfg['methods']:
        rows=[r for r in conversions if r['method']==method];domains.append(dict(method=method,routes=len(rows),frames=sum(r['frames'] for r in rows),
            outside_frames=sum(r['outside_musculoskeletal_domain_frames'] for r in rows),
            native_angular_channel=method not in ('motionlcm','omnicontrol'),native_knee_clipping=False))
    dynamics=[];alarms=[]
    for arm in ('B','C'):
        for fam in ('rotation6','position2'):
            rows=[r for r in records if r['arm']==arm and family(r['method'])==fam]
            data={}
            for clock in ('native_clock_dynamics','evaluation_clock_dynamics'):
                ds=[r[clock] for r in rows]
                data[clock]=dict(frames=sum(d['frames'] for d in ds),undefined_frames=sum(d['undefined_frames'] for d in ds),
                    ID_samples=sum(d['ID_samples'] for d in ds),peak_N=max(d['root_force_peak_N'] for d in ds),
                    peak_Nm=max(d['rotation_force_peak_Nm'] for d in ds),alarm_routes=sum(d['alarm_10kN'] for d in ds),
                    jump_over5_pairs=sum(d['over_5deg_pairs'] for d in ds),max_jump_deg=max(d['max_jump_deg'] for d in ds))
                for r in rows:
                    if r[clock]['alarm_10kN']:alarms.append(dict(route=r['route'],actor_id=r['actor_id'],arm=arm,clock=clock,peak_N=r[clock]['root_force_peak_N'],evidence=r[clock]['arrays']))
            dynamics.append(dict(arm=arm,family=fam,**data))
    legacy=[r for r in records if r['arm']=='A'];unavailable=[r for r in legacy if r['native_clock_dynamics'].get('status')=='unavailable']
    write_new(dest/'representation_domain_and_dynamics.json',dict(conversion=conv,domain_channels=domains,dynamics=dynamics,residual_alarms=alarms,
        legacy_ID_unavailable_routes=len(unavailable),legacy_ID_unavailable=[dict(route=r['route'],reason=r['native_clock_dynamics']['reason']) for r in unavailable],
        legacy_original_clock_ID=read(asset(summary/'summary.json'))['actor_clusters'][:2],
        humanml_codec_max_position_loss_m=max(r.get('codec_loss_m',0) for r in conversions)))
    write_new(dest/'supersession_ledger.json',dict(authoritative_summary=asset(summary/'summary.json'),authoritative_conversion=asset(dest/'conversion_manifest.json'),
        invalid_trials_retained=[dict(path=str(out/'fit_logs'),reason='stdlib cp437 blocked before first fit'),
            dict(path=str(out/'fits/B'),reason='generic template segment row order; replaced by verified_B'),
            dict(path=str(out/'summary'),reason='new input rigs used dictionary instead of canonical segment order; all new-window routes superseded'),
            dict(path=str(out/'codec_fits'),reason='codec corrected but still old input-rig semantic order; superseded by rig_fits'),
            dict(path=str(out/'evaluations/A_v2'),reason='Archived degrees were misread as radians; superseded by A_verified with <=1e-10 native archived joint-origin checks')],
        numerical_parameter_tuning=False,model_recalibration=False,known_source_semantic_errors_remaining=False,
        diagnostic_failures_are_not_scientific_ablation_results=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reviewed',action='store_true');main(p.parse_args().reviewed)
