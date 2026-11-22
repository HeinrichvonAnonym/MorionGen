"""Source-only landing candidates; never an automatic event qualification.

No predictions, residuals or candidate scores are read. Numerical minima and
window censoring are exposed for optical review, rather than silently treating
every derivative crossing as a reliable physiological endpoint.
"""
import json
from pathlib import Path

import numpy as np

from .common import ROOT,save_json,sha256
from .derivatives import differentiate
from .wrench import WrenchSeries,clock


def candidates(reference_times,com_height,measured_times,normal_force,threshold_N):
    rt,mt=clock(reference_times),clock(measured_times)
    h=np.asarray(com_height,float);force=np.asarray(normal_force,float)
    if h.shape!=rt.shape or force.shape!=(len(mt),2) or not np.isfinite(h).all() or not np.isfinite(force).all() or threshold_N<=0:
        raise ValueError('Full finite fixed-reference COM and two source-associated foot channels required')
    if mt[0]<rt[0]-1e-9 or mt[-1]>rt[-1]+1e-9:raise ValueError('Measured interval must use the physical reference clock')
    velocity=differentiate(h,rt);minima=np.flatnonzero((velocity[:-1]<0)&(velocity[1:]>=0))+1
    flight=(force<=threshold_N).all(axis=1);edges=np.flatnonzero(np.diff(np.r_[False,flight,False]));rows=[]
    starts=edges[::2]
    for ordinal,(a,b) in enumerate(zip(starts,edges[1::2])):
        row=dict(id=f'landing_candidate_{ordinal+1}',flight_start_s=float(mt[a]),flight_last_sample_s=float(mt[b-1]),
            flight_left_censored=bool(a==0),qualification='pending_optical_flight_and_endpoint_reliability_review',formal_complete=None)
        if b==len(mt):
            row.update(status='touchdown_not_observed',censor_reason='measured association interval ends during operational flight');rows.append(row);continue
        touchdown=float(mt[b]);next_flight=float(mt[starts[ordinal+1]]) if ordinal+1<len(starts) else None
        eligible=minima[rt[minima]>touchdown]
        if next_flight is not None:eligible=eligible[rt[eligible]<next_flight]
        row.update(touchdown_time_s=touchdown,touchdown_native_index=int(b),native_touchdown_resolution_s=float(np.median(np.diff(mt))))
        if not len(eligible):
            row.update(status='no_COM_minimum_candidate',censor_reason='no descent-to-ascent crossing before renewed measured flight or reference end');rows.append(row);continue
        i=int(eligible[0]);end=float(rt[i]);covered=end<=mt[-1]+1e-9
        row.update(status='candidate_within_measurement_window' if covered else 'measurement_window_censored',COM_minimum_reference_index=i,
            COM_minimum_candidate_time_s=end,COM_height_m=float(h[i]),COM_velocity_crossing_bracket_s=[float(rt[i-1]),end],
            candidate_duration_s=end-touchdown,measurement_covers_candidate=bool(covered),reliability='unconfirmed; first numerical crossing, not automatically first reliable minimum')
        if not covered:row['censor_reason']='COM minimum candidate occurs after the source-associated measured interval ends'
        rows.append(row)
    return rows,velocity


def audit(reference,measured,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reference,measured,output=map(Path,(reference,measured,output))
    if output.exists():raise FileExistsError('Preserve source event review versions')
    meta=json.loads(reference.with_suffix('.json').read_text());gold=WrenchSeries.load(measured)
    if meta['source_sha256']!=gold.metadata['source_sha256'] or meta['arrays_sha256']!=sha256(reference):raise ValueError('Source/reference binding mismatch')
    if [c['id'] for c in gold.contacts]!=['foot_l','foot_r']:raise ValueError('Explicit left/right source association required')
    config=ROOT/'config/evalkit_x_20261122/han_method_pilot.json';threshold=json.loads(config.read_text())['contact_threshold_N']
    with np.load(reference) as k:
        times=k['times'];com=np.einsum('tbi,b->ti',k['centers'],k['masses'])/k['masses'].sum()
    normal=np.stack([gold.force[:,i]@np.asarray(c['plane_normal']) for i,c in enumerate(gold.contacts)],axis=1)
    rows,velocity=candidates(times,com[:,1],gold.times,normal,threshold)
    optical=Path(meta['reference_ik'])/'optical_reference_audit.npz'
    with np.load(optical) as d:
        names=d['names'].tolist();observed=d['observed'];ot=d['times']
    if not np.array_equal(ot,times):raise ValueError('Optical/reference physical clocks differ')
    output.mkdir(parents=True)
    fig,ax=plt.subplots(3,1,figsize=(11,8),sharex=True,layout='constrained')
    ax[0].plot(times,com[:,1],label='Fixed-model whole-body COM height');ax[0].set_ylabel('COM height / m')
    for side,color in [('l','#4663d6'),('r','#c57622')]:
        ids=[i for i,name in enumerate(names) if name.startswith(side+'_foot_')]
        if len(ids)!=8:raise ValueError('Eight optical foot markers required for source review')
        points=observed[:,ids,1];valid=np.isfinite(points).all(axis=1);height=np.full(len(times),np.nan);height[valid]=points[valid].min(axis=1)
        ax[1].plot(times,height,color=color,label=side+' optical foot lowest marker (not sole)')
    for i,c in enumerate(gold.contacts):ax[2].plot(gold.times,normal[:,i],label=c['id']+' native measured normal force')
    ax[1].set_ylabel('Optical marker height / m');ax[2].set_ylabel('Normal force / N');ax[2].set_xlabel('Physical time / s')
    for row in rows:
        if 'touchdown_time_s' not in row:continue
        for a in ax:a.axvline(row['touchdown_time_s'],color='#168064',ls='--',lw=.8)
        if 'COM_minimum_candidate_time_s' in row:
            for a in ax:a.axvline(row['COM_minimum_candidate_time_s'],color='#9b459e',ls=':',lw=.8)
    for a in ax:
        a.axvspan(gold.times[-1],times[-1],color='#b9bec5',alpha=.2);a.grid(alpha=.15);a.legend(loc='best',fontsize=8)
    fig.suptitle('Source-only landing review: dashed touchdown, dotted numerical COM minimum; no event acceptance',fontsize=10)
    fig.savefig(output/'landing_candidates.png',dpi=150);fig.savefig(output/'landing_candidates.svg');plt.close(fig)
    np.savez_compressed(output/'source_event_curves.npz',reference_times=times,COM_height_m=com[:,1],COM_velocity_m_s=velocity,measured_times=gold.times,measured_normal_force_N=normal)
    result=dict(status='source_event_candidates_not_qualified',source_original_id=meta['source_original_id'],events=rows,
        source_sha256=meta['source_sha256'],reference_sha256=sha256(reference),measured_sha256=sha256(measured),optical_sha256=sha256(optical),
        user_definition_sha256=sha256(ROOT/'config/evalkit_x_20261122/landing_event.json'),contact_convention_sha256=sha256(config),
        contact_threshold_N=threshold,no_prediction_or_residual_read=True,numerical_minima_are_not_reliability_qualification=True,
        complete_events_qualified=0,event_scores_computed=False,limitations=['Operational flight requires optical confirmation; plate silence alone is insufficient',
        'Foot-marker height is optical evidence, not a pressure/sole contact measurement','Numerical endpoint reliability remains pending; no automatic substitute using a later minimum'])
    save_json(output/'landing_audit.json',result);return result
