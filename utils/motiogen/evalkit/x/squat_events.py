"""Source-only squat repetition proposals; never read measured/predicted loads."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, binary_closing
from scipy.signal import find_peaks, peak_widths

from .common import ROOT, save_json, sha256, stamp

CONFIG = ROOT/'config/evalkit_x_20261122/squat_events_v1.json'


def runs(mask):
    edge=np.flatnonzero(np.diff(np.r_[False,np.asarray(mask,bool),False]))
    return list(zip(edge[::2],edge[1::2]))


def propose(times, com_height, knee_flexion, height, config=None):
    config=json.loads(CONFIG.read_text()) if config is None else config
    t=np.asarray(times,float);h=np.asarray(com_height,float);q=np.asarray(knee_flexion,float)
    dt=np.median(np.diff(t))
    if len(t)<5 or h.shape!=t.shape or q.shape!=(len(t),2) or height<=0 or not np.allclose(np.diff(t),dt,atol=1e-9,rtol=0) or not np.isfinite(h).all() or not np.isfinite(q).all():
        raise ValueError('Complete fixed-reference optical-clock motion required')
    minima,properties=find_peaks(-h,prominence=config['min_COM_prominence_per_height']*height,
                                distance=max(1,int(np.ceil(config['min_repetition_separation_s']/dt))))
    if not len(minima):
        return [],dict(status='no_reliable_COM_repetition_candidate',no_force_read=True)
    cadence=float(np.median(np.diff(t[minima]))) if len(minima)>1 else float(2*peak_widths(-h,minima)[0][0]*dt)
    sigma=max(config['minimum_sigma_samples']*dt,cadence/config['cadence_to_sigma_divisor'])
    theta=gaussian_filter1d(q.mean(axis=1),sigma/dt,mode='reflect')
    velocity=np.gradient(theta,t)
    quiet=theta<=np.quantile(theta,.25)
    vq=velocity[quiet];noise=1.4826*np.median(abs(vq-np.median(vq)))
    threshold=max(np.deg2rad(config['minimum_velocity_deg_s']),config['noise_sigma_multiplier']*noise)
    gap=int(np.ceil(config['join_velocity_run_gap_sigma']*sigma/dt))
    structure=np.ones(max(1,gap+1),bool)
    rising=binary_closing(velocity>threshold,structure=structure)
    falling=binary_closing(velocity<-threshold,structure=structure)
    results=[]
    for i,p in enumerate(minima):
        first=0 if i==0 else int((minima[i-1]+p)//2)
        last=len(t)-1 if i==len(minima)-1 else int((p+minima[i+1])//2)
        peak=first+int(np.argmax(theta[first:last+1]))
        left=[(a+first,b+first) for a,b in runs(rising[first:peak+1])]
        right=[(a+peak,b+peak) for a,b in runs(falling[peak:last+1])]
        event=dict(id=f'squat_{i+1:03d}',COM_minimum_frame=int(p),maximal_flexion_frame=peak,
                   source_search_first_frame=first,source_search_last_frame=last,boundary_uncertainty_s=2*sigma)
        if not left or not right:
            event.update(complete_proposal=False,reason='missing_observed_flexion_or_extension_run');results.append(event);continue
        a,b=max(left,key=lambda ab:float(np.sum(np.maximum(velocity[ab[0]:ab[1]],0))*dt))
        c,d=max(right,key=lambda ab:float(np.sum(np.maximum(-velocity[ab[0]:ab[1]],0))*dt))
        start,end=int(a),int(d-1)
        amplitude=theta[peak]-min(theta[start],theta[end])
        flex=float(np.sum(np.maximum(velocity[a:b],0))*dt)
        extend=float(np.sum(np.maximum(-velocity[c:d],0))*dt)
        left_top=float(np.max(h[first:peak+1]));right_top=float(np.max(h[peak:last+1]))
        recovery=[float((h[start]-h[p])/max(left_top-h[p],1e-12)),float((h[end]-h[p])/max(right_top-h[p],1e-12))]
        reasons=[]
        if not start<p<end:reasons.append('COM_bottom_not_bracketed_by_movement')
        if min(flex,extend)<config['minimum_main_run_angle_fraction']*amplitude:reasons.append('incomplete_dominant_flexion_or_extension')
        if max(theta[start],theta[end])>np.deg2rad(config['maximum_mean_upright_flexion_deg']):reasons.append('upright_endpoint_not_observed')
        if min(recovery)<config['minimum_endpoint_COM_recovery_fraction']:reasons.append('COM_not_returned_to_standing_level')
        event.update(first_frame=start,last_frame=end,time_start_s=float(t[start]),time_end_s=float(t[end]),
                     mean_knee_flexion_start_end_deg=np.rad2deg(theta[[start,end]]).tolist(),
                     COM_recovery_fraction=recovery,complete_proposal=not reasons,reason=';'.join(reasons) if reasons else None)
        results.append(event)
    return results,dict(status='source_only_motion_proposals_not_reviewed',cadence_s=cadence,event_only_sigma_s=sigma,
                        knee_velocity_noise_sigma_rad_s=float(noise),velocity_threshold_rad_s=float(threshold),
                        no_force_read=True,reference_not_modified=True)


def review_record(reference, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    reference,output=Path(reference),Path(output)
    if output.exists():raise FileExistsError('Preserve source-only event proposals and their review history')
    meta=json.loads(reference.with_suffix('.json').read_text())
    if sha256(reference)!=meta['arrays_sha256']:raise ValueError('Fixed reference changed')
    with np.load(reference)as z:k={name:z[name]for name in z.files}
    com=np.einsum('b,tbi->ti',k['masses'],k['centers'])/k['masses'].sum()
    names=k['coordinate_names'].tolist();q=k['resolved_coordinates_rad_m'][:,[names.index('knee_angle_'+s)for s in ['l','r']]]
    events,diagnostic=propose(k['times'],com[:,1],q,meta['height_m'])
    output.mkdir(parents=True)
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    axes[0].plot(k['times'],com[:,1]);axes[0].set_ylabel('Fixed-R COM height (m)')
    axes[1].plot(k['times'],np.rad2deg(q));axes[1].set_ylabel('Left / right knee flexion (deg)');axes[1].set_xlabel('Physical source time (s)')
    for event in events:
        for ax in axes:
            if 'first_frame'in event:
                ax.axvspan(event['time_start_s'],event['time_end_s'],alpha=.12,color='#168064'if event['complete_proposal']else'#b34432')
                ax.axvline(event['time_start_s'],lw=.8,color='#168064');ax.axvline(event['time_end_s'],lw=.8,color='#b34432')
            ax.axvline(k['times'][event['COM_minimum_frame']],ls=':',lw=.8,color='#7a53a1');ax.grid(alpha=.2)
    fig.suptitle(meta['original_id']+' — source-only repetition proposals; no load/error read')
    fig.savefig(output/'source_events.png',dpi=140);fig.savefig(output/'source_events.svg');plt.close(fig)
    if events:
        fig,axes=plt.subplots(len(events),3,figsize=(10,3*len(events)),squeeze=False,subplot_kw=dict(projection='3d'),layout='constrained')
        with np.load(Path(meta['reference_ik'])/'optical_reference_audit.npz')as z:optical=z['observed']
        for row,event in enumerate(events):
            frames=[event.get('first_frame',event['source_search_first_frame']),event['COM_minimum_frame'],event.get('last_frame',event['source_search_last_frame'])]
            for col,frame in enumerate(frames):
                ax=axes[row,col];points=k['joint_child_points'][frame];root=k['origins'][frame,list(k['body_names']).index('pelvis')]
                for body,parent in enumerate(k['body_parents']):
                    if parent>=0:
                        a,b=points[int(parent)],points[body];ax.plot([a[0],b[0]],[a[2],b[2]],[a[1],b[1]],color='#4663d6',lw=2)
                p=optical[frame];ax.scatter(p[:,0],p[:,2],p[:,1],s=3,color='#d98222',alpha=.5)
                span=meta['height_m']*.55;ax.set_xlim(root[0]-span,root[0]+span);ax.set_ylim(root[2]-span,root[2]+span);ax.set_zlim(0,meta['height_m']*1.1);ax.set_box_aspect([1,1,1]);ax.view_init(elev=15,azim=-60)
                ax.set_title(event['id']+' / '+['onset','bottom','upright'][col]+f' / {k["times"][frame]:.3f}s',fontsize=8)
        fig.savefig(output/'endpoint_poses.png',dpi=140);plt.close(fig)
    result=dict(original_id=meta['original_id'],subject=meta['subject'],reference_sha256=sha256(reference),config_sha256=sha256(CONFIG),
                time=stamp(),events=events,diagnostic=diagnostic,source_review_status='pending',
                no_force_or_prediction_read=True,formal_qualification=False,first_peak_impulse_feedback_not_read=True)
    save_json(output/'proposals.json',result)
    return result


def freeze_source_review(proposals, decisions, output):
    """Explicit source-only annotation decisions; never inspect error files."""
    proposals,decisions,output=map(Path,(proposals,decisions,output))
    if output.exists():raise FileExistsError('Preserve source annotation and later feedback history')
    source=json.loads((proposals/'proposals.json').read_text());review=json.loads(decisions.read_text())
    if review.get('source_only_review') is not True or review.get('peak_impulse_feedback_read') is not False:
        raise ValueError('Source-motion review must precede event-error feedback')
    choices=review['records'][source['original_id']];events=[]
    if set(choices)!=set(e['id']for e in source['events']):raise ValueError('Review every proposed repetition, including warnings')
    for event in source['events']:
        decision=choices[event['id']]
        if not decision.get('source_motion_evidence') or not isinstance(decision.get('complete'),bool):raise ValueError('Explicit source-motion completeness and evidence required')
        if decision['complete'] and ('first_frame'not in event or not event['first_frame']<event['COM_minimum_frame']<event['last_frame']):raise ValueError('Complete repetition must be fully bracketed by source motion')
        events.append(dict(event,complete=decision['complete'],source_review_evidence=decision['source_motion_evidence'],
                           proposal_warning_retained=event['reason'],boundary_time_changed=False))
    result=dict(source,events=events,source_review_status='agent_reviewed_source_motion',user_final_visual_signoff='pending',
                source_proposals_sha256=sha256(proposals/'proposals.json'),source_review_decisions_sha256=sha256(decisions),
                source_figure_sha256={name:sha256(proposals/name)for name in ['source_events.png','endpoint_poses.png']},
                frozen_before_first_peak_impulse_feedback=True,full_record_source_qualification=False,time=stamp())
    output.mkdir(parents=True);save_json(output/'events.json',result)
    return result
