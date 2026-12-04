"""Source-only geometric excursion review; no model, pose fit or IK residual.

Gross pair contradictions localize one marker only when two other observed
markers agree with each other. Temporal return/loss context separates transient
excursions from an entire recording's changed layout. Ambiguities stay explicit.
"""
import numpy as np
from .optical_quality import repair_positions

GEOMETRY_EPISODE=np.uint8(8)


def ranges(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)-1)


def calibrate_source_geometry(recordings,names,groups,config):
    if len(recordings)!=2 or len({r['id'] for r in recordings})!=2:raise ValueError('Two original calibration actions required')
    pairs=[]
    floor=64*np.finfo(float).eps*max(1.,max(np.nanmax(abs(r['points'])) for r in recordings))
    for body,markers in groups.items():
        for a,left in enumerate(markers):
            for right in markers[a+1:]:
                per=[]
                for record in recordings:
                    p,t=record['points'],record['times'];d=np.linalg.norm(p[:,names.index(left)]-p[:,names.index(right)],axis=1)
                    values=d[np.isfinite(d)];rate=abs(np.diff(d)/np.diff(t));rate=rate[np.isfinite(rate)]
                    if len(values)<3 or len(rate)<3:break
                    med=float(np.median(values));mad=float(1.4826*np.median(abs(values-med)))
                    speed=float(np.median(rate));speedmad=float(1.4826*np.median(abs(rate-speed)))
                    per.append({'n':len(values),'median_m':med,'robust_sigma_m':mad,'rate_median_m_s':speed,
                        'rate_robust_sigma_m_s':speedmad,'minimum_dt_s':float(np.min(np.diff(t)))})
                if len(per)!=2:
                    pairs.append({'body':body,'markers':[left,right],'qualified':False,'reason':'insufficient calibration pair observations'});continue
                med=float(np.mean([r['median_m'] for r in per]))
                # Include action-to-action calibration spread, robust dispersion
                # and a deliberately broad relative-change guard. This is a
                # detector setting, not sensor accuracy or an A pass threshold.
                dispersion=max(abs(r['median_m']-med)+config['mad_multiplier']*r['robust_sigma_m'] for r in per)
                bound=max(config['relative_change_guard']*med,dispersion,floor)
                rate=max(np.mean([r['rate_median_m_s']+config['mad_multiplier']*r['rate_robust_sigma_m_s'] for r in per]),floor/min(r['minimum_dt_s'] for r in per))
                pairs.append({'body':body,'markers':[left,right],'qualified':True,'median_m':med,
                    'absolute_deviation_bound_m':float(bound),'rate_bound_m_s':float(rate),'calibration_actions':per})
    return {'schema':'source-geometry-excursion-detector-v1','names':list(names),'groups':groups,'pairs':pairs,
        'config':config,'calibration_records':[r['id'] for r in recordings],
        'uses_IK':False,'uses_OSIM_geometry':False,'anatomical_accuracy_claim':False,
        'scope':'Developed source-quality decision, not independently certified error bound or A criterion'}


def source_geometry_mask(raw,times,names,old_reasons,detector):
    if list(names)!=detector['names'] or raw.shape[:2]!=old_reasons.shape:raise ValueError('Source identities differ')
    if not np.all(np.diff(times)>0):raise ValueError('Original strictly increasing clock required')
    p=raw.copy();p[old_reasons!=0]=np.nan;n=len(p);m=len(names)
    finite=np.isfinite(p).all(-1);qualified=[r for r in detector['pairs'] if r['qualified']]
    bad={};normal={};rapid={}
    for row in qualified:
        a,b=[names.index(k) for k in row['markers']];key=tuple(sorted((a,b)))
        d=np.linalg.norm(p[:,a]-p[:,b],axis=1);valid=np.isfinite(d)
        bad[key]=valid&(abs(d-row['median_m'])>row['absolute_deviation_bound_m'])
        normal[key]=valid&~bad[key]
        delta=abs(np.diff(d)/np.diff(times));r=np.isfinite(delta)&(delta>row['rate_bound_m_s'])
        rapid[key]=np.r_[False,r]|np.r_[r,False]
    localized=np.zeros((n,m),bool);ambiguous=np.zeros((n,m),bool);gross=np.zeros((n,m),bool);speed=np.zeros((n,m),bool)
    incident_normal=np.zeros((n,m),bool)
    for body,markers in detector['groups'].items():
        js=[names.index(k) for k in markers];witness=np.zeros((n,len(js)),int)
        for c,a in enumerate(js):
            peers=[b for b in js if b!=a]
            for j,b in enumerate(peers):
                key=tuple(sorted((a,b)))
                if key not in bad:continue
                gross[:,a]|=bad[key];speed[:,a]|=rapid[key];incident_normal[:,a]|=normal[key]
                for d in peers[j+1:]:
                    ad,bd=tuple(sorted((a,d))),tuple(sorted((b,d)))
                    if ad in bad and bd in normal:witness[:,c]+=bad[key]&bad[ad]&normal[bd]
        maximum=witness.max(1) if len(js) else np.zeros(n)
        winners=(witness==maximum[:,None])&(maximum[:,None]>0)
        unique=winners.sum(1)==1
        localized[:,js]=winners&unique[:,None]
        ambiguous[:,js]=winners&~unique[:,None]
    added=np.zeros((n,m),bool);long_protected=np.zeros((n,m),bool);episodes=[]
    context=detector['config']['context_s'];cap=detector['config']['maximum_repair_endpoint_interval_s']
    for j,name in enumerate(names):
        for first,last in ranges(localized[:,j]):
            left=int(np.searchsorted(times,times[first]-context));right=int(np.searchsorted(times,times[last]+context,side='right'))
            normal_point=finite[:,j]&~gross[:,j]&incident_normal[:,j]
            before=np.flatnonzero(normal_point[left:first])+left;after=np.flatnonzero(normal_point[last+1:right])+last+1
            loss_before=first>0 and old_reasons[first-1,j]!=0
            loss_after=last+1<n and old_reasons[last+1,j]!=0
            # A one-sided observed excursion abutting raw loss is reviewable;
            # an unsupported whole-motion layout change is not auto-deleted.
            context_ok=(len(before)>0 and len(after)>0) or (len(before)>0 and loss_after) or (len(after)>0 and loss_before)
            temporal=bool(speed[max(0,first-1):min(n,last+2),j].any())
            accepted=bool(context_ok and temporal)
            endpoints=[max(0,first-1),min(n-1,last+1)];span=float(times[endpoints[1]]-times[endpoints[0]])
            if accepted:
                added[first:last+1,j]=True
                if span>cap:long_protected[first:last+1,j]=True
            episodes.append({'marker':name,'frames_zero_based':[int(first),int(last)],'observations':int(last-first+1),
                'endpoint_span_s':span,'accepted':accepted,'pair_rate_witness':temporal,
                'normal_before_frame':int(before[-1]) if len(before) else None,'normal_after_frame':int(after[0]) if len(after) else None,
                'raw_loss_before':bool(loss_before),'raw_loss_after':bool(loss_after),'long_repair_protected':bool(accepted and span>cap)})
    reasons=old_reasons.copy();reasons[added]|=GEOMETRY_EPISODE
    repair=repair_positions(raw,times,reasons,maximum_endpoint_interval_s=cap)
    # Preserve long-episode protection even if a later policy can split a gap.
    repair['points'][long_protected]=np.nan;repair['imputed'][long_protected]=False
    repair['unresolved']=~repair['observed']&~repair['imputed']
    repair['spans']=[s for s in repair['spans'] if not long_protected[s['endpoints'][0]+1:s['endpoints'][1],s['marker_index']].any()]
    if np.any(added&(old_reasons!=0)):raise AssertionError('New decision overwrote old missingness')
    np.testing.assert_array_equal(repair['points'][reasons==0],raw[reasons==0])
    return {'reasons':reasons,'added':added,'localized_candidates':localized,'ambiguous':ambiguous,
        'gross_pair_incidence':gross,'long_protected':long_protected,'episodes':episodes,'repair':repair}
