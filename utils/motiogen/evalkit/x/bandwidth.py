"""Declared common operator; no cutoff selection using validation errors."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

from .wrench import WrenchSeries, clock, foot_components
from .common import protocol


def common_bandwidth(series, rule, bw, cop_role='reference'):
    if cop_role not in ('reference','prediction'):raise ValueError('Declare reference/prediction COP availability role')
    series.validate(); clock(series.times)
    for key in ('id', 'cutoff_hz', 'order', 'analysis_rate_hz', 'evidence', 'registered_before_scores'):
        if key not in rule:
            raise ValueError('Incomplete pre-registered bandwidth rule')
    if rule['registered_before_scores'] is not True:
        raise ValueError('Bandwidth must be registered before prediction scoring')
    dt = np.diff(series.times)
    if not np.allclose(dt, np.median(dt), rtol=1e-4, atol=1e-8):
        raise ValueError('Resample using declared source clock before applying a digital filter')
    if not np.isclose(1/np.median(dt),rule['analysis_rate_hz'],rtol=1e-5):
        raise ValueError('Both loads must use the same registered analysis clock/operator')
    sos = butter(rule['order'], rule['cutoff_hz'], fs=1/np.median(dt), output='sos')
    force = np.full_like(series.force, np.nan); moment = np.full_like(series.moment, np.nan)
    fv = series.force_valid.copy(); mv = (series.moment_valid & series.force_valid).copy()
    origin = np.zeros_like(series.reference)
    origin_moment = series.about(origin)
    for target, values, mask in ((force, series.force, fv), (moment, origin_moment, mv)):
        for c in range(len(series.contacts)):
            edges = np.flatnonzero(np.diff(np.r_[False, mask[:, c], False]))
            for start, end in zip(edges[::2], edges[1::2]):
                try:
                    target[start:end, c] = sosfiltfilt(sos, values[start:end, c], axis=0)
                except ValueError as exc:
                    raise ValueError('Run too short for the registered common operator; record a processing failure, do not shrink the scoring mask') from exc
    cop = np.full_like(force, np.nan); free = np.full_like(force, np.nan)
    cv = np.zeros_like(fv); tv = np.zeros_like(fv)
    for c, contact in enumerate(series.contacts):
        if contact['kind'] == 'foot' and 'plane_normal' in contact and 'plane_point_m' in contact:
            minimum=rule['cop_min_normal_force_bw']*bw if cop_role=='reference' else 10*protocol()['engineering_defaults']['conic_solver_tolerance']*bw
            cop[:, c], free[:, c], usable = foot_components(force[:, c], moment[:, c], origin[:, c],
                np.asarray(contact['plane_point_m']), np.asarray(contact['plane_normal']),
                fv[:, c] & mv[:, c], minimum)
            cv[:, c] = usable; tv[:, c] = usable
    return WrenchSeries(series.times.copy(), force, moment, origin, fv, mv, series.contacts,
                        dict(series.metadata, common_bandwidth=rule,cop_availability_role=cop_role,
                             prediction_cop_policy='reference sets loaded scoring mask; prediction needs positive normal force above 10 times normalized solver tolerance, never the reference loading threshold'), cop, free, cv, tv).validate()


def on_analysis_clock(series, times, rule):
    """Band-limited upsampling only; never interpolate across missing runs.

    All selected datasets have integer optical/analog rate ratios. An unhandled
    clock must get an explicit adapter rather than a guessed phase or delay.
    """
    series.validate();times=clock(times)
    delta=np.diff(series.times);native=1/np.median(delta);rate=rule['analysis_rate_hz']
    factor=int(round(rate/native))
    if factor<1 or not np.isclose(factor*native,rate,rtol=1e-5) or not np.allclose(delta,np.median(delta),rtol=1e-4,atol=1e-8):
        raise ValueError('Registered analysis rate must be an integer multiple of native rate; no implicit downsampling')
    if rule['cutoff_hz']>=native/2:raise ValueError('Common bandwidth exceeds a source Nyquist limit')
    if rule.get('resampling_window')!=['kaiser',5.0] or rule.get('resampling_padtype')!='line':
        raise ValueError('Register the fixed resampling kernel and edge policy before scoring')
    phase=(times[0]-series.times[0])*rate
    if not np.isclose(phase,round(phase),atol=1e-4):
        raise ValueError('Unaligned physical clocks require source synchronization evidence, not a residual shift search')
    force=np.full((len(times),len(series.contacts),3),np.nan);moment=np.full_like(force,np.nan)
    fv=np.zeros(force.shape[:2],bool);mv=np.zeros_like(fv)
    origin_moment=series.about(np.zeros_like(series.reference))
    for dest,values,valid,target_valid in ((force,series.force,series.force_valid,fv),
            (moment,origin_moment,series.moment_valid & series.force_valid,mv)):
        for c in range(len(series.contacts)):
            edges=np.flatnonzero(np.diff(np.r_[False,valid[:,c],False]))
            for start,end in zip(edges[::2],edges[1::2]):
                if end-start<2:raise ValueError('Insufficient contiguous measurement for resampling')
                expanded=resample_poly(values[start:end,c],factor,1,axis=0,window=('kaiser',5.0),padtype='line') if factor>1 else values[start:end,c]
                selected=(times>=series.times[start]-1e-9)&(times<=series.times[end-1]+1e-9)
                indices=np.rint((times[selected]-series.times[start])*rate).astype(int)
                dest[selected,c]=expanded[indices];target_valid[selected,c]=True
    return WrenchSeries(times,force,moment,np.zeros_like(force),fv,mv,series.contacts,
        dict(series.metadata,native_rate_hz=native,resampling_rule=rule)).validate()


def common_pair(reference,prediction,rule,bw,times):
    """Identical force/origin-moment operator at one physical clock for both loads."""
    times=clock(times);rate=rule['analysis_rate_hz']
    if not np.allclose(np.diff(times),1/rate,rtol=1e-5,atol=1e-9):raise ValueError('Pre-fixed score clock differs from common operator')
    if times[0]<reference.times[0]-1e-8 or times[-1]>reference.times[-1]+1e-8:
        raise ValueError('Source qualification does not cover the complete pre-fixed score clock')
    if times[0]<prediction.times[0]-1e-8 or times[-1]>prediction.times[-1]+1e-8:
        raise ValueError('Missing prediction interval; do not shrink the reference window')
    r=common_bandwidth(on_analysis_clock(reference,times,rule),rule,bw)
    p=common_bandwidth(on_analysis_clock(prediction,times,rule),rule,bw,cop_role='prediction')
    return r,p
