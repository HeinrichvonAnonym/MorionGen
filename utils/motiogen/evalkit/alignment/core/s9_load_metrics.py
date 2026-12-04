"""X5 load semantics and prospective scoring; no source discovery or fitting."""
import csv
import io
import re
from datetime import datetime
import numpy as np

LBF_N = 4.4482216152605
INLB_NM = LBF_N * .0254
GC_SUBJECTS = {'1':'JW','3':'SC','4':'JW','5':'PS','6':'DM'}


def require_gc(competition, trial, roster):
    competition = str(competition)
    if competition not in GC_SUBJECTS or trial not in roster.get(competition, ()):
        raise PermissionError('GC_outside_certified_layout1_before_IO')
    return GC_SUBJECTS[competition]


def numeric_csv(payload):
    rows=list(csv.reader(payload.decode('utf-8-sig').splitlines()))
    rows=[[s.strip() for s in row] for row in rows if any(s.strip() for s in row)]
    for row in rows:
        while row and not row[-1]:row.pop()
    names=rows[0]
    if not names or 'time' not in names[0].lower():raise ValueError('explicit_time_column_required')
    values=np.array([[float(v) if v else np.nan for v in row] for row in rows[1:]],float)
    if values.ndim!=2 or values.shape[1]!=len(names):raise ValueError('channel_width')
    if not np.isfinite(values[:,0]).all() or np.any(np.diff(values[:,0])<=0):raise ValueError('source_clock')
    return names,values


def knee_channels(names, values, *, representation, units):
    """Units must come from a bound publisher README, never signal magnitude.

    eKnee four cells measure axial force only; missing shear is NOT zero.
    eTibia +Fz is inferior/compression, +Fy anterior, +Fx left-lateral/right-medial.
    No implant-to-bone mounting rotation is guessed from anatomical labels.
    """
    if units not in ('lbf','N','BW'):raise ValueError('unqualified_force_unit')
    if units=='BW':raise ValueError('BW_requires_independent_bodyweight_conversion')
    scale=LBF_N if units=='lbf' else 1.
    if representation=='four_axial_cells':
        labels=['Sensor'+str(i) for i in range(1,5)] if 'Sensor1' in names else ['PM','AM','AL','PL']
        cols=[names.index(k) for k in labels];f=values[:,cols]*scale
        return dict(time=values[:,0],axial=f.sum(1),norm=None,force=None,medial=f[:,:2].sum(1),lateral=f[:,2:].sum(1),axial_axis='tibial_tray_compression_only')
    if representation!='etibia_six_axis':raise ValueError('unqualified_implant_representation')
    f=values[:,[names.index(k) for k in ('Fx','Fy','Fz')]]*scale
    moment=values[:,[names.index(k) for k in ('Tx','Ty','Tz')]]*(INLB_NM if units=='lbf' else 1.)
    return dict(time=values[:,0],axial=f[:,2],norm=np.linalg.norm(f,axis=1),force=f,moment=moment,medial=None,lateral=None,axial_axis='implant_local_positive_z_inferior')


def support_reasons(trial, *, grf_present, has_complete_foot_assignment=False, seat_off_verified=False):
    s=trial.lower();reasons=[]
    if not grf_present:reasons.append('missing_GRF')
    if any(k in s for k in ('wpgait','pole','crutch','rail')):reasons.append('unmeasured_nonfoot_support')
    if 'loadleg' in s or 'unloadleg' in s:reasons.append('seated_or_added_load_unmeasured')
    if any(k in s for k in ('chairrise','sit','staticelbow')) and not seat_off_verified:reasons.append('seat_or_upper_support_not_observed')
    if not has_complete_foot_assignment:reasons.append('foot_plate_assignment_pending')
    return reasons


def orthoload_identity(trial_id):
    patient,day,*rest=trial_id.lower().split('_')
    if patient not in ('wp1','wp2','wp3','wp4','wp5') or not rest:raise PermissionError('non_VBR_identity')
    return patient,datetime.strptime(day,'%d%m%y').date().isoformat()


def relaxed_baseline(labels, comments):
    """Explicit relaxed standing AND no documented breathing/bracing/support task."""
    if not any(s.split('|')[0].strip().lower() in ('standing relaxed','standing relaxed unsupported') for s in labels):
        return False,'no_explicit_relaxed_standing'
    s=' '.join(comments).lower()
    for token in ('breathing deeply','stomach pulled in','supported by a bench','moving head','looking up'):
        if token in s:return False,'documented_nonquiet_task:'+token
    return True,None


def same_day_baseline(record, baselines):
    candidates=[r for r in baselines if r['patient']==record['patient'] and r['day']==record['day'] and r['baseline_qualified']]
    if not candidates:raise ValueError('same_patient_same_day_relaxed_standing_missing')
    return sorted(candidates,key=lambda r:r['trial_id'])


def joint_reaction(names, values, joint, body):
    prefix=joint+'_on_'+body+'_in_'+body+'_'
    keys=[prefix+k for k in ('fx','fy','fz')]
    if any(names.count(k)!=1 for k in keys):raise ValueError('JointReaction_joint_body_frame_mismatch')
    force=np.asarray(values)[:,[names.index(k) for k in keys]]
    if not np.isfinite(force).all():raise ValueError('JointReaction_nonfinite')
    return dict(force=force,norm=np.linalg.norm(force,axis=1),compression=-force[:,1],frame=body)


def paired_metrics(predicted, measured, bw):
    a=np.asarray(predicted,float);b=np.asarray(measured,float)
    if a.shape!=b.shape or a.ndim!=1 or not len(a) or not np.isfinite([a,b]).all() or not bw>0:raise ValueError('identical_finite_support_required')
    peak_error=abs(float(a.max()-b.max()))
    r=float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None
    return dict(n=len(a),rmse_bw=float(np.sqrt(np.mean((a-b)**2))/bw),peak_error_bw=peak_error/bw,peak_relative_error=peak_error/abs(float(b.max())) if b.max()!=0 else None,pearson_r=r)


def wording(metrics, bounds, *, eligible, coverage_complete):
    if not eligible or not coverage_complete:return '仅为 evalkit 测得量'
    if any(metrics.get(k) is None or not np.isfinite(metrics[k]) for k in ('rmse_bw','peak_error_bw','peak_relative_error','pearson_r','reserve_rms_nm','reserve_peak_nm','SO_failure_fraction')):return '仅为 evalkit 测得量'
    tests=[metrics.get('rmse_bw',np.inf)<=bounds['window_rmse_bw_max'],metrics.get('peak_error_bw',np.inf)<=bounds['peak_absolute_error_bw_max'],metrics.get('peak_relative_error',np.inf)<=bounds['peak_relative_error_max'],(metrics.get('pearson_r') or -np.inf)>=bounds['pearson_r_min'],metrics.get('reserve_rms_nm',np.inf)<=bounds['reserve_rms_nm_max'],metrics.get('reserve_peak_nm',np.inf)<=bounds['reserve_peak_nm_max'],metrics.get('SO_failure_fraction',np.inf)<=bounds['SO_failure_fraction_max']]
    return '与体内实测一致' if all(tests) else '仅为 evalkit 测得量'


def so_failed_times(text):
    return np.unique([float(x) for x in re.findall(r'could not find a solution at time\s*=\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)',text)])


def emg_envelope(time,signal):
    """No phase fitting; a declared uniform clock and 450 Hz Nyquist are required."""
    from scipy.signal import butter,sosfiltfilt,detrend
    time=np.asarray(time);signal=np.asarray(signal);dt=np.median(np.diff(time))
    # Publisher text rounds clocks; allow the known decimal quantization only.
    if dt<=0 or not np.allclose(np.diff(time),dt,rtol=.01,atol=2e-6):raise ValueError('EMG_nonuniform_clock')
    fs=1/np.mean(np.diff(time))
    if fs<=900 or len(time)<40 or not np.isfinite(signal).all():raise ValueError('EMG_bandwidth_or_context_unqualified')
    band=sosfiltfilt(butter(4,[20,450],btype='bandpass',fs=fs,output='sos'),detrend(signal,axis=0),axis=0)
    return sosfiltfilt(butter(4,6,fs=fs,output='sos'),abs(band),axis=0)


def timing_description(time,activation,envelope):
    if len(time)<3 or not np.isfinite([activation,envelope]).all():raise ValueError('EMG_finite_common_support')
    r=float(np.corrcoef(activation,envelope)[0,1]) if np.std(activation)>1e-12 and np.std(envelope)>1e-12 else None
    delay=float(time[np.argmax(activation)]-time[np.argmax(envelope)])
    return dict(n=len(time),pearson_r=r,peak_difference_s=delay,peak_phase_fraction=delay/(time[-1]-time[0]),interpretation='censored-window timing only; no amplitude or electromechanical-lag fit')
