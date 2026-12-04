"""X4.1 operators: immutable q, segmented wrench filtering and metrics."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, savgol_filter
from .s8_core1_math import G, runs, describe, band_energy


def differentiate(q, times, valid):
    """Registered five-point physical-time polynomial; no coordinate smoothing."""
    q = np.asarray(q, float)
    d = np.full_like(q, np.nan); dd = d.copy(); edge = np.zeros(len(q), bool)
    for lo, hi in runs(valid):
        if hi-lo < 5:
            continue
        t = times[lo:hi]; dt = np.diff(t)
        if not np.allclose(dt, dt[0], atol=1e-9, rtol=1e-8):
            for i in range(lo, hi):
                start = min(max(i-2,lo),hi-5); ix = np.arange(start,start+5)
                A = np.vander(times[ix]-times[i],5,increasing=True)
                coef = np.linalg.solve(A,q[ix]); d[i]=coef[1]; dd[i]=2*coef[2]
        else:
            d[lo:hi] = savgol_filter(q[lo:hi],5,4,deriv=1,delta=dt[0],axis=0,mode='interp')
            dd[lo:hi] = savgol_filter(q[lo:hi],5,4,deriv=2,delta=dt[0],axis=0,mode='interp')
        edge[lo:lo+2]=True; edge[hi-2:hi]=True
    return d, dd, edge


def antialias(native, valid, ratio=8):
    """Reflect only the observed segment. Retain and identify reflected edges."""
    out = np.full((len(valid),)+native.shape[1:],np.nan)
    edge = np.zeros(len(valid),bool)
    for lo,hi in runs(valid):
        out[lo:hi] = resample_poly(native[lo*ratio:hi*ratio],1,ratio,axis=0,
                                 window=('kaiser',5.),padtype='reflect')
        edge[lo:min(hi,lo+10)]=True; edge[max(lo,hi-10):hi]=True
    return out, edge


def lowpass(values, valid, cutoff=10., fs=250.):
    out = np.full_like(values,np.nan,dtype=float); edge=np.zeros(len(valid),bool)
    for lo,hi in runs(valid):
        if cutoff is None or hi-lo<3:
            out[lo:hi]=values[lo:hi]
        else:
            pad=min(15,hi-lo-1)
            out[lo:hi]=sosfiltfilt(butter(4,cutoff,fs=fs,output='sos'),
                values[lo:hi],axis=0,padtype='odd',padlen=pad)
            edge[lo:min(hi,lo+pad)]=True;edge[max(lo,hi-pad):hi]=True
    return out,edge


def interpolate_segments(t, values, valid, target):
    out=np.full((len(target),)+values.shape[1:],np.nan)
    flat=values.reshape(len(values),-1); dest=out.reshape(len(target),-1)
    for lo,hi in runs(valid):
        if hi-lo<2:continue
        ids=np.flatnonzero((target>=t[lo]-1e-9)&(target<=t[hi-1]+1e-9))
        for k in range(flat.shape[1]):dest[ids,k]=np.interp(target[ids],t[lo:hi],flat[lo:hi,k])
    return out


def wrench_components(w, normal_floor=1e-10):
    """World-origin, Y-up wrench -> ground COP and free moment (no ratio filter)."""
    f=w[...,:3];m=w[...,3:];n=f[...,1]
    cop=np.full_like(f,np.nan);good=np.isfinite(w).all(-1)&(n>normal_floor)
    cop[...,0][good]=m[...,2][good]/n[good]
    cop[...,1][good]=0.;cop[...,2][good]=-m[...,0][good]/n[good]
    return f,cop,m-np.cross(cop,f)


def residual_metrics(required, external, valid, mass, height):
    diff=required-external.sum(1); f=diff[valid,:3]/(mass*G); m=diff[valid,3:]/(mass*G*height)
    return dict(frames=int(valid.sum()),force=describe(np.linalg.norm(f,axis=1)),
        moment=describe(np.linalg.norm(m,axis=1)),vertical_dc=float(f[:,1].mean()) if len(f) else None,
        spectrum=band_energy(diff[:,:3]/(mass*G),valid))


def auc(negative,positive):
    from scipy.stats import rankdata
    a=np.asarray(negative);b=np.asarray(positive)
    if not len(a) or not len(b):return None
    r=rankdata(np.r_[a,b],method='average')
    return float((r[len(a):].sum()-len(b)*(len(b)+1)/2)/(len(a)*len(b)))
