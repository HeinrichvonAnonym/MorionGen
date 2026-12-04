"""Clock-preserving native GRF antialias transport and common context masks."""
from math import gcd, ceil
import numpy as np
from scipy.signal import resample_poly
from .s8_core2a_math import runs


def native_wrench_to_grid(time, values, bounds, target, native_rate):
    """Filter the known constant-owner interval before any optical sampling.

    The source clock is retained. The 2 us tolerance only checks publisher
    decimal timestamp quantization against the documented 1000/1200 Hz clock.
    The Kaiser(5) polyphase FIR matches the existing X4 transport convention.
    Reflection uses this interval only. Ten target cells identify FIR context.
    """
    time=np.asarray(time,float);values=np.asarray(values,float);target=np.asarray(target,float)
    if native_rate not in (1000,1200) or values.shape[0]!=len(time):
        raise ValueError('unregistered_native_force_clock')
    if len(time)<2 or not np.isfinite(time).all() or np.max(abs(time-(time[0]+np.arange(len(time))/native_rate)))>2e-6:
        raise ValueError('native_clock_quantization_mismatch')
    start,end=map(float,bounds)
    if not time[0]-1e-9<=start<=end<=time[-1]+1e-9:
        raise ValueError('native_interval_outside_observed_clock')
    lo=int(np.searchsorted(time,start,side='left'));hi=int(np.searchsorted(time,end,side='right'))
    if hi-lo<2 or not np.isfinite(values[lo:hi]).all():
        raise ValueError('unknown_native_force_interval_or_short_context')
    ids=np.flatnonzero((target>=start-1e-9)&(target<=end+1e-9))
    out=np.full((len(target),)+values.shape[1:],np.nan);edge=np.zeros(len(target),bool)
    factor=gcd(native_rate,250);up=250//factor;down=native_rate//factor
    # Explicit reflection also provides interpolation brackets at fractional
    # phase endpoints. No adjacent unknown interval supplies a sample.
    pad=ceil(10*native_rate/250)+2
    extended=np.pad(values[lo:hi],((pad,pad),)+((0,0),)*(values.ndim-1),mode='reflect')
    filtered=resample_poly(extended,up,down,axis=0,window=('kaiser',5.),padtype='reflect')
    clock=time[lo]-pad/native_rate+np.arange(len(filtered))/250
    flat=filtered.reshape(len(filtered),-1);dest=out.reshape(len(target),-1)
    for k in range(flat.shape[1]):dest[ids,k]=np.interp(target[ids],clock,flat[:,k])
    edge[ids]=(target[ids]<time[lo]+10/250)|(target[ids]>time[hi-1]-10/250)
    return out,edge,dict(native_rate=native_rate,target_rate=250,up=up,down=down,
        native_samples=hi-lo,reflection_samples=pad,source_first_s=float(time[lo]),
        source_last_s=float(time[hi-1]),target_samples=len(ids),clock_shift_fitted=False)


def comparison_context(support, antialias_edge):
    """Common conservative context: 10 FIR + 15 LP + 2 SO samples at 125 Hz."""
    valid=np.asarray(support,bool).copy()&~np.asarray(antialias_edge,bool)
    margin=10+15+4
    for lo,hi in runs(support):
        valid[lo:min(hi,lo+margin)]=False
        valid[max(lo,hi-margin):hi]=False
    return valid
