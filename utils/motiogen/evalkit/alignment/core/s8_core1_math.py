"""Pure wrench, segment, matched-bandwidth and spectral operations for X3."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

G = 9.80665


def shift_moment(force, moment, old_point, new_point):
    return np.asarray(moment) + np.cross(np.asarray(old_point) - new_point, force)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(mask, bool), False]))
    return list(zip(edges[::2], edges[1::2]))


def describe(x):
    x = np.asarray(x, float).ravel()
    finite = np.isfinite(x)
    v = x[finite]
    return dict(n=int(len(x)), finite=int(len(v)), missing=int((~finite).sum()),
                mean=float(v.mean()) if len(v) else None,
                rms=float(np.sqrt(np.mean(v * v))) if len(v) else None,
                median=float(np.median(v)) if len(v) else None,
                p95=float(np.percentile(v, 95)) if len(v) else None,
                max=float(v.max()) if len(v) else None)


def antialias_native(wrench, valid, ratio=8):
    """No filtering across invalid native cells; discard FIR context edges."""
    if len(wrench) != ratio * len(valid):
        raise ValueError('analog_optical_extent')
    result = np.full((len(valid),) + wrench.shape[1:], np.nan)
    usable = np.zeros(len(valid), bool)
    for lo, hi in runs(valid):
        if hi - lo <= 20:
            continue
        v = resample_poly(wrench[lo*ratio:hi*ratio], 1, ratio, axis=0,
                          window=('kaiser', 5.0), padtype='reflect')
        result[lo:hi] = v
        usable[lo+10:hi-10] = True  # default FIR half-support = 10 optical cells
    return result, usable


def matched(q, wrench, valid, cutoff=None, fs=250.):
    """Identical operator on q and world-origin wrench; no COP division."""
    qout = np.full_like(q, np.nan, dtype=float)
    xout = np.full_like(wrench, np.nan, dtype=float)
    support = np.zeros(len(q), bool)
    for lo, hi in runs(valid):
        if hi - lo <= 34:
            continue
        if cutoff is None:
            qout[lo:hi], xout[lo:hi] = q[lo:hi], wrench[lo:hi]
        else:
            sos = butter(4, cutoff, fs=fs, output='sos')
            qout[lo:hi] = sosfiltfilt(sos, q[lo:hi], axis=0, padtype='odd', padlen=15)
            xout[lo:hi] = sosfiltfilt(sos, wrench[lo:hi], axis=0, padtype='odd', padlen=15)
        support[lo+17:hi-17] = True  # common 15-pad + two derivative edge rows
    return qout, xout, support


def derivatives(q, times, valid):
    qd, qdd = np.full_like(q, np.nan), np.full_like(q, np.nan)
    for lo, hi in runs(valid):
        if hi-lo < 3:
            continue
        qd[lo:hi] = np.gradient(q[lo:hi], times[lo:hi], axis=0)
        qdd[lo:hi] = np.gradient(qd[lo:hi], times[lo:hi], axis=0)
    return qd, qdd


def band_energy(values, valid, fs=250.):
    """Parseval with DC retained, no concatenation/window/detrend/zero padding."""
    energy = np.zeros(3); dc = total = 0.; n = 0; short = 0
    for lo, hi in runs(valid):
        v = values[lo:hi]
        N = len(v)
        if not N:
            continue
        spec = np.fft.rfft(v, axis=0)
        power = (spec.real**2 + spec.imag**2).sum(axis=1) / N
        power[1: -1 if N % 2 == 0 else None] *= 2
        hz = np.fft.rfftfreq(N, 1 / fs)
        for k, m in enumerate((hz <= 6, (hz > 6) & (hz <= 10), hz > 10)):
            energy[k] += power[m].sum()
        total += np.sum(v*v); dc += N*np.sum(v.mean(axis=0)**2); n += N
        short += int(fs/N > 4)
    if not np.isclose(energy.sum(), total, rtol=1e-10, atol=1e-12):
        raise ValueError('Parseval_identity')
    return dict(frames=n, sum_squares=total, band_sum_squares=energy.tolist(),
                fractions=(energy/total).tolist() if total else [None]*3,
                dc_sum_squares=dc, fluctuation_sum_squares=max(0., total-dc),
                coarse_resolution_segments=short, frequency_hz=[6, 10, fs/2])


def closure_statistics(force, torque, valid, mass, height):
    v = force[valid]/(mass*G); m = torque[valid]/(mass*G*height)
    return dict(force_norm_bw=describe(np.linalg.norm(v, axis=1)),
                torque_norm_bwh=describe(np.linalg.norm(m, axis=1)),
                force_components_bw=[describe(v[:,i]) for i in range(3)],
                vertical_dc_bw=float(v[:,1].mean()) if len(v) else None,
                spectrum=band_energy(force/(mass*G), valid))
