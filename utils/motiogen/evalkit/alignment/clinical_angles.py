"""Calibrate fixed clinical angle polarity, without a convention candidate pool.

Clinical flexion/abduction signs need not equal positive right-handed Cardan
angles. Only the two registered actions determine the per-joint signs. No
rotation offsets, amplitudes, body geometry or action-specific corrections fit.
"""
from __future__ import annotations
import numpy as np


def infer_polarity(recordings, field):
    """Use analytic intrinsic Cardan sine terms and interval-bounded correlation.

    For R=Rz(z)Rx(x)Ry(y), signs of the canonical (x,y,z) sines are
    signs of (R21,-R20,-R01), provided the middle angle is in [-pi/2,pi/2].
    For R=Rx(x)Rz(z)Ry(y), use (R21,R02,-R01). This avoids differentiating
    Euler angles at gimbal lock. Vanishing terms cannot establish polarity.
    """
    if len(recordings) != 2 or field not in ('jointAngle', 'jointAngleXZY'):
        raise ValueError('Exactly two registered actions and a known source field required')
    correlations = []; errors = []
    for relative, angles, rotation_radius in recordings:
        r, a, b = np.asarray(relative), np.asarray(angles), np.asarray(rotation_radius)
        if r.shape != a.shape[:-1]+(3, 3) or b.shape != a.shape[:-1] or not len(r):
            raise ValueError('Complete original matched calibration frames required')
        if not all(np.isfinite(v).all() for v in (r,a,b)) or np.any(b < 0):
            raise ValueError('Invalid source values or independent precision bounds')
        middle = 0 if field == 'jointAngle' else 2
        if np.any(abs(a[..., middle]) > 90.+1e-6):
            raise ValueError('Source uses a different middle-angle branch')
        proxy = np.stack((r[...,2,1], -r[...,2,0] if middle == 0 else r[...,0,2], -r[...,0,1]), -1)
        source_sine = np.sin(np.deg2rad(a)); scalar_radius = np.deg2rad(1e-6)
        # |delta R_ij| <= rotation geodesic radius and sine is 1-Lipschitz.
        uncertainty = (abs(proxy)*scalar_radius + abs(source_sine)*b[...,None]
                       +b[...,None]*scalar_radius)
        u = np.finfo(float).eps/2
        gamma = (len(r)+32)*u/(1-(len(r)+32)*u)
        correlations.append(np.mean(proxy*source_sine, axis=0))
        errors.append(np.mean(uncertainty, axis=0)+gamma)
    correlation = (correlations[0]+correlations[1])/2
    error = np.nextafter((errors[0]+errors[1])/2+8*np.finfo(float).eps, np.inf)
    if np.any(abs(correlation) <= error):
        missing=np.argwhere(abs(correlation)<=error).tolist()
        raise ValueError('Unidentifiable clinical polarity from registered actions: '+str(missing))
    polarity=np.where(correlation>0,1,-1)
    return polarity, {'method':'signed analytic Cardan sine correlation, equal action weights',
        'correlation':correlation.tolist(),'input_derived_error_bound':error.tolist(),
        'identification_margin':(abs(correlation)-error).tolist(),
        'parameter_origin':'calibrated_from_two_registered_actions',
        'anatomical_sign_meaning_independently_proven':False,
        'validation_used':False,'rotations_or_offsets_fitted':False}
