"""Strict native Han Type-4 decoder; no zeroing, assignment, filter or fitting.

C3D TYPE/CAL_MATRIX/CHANNEL/CORNERS conventions and the documented ezc3d
ForcePlatforms implementation define the plate frame and electrical-origin
correction. Only existing NumPy and the independently tested point reader run.
"""
from pathlib import Path
import struct
import numpy as np
from .c3d_points import IntelFloatPoints
from .core.s8_core1_math import shift_moment

BASIS = np.array([[1.,0,0],[0,0,1],[0,-1,0]])


def numeric(p):
    if p.kind not in (1,2,4):
        raise ValueError('numeric_parameter_required')
    return np.frombuffer(p.payload, dtype={1:'i1',2:'<i2',4:'<f4'}[p.kind]).reshape(p.dimensions or (), order='F').astype(float)


def calibrate_analog(raw, offset, scale, gen_scale, channel, matrices):
    analog = (raw - offset) * scale * gen_scale
    if channel.min() < 0 or channel.max() >= raw.shape[1] or len(np.unique(channel)) != channel.size:
        raise ValueError('invalid_force_channel_map')
    return analog, np.einsum('pij,tpj->tpi', matrices, analog[:, channel])


def plate_frame(corners):
    x = corners[0]-corners[1]; y = corners[0]-corners[3]
    x = x/np.linalg.norm(x); z = np.cross(x, y); z = z/np.linalg.norm(z)
    R = np.column_stack((x, np.cross(z, x), z))
    if not np.isfinite(R).all() or not np.allclose(R.T@R, np.eye(3), atol=1e-12):
        raise ValueError('invalid_plate_frame')
    return R


def decode(path):
    raw = Path(path).read_bytes()
    points = IntelFloatPoints(raw); p = points.parameters
    npf = int(p['FORCE_PLATFORM:USED'].number(unsigned=True))
    used = int(p['ANALOG:USED'].number(unsigned=True))
    if npf == 0 or used == 0:
        raise ValueError('no_force_platform_data')
    if npf != 5 or not np.all(numeric(p['FORCE_PLATFORM:TYPE']) == 4):
        raise ValueError('unregistered_platform_layout')
    rate = float(p['ANALOG:RATE'].number()); ratio = int(round(rate/points.rate))
    if (points.rate, rate, ratio) != (250., 2000., 8):
        raise ValueError('unregistered_clock_rates')
    count = len(points.names); start = int(p['POINT:DATA_START'].number(unsigned=True))
    stride = count*4 + used*ratio
    words = np.frombuffer(raw, '<f4', count=points.frames*stride, offset=(start-1)*512).reshape(points.frames,stride)
    raw_analog = words[:, count*4:].reshape(-1, used).astype(float)
    channel = numeric(p['FORCE_PLATFORM:CHANNEL']).T.astype(int)-1
    cal = numeric(p['FORCE_PLATFORM:CAL_MATRIX']).transpose(2,0,1)
    if channel.shape != (5,6) or cal.shape != (5,6,6) or not np.isfinite(cal).all():
        raise ValueError('invalid_calibration_dimensions')
    if any(u != 'V' for u in np.asarray(p['ANALOG:UNITS'].strings())[channel.ravel()]):
        raise ValueError('Type4_requires_declared_volts')
    analog, local = calibrate_analog(raw_analog, numeric(p['ANALOG:OFFSET']),
        numeric(p['ANALOG:SCALE']), float(p['ANALOG:GEN_SCALE'].number()), channel, cal)
    units = p['POINT:UNITS'].strings()
    if units != ['mm']:
        raise ValueError('Han_mm_contract')
    if 'FORCE_PLATFORM:UNITS' in p and p['FORCE_PLATFORM:UNITS'].strings() != ['N']:
        raise ValueError('Han_force_units')
    corners = numeric(p['FORCE_PLATFORM:CORNERS']).transpose(2,1,0)*.001
    origins = numeric(p['FORCE_PLATFORM:ORIGIN']).T*.001
    if np.any(origins[:,2] > 0):
        raise ValueError('unregistered_positive_origin_convention')
    frames = np.stack([plate_frame(c) for c in corners])
    center = corners.mean(axis=1) @ BASIS.T
    force_local = local[...,:3]
    # C3D electrical origin is a moment-reference convention, not a COP.
    moment_local = local[...,3:]*.001 + np.cross(force_local, origins)
    R = BASIS[None] @ frames
    force = np.einsum('pij,tpj->tpi', R, force_local)
    moment_center = np.einsum('pij,tpj->tpi', R, moment_local)
    moment_origin = shift_moment(force, moment_center, center, np.zeros(3))
    cop_local = np.full_like(force_local, np.nan)
    good = np.isfinite(local).all(-1) & (np.abs(force_local[...,2]) > 1e-12)
    cop_local[good,0] = -moment_local[good,1]/force_local[good,2]
    cop_local[good,1] = moment_local[good,0]/force_local[good,2]
    cop_local[good,2] = 0.
    cop = np.einsum('pij,tpj->tpi', R, cop_local) + center
    free = shift_moment(force, moment_origin, np.zeros(3), cop)
    optical = points.points @ BASIS.T
    optical[~points.valid] = np.nan
    return dict(time=points.times, native_time=points.times[0]+np.arange(len(force))/rate,
        points=optical, names=np.array([n.removeprefix('QTMMod_') for n in points.names]),
        raw_analog=raw_analog, analog_V=analog, force_N=force, moment_origin_Nm=moment_origin,
        moment_center_Nm=moment_center, cop_m=cop, free_moment_Nm=free,
        corners_m=corners@BASIS.T, centers_m=center, electrical_origin_local_m=origins,
        plate_rotation=R, channel_indices=channel, calibration_matrix=cal,
        analog_offset=numeric(p['ANALOG:OFFSET']), analog_scale=numeric(p['ANALOG:SCALE']),
        analog_labels=np.array(p['ANALOG:LABELS'].strings()), basis=BASIS)
