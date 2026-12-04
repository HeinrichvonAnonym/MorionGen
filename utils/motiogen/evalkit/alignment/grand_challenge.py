"""Original knee-challenge text trajectories and explicit source identities.

No resampling, gap filling, zero-to-missing heuristic or fitted K reference.
"""
from __future__ import annotations
import csv
import io
import re
import numpy as np
from .optical_sources import trc_points


def marker_key(name, actor_code):
    """Only the publisher's actor prefix, dots and case are spelling aliases."""
    prefix, sep, label = name.partition(':')
    # The publisher includes a separate synchronization bar in fluoroscopy
    # trials. Preserve that observed object; never assign it to the actor.
    if re.fullmatch(r'synch_bar[1-4]', name, re.I):
        return 'auxiliary/'+name.casefold()
    if sep and prefix.casefold() == 'synch_bar' and re.fullmatch(r'synch_bar[1-4]', label, re.I):
        return 'auxiliary/'+label.casefold()
    if re.fullmatch(r'(DistCable[1-4]|ProxCable1)',name,re.I):
        return 'auxiliary/cable/'+name.casefold()
    if sep and prefix.casefold()=='cable' and re.fullmatch(r'(DistCable[1-4]|ProxCable1)',label,re.I):
        return 'auxiliary/cable/'+label.casefold()
    if sep:
        if prefix.casefold() != actor_code.casefold():
            raise ValueError('Marker belongs to a different declared actor')
        name = label
    if not re.fullmatch(r'[A-Za-z0-9.]+', name):
        raise ValueError('Unregistered marker spelling: '+name)
    return name.replace('.', '').casefold()


def _check_oracle(data, oracle):
    if data.shape != oracle.shape or not np.array_equal(np.isnan(data), np.isnan(oracle)):
        raise ValueError('Independent text decoder dimensions/missing mask differ')
    finite = np.isfinite(data)
    if np.isinf(data).any() or not np.array_equal(data[finite], oracle[finite]):
        raise ValueError('Independent text numeric values differ')


def trajectory_csv(payload, *, units):
    """Strict XYZ triplets plus original time and optional frame identity."""
    if units != 'mm':
        raise ValueError('Publisher trajectory units must be explicitly bound')
    text = payload.decode('utf-8-sig')
    rows = list(csv.reader(io.StringIO(text, newline=None)))
    header = rows[0]
    while header and not header[-1].strip():
        header.pop()
    offset = 2 if header[:2] == ['Frame', 'time(sec)'] else 1
    if offset == 1 and header[:1] != ['time(sec)']:
        raise ValueError('Unregistered original trajectory clock fields')
    if (len(header)-offset) % 3 or len(header) <= offset:
        raise ValueError('Incomplete trajectory XYZ fields')
    names = []
    for i in range(offset, len(header), 3):
        name = header[i][:-1]
        if header[i:i+3] != [name+axis for axis in 'XYZ']:
            raise ValueError('Trajectory XYZ axes/name order changed')
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError('Duplicate original point names')
    numbers = []; extras = []; extra_width = None
    for row in rows[1:]:
        if not any(value.strip() for value in row):
            continue
        if len(row) < len(header):
            raise ValueError('Original CSV field count changed')
        tail = row[len(header):]
        while tail and not tail[-1].strip():tail.pop()
        if extra_width is None:extra_width=len(tail)
        if len(tail)!=extra_width:raise ValueError('Unlabelled source column count changes across frames')
        extras.append([float(v) if v.strip() else np.nan for v in tail])
        numbers.append([float(v) if v.strip() else np.nan for v in row[:len(header)]])
    data = np.asarray(numbers, float)
    extra = np.asarray(extras, float)
    oracle = np.genfromtxt(io.StringIO(text, newline=None), delimiter=',', skip_header=1,
                          usecols=range(len(header)+(extra_width or 0)), ndmin=2)
    _check_oracle(np.concatenate([data,extra],axis=1), oracle)
    times = data[:, offset-1]
    if not len(times) or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
        raise ValueError('Original CSV time is not strictly increasing')
    frames = data[:, 0] if offset == 2 else np.full(len(data), np.nan)
    values = data[:, offset:].reshape(len(data), len(names), 3)
    return {'source_values': values, 'points': values*.001, 'names': names,
            'times': times, 'frames': frames, 'units': units,
            'unlabelled_source_values':extra,
            'valid': np.isfinite(values).all(-1), 'independent_decoder_exact': True}


def trajectory_trc(payload):
    decoded = trc_points(payload, compact_label_row=True)
    text = payload.decode('utf-8-sig')
    width = 2+3*len(decoded['names'])
    oracle = np.genfromtxt(io.StringIO(text, newline=None), delimiter='\t', skip_header=5,
                          usecols=range(width), ndmin=2)
    _check_oracle(decoded['source_values'], oracle[:, 2:].reshape(decoded['source_values'].shape))
    if not np.array_equal(decoded['times'], oracle[:, 1]) or not np.array_equal(decoded['frames'], oracle[:, 0]):
        raise ValueError('Independent TRC clock/frame identities differ')
    decoded['independent_decoder_exact'] = True
    return decoded


def source_trial(member):
    stem = member.rsplit('/', 1)[-1].rsplit('.', 1)[0].casefold()
    return re.sub(r'(_new|_trajectories)$', '', stem)


def calibration_sources(rows, actions):
    """Choose trial identities by names before observing coordinates.

    Source representations of a calibration trial never become validation.
    Identical bytes at a different path are recorded as aliases by the caller.
    """
    chosen = []
    for action in actions:
        matches = [r for r in rows if re.fullmatch(r'[a-z]+_'+action+r'_?\d+', r['trial'])]
        if not matches:
            raise ValueError('Registered calibration action absent: '+action)
        selected = sorted(matches, key=lambda r: (r['trial'], r['preprocessing'] != 'raw', r['format'] != 'trc', r['source']['path']))[0]
        chosen.append(selected)
    if len({r['trial'] for r in chosen}) != len(actions):
        raise ValueError('Calibration source trials overlap')
    return chosen
