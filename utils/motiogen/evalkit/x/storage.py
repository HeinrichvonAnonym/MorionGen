"""OpenSim text storage without implicit filtering, resampling or precision loss."""
import io
from pathlib import Path

import numpy as np

from .wrench import clock


def read_text(text):
    lines = text.splitlines()
    end = next(i for i,line in enumerate(lines) if line.strip().lower() == 'endheader')
    header = {}
    for line in lines[:end]:
        if '=' in line:
            key,value = line.split('=',1); header[key.strip()] = value.strip()
    rest = [line for line in lines[end+1:] if line.strip()]
    labels = rest[0].split()
    values = np.loadtxt(io.StringIO('\n'.join(rest[1:])), ndmin=2)
    if labels[0].lower() != 'time' or values.shape[1] != len(labels):
        raise ValueError('Invalid source storage layout')
    clock(values[:,0])
    return values[:,0], labels[1:], values[:,1:], header


def write_motion(path, times, labels, values, in_degrees=False):
    times = clock(times); values = np.asarray(values)
    if values.shape != (len(times), len(labels)) or not np.isfinite(values).all():
        raise ValueError('Invalid motion export')
    header = '\n'.join(['Coordinates', 'version=1', f'nRows={len(times)}', f'nColumns={len(labels)+1}',
                        'inDegrees='+('yes' if in_degrees else 'no'), 'endheader', 'time\t'+'\t'.join(labels)])
    with Path(path).open('w') as handle:
        handle.write(header+'\n')
        np.savetxt(handle, np.column_stack([times,values]), fmt='%.17g', delimiter='\t')
