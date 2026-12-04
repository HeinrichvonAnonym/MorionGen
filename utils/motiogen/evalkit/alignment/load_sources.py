"""Source load-channel semantics; an implant-frame declaration is not a pose."""
from __future__ import annotations
import re
import numpy as np


def akf_channels(payload):
    text=payload.decode('latin-1');lines=text.splitlines()
    start=next((i for i,line in enumerate(lines) if line.split()[:2]==['Time','Fx']),None)
    if start is None:raise ValueError('Original load channel header missing')
    names=lines[start].split();units=lines[start+1].split()
    if names!=['Time','Fx','Fy','Fz','F','Mx','My','Mz','Marker']:
        raise ValueError('Unexpected AKF observations; no inferred kinematic channels')
    if len(units)!=len(names):raise ValueError('Load unit declarations differ')
    count=re.search(r'Number of Data Sets\s*=\s*(\d+)',text)
    if count is None:raise ValueError('Missing original sample count')
    values=np.array([[float(v) for v in line.split()] for line in lines[start+2:] if line.strip()],float)
    if values.shape!=(int(count[1]),len(names)) or not np.isfinite(values).all():
        raise ValueError('Original load sample extent/values differ')
    if not np.all(np.diff(values[:,0])>0):raise ValueError('Original load clock is not strictly increasing')
    return {'names':names,'units':units,'values':values,
        'marker_meaning':'scalar flag, not spatial marker coordinates',
        'pose_fields':[], 'implant_axes_are_pose':False}
