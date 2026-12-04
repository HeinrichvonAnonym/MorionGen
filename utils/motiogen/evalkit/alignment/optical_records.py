"""Load one immutable optical recording for all of its observation clusters."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .artifacts import verify_asset


def source_id(source):
    if source.get('recording_id'):return source['recording_id']
    if source.get('path'):return source['path']
    return source['archive']['path']+'#'+source['member']


@dataclass(frozen=True)
class OpticalRecord:
    recording_id:str
    names:tuple
    points:np.ndarray
    times:np.ndarray
    source_times:np.ndarray

    def cluster(self,names):
        missing=sorted(set(names)-set(self.names))
        if missing:raise ValueError('Missing named source markers: '+','.join(missing))
        return {'points':self.points[:,[self.names.index(n) for n in names]],'recording_id':self.recording_id}


def load_record(row):
    verify_asset(row['decoded'])
    with np.load(row['decoded']['path'],allow_pickle=False) as z:
        points=z['points'];names=tuple(z['names'].tolist());valid=z['valid'];times=z['times'];source_times=z['source_times']
    if (points.shape!=(row['frames'],len(names),3) or valid.shape!=points.shape[:2]
            or times.shape!=(row['frames'],) or source_times.shape!=times.shape
            or len(set(names))!=len(names) or list(names)!=row['marker_names']):
        raise ValueError('Frozen source fields and decoded observation shape differ')
    finite=np.isfinite(points)
    if (np.isinf(points).any() or np.any(finite.any(-1)!=finite.all(-1))
            or not np.array_equal(valid,finite.all(-1))):
        raise ValueError('Frozen explicit observation mask changed')
    if (not np.isfinite(times).all() or not np.isfinite(source_times).all()
            or not np.all(np.diff(times)>0) or not np.all(np.diff(source_times)>0)):
        raise ValueError('Frozen source clocks are invalid')
    for array in (points,times,source_times):array.flags.writeable=False
    return OpticalRecord(source_id(row['source']),names,points,times,source_times)
