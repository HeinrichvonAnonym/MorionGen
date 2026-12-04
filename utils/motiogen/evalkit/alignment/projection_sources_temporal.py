"""Arrival-order views of the two frozen native-A caches.

NPZ storage is decoded by the existing authorized adapter. The solver receives
only copies of the current frame, never this cursor or the full storage array.
Whole-motion views are released for offline audits only after the last arrival.
"""
import numpy as np
from .projection_sources_v2 import FrozenPilotSourceV2


class ArrivalCursor:
    def __init__(self,record,v1):
        self._record=record;self._v1=v1;self.index=0;self.count=len(record['time'])
        self.motion_id=record['motion_id'];self.role=record['role'];self.arrivals=[]

    def current(self,index):
        if index!=self.index or index>=self.count:raise PermissionError('future_or_repeated_frame_access')
        row={key:self._record[key][index:index+1].copy() for key in ('time','frames','position_valid','rotation_valid')}
        self.arrivals.append(index);self.index+=1
        return row

    def completed(self):
        if self.index!=self.count:raise PermissionError('whole_motion_before_last_arrival')
        return self._record,self._v1


class FrozenCausalSource(FrozenPilotSourceV2):
    def cursor(self,motion):return ArrivalCursor(*self.load(motion))


def current_batch(cursors,index):
    active=[cursor for cursor in cursors if index<cursor.count]
    rows=[cursor.current(index) for cursor in active]
    return active,{key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
