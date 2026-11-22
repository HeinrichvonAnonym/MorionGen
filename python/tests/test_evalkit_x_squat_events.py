"""Movement-defined complete repetitions exclude long standing and retain censoring."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.squat_events import propose


def motion(rate=250):
    t=np.arange(0,16+1/rate,1/rate);q=np.zeros((len(t),2));h=np.full(len(t),.95)
    for first,last in [(2.,4.),(6.,8.),(10.,12.)]:
        chosen=(t>=first)&(t<=last);a=np.sin(np.pi*(t[chosen]-first)/(last-first))**2
        q[chosen]=np.deg2rad(120*a)[:,None];h[chosen]-=.4*a
    return t,h,q


def test_three_complete_repetitions_exclude_pre_post_and_between_long_standing():
    t,h,q=motion();events,diagnostic=propose(t,h,q,1.7)
    assert len(events)==3 and all(e['complete_proposal']for e in events)
    for e,first,last in zip(events,[2.,6.,10.],[4.,8.,12.]):
        assert abs(e['time_start_s']-first)<.15 and abs(e['time_end_s']-last)<.15
    assert diagnostic['no_force_read'] and diagnostic['reference_not_modified']


def test_time_origin_height_translation_and_source_rate_do_not_choose_event_duration():
    t,h,q=motion();a,_=propose(t,h,q,1.7);b,_=propose(t+41,h+3,q,1.7)
    for left,right in zip(a,b):
        assert left['first_frame']==right['first_frame'] and left['last_frame']==right['last_frame']
    t,h,q=motion(125);c,_=propose(t,h,q,1.7)
    for left,right in zip(a,c):
        assert abs(left['time_start_s']-right['time_start_s'])<=.012
        assert abs(left['time_end_s']-right['time_end_s'])<=.012


def test_partial_source_repetition_is_not_relabeled_complete_and_static_has_no_events():
    t,h,q=motion();chosen=(t>=2.6)&(t<=5.)
    events,_=propose(t[chosen],h[chosen],q[chosen],1.7)
    assert len(events)==1 and not events[0]['complete_proposal']
    events,_=propose(t,np.full_like(t,.9),np.zeros((len(t),2)),1.7)
    assert events==[]
