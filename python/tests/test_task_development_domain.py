import copy
import json
import hashlib
from pathlib import Path
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.task_domain_sources import SelectiveJSON,DevelopmentTrajectoryReader,select_development
from motiogen.evalkit.alignment.core.task_domain import geometric_screen,clip_counts,aggregate_clips


def test_array_partition_checked_before_payload_decode(tmp_path):
    p=tmp_path/'mixed.json'
    # The forbidden payload contains an invalid escape. A full JSON decode or
    # any decode of that row would fail; structural skipping must succeed.
    p.write_text('[ ["visible", "development"], ["DO_NOT_DECODE\\q", "held_out"] ]')
    r=SelectiveJSON(p);rows=list(r.development_arrays((0,len(r.raw)),['prompt','split']))
    assert rows==[dict(prompt='visible',split='development')]
    assert r.audit()['heldout_payload_decodes']==0
    with pytest.raises(PermissionError):r.value(r.blocked_spans[0])
    assert r.audit()['denied_payload_decodes']==1


def test_object_partition_checked_before_seed_prompt_or_path(tmp_path):
    p=tmp_path/'mixed.json';p.write_text('[{"prompt":"DO_NOT_DECODE\\q","source":"unopened","split":"held_out"},{"split":"development","id":"ok"}]')
    r=SelectiveJSON(p);assert list(r.development_objects((0,len(r.raw))))==[dict(split='development',id='ok')]
    assert r.audit()['heldout_payload_decodes']==0
    assert all(kind in ('structure_key','partition') for a,b,kind in r.decode_events if a>=r.blocked_spans[0][0] and b<=r.blocked_spans[0][1])


def test_development_row_cannot_decode_heldout_task_definition(tmp_path):
    payload=b'{"rows":{"header":["method","task","split"],"data":[["x",0,"development"]]},"methods":{"x":{"tasks":[{"id":0,"prompt":"DO_NOT_DECODE\\q","split_position":"held_out"}],"family":"f","conditions":[]}}}'
    tasks=tmp_path/'tasks.json';tasks.write_bytes(payload);registration=tmp_path/'registration.json'
    registration.write_text(json.dumps(dict(files=dict(tasks=dict(sha256=hashlib.sha256(payload).hexdigest())))))
    with pytest.raises(PermissionError,match='payload not decoded'):select_development(tasks,registration)


@pytest.mark.parametrize('change',['split','source','id'])
def test_unregistered_trajectory_rejected_before_filesystem_resolution(change,monkeypatch):
    row=dict(id='one',split='development',source='/not/opened',input_sha256='a'*64)
    reader=DevelopmentTrajectoryReader([row]);row[change]='held_out' if change=='split' else 'forged'
    monkeypatch.setattr(Path,'resolve',lambda *a,**k:pytest.fail('Filesystem reached before scope rejection'))
    with pytest.raises(PermissionError):reader.open(row)
    assert not reader.opened


def fixture_points():
    names=['pelvis','spine3','left_hip','right_hip','left_knee','right_knee','left_ankle','right_ankle']
    P=np.zeros((100,8,3));P[:,0]=[0,0,1];P[:,1]=[0,0,1.5]
    for side,x in [('left',-.1),('right',.1)]:
        P[:,names.index(side+'_hip')]=[x,0,1];P[:,names.index(side+'_knee')]=[x,0,.6]
        P[:,names.index(side+'_ankle')]=[x,0,.2]
        P[0,names.index(side+'_ankle')]=[x,.2,.6+.4*np.cos(np.deg2rad(30))]
    return P,names


def test_known_geometry_world_invariance_and_clip_thresholds():
    P,names=fixture_points();a=geometric_screen(P,names);c=clip_counts(a)
    assert abs(a['knee_deg'][0,0]-150)<1e-10
    assert c['knee_deg']['outside_frames']==1 and c['knee_deg']['fraction_all_frames']==.01
    G=Rotation.from_rotvec([.3,-.1,.8]).as_matrix();b=geometric_screen(P@G.T+[2,-3,4],names)
    for k in a:assert np.max(abs(a[k]-b[k]))<1e-8
    totals=aggregate_clips([dict(status='readable',frames=100,counts=c),dict(status='unavailable',frames=None)])
    assert totals['registered_clips']==2 and totals['readable_clips']==1 and totals['unavailable_clips']==1
    assert totals['knee_deg']['clips_at_least_fraction']=={'0.01':1,'0.05':0,'0.1':0}


def test_missing_geometry_not_zero_or_removed_frame_denominator():
    P,names=fixture_points();P[1:11,names.index('left_knee')]=np.nan
    c=clip_counts(geometric_screen(P,names));assert c['knee_deg']['frames']==100 and c['knee_deg']['unknown_frames']==10
    missing=aggregate_clips([dict(status='unavailable',frames=None)])
    assert missing['frames'] is None and missing['knee_deg']['fraction_all_frames'] is None
