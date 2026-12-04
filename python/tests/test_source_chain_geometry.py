import numpy as np
from motiogen.evalkit.alignment.source_chain_geometry import inspect_chain


def definition():
    return {'tree':{'names':['parent','child'],'parents':[-1,0], 'topological_order':[0,1],
        'parent_connector_m':[[0,0,0],[0,-1,0]],'child_connector_m':[[0,0,0],[0,0,0]],
        'joint_names':[None,'joint']}}


def test_constant_length_does_not_imply_correct_orientation_connector_mapping():
    a=np.linspace(-.04,.04,101)
    p=np.zeros((101,2,3));p[:,1,0]=np.sin(a);p[:,1,1]=-np.cos(a)
    r=np.broadcast_to(np.eye(3),(101,2,3,3))
    row=inspect_chain(definition(),p,r,.005)[0]
    assert row['origin_distance_minus_declared']['absolute_quantiles_m'][-1]<3e-16
    assert row['declared_connector_separation']['absolute_quantiles_m'][-1]>.039
    assert row['origin_distance_minus_declared']['above_reporting_threshold_frames']==0


def test_original_length_changes_are_separate_and_keep_every_frame():
    p=np.zeros((6,2,3));p[:,1,1]=-np.array([1.,1.006,1.007,1.,.994,1.])
    r=np.broadcast_to(np.eye(3),(6,2,3,3))
    row=inspect_chain(definition(),p,r,.005)[0];length=row['origin_distance_minus_declared']
    assert length['total_frames']==6
    assert length['above_reporting_threshold_frames']==3
    assert length['above_reporting_threshold_runs_half_open']==[[1,3],[4,5]]
    assert abs(row['within_record_origin_distance_span_m']-.013)<1e-14
