import json
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.optical_full_roster import masked_original,distribution
from motiogen.evalkit.alignment.optical_pipeline import read

ROOT=Path(__file__).resolve().parents[2]


def test_validated_2274_source_mask_keeps_exact_denominator():
    cfg=json.loads((ROOT/'config/evalkit_osim_alignment_v1/andy_optical_pig_v3.json').read_text())
    index=json.loads((ROOT/'develop_logs/test_runs/20261127_andy_pig_engineering/step2_source_mask_v1/index.json').read_text())
    old_count=new_count=frames=0
    for row in index['records']:
        if row['role']=='calibration':continue
        mask=read(row['result']);source={'result':mask['source'],'mask_result':row['result']}
        old,new,t,_=masked_original(source,cfg)
        good=np.isfinite(new).all(-1)
        assert np.array_equal(old[good],new[good])
        assert np.all(np.isfinite(old).any((1,2)))
        old_count+=int(np.isfinite(old).all(-1).sum());new_count+=int(good.sum());frames+=len(t)
    assert (frames,old_count,new_count)==(171630,6815578,6813865)


def test_statistics_include_failed_tail_and_p90():
    d=distribution([0.,1.,2.,100.,np.nan])
    assert d['n']==4 and d['max']==100 and d['p90']==np.percentile([0.,1.,2.,100.],90)
    assert d['rms']>50 and distribution([np.nan])['n']==0


def test_empty_frames_stay_unsolved_and_never_seed_history():
    from motiogen.evalkit.alignment.articulated import FixedSkeleton
    from motiogen.evalkit.alignment.fixed_tree_ik_review import ReviewedFixedTreeIK
    from motiogen.evalkit.alignment.optical_full_roster import causal_seed,solve_with_missing
    sk=FixedSkeleton(('Root','Child'),(-1,0),np.array([[0,0,0],[0,1,0.]]),('ZXY','ZXY'))
    ik=ReviewedFixedTreeIK(sk,np.array([0,0,1]),np.array([[1,0,0],[0,0,1],[1,0,0.]]))
    frames=np.broadcast_to(np.eye(3),(10,2,3,3)).copy();q=frames.copy();r=np.zeros((10,3));p=ik.evaluate(q,r)
    p[3:6]=np.nan;frames[3:6]=np.nan;t=np.arange(10)*.01
    init,root,src=causal_seed(ik,frames,p,t,.1)
    assert (src[3:6]==-1).all()
    cfg=json.loads((ROOT/'config/evalkit_osim_alignment_v1/andy_optical_pig_v3.json').read_text())
    cfg.update(history_max_age_s=.1,causal_block_frames=8,logging_error_m=.03);cfg['ik']['max_iterations']=120
    value=solve_with_missing(ik,p,init,root,t,cfg,lambda n:json.dumps({'frames_done':int(n)}))
    assert (value[3][3:6]==-1).all() and (value[4][3:6]==0).all()
    assert (value[3][[0,1,2,6,7,8,9]]>0).all()
    assert (value[5]['history_source'][3:6]==-1).all()
    assert value[5]['history_source'][6]==-1


def test_calibration_seed_uses_available_actions_without_inventing_points():
    from motiogen.evalkit.alignment.optical_calibration_seed import available_seed_geometry
    from motiogen.evalkit.alignment.pig_tracking import seed_geometry
    import pytest
    cfg={'names':['Root','Child'],'parents':[-1,0],'intrinsic_orders':['ZXY','ZXY'],
        'markers':{'A':{'body':'Root'},'B':{'body':'Child'}}}
    frames=np.broadcast_to(np.eye(3),(3,2,3,3)).copy()
    anchors=np.tile([[0.,0,0],[0,1.,0]],(3,1,1));points=anchors+.1
    records=[(points,frames,anchors),(points,frames,anchors)]
    old=seed_geometry(records,cfg);new=available_seed_geometry(records,cfg)
    assert np.array_equal(old[0].offsets_m,new[0].offsets_m) and np.array_equal(old[2],new[2])
    broken=points.copy();broken[:,1]=np.nan
    result=available_seed_geometry([(broken,frames,anchors),records[1]],cfg)
    assert result[3]['single_action_seeded_markers']==['B']
    assert np.array_equal(result[2],old[2]) and result[3]['imputed_points']==0
    with pytest.raises(ValueError):available_seed_geometry([(broken,frames,anchors)]*2,cfg)
