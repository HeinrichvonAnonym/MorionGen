"""Approved Han A/B role semantics; no source disposition or acceptance changes."""
import copy
import numpy as np
from . import native_optical_tracking as native
from .core import selected_anchor_calibration as calibration

FREE_ANCHORS=('LThigh','RThigh','Thorax')
MONITORS=('l_hip_grtr','r_hip_grtr','l_sho_ant','l_sho_post','r_sho_ant','r_sho_post')


def primary_names(cfg,variant):
    if variant not in ('A','B'):
        raise ValueError('Only approved A/B variants')
    names=[n for n in cfg['markers'] if variant=='A' or n not in MONITORS]
    assert len(names)==(95 if variant=='A' else 89)
    for side in ('L','R'):
        assert sum(cfg['markers'][n]['body']==side+'Thigh' for n in names)==(10 if variant=='A' else 9)
        assert sum(cfg['markers'][n]['body']==side+'UpperArm' for n in names)==(6 if variant=='A' else 4)
    return names


def monitoring_sites(sk,cfg,raws,metadata,poses):
    """Estimate only auxiliary local sites after primary parameters are frozen."""
    allnames=list(cfg['markers']);ix=[allnames.index(n) for n in MONITORS]
    p=np.concatenate([r.original_only()[np.array(ids)][:,ix]
                      for r,ids in zip(raws,metadata['calibration_frame_indices'])])
    owners=np.array([cfg['names'].index(cfg['markers'][n]['body']) for n in MONITORS])
    sites,count=calibration.conditional_monitor_sites(sk,owners,p,poses['local_rotations'],
        poses['root_translation_m'],poses['weights'])
    return dict(zip(MONITORS,sites.tolist())),dict(names=list(MONITORS),original_observations=count.tolist(),
        method='weighted conditional local means on unchanged original calibration grid, after primary geometry freeze',
        geometry_or_pose_feedback=False,validation_used=False,repaired_points_used=0)


def initialization(raw,cal,cfg,variant):
    # Keep the original source semantic fallback and causal policy. The primary
    # current-frame surface fit excludes the six auxiliary points in B. They
    # never contribute to its Kabsch objective, calibration residual or IK cost.
    # The legacy fallback/gauge convention (including shoulder construction)
    # and shared initial geometry remain explicit common initialization inputs.
    seed_cfg=copy.deepcopy(cfg)
    if variant=='B':
        for n in MONITORS:
            seed_cfg['markers'][n]['body']='auxiliary_monitor_not_in_surface_fit'
    return native.current_surface_rotations(raw,cal,seed_cfg)
