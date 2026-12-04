"""Post-freeze BVH pelvis chart diagnostic; fits no parameters."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from ..artifacts import asset,write_new,verify_asset
from ..core._io import read
from .access import OUT,install_guard,require_actor
from .sandbox import install_write_sandbox


def main(run):
    install_write_sandbox(OUT);guard=install_guard(run/'logs'/('python_pose_diagnostic_'+str(time.time_ns())+'.jsonl'))
    actor='bvh/AirplaneRiveting/S01';folder=run/require_actor(actor)
    registration=read(asset(run/'registration.json'));row=next(r for r in registration['actors'] if r['actor_id']==actor)
    result=read(asset(folder/'validation_000/result.json'))
    mapping=read(read(asset(folder/'target/freeze.json'))['mapping'])
    old_mapping=read(read(row['old_freeze'])['mapping'])
    meta=next(read(asset(p)) for p in (folder/'source').glob('record_*.json') if read(asset(p))['motion_id']==result['motion_id'])
    verify_asset(meta['arrays'])
    with np.load(meta['arrays']['path'],allow_pickle=False) as z:S=z['frames'][:,0,:3,:3];valid=z['rotation_valid'][:,0];t=z['time']
    targets={}
    for k in ('old_K','new_K'):
        ref=result[k]['arrays'];verify_asset(ref)
        with np.load(ref['path'],allow_pickle=False) as z:targets[k]=z['target_transforms'][:,0,:3,:3]
    Co=np.asarray(old_mapping['segments']['Pelvis']['local_frame'])[:3,:3]
    Cn=np.asarray(mapping['segments']['Pelvis']['local_frame'])[:3,:3]
    angle=lambda M:Rotation.from_matrix(M).as_euler('ZXY',degrees=True)[:,1]
    series=dict(source_chart=angle(S),old_body=angle(targets['old_K']@Co.T),new_body=angle(targets['new_K']@Cn.T),
        source_implied_old=angle(S@Co.T),source_implied_new=angle(S@Cn.T),new_in_old_readout=angle(targets['new_K']@Co.T))
    median=lambda v:float(np.median(v[valid]))
    med={k:median(v) for k,v in series.items()}
    actual=med['new_body']-med['old_body'];expected=med['source_implied_new']-med['source_implied_old']
    residual=series['new_body']-series['old_body']-(series['source_implied_new']-series['source_implied_old'])
    data=folder/'pelvis_coordinate_diagnostic.npz'
    with data.open('xb') as h:np.savez_compressed(h,time=t,valid=valid,**series,unexplained_delta=residual)
    os.environ['MPLCONFIGDIR']=str(run/'tmp/matplotlib');os.environ['XDG_CACHE_HOME']=str(run/'tmp/cache')
    os.environ['FONTCONFIG_FILE']=str(next((run/'tmp').glob('fonts_*.conf')));os.environ['FONTCONFIG_PATH']=str(run/'tmp')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
    for key,label in [('old_body','old fitted body'),('new_body','new fitted body'),('source_chart','source Pelvis chart')]:
        axes[0].plot(t,np.where(valid,series[key],np.nan),label=f'{label}: median {med[key]:.2f} deg',lw=1)
    for key,label in [('source_implied_old','source through old frozen readout'),('source_implied_new','source through new frozen readout')]:
        axes[1].plot(t,np.where(valid,series[key],np.nan),label=f'{label}: median {med[key]:.2f} deg',lw=1)
    axes[2].plot(t,np.where(valid,residual,np.nan),label='actual framewise delta minus source-implied delta',lw=1)
    for ax in axes:ax.set_ylabel('ZXY pelvis_list (deg)');ax.grid(alpha=.25);ax.legend(fontsize=8);ax.axhline(0,color='gray',lw=.6)
    axes[-1].set_xlabel('source time (s)')
    fig.suptitle('BVH S01 / PLNS01P01R04 | frozen calibration matrices only; no validation fitting')
    fig.tight_layout();png=folder/'pelvis_coordinate_diagnostic.png'
    if png.exists():raise FileExistsError(png)
    fig.savefig(png,dpi=150);plt.close(fig)
    ref=write_new(folder/'pelvis_coordinate_diagnostic.json',dict(actor_id=actor,motion_id=result['motion_id'],
        median_deg=med,actual_median_delta_deg=actual,source_implied_median_delta_deg=expected,
        unexplained_median_delta_deg=actual-expected,unexplained_framewise_RMS_deg=float(np.sqrt(np.mean(residual[valid]**2))),
        old_Pelvis_rotation=Co.tolist(),new_Pelvis_rotation=Cn.tolist(),arrays=asset(data),figure=asset(png),
        inputs=[meta['arrays'],result['old_K']['arrays'],result['new_K']['arrays'],row['old_freeze'],asset(folder/'target/freeze.json')],
        parameters_fitted=0,independent_anatomical_truth=False))
    if guard['denied']:raise PermissionError('unexpected_pose_diagnostic_denial')
    print(ref['path'],med,'unexplained_delta',actual-expected,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
    if not run.is_relative_to(OUT):raise PermissionError('task_output_only')
    main(run)
