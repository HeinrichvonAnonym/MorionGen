"""Conservative independent static optical support envelope + full 3D mesh."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from .common import ROOT,save_json,sha256,stamp
from .optical_air import static_geometry,candidates

CONFIG=ROOT/'config/evalkit_x_20261122/optical_no_contact_v2.json'


def render_review(directory, output):
    """Source-only interval endpoint geometry, including the raw foot markers."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .reference_ik import read_point_measurements
    directory,output=Path(directory),Path(output)
    if output.exists():raise FileExistsError('Preserve the source visual review')
    receipt=json.loads((directory/'receipt.json').read_text())
    if sha256(directory/'optical_air.npz')!=receipt['arrays_sha256'] or sha256(receipt['source'])!=receipt['source_sha256']:
        raise ValueError('Source optical candidates changed')
    optical=read_point_measurements(receipt['source']);output.mkdir(parents=True)
    with np.load(directory/'optical_air.npz')as z:arrays={k:z[k]for k in z.files}
    files=[]
    for foot in receipt['feet']:
        side=foot['side'];ids=[i for i,n in enumerate(optical['names'])if n.startswith(side+'_foot_')]
        if len(ids)!=8:raise ValueError('All eight source foot markers required')
        for j,interval in enumerate(foot['candidate_intervals']):
            fig,axes=plt.subplots(3,2,figsize=(10,8),layout='constrained')
            frames=[interval['first_frame'],(interval['first_frame']+interval['last_frame'])//2,interval['last_frame']]
            for row,frame in enumerate(frames):
                world=arrays['local_mesh_'+side]@arrays['rotations_'+side][frame].T+arrays['origins_'+side][frame]
                points=optical['positions'][frame,ids]
                for col,axis in enumerate([0,2]):
                    ax=axes[row,col];v=world[:,[axis,1]];hull=ConvexHull(v);v=v[np.r_[hull.vertices,hull.vertices[0]]]
                    ax.plot(v[:,0],v[:,1],color='#4663d6');ax.scatter(points[:,axis],points[:,1],s=14,color='#d98222')
                    ax.axhline(0,color='#333333');ax.set_aspect('equal');ax.grid(alpha=.2)
                    ax.set_ylim(-.03,max(.25,float(world[:,1].max()+.03)))
                    ax.set_title(f'{side} / {arrays["times"][frame]:.3f}s / '+['X-Y','Z-Y'][col],fontsize=9)
            fig.suptitle('V2 full support envelope / raw optical markers; no force read')
            name=f'foot_{side}_interval_{j:02d}.png';fig.savefig(output/name,dpi=100);plt.close(fig);files.append(name)
    result=dict(time=stamp(),candidate_receipt_sha256=sha256(directory/'receipt.json'),files=files,
                interval_count=len(files),all_interval_endpoints_and_midpoints=True,no_force_COP_or_prediction_read=True)
    save_json(output/'review.json',result);return result


def run(parent,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    parent,output=Path(parent),Path(output)
    if output.exists():raise FileExistsError('Preserve V1 contact conflicts and geometry controls')
    old=json.loads((parent/'receipt.json').read_text());cfg=json.loads(CONFIG.read_text())
    if old.get('no_force_COP_or_prediction_read')is not True or sha256(parent/'optical_air.npz')!=old['arrays_sha256']:
        raise ValueError('Independent raw-optical parent required')
    with np.load(parent/'optical_air.npz')as z:arrays={k:z[k]for k in z.files}
    feet=[];figure,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,layout='constrained')
    for c,side in enumerate(['l','r']):
        mesh,local,names,noise,geometry=static_geometry(old['calibration'],side)
        projection=np.array(geometry['optical_ground_projection_points_local_m'])
        union=np.vstack([mesh,projection]);vertices=union[ConvexHull(union).vertices]
        mask,height,margin,intervals=candidates(arrays['times'],arrays['rotations_'+side],arrays['origins_'+side],vertices,
            arrays['optical_valid_'+side],arrays['cluster_rms_'+side],noise,cfg)
        old_mask=arrays['air_candidate_'+side].copy();old_height=arrays['clearance_'+side].copy()
        if np.any(mask&~old_mask)or np.any(height[np.isfinite(height)]>old_height[np.isfinite(height)]+1e-10):
            raise AssertionError('Independent conservative union cannot introduce new air claims')
        arrays.update({f'air_candidate_{side}':mask,f'clearance_{side}':height,f'local_mesh_{side}':vertices,
                       f'v1_air_candidate_{side}':old_mask,f'v1_clearance_{side}':old_height})
        feet.append(dict(side=side,candidate_optical_samples=int(mask.sum()),candidate_intervals=intervals,geometry=geometry,
                         original_mesh_vertices=len(mesh),conservative_union_vertices=len(vertices),no_force_COP_or_prediction_read=True))
        ax=axes[c];ax.plot(arrays['times'],old_height*100,label='V1 generic mesh',alpha=.5);ax.plot(arrays['times'],height*100,label='V2 static optical support + full mesh');ax.plot(arrays['times'],margin*100,label='Unchanged source-only margin')
        ax.axhline(0,color='#333333',lw=.7);ax.fill_between(arrays['times'],0,1,where=mask,transform=ax.get_xaxis_transform(),alpha=.12,color='#168064');ax.set_ylabel(side+' clearance (cm)');ax.grid(alpha=.2);ax.legend(fontsize=7)
    axes[1].set_xlabel('Physical source acquisition time (s)');figure.suptitle('Independent conservative foot-volume control — no force, COP or X error read')
    output.mkdir(parents=True);figure.savefig(output/'clearance.png',dpi=140);figure.savefig(output/'clearance.svg');plt.close(figure)
    np.savez_compressed(output/'optical_air.npz',**arrays)
    result=dict(old,status='V2_source_only_candidates_pending_review',time=stamp(),config_sha256=sha256(CONFIG),parent_receipt_sha256=sha256(parent/'receipt.json'),
                arrays_sha256=sha256(output/'optical_air.npz'),feet=feet,geometry_rule='static optical ground-projected support envelope union full3D mesh',
                V1_quarantine_retained=True,V2_air_is_subset_of_V1=True,known_no_contact_labels_created=False,
                individual_sole_error_bound_verified=False,no_force_COP_or_prediction_read=True)
    # V1 image paths show a different volume and must never stand in for V2.
    result.pop('candidate_pose_files',None);result.pop('candidate_display_frames',None)
    save_json(output/'receipt.json',result);return result
