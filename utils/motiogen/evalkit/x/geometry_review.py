"""Fixed-time source geometry review; no error-based frame or region selection."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from .common import save_json,sha256
from .wrench import WrenchSeries,foot_components


def planarization_bound(local_height_span,rotations):
    """Hull displacement bound for flatten-before-rotation versus full 3D projection.

    It bounds only approximation of the provided mesh, not the actual foot or
    COP error. A local-Y displacement projects horizontally with gain
    sqrt(R_XY²+R_ZY²); convexification cannot increase the resulting bound.
    """
    rotations=np.asarray(rotations,float)
    if local_height_span<0 or rotations.shape[-2:]!=(3,3):raise ValueError('Nonnegative mesh span and rigid rotations required')
    return local_height_span*np.linalg.norm(rotations[...,[0,2],1],axis=-1)


def run(pilot,reference,optical_geometry,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pilot,reference,optical_geometry,output=map(Path,(pilot,reference,optical_geometry,output))
    if output.exists():raise FileExistsError('Preserve geometry review versions')
    meta=json.loads(reference.with_suffix('.json').read_text());reg=json.loads((pilot/'registration.json').read_text());geom=json.loads(optical_geometry.with_suffix('.json').read_text())
    if reg['reference_sha256']!=sha256(reference)or geom['reference_sha256']!=sha256(reference)or geom['arrays_sha256']!=sha256(optical_geometry):raise ValueError('Geometry review inputs differ')
    gold=WrenchSeries.load(pilot/'measured_foot_wrenches.npz')
    with np.load(pilot/'given_contacts.npz')as d:times=d['times'];mesh=[d['vertices_'+str(i)]for i in range(2)]
    with np.load(optical_geometry)as d:
        optical_mesh=[d['vertices_'+s]for s in ['l','r']]
        bounds=[planarization_bound(np.ptp(geom['feet'][c]['local_mesh_Y_range_m']),d['optical_rotations_'+s])for c,s in enumerate(['l','r'])]
    with np.load(Path(meta['reference_ik'])/'optical_reference_audit.npz')as d:names=d['names'].tolist();observed=d['observed']
    cop,_,valid=foot_components(gold.force,gold.moment,gold.reference,np.array([0.,0.,0.]),np.array([0.,1.,0.]),gold.force_valid&gold.moment_valid,.05*meta['bw_N'])
    indices=np.unique(np.linspace(0,len(times)-1,3).astype(int));fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
    for c,side in enumerate(['l','r']):
        ids=[i for i,n in enumerate(names)if n.startswith(side+'_foot_')]
        for panel,i in enumerate(indices):
            ax=axes[c,panel];frame=reg['window']['first_frame']+int(i);points=observed[frame,ids][:,[0,2]]
            variants=[(mesh[c][i][:,[0,2]],'#4663d6','IK-attached mesh'),(optical_mesh[c][frame][:,[0,2]],'#9a56ac','Optical rigid mesh'),(points,'#333333','Raw 8-marker hull')]
            all_points=[]
            for vertices,color,label in variants:
                hull=ConvexHull(vertices);polygon=vertices[np.r_[hull.vertices,hull.vertices[0]]];ax.plot(polygon[:,0],polygon[:,1],color=color,label=label,lw=1.5);all_points.append(vertices)
            ax.scatter(points[:,0],points[:,1],s=12,color='#333333')
            native=int(round((times[i]-gold.times[0])/np.median(np.diff(gold.times))))
            if not np.isclose(gold.times[native],times[i],atol=1e-8):raise ValueError('No display time-shift search permitted')
            if valid[native,c]:
                point=cop[native,c,[0,2]];ax.scatter(*point,s=90,marker='*',color='#168064',label='Measured native COP');all_points.append(point[None])
            full=np.concatenate(all_points);lo=full.min(axis=0)-.025;hi=full.max(axis=0)+.025;ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');ax.grid(alpha=.2)
            ax.set_xlabel('World X / m');ax.set_ylabel('World Z / m');ax.set_title(f'{side}, {times[i]:.3f} s; native Fy={gold.force[native,c,1]:.1f} N\nFlat-proxy geometric bound: {100*bounds[c][frame]:.2f} cm',fontsize=9)
    axes[0,0].legend(fontsize=7,loc='best');fig.suptitle('Same-source footprint proxies; first / middle / last timing-window frames, not error-selected',fontsize=11)
    output.mkdir(parents=True);fig.savefig(output/'geometry_controls.png',dpi=150);fig.savefig(output/'geometry_controls.svg');plt.close(fig)
    receipt=dict(role='source_geometry_visual_diagnostic_not_acceptance',reference_sha256=sha256(reference),pilot_registration_sha256=sha256(pilot/'registration.json'),
        optical_geometry_sha256=sha256(optical_geometry),source_window_frames=indices.tolist(),source_original_frames=(indices+reg['window']['first_frame']).tolist(),
        times_s=times[indices].tolist(),selection='first, midpoint and last source-window samples, independent of force/COP/prediction error',
        true_pressure_boundary_measured=False,regions_not_changed_by_measured_COP=True,visual_signoff='pending')
    receipt['planarization_displacement_bound']=[dict(side=side,maximum_m=float(np.nanmax(bounds[c])),
        fixed_display_frame_bounds_m=bounds[c][indices+reg['window']['first_frame']].tolist())for c,side in enumerate(['l','r'])]
    receipt['planarization_bound_interpretation']='Hull displacement upper bound relative to the unflattened provided 3D mesh projected after rotation: height_span * sqrt(R_XY²+R_ZY²). Not true-sole accuracy, not a COP error bound; no geometry or estimator changed.'
    save_json(output/'review.json',receipt);return receipt
