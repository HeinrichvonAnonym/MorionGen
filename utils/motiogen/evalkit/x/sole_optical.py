"""Track the same static mesh envelope with raw foot optics, independently of IK."""
import json
from pathlib import Path
import numpy as np

from .common import ROOT,save_json,sha256
from .temporal_optics import rigid_rotations

CONFIG=ROOT/'config/evalkit_x_20261122/sole_geometry_optical.json'


def build(reference,base_regions,output):
    import opensim as osim
    osim.Logger.removeFileSink()
    reference,base_regions,output=map(Path,(reference,base_regions,output))
    if output.exists():raise FileExistsError('Preserve geometry attribution variants')
    meta=json.loads(reference.with_suffix('.json').read_text());base=json.loads(base_regions.with_suffix('.json').read_text());cfg=json.loads(CONFIG.read_text())
    if meta['dataset']!='han'or meta['arrays_sha256']!=sha256(reference)or base['reference_sha256']!=sha256(reference)or base['arrays_sha256']!=sha256(base_regions):raise ValueError('Bound fixed Han reference and original envelope required')
    ik=Path(meta['reference_ik']);source=json.loads((ik/'reference.json').read_text());calibration=Path(source['calibration'])
    if source['model_sha256']!=sha256(calibration/'calibrated_model.osim'):raise ValueError('Static mechanical model changed')
    with np.load(ik/'optical_reference_audit.npz')as d:times=d['times'];names=d['names'].tolist();observed=d['observed']
    with np.load(base_regions)as d:
        if not np.array_equal(times,d['times']):raise ValueError('Original source clocks differ')
        original={k:d[k]for k in d.files}
    model=osim.Model(str(calibration/'calibrated_model.osim'));state=model.initSystem();coords=model.getCoordinateSet()
    with np.load(calibration/'static_calibration.npz')as d:
        for name,value in zip(d['coordinate_names'],d['coordinates_rad_m']):coords.get(str(name)).setValue(state,float(value),False)
        static_names=d['names'].tolist();average=d['average']
    model.realizePosition(state);arrays=dict(times=times);details=[]
    for side in ['l','r']:
        ids=[i for i,n in enumerate(names)if n.startswith(side+'_foot_')]
        if len(ids)!=8:raise ValueError('Preserve all eight source foot markers')
        body=model.getBodySet().get('calcn_'+side);tr=body.getTransformInGround(state)
        r0=np.array([[tr.R().get(i,j)for j in range(3)]for i in range(3)]);p0=np.array([tr.p()[i]for i in range(3)])
        local=(average[[static_names.index(names[i])for i in ids]]-p0)@r0
        points=observed[:,ids];rotations,valid,error=rigid_rotations(local,points,cfg['cluster_second_singular_relative_minimum'])
        origin=np.full((len(times),3),np.nan)
        for frame in np.flatnonzero(valid):
            mask=np.isfinite(points[frame]).all(axis=1)
            origin[frame]=points[frame,mask].mean(axis=0)-rotations[frame]@local[mask].mean(axis=0)
        envelope=original['local_vertices_'+side]
        vertices=np.einsum('tij,vj->tvi',rotations,envelope)+origin[:,None]
        vertices[valid,:,1]=0.
        arrays.update({f'vertices_{side}':vertices,f'local_vertices_{side}':envelope,
            f'optical_rotations_{side}':rotations,f'optical_origins_{side}':origin,
            f'optical_valid_{side}':valid,f'cluster_rms_m_{side}':error,
            f'marker_names_{side}':np.array([names[i]for i in ids]),f'static_marker_locations_{side}':local})
        delta=np.linalg.norm(vertices[valid]-original['vertices_'+side][valid],axis=2)
        details.append(dict(side=side,valid_frames=int(valid.sum()),invalid_frames=int((~valid).sum()),
            optical_cluster_rms_m=float(np.sqrt(np.nanmean(error**2))),
            model_attached_vs_optical_vertex_displacement_rms_m=float(np.sqrt(np.mean(delta**2))),
            model_attached_vs_optical_maximum_vertex_displacement_m=float(delta.max()),
            same_static_envelope_vertex_count=len(envelope),no_COP_or_force_read=True))
    output.mkdir(parents=True);np.savez_compressed(output/'sole_regions.npz',**arrays)
    receipt=dict(base,status='independent_optically_tracked_geometric_approximation',arrays_sha256=sha256(output/'sole_regions.npz'),
        base_regions=str(base_regions),base_regions_sha256=sha256(base_regions),base_receipt_sha256=sha256(base_regions.with_suffix('.json')),
        tracking_config_sha256=sha256(CONFIG),tracking_config=str(CONFIG),optical_source_sha256=sha256(ik/'optical_reference_audit.npz'),
        optical_tracking=details,no_force_or_prediction_error_read=True,
        geometric_approximation=base['geometric_approximation']+'; same envelope tracked by static/dynamic raw foot optics independently of whole-body IK',
        formal_sole_accuracy_verified=False)
    save_json(output/'sole_regions.json',receipt);return receipt
