"""Independent, explicit plantar-envelope approximation from fixed source geometry."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from .common import ROOT,save_json,sha256


def planar_envelope(points):
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError('Complete geometric source vertices required')
    hull=ConvexHull(points[:,[0,2]]);vertices=points[hull.vertices].copy();vertices[:,1]=points[:,1].min()
    return vertices,dict(vertex_count=len(vertices),projected_area_m2=float(hull.volume),local_mesh_Y_range_m=[float(points[:,1].min()),float(points[:,1].max())])


def build(reference,output):
    import opensim as osim
    osim.Logger.removeFileSink()
    reference,output=map(Path,(reference,output))
    if output.exists():raise FileExistsError('Preserve independent geometry versions')
    meta=json.loads(reference.with_suffix('.json').read_text())
    if meta['dataset']!='han' or meta['arrays_sha256']!=sha256(reference):raise ValueError('Bound Han fixed reference required for development geometry')
    config_path=ROOT/'config/evalkit_x_20261122/sole_geometry.json';config=json.loads(config_path.read_text())
    ik=json.loads((Path(meta['reference_ik'])/'reference.json').read_text());calibration=Path(ik['calibration']);model_path=calibration/'calibrated_model.osim'
    if meta['model_sha256']!=sha256(model_path):raise ValueError('Geometry must use the unchanged corresponding provided model')
    model=osim.Model(str(model_path));state=model.initSystem();coords=model.getCoordinateSet();xml=ET.parse(model_path)
    with np.load(calibration/'static_calibration.npz') as d:
        for name,value in zip(d['coordinate_names'],d['coordinates_rad_m']):coords.get(str(name)).setValue(state,float(value),False)
        marker_names=d['names'].tolist();observed=d['average']
    model.realizePosition(state)
    with np.load(reference) as d:origins=d['origins'];rotations=d['rotations'];names=d['body_names'].tolist();times=d['times']
    arrays=dict(times=times);sources=[];feet=[]
    for side in ['l','r']:
        calcn=model.getBodySet().get('calcn_'+side).getTransformInGround(state)
        cR=np.array([[calcn.R().get(i,j) for j in range(3)] for i in range(3)]);cp=np.array([calcn.p()[i] for i in range(3)])
        local=[];ci=names.index('calcn_'+side)
        for part in ['calcn','toes']:
            body_name=part+'_'+side;body=model.getBodySet().get(body_name);tr=body.getTransformInGround(state)
            r=np.array([[tr.R().get(i,j) for j in range(3)] for i in range(3)]);p=np.array([tr.p()[i] for i in range(3)])
            bi=names.index(body_name);relative_r=np.swapaxes(rotations[:,ci],1,2)@rotations[:,bi]
            relative_p=np.einsum('tji,tj->ti',rotations[:,ci],origins[:,bi]-origins[:,ci])
            if not np.allclose(relative_r,cR.T@r,atol=config['geometry_transform_tolerance'],rtol=0) or not np.allclose(relative_p,(p-cp)@cR,atol=config['geometry_transform_tolerance'],rtol=0):
                raise ValueError('Articulated toe geometry needs a separate explicit region adapter; do not freeze its pose')
            for mesh in xml.findall('.//Body[@name="'+body_name+'"]//Mesh'):
                if mesh.findtext('socket_frame')!='..':raise ValueError('Unmapped mesh attachment frame')
                source=Path(config['geometry_root'])/mesh.findtext('mesh_file');scale=np.array(mesh.findtext('scale_factors').split(),float)
                array=ET.parse(source).find('.//Points/DataArray')
                if array.attrib.get('format')!='ascii':raise ValueError('Unregistered VTP geometry encoding')
                points=np.array(array.text.split(),float).reshape(-1,3)*scale
                local.append(((points@r.T+p)-cp)@cR)
                sources.append(dict(body=body_name,path=str(source),sha256=sha256(source),scale=scale.tolist()))
        local=np.concatenate(local);envelope,summary=planar_envelope(local)
        world=np.einsum('tij,vj->tvi',rotations[:,ci],envelope)+origins[:,ci,None];world[:,:,1]=config['source_ground_plane_Y_m']
        arrays['vertices_'+side]=world;arrays['local_vertices_'+side]=envelope
        ids=[i for i,n in enumerate(marker_names) if n.startswith(side+'_foot_')]
        markers_local=(observed[ids]-cp)@cR;hull=ConvexHull(envelope[:,[0,2]])
        distances=np.max(markers_local[:,[0,2]]@hull.equations[:,:2].T+hull.equations[:,2],axis=1)
        feet.append(dict(side=side,**summary,static_optical_foot_markers=len(ids),
            static_marker_signed_distance_to_mesh_envelope_m=distances.tolist(),
            static_mesh_minimum_world_Y_m=float((local@cR.T+cp)[:,1].min()),
            uncertainty='marker-to-envelope distances and static floor discrepancy are geometry diagnostics, not measured sole error bounds'))
    output.mkdir(parents=True);np.savez_compressed(output/'sole_regions.npz',**arrays)
    receipt=dict(status='independent_geometric_approximation_registered_before_X',reference_sha256=sha256(reference),model_sha256=sha256(model_path),
        calibration_sha256=sha256(calibration/'calibration.json'),config_sha256=sha256(config_path),geometry_sources=sources,feet=feet,
        arrays_sha256=sha256(output/'sole_regions.npz'),no_force_or_prediction_error_read=True,source_ground='original C3D plate-corner world plane Y=0',
        geometric_approximation=config['approximation'],formal_sole_accuracy_verified=False)
    save_json(output/'sole_regions.json',receipt);return receipt
