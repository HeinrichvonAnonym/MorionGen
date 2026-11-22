"""Measurement feasibility inside declared regions; not an X estimator result."""
import numpy as np
import json
from pathlib import Path
from scipy.spatial import ConvexHull

from .balance_diagnostic import solve
from .wrench import foot_components,shift_moment
from .wrench import WrenchSeries
from .common import ROOT,save_json,sha256
from .experiment import load_pilot_contacts


def measured_feasibility(series,contacts,bw,height):
    series.validate()
    if not (series.force_valid.all() and series.moment_valid.all()):raise ValueError('No missing measured channels may be projected as zeros')
    projections=[];rows=[]
    for c,contact in enumerate(contacts):
        if contact.description['kind']!='foot' or not np.allclose(contact.description['plane_normal'],[0,1,0]) or not np.allclose(contact.description['plane_point_m'],0):
            raise ValueError('Foot-only same-clock measurement feasibility diagnostic')
        moment=shift_moment(series.force[:,c],series.moment[:,c],series.reference[:,c],contact.reference)
        projected,rf,rm=solve(series.times,series.force[:,c],moment,contact.reference,[contact],bw,height)
        projected.metadata.update(role='GT-based contact-cone feasibility projection; not a candidate prediction and never a source exclusion criterion')
        cop,_,valid=foot_components(series.force[:,c],series.moment[:,c],series.reference[:,c],np.array([0.,0.,0.]),np.array([0.,1.,0.]),
            series.force_valid[:,c]&series.moment_valid[:,c],.05*bw)
        signed=[]
        for i in np.flatnonzero(valid):
            hull=ConvexHull(contact.vertices[i][:,[0,2]])
            signed.append(float(np.max(hull.equations[:,:2]@cop[i,[0,2]]+hull.equations[:,2])))
        fn=series.force[:,c,1];tangent=np.linalg.norm(series.force[:,c,[0,2]],axis=1)
        rows.append(dict(contact=contact.description['id'],loaded_optical_samples=int(valid.sum()),
            loaded_COP_outside_unexpanded_region_samples=sum(d>1e-7 for d in signed),
            maximum_signed_region_distance_m=max(signed) if signed else None,
            friction_exceeded_loaded_samples=int(np.sum(valid & (tangent>contact.friction*fn+1e-7))),
            contact_cone_force_projection_rmse_bw=float(np.sqrt(np.mean(np.sum(rf**2,axis=1)))/bw),
            contact_cone_moment_projection_rmse_bwh=float(np.sqrt(np.mean(np.sum(rm**2,axis=1)))/(bw*height)),
            no_contact_constraints_or_scores_changed=True))
        projections.append(projected)
    return dict(role='measurement/support-model attribution, not force accuracy acceptance',sampling='same-clock complete wrench samples supplied by the source adapter; no implicit interpolation',
        reference_loading_mask_bw=.05,source_exclusion_permitted=False,contacts=rows),projections


def run(pilot,reference,output,alternative_regions=None,marker_hull=False):
    pilot,reference,output=map(Path,(pilot,reference,output))
    if output.exists():raise FileExistsError('Preserve prior input-geometry audit versions')
    meta=json.loads(reference.with_suffix('.json').read_text());registration=json.loads((pilot/'registration.json').read_text())
    if meta['dataset']!='han' or registration['reference_sha256']!=sha256(reference):raise ValueError('Bound Han development reference required')
    config=json.loads((ROOT/'config/evalkit_x_20261122/han_method_pilot.json').read_text())
    gold=WrenchSeries.load(pilot/'measured_foot_wrenches.npz');contacts=load_pilot_contacts(pilot,gold,config)
    with np.load(pilot/'given_contacts.npz') as d:times=d['times']
    control=dict(kind='original_registered_region')
    if alternative_regions is not None and marker_hull:raise ValueError('Choose one explicit region control')
    sl=slice(registration['window']['first_frame'],registration['window']['last_frame']+1)
    if alternative_regions is not None:
        path=Path(alternative_regions);receipt=json.loads(path.with_suffix('.json').read_text())
        if receipt['reference_sha256']!=sha256(reference)or receipt['arrays_sha256']!=sha256(path)or receipt.get('no_force_or_prediction_error_read')is not True:raise ValueError('Independent geometry control binding mismatch')
        with np.load(path)as d:
            if not np.array_equal(d['times'][sl],times):raise ValueError('Region control cannot change time')
            for c,side in enumerate(['l','r']):contacts[c].vertices=d['vertices_'+side][sl]
        control=dict(kind='independent_optically_tracked_same_mesh',arrays_sha256=sha256(path),receipt_sha256=sha256(path.with_suffix('.json')))
    elif marker_hull:
        optical=Path(meta['reference_ik'])/'optical_reference_audit.npz'
        with np.load(optical)as d:
            if not np.array_equal(d['times'][sl],times):raise ValueError('Optical source clock mismatch')
            names=d['names'].tolist();points=d['observed'][sl]
            for c,side in enumerate(['l','r']):
                ids=[i for i,n in enumerate(names)if n.startswith(side+'_foot_')]
                if len(ids)!=8:raise ValueError('Preserve all eight independent foot markers')
                vertices=points[:,ids].copy();vertices[:,:,1]=0.;contacts[c].vertices=vertices
        control=dict(kind='original_unexpanded_raw_eight_marker_hull',optical_sha256=sha256(optical))
    indices=np.rint((times-gold.times[0])/np.median(np.diff(gold.times))).astype(int)
    if not np.allclose(gold.times[indices],times,atol=1e-8,rtol=0):raise ValueError('No implicit geometry/measurement phase shift')
    measured=WrenchSeries(times,gold.force[indices],gold.moment[indices],gold.reference[indices],gold.force_valid[indices],gold.moment_valid[indices],gold.contacts).validate()
    result,projections=measured_feasibility(measured,contacts,meta['bw_N'],meta['height_m'])
    output.mkdir(parents=True);result.update(pilot_registration_sha256=sha256(pilot/'registration.json'),reference_sha256=sha256(reference))
    result['support_region_control']=control
    save_json(output/'audit.json',result)
    for i,w in enumerate(projections):w.save(output/f'contact_{i}_admissible_projection.npz')
    return result
