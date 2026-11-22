"""Recover a source clock using optical-marker identity, never load residuals."""
from pathlib import Path
import struct

import ezc3d
import numpy as np

from .common import save_json, sha256


def marker_match(source_c3d, segment_markers, destination):
    source_c3d=Path(source_c3d);segment_markers=Path(segment_markers)
    c=ezc3d.c3d(str(source_c3d));point=c['parameters']['POINT']
    units=point['UNITS']['value'][0].lower()
    if units not in ('mm','m'):raise ValueError('Audit source marker units before clock recovery')
    scale=.001 if units=='mm' else 1.
    source_names=[n.removeprefix('QTMMod_') for n in point['LABELS']['value']]
    p=c['data']['points'][:3].transpose(2,1,0)*scale
    p[c['data']['points'][3].T<0]=np.nan
    with np.load(segment_markers,allow_pickle=False) as segment:
        names=list(segment['names']);q=segment['positions'];supplied_times=segment['times']
    common=sorted(set(names)&set(source_names))
    if len(common)<8:raise ValueError('Too few shared original markers for an independent clock audit')
    p=p[:,[source_names.index(n) for n in common]];q=q[:,[names.index(n) for n in common]]
    if len(p)<len(q):raise ValueError('Source shorter than exported segment; explicit resampling audit required')
    chosen=np.unique(np.linspace(0,len(common)-1,min(12,len(common)),dtype=int))
    pairs=[(int(a),int(b)) for i,a in enumerate(chosen) for b in chosen[i+1:]]
    def features(points):
        return np.stack([np.linalg.norm(points[:,a]-points[:,b],axis=-1) for a,b in pairs],axis=1)
    pf=features(p);qf=features(q)
    picked=np.unique(np.linspace(0,len(q)-1,min(24,len(q)),dtype=int))
    errors=[]
    for start in range(len(p)-len(q)+1):
        diff=pf[start+picked]-qf[picked];valid=np.isfinite(diff)
        errors.append(float(np.sqrt(np.mean(diff[valid]**2))) if valid.sum()>=len(pairs)*len(picked)*.5 else float('inf'))
    order=np.argsort(errors);offset=int(order[0]);best=errors[offset]
    # Optical correspondence tolerance, not an X accuracy threshold. Allows small
    # upstream marker processing changes; their full error remains in the receipt.
    if not np.isfinite(best) or best>.001:
        raise ValueError('Original optical measurements do not match; do not search a load-based time shift')
    if len(order)>1 and errors[int(order[1])]-best<1e-6:
        raise ValueError('Marker clock match is ambiguous; preserve unresolved status')
    aligned=p[offset:offset+len(q)];valid=np.isfinite(aligned).all(-1)&np.isfinite(q).all(-1)
    a=aligned[valid];b=q[valid];ac=a.mean(0);bc=b.mean(0)
    u,_,vt=np.linalg.svd((a-ac).T@(b-bc));rotation=vt.T@u.T
    if np.linalg.det(rotation)<0:
        vt[-1]*=-1;rotation=vt.T@u.T
    translation=bc-rotation@ac
    error=np.linalg.norm(a@rotation.T+translation-b,axis=1)
    if np.sqrt(np.mean(error**2))>.001 or np.max(error)>.005:
        raise ValueError('One proper rigid transform does not explain the source measurements within the declared optical correspondence tolerance')
    rate=float(point['RATE']['value'][0]);first=int(c['header']['points']['first_frame'])
    # C3D stores a first frame counter; retain both raw header and decoder index.
    with source_c3d.open('rb') as handle:raw_header=handle.read(512)
    first_word=struct.unpack_from('<H',raw_header,6)[0]
    result=dict(status='optical_source_identity_matched',source=str(source_c3d),source_sha256=sha256(source_c3d),
        segment_markers_sha256=sha256(segment_markers),matched_marker_names=common,source_frame_offset=offset,
        source_marker_rate_hz=rate,source_point_first_index_ezc3d=first,source_raw_header_first_frame_word=first_word,
        source_segment_frame_index_start=first+offset,source_segment_frame_index_end=first+offset+len(q)-1,
        frame_counter_time_start_s=(first+offset)/rate,physical_sample_dt_s=1/rate,
        clock_origin='source acquisition frame counter / point rate; not wall-clock time',
        supplied_b3d_dt_s=float(np.median(np.diff(supplied_times))),
        supplied_segment_end_s=float(supplied_times[-1]),corrected_segment_duration_s=(len(q)-1)/rate,
        b3d_zero_provenance_not_used=True,load_or_prediction_based_time_search=False,
        marker_distance_fingerprint_rms_m=best,marker_rigid_transform_max_error_m=float(error.max()),
        marker_rigid_transform_rms_m=float(np.sqrt(np.mean(error**2))),
        optical_correspondence_tolerance=dict(fingerprint_rms_m=.001,rigid_rms_m=.001,rigid_max_m=.005,
            basis='engineering source-identity check, not force accuracy or exact bit identity'),
        exact_sample_identity=bool(error.max()<1e-6),upstream_marker_processing_differences_retained=True,
        source_lab_to_b3d_rotation=rotation.tolist(),source_lab_to_b3d_translation_m=translation.tolist())
    save_json(destination,result);return result
