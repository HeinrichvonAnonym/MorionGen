"""Whole-body R + native summed sensors; no invented per-body GT or ID."""
import json
from pathlib import Path

import numpy as np

from .c3d_native import export
from .common import identity,save_json,sha256
from .wrench import required_wrench


def run(reference,output):
    reference,output=map(Path,(reference,output))
    if output.exists():raise FileExistsError('Preserve native baseline feedback')
    output.mkdir(parents=True);meta=json.loads(reference.with_suffix('.json').read_text())
    if meta['arrays_sha256']!=sha256(reference):raise ValueError('Fixed reference arrays changed')
    if meta['source_sha256']!=sha256(meta['source']):raise ValueError('Native measurement source changed')
    import ezc3d
    source=ezc3d.c3d(meta['source']);count=int(source['parameters']['FORCE_PLATFORM']['USED']['value'][0])
    native=export(meta['source'],output/'native', ['floor']*count,
        [[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],[0.,0.,0.],
        'GroundLink original C3D force-platform calibration; source lab Z up to OpenSim Y up; no zeroing or filtering')
    with np.load(reference) as data:k={key:data[key] for key in ['times','centers','rotations','masses','inertias_body','gravity']}
    f,m,com=required_wrench(**k);rate=native.metadata['native_analog_rate_hz']
    indices=np.rint((k['times']-native.times[0])*rate).astype(int)
    if np.any(indices<0) or np.any(indices>=len(native.times)) or not np.allclose(native.times[indices],k['times'],rtol=0,atol=1e-8):
        raise ValueError('Physical source sample clocks do not match; no load-based offset search allowed')
    valid=(native.force_valid[indices]&native.moment_valid[indices]).all(axis=1)
    measured_f=native.force[indices].sum(axis=1)
    measured_m=np.sum(native.moment[indices]+np.cross(native.reference[indices]-com[:,None],native.force[indices]),axis=1)
    rf=f-measured_f;rm=m-measured_m
    np.savez_compressed(output/'closure.npz',times=k['times'],required_force=f,required_moment=m,measured_force=measured_f,
        measured_moment=measured_m,residual_force=rf,residual_moment=rm,valid=valid,com=com)
    bw=meta['bw_N'];result=dict(status='native_total_closure_diagnostic_not_per_body_accuracy',reference_sha256=sha256(reference),
        frames=len(f),source_sensor_count=count,complete_sensor_samples=int(valid.sum()),bw_N=bw,
        all_active_contact_coverage_certified=False,complete_sensor_samples_not_contact_coverage=True,
        normalization_evidence=meta['bw_evidence'],force_closure_vector_rms_bw=float(np.sqrt(np.mean(np.sum(rf[valid]**2,axis=1)))/bw),
        moment_closure_vector_rms_Nm=float(np.sqrt(np.mean(np.sum(rm[valid]**2,axis=1)))),
        mean_measured_vertical_force_N=float(np.mean(measured_f[valid,1])),model_weight_N=float(k['masses'].sum()*np.linalg.norm(k['gravity'])),
        per_body_id='not performed without certified contact assignment; total plate wrench cannot resolve two-feet-one-plate',
        native_full_rate_waveforms_preserved=True,no_native_zeroing_or_filtering=True,no_GT_mass_or_clock_fit=True,
        formal_acceptance=False,identity=identity())
    save_json(output/'native_total_baseline.json',result);return result
