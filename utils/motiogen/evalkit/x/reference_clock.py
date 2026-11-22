"""Apply an independently recovered physical clock, keeping all source values."""
import json
from pathlib import Path
import shutil

import numpy as np

from .common import save_json, sha256
from .storage import read_text, write_motion
from .wrench import WrenchSeries


def apply(source, destination, clock_receipt):
    source=Path(source);destination=Path(destination);clock_receipt=Path(clock_receipt)
    if destination.exists():raise FileExistsError('Physical-clock export must be a new version directory')
    audit=json.loads(clock_receipt.read_text())
    if audit['status']!='optical_source_identity_matched' or audit['load_or_prediction_based_time_search']:
        raise ValueError('Physical clock requires independent source evidence')
    if sha256(source/'source_markers.npz')!=audit['segment_markers_sha256']:
        # Filtered and unfiltered coordinate passes share the same optical source
        # markers. Check positions and names, never forces, if their time bytes differ.
        raise ValueError('Clock evidence does not cover these source marker measurements')
    receipt=json.loads((source/'source.receipt.json').read_text())
    old_times,labels,q,header=read_text((source/'source_kinematics.mot').read_text())
    times=audit['frame_counter_time_start_s']+np.arange(len(old_times))*audit['physical_sample_dt_s']
    destination.mkdir(parents=True)
    shutil.copy2(source/'source_kinematic_model.osim',destination/'source_kinematic_model.osim')
    write_motion(destination/'source_kinematics.mot',times,labels,q,header.get('inDegrees','no').lower()=='yes')
    for name in ('raw_plates.npz','source_fk.npz','source_markers.npz'):
        with np.load(source/name,allow_pickle=False) as arrays:
            content={k:arrays[k] for k in arrays.files}
        content['times']=times
        np.savez_compressed(destination/name,**content)
    loads=WrenchSeries.load(source/'upstream_body_loads.npz');loads.times=times
    loads.metadata['clock']='native C3D source-frame counter / marker rate, recovered by optical correspondence'
    loads.metadata['clock_receipt_sha256']=sha256(clock_receipt)
    loads.save(destination/'upstream_body_loads.npz')
    receipt.update(clock_audit=audit,clock_receipt_sha256=sha256(clock_receipt),source_export=str(source),
                   original_supplied_clock_scope=receipt['times_scope'],times_scope='source acquisition frame-counter seconds')
    receipt['blockers']=[s for s in receipt['blockers'] if s!='original physical clock not recovered']
    if not audit['exact_sample_identity']:
        receipt['blockers'].append('small upstream marker-processing differences remain in source reference audit')
    save_json(destination/'source.receipt.json',receipt)
    return receipt
