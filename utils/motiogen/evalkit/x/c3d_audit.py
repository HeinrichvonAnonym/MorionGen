"""Source-level coverage audit only. Does not evaluate or tune an X predictor."""
from pathlib import Path

import ezc3d
import numpy as np

from .common import save_json, sha256


def audit(directory, destination, dataset):
    root = Path(directory); rows = []
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() != '.c3d' or path.name.startswith('._'): continue
        row = dict(original_id=path.stem, file=str(path.relative_to(root)), sha256=sha256(path), bytes=path.stat().st_size)
        try:
            c = ezc3d.c3d(str(path), extract_forceplat_data=True)
            point = c['parameters']['POINT']; analog = c['parameters'].get('ANALOG', {})
            platforms = c['data'].get('platform', [])
            row.update(marker_rate=float(point['RATE']['value'][0]), marker_frames=c['data']['points'].shape[-1],
                       marker_count=len(point['LABELS']['value']), marker_units=point['UNITS']['value'],
                       first_frame=int(c['header']['points']['first_frame']),
                       analog_rate=float(analog['RATE']['value'][0]) if 'RATE' in analog else None,
                       analog_labels=analog.get('LABELS',{}).get('value',[]),
                       platforms=[dict(units={k:p[k] for k in ('unit_force','unit_moment','unit_position')},
                            samples=p['force'].shape[-1], corners=np.asarray(p['corners']).tolist(), origin=np.asarray(p['origin']).tolist(),
                            full_six_dimensional_channels=True) for p in platforms],
                       qualification='pending_reference_contact_assignment_clock_and_calibration_audit')
            row['source_measurement_status']='channels_available_assignment_pending' if platforms else 'no_force_platform_measurement'
            subject=c['parameters'].get('SUBJECTS',{})
            row['anthropometry']={}
            for key,scale,target in (('weight_kg',1.,'mass_kg'),('height_mm',.001,'height_m')):
                if key in subject:
                    value=float(np.asarray(subject[key]['value']).ravel()[0])*scale
                    row['anthropometry'][target]=value if np.isfinite(value) and value>0 else None
        except Exception as exc:
            row.update(qualification='source_read_failure', error=type(exc).__name__+': '+str(exc))
        rows.append(row)
    result = dict(dataset=dataset, source_files=len(rows), original_record_candidates=len(rows), records=rows,
                  role='source adapter audit; held-out prediction not run',
                  limitations=['Channel availability does not establish body assignment, full contact coverage or reference-model quality'])
    save_json(destination, result); return result
