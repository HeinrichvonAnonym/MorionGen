"""GroundLink publisher GRF/CoP layer; never promotes it to native 6D GT.

Publisher npy files contain a NumPy object dictionary of Torch tensors. Decode
only the documented six globals; nested Torch storage uses weights_only=True.
No model or other pickle class can be loaded. Run in the existing Torch env.
"""
import collections
import io
import pickle
from pathlib import Path
import time

import numpy as np

from .common import save_json,sha256


def read_publisher(path):
    import torch
    allowed={('numpy.core.multiarray','_reconstruct'):np.core.multiarray._reconstruct,
             ('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,
             ('torch._utils','_rebuild_tensor_v2'):torch._utils._rebuild_tensor_v2,
             ('collections','OrderedDict'):collections.OrderedDict,
             ('torch.storage','_load_from_bytes'):lambda b:torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)}
    class Reader(pickle.Unpickler):
        def find_class(self,module,name):
            if (module,name) not in allowed:raise ValueError('Undocumented publisher object type: '+module+'.'+name)
            return allowed[module,name]
    with Path(path).open('rb') as handle:
        version=np.lib.format.read_magic(handle)
        if version!=(1,0):raise ValueError('Unregistered publisher npy version')
        shape,fortran,dtype=np.lib.format.read_array_header_1_0(handle)
        if shape!=() or fortran or dtype!=np.dtype('O'):raise ValueError('Unexpected publisher object layout')
        value=Reader(handle).load()
    data=value.item()
    if not isinstance(data,dict) or set(data)!={'GRF','CoP'}:raise ValueError('Publisher modalities changed; re-audit')
    arrays={key:data[key].detach().cpu().numpy().astype(float) for key in data}
    if arrays['GRF'].ndim!=3 or arrays['GRF'].shape[1:]!=(2,3) or arrays['CoP'].shape!=arrays['GRF'].shape:
        raise ValueError('Expected time x left/right x xyz')
    return arrays


def convert(directory,output,source_code_directory):
    directory,output,source_code_directory=map(Path,(directory,output,source_code_directory))
    if output.exists():raise FileExistsError('Preserve publisher-layer audits; choose a new version')
    output.mkdir(parents=True);rows=[]
    source_codes={p.name:sha256(p) for p in [source_code_directory/'process_force.py',source_code_directory/'data_processing_utility.py']}
    for path in sorted(directory.rglob('*.npy')):
        started=time.monotonic();row=dict(source=str(path),original_id=path.stem,source_sha256=sha256(path))
        try:
            arrays=read_publisher(path);target=output/path.relative_to(directory).with_suffix('.npz')
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():raise FileExistsError('Publisher variants must never overwrite one another')
            # Source resample: csv *.1, extracted data *.01; source CSV force
            # is N, COP mm. Thus GRF is kN and CoP m, independently of magnitude.
            fv=np.isfinite(arrays['GRF']).all(axis=-1);cv=np.isfinite(arrays['CoP']).all(axis=-1)
            np.savez_compressed(target,force_N=arrays['GRF']*1000.,cop_m=arrays['CoP'],force_valid=fv,cop_valid=cv)
            row.update(status='decoded',frames=len(arrays['GRF']),arrays=str(target),arrays_sha256=sha256(target),
                layer='publisher filtered per-foot GRF/COP, not native sensor channels',body_order=['left','right'],
                units=dict(force='N; publisher kN multiplied by 1000 from declared processing arithmetic',cop='m'),
                processing=dict(analog_rate_hz=2000.,cutoff_hz=20.,butterworth_order=6.,zero_phase=True,
                    sampling='source code takes every rate-th sample; exact export invocation/rate and offset need certification',
                    walking_assignment='publisher switches first/third plate at half record; not independent physical transition evidence'),
                full_six_dimensional_gt=False,free_moment_available=False,physical_clock_certified=False,
                unavailable_force_samples=int((~fv).sum()),unavailable_cop_samples=int((~cv).sum()),
                body_assignment_independently_certified=False,processing_source_sha256=source_codes,
                no_X_prediction_or_error=True)
        except Exception as exc:row.update(status='publisher_decode_failure',error=type(exc).__name__+': '+str(exc))
        row['elapsed_s']=time.monotonic()-started;rows.append(row)
        save_json(output/'index.json',dict(records=rows,source_files=len(rows),qualified_records=0,
            role='source-only processing and assignment audit; not eligibility by prediction error'))
    return dict(source_files=len(rows),decoded=sum(r['status']=='decoded' for r in rows),failures=sum(r['status']!='decoded' for r in rows))
