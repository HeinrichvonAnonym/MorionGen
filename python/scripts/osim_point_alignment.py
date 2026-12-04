#!/usr/bin/env python
"""Independent HumanML decoder and real exported-point acceptance, without K."""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'utils'))
from motiogen.evalkit.alignment.artifacts import asset, verify_asset, write_new
from motiogen.evalkit.alignment.point_sources import decode_humanml_ric, ric_roundoff_bound, capabilities


def register(config, output):
    cfg = json.loads(config.read_text()); paths = {Path(__file__), config,
        ROOT/'utils/motiogen/evalkit/alignment/artifacts.py', ROOT/'utils/motiogen/evalkit/alignment/point_sources.py'}
    for method in cfg['methods'].values():
        for key in ('python', 'motion', 'raw', 'mean', 'std'):
            if key in method: paths.add(Path(method[key]))
        paths.update(Path(method['repository']).joinpath(method['source_directory']).rglob('*.py'))
    source = json.loads(Path(cfg['known_state_receipt']).read_text())
    paths.add(Path(cfg['known_state_receipt'])); paths.add(Path(source['fixture']['path']))
    refs = [asset(p) for p in sorted(paths)]
    snapshot = output.with_name(output.stem+'_implementation'); snapshot.mkdir(parents=True, exist_ok=False)
    for p in (Path(__file__), ROOT/'utils/motiogen/evalkit/alignment/point_sources.py', config):
        shutil.copyfile(p, snapshot/p.name)
    write_new(output, {'schema':'humanml-point-alignment-v1', 'config':cfg, 'identity':refs,
                       'k_fit_used':False, 'reference_origin':'known_native_asset_states_and_raw_exports',
                       'missing_rotations':'no SE3 qualification', 'k2_0_allowed':False})
    print('registered', output, flush=True)


def native(registration, method, output):
    import torch
    r = json.loads(registration.read_text()); spec = r['config']['methods'][method]
    if Path(sys.executable).resolve() != Path(spec['python']).resolve(): raise ValueError('Wrong registered native environment')
    for ref in r['identity']: verify_asset(ref)
    sys.path.insert(0, spec['repository']); torch.set_num_threads(1)
    decode = importlib.import_module(spec['decoder']).recover_from_ric
    source = json.loads(Path(r['config']['known_state_receipt']).read_text())
    with np.load(source['fixture']['path']) as z: original = np.array(z['positions_m'][:, :22])
    # Preserve all native positions, with a declared scene XZ origin. HumanML
    # does not encode initial world XZ. No anatomical shape is fitted here.
    original[:, :, [0,2]] -= original[0,0,[0,2]][None,None]
    n = len(original); f = np.zeros((n,263), dtype=np.float32)
    f[:,3] = original[:,0,1]; f[:-1,1:3] = np.diff(original[:,0][:,[0,2]],axis=0)
    ric = original[:,1:].copy(); ric[:,:,[0,2]] -= original[:,0:1,[0,2]]
    f[:,4:67] = ric.reshape(n,-1)
    # Analytic turning fixture independently tests half-angle and timing, which
    # the zero-heading known-asset fixture cannot exercise.
    rng=np.random.default_rng(r['config']['seed']); turning=rng.uniform(-.02,.02,(196,263)).astype('float32')
    turning[:,3]=1.; turning[:,4:67]=rng.uniform(-1.,1.,(196,63))
    output.mkdir(parents=True,exist_ok=False)
    arrays={'known_features':f, 'known_reference':decode(torch.tensor(f),22).numpy(), 'known_source':original,
            'turning_features':turning,'turning_reference':decode(torch.tensor(turning),22).numpy()}
    if method=='omnicontrol':
        features=np.load(spec['raw']).reshape(-1,263)
        features=features*np.load(spec['std']).astype('float32')+np.load(spec['mean']).astype('float32')
        arrays.update(actual_features=features, actual_reference=decode(torch.tensor(features),22).numpy())
    else:
        arrays['actual_reference']=np.load(spec['raw']).reshape(-1,22,3)
    np.savez_compressed(output/'fixture.npz',**arrays)
    loaded=[asset(m.__file__) for m in sys.modules.values() if getattr(m,'__file__',None)
            and str(Path(m.__file__).resolve()).startswith(spec['repository']) and Path(m.__file__).is_file()]
    for ref in r['identity']: verify_asset(ref)
    write_new(output/'receipt.json', {'method':method,'fixture':asset(output/'fixture.npz'),
              'sdk':loaded, 'python':sys.executable,'torch':torch.__version__,
              'known_state_source':asset(r['config']['known_state_receipt']),
              'observed':'positions only; unused 6D rotation channels not promoted to observations'})
    print(method, 'native decode complete', flush=True)


def validate(registration, method, fixture, output):
    r=json.loads(registration.read_text()); spec=r['config']['methods'][method]
    for ref in r['identity']: verify_asset(ref)
    rec=json.loads((fixture/'receipt.json').read_text())
    if rec['method']!=method: raise ValueError('Wrong method binding')
    for ref in rec['sdk']+[rec['fixture']]: verify_asset(ref)
    with np.load(rec['fixture']['path']) as z:a={k:z[k] for k in z.files}
    comparisons={}
    for group in ('known','turning','actual'):
        if group+'_features' not in a: continue
        pred=decode_humanml_ric(a[group+'_features']); error=np.linalg.norm(pred-a[group+'_reference'],axis=-1)
        bound=ric_roundoff_bound(a[group+'_features'])
        comparisons[group]={'status':'passed' if np.all(error<=bound[:,None]) else 'failed',
                            'frames':len(pred),'maximum_error_m':float(error.max()),
                            'per_frame_bound_m':bound.tolist(), 'failed_frames':np.flatnonzero(np.any(error>bound[:,None],axis=1)).tolist()}
    with np.load(spec['motion']) as z:
        canonical=z['joints'].astype(float); names=z['joint_names'].tolist(); fps=float(z['fps'])
    if names != r['config']['position_names']: raise ValueError('Changed or reordered point semantics')
    # Frozen Y-up -> Z-up export convention, not an estimated rigid fit.
    basis=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    direct=a['actual_reference'] @ basis.T
    if direct.shape != canonical.shape: raise ValueError('Native/export time or layout differs')
    e=np.linalg.norm(direct-canonical,axis=-1)
    export_bound=64*np.finfo('float32').eps*(1+np.linalg.norm(direct,axis=-1))
    comparisons['real_export']={'status':'passed' if np.all(e<=export_bound) and fps==20. else 'failed',
         'maximum_error_m':float(e.max()),'frames':len(e),'fps':fps,
         'time_mapping':'frame i -> i/20 s; no resampling',
         'bound_basis':'64 float32 eps times coordinate magnitude, before errors; fixed signed permutation and CPU/GPU decoder evaluation',
         'upstream_raw_features_available':method=='omnicontrol'}
    source_error=np.linalg.norm(a['known_reference']-a['known_source'],axis=-1)
    comparisons['known_asset_positions']={'status':'passed' if np.all(source_error<=ric_roundoff_bound(a['known_features'])[:,None]) else 'failed',
         'maximum_error_m':float(source_error.max()),'source':'native actual SMPL-X fixed geometry known states, with declared initial XZ removal'}
    output.mkdir(parents=True,exist_ok=False)
    write_new(output/'result.json', {'method':method,'status':'passed' if all(c['status']=='passed' for c in comparisons.values()) else 'failed',
         'comparisons':comparisons,'capabilities':capabilities(points=names), 'source':asset(fixture/'receipt.json'),
         'scope':'Position decoder and export convention; not anatomy or common actor geometry. No rotation or ROM certificate.',
         'precision_assumptions':['IEEE float32 nearest arithmetic','native sin/cos within four ulps; audit still required'],
         'actor_A_qualified':False,'k2_0_allowed':False,'k_fit_used':False})
    print(json.dumps({'method':method, 'comparisons':{k:{x:v for x,v in c.items() if x in ('status','maximum_error_m','frames')} for k,c in comparisons.items()}}),flush=True)


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True)
    q=s.add_parser('register');q.add_argument('--config',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    for name in ('native','validate'):
        q=s.add_parser(name);q.add_argument('--registration',type=Path,required=True);q.add_argument('--method',choices=('motionlcm','omnicontrol'),required=True);q.add_argument('--output',type=Path,required=True)
        if name=='validate':q.add_argument('--fixture',type=Path,required=True)
    a=p.parse_args()
    if a.command=='register':register(a.config,a.output)
    elif a.command=='native':native(a.registration,a.method,a.output)
    else:validate(a.registration,a.method,a.fixture,a.output)


if __name__=='__main__':main()
