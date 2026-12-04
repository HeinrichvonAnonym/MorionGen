#!/usr/bin/env python
"""Replay actual retained outputs through the new adapter IO, without inference."""
from __future__ import annotations
import argparse
import contextlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new


def register(source,output):
    from osim_alignment import environment
    old=json.loads(source.read_text())
    for ref in old['identity']:verify_asset(ref)
    paths={source,Path(__file__),ROOT/'python/scripts/osim_alignment.py'}
    for directory in ('utils/motiogen',):
        paths.update(ROOT/directory/name for name in ('adapters.py','humanml_io.py','assets.py','config.py','motion.py','runtime.py'))
    paths.add(ROOT/'utils/motiogen/evalkit/alignment/artifacts.py')
    refs=[asset(p) for p in sorted(paths)];snap=output.with_name(output.stem+'_implementation')
    snap.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python'):
            target=snap/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write_new(output,{'source':asset(source),'identity':refs,'source_identity':old['identity'],
        'methods':old['methods'],'native_environments':old['native_environments'],
        'registration_environment':environment(),'scope':'CPU replay of already generated actual native features through adapter decode/capture/export; no neural inference, no GPU, no runtime K',
        'A_passed':False,'k2_0_allowed':False})


def checked(path,method):
    from osim_alignment import environment
    r=json.loads(path.read_text())
    if environment()!=r['native_environments'][method]:raise ValueError('Wrong registered decoder environment')
    for ref in r['identity']+r['source_identity']:verify_asset(ref)
    return r


def replay(registration,method,output):
    import torch
    from motiogen.adapters import MotionLCM,OmniControl
    from motiogen.motion import Y_TO_Z
    r=checked(registration,method);spec=r['methods'][method]['spec'];sys.path.insert(0,spec['repository'])
    recover=importlib.import_module(spec['decoder']).recover_from_ric
    mean=np.load(spec['mean']).astype(np.float32);std=np.load(spec['std']).astype(np.float32)
    output.mkdir(parents=True,exist_ok=False);rows=[]
    for row in r['methods'][method]['records']:
        if method=='motionlcm':
            with np.load(row['raw']['path']) as z:f=z['normalized_features'].copy()
        else:f=np.load(row['raw']['path']).reshape(-1,263)
        folder=output/row['id'];folder.mkdir();(folder/'raw').mkdir()
        adapter=(MotionLCM if method=='motionlcm' else OmniControl).__new__(MotionLCM if method=='motionlcm' else OmniControl)
        adapter.path=folder;adapter.name=method;adapter.mean=mean;adapter.std=std;adapter.fps=20
        adapter.native_checkpoint='See original bound generation/load receipts; replay does not load or execute checkpoint'
        if method=='motionlcm':
            class Replay:
                def feats2joints(self,features):return recover(features*torch.tensor(std).to(features)+torch.tensor(mean).to(features),22)
                def __call__(self,batch):
                    # This supplies the actual original neural output, not a
                    # mocked reference used to certify neural generation.
                    return [self.feats2joints(torch.from_numpy(f)[None])[0]],None
            adapter.model=Replay();adapter.scene={'prompt':'original output replay','duration_seconds':len(f)/20}
            adapter.batch=lambda *args:{'length':[len(f)]}
            adapter.timed=lambda *args,**kwargs:contextlib.nullcontext()
            points=adapter.generate(cold=True)
            path=adapter.save_native(folder/'raw/humanml263.npz',points)
        else:
            adapter.recover=recover
            points=adapter.decode_features(torch.from_numpy(f).reshape(1,1,-1,263),retain_native=True)
            path=folder/'raw/humanml263.npz'
        with np.load(row['motion']['path']) as old:original=old['joints'].copy()
        if not np.array_equal(points@Y_TO_Z.T,original):raise ValueError('Original exported point output changed')
        with np.load(path,allow_pickle=False) as z:
            if not np.array_equal(z['normalized_features'],f):raise ValueError('Some original feature fields were lost')
            decoded=recover(torch.from_numpy(z['denormalized_features']),22).numpy()
            if not np.array_equal(decoded,points):raise ValueError('Native feature export cannot reproduce original points')
            if not np.array_equal(z['mean'],mean) or not np.array_equal(z['std'],std):raise ValueError('Normalization identity lost')
            if 'global_rotations' in z.files or json.loads(str(z['metadata_json']))['full_anatomical_rotations']:
                raise ValueError('Native gauge was promoted to anatomical rotation')
        rows.append({'source':row,'export':asset(path),'frames':len(f),'all_263_channels_exact':True,
            'original_point_export_exact':True,'native_decode_roundtrip_exact':True})
    rolling=None
    if method=='motionlcm':
        from motiogen.motion import HUMANML_NAMES
        folder=output/'rolling_replay';folder.mkdir();(folder/'raw').mkdir()
        adapter.path=folder;adapter.events=folder/'events.jsonl';adapter.seed=0;adapter.names=HUMANML_NAMES
        adapter.spec={'axes':'Y-up','skeleton':'HumanML22','model':'original retained output replay'}
        adapter.scene={'name':'native chunk IO replay','kind':'online','prompt':'original output replay',
            'duration_seconds':3.75,'commit_seconds':1.25,'overlap_seconds':.5,'horizon_seconds':9.8}
        adapter.rolling()
        chunks=json.loads((folder/'raw/humanml_chunks.json').read_text())['chunks']
        if [row['start_frame'] for row in chunks]!=[0,25,50]:raise ValueError('Chunk identities lost')
        for chunk in chunks:
            with np.load(folder/chunk['path']) as z:
                if not np.array_equal(z['normalized_features'],f):raise ValueError('A native chunk was externally stitched')
                if chunk['committed_frames']!=25 or len(z['times_s'])!=len(f):raise ValueError('Committed and predicted clocks confused')
        with np.load(folder/'motion.npz') as z:
            if len(z['joints'])!=75 or 'global_rotations' in z.files:raise ValueError('Stitched output gained fake native rotations')
        rolling={'index':asset(folder/'raw/humanml_chunks.json'),'predictions':len(chunks),
            'scope':'Actual previously generated features replayed through rolling export, not new online inference'}
    checked(registration,method)
    write_new(output/'index.json',{'registration':asset(registration),'method':method,'rows':rows,
        'status':'passed_native_io_replay','scope':r['scope'],'rolling':rolling,'A_passed':False,'k2_0_allowed':False})
    print(method,len(rows),sum(row['frames'] for row in rows),'frames passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','replay'])
    p.add_argument('--source',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--method',choices=['motionlcm','omnicontrol'])
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.source.resolve(),a.output.resolve())
    else:replay(a.registration.resolve(),a.method,a.output.resolve())
