"""Recover only certified source bytes from original archives into X5 output.

Historical absolute aliases disappeared. Every recovered original and decoded
array is checked against the already frozen Phase A SHA before use.
"""
import io,zipfile,hashlib
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import ROOT,DISK,OUT,read,write,verify,asset
from motiogen.evalkit.alignment.grand_challenge import trajectory_trc,trajectory_csv,marker_key


def main(regression=False):
 reg=read(DISK/'outputs/20261128_grand_challenge_lowerlimb_cert_v1/registration.json');aliases=[]
 for a in reg['actors']:
  c=a['competition']
  if (c=='2') != regression:continue
  if regression:a=dict(a,records=a['records'][:1])
  expected={}
  for r in a['records']:
   if r.get('native_C3D'):verify(r['source']);continue
   s=r['source']['path'].split('/competition_'+c+'/',1)[1];expected[s]=r
  name=next(n for n in read(ROOT/'config/evalkit_osim_alignment_v1/grand_challenge_sources_v1.json')['archives'] if n[0]==c)
  outer=zipfile.ZipFile(DISK/'datasets/grand_challenge_kneeloads_v1/files'/name)
  containers=sorted({s.split('/',1)[0] for s in expected})
  for container in containers:
   z=outer if container=='outer' else zipfile.ZipFile(io.BytesIO(outer.read(container+'.zip')))
   for key,r in expected.items():
    if not key.startswith(container+'/'):continue
    member=key[len(container)+1:];raw=z.read(member)
    if hashlib.sha256(raw).hexdigest()!=r['source']['sha256']:raise ValueError('Original source SHA differs')
    p=OUT/'gc/restored'/c/key;p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():p.write_bytes(raw)
    aliases.append(dict(original=r['source'],replacement=asset(p)))
    d=trajectory_trc(raw) if r['format']=='trc' else trajectory_csv(raw,units='mm');names=[marker_key(n,a['source_code']) for n in d['names']]
    q=OUT/'gc/restored'/c/(r['source']['sha256']+'.npz')
    if not q.exists():np.savez_compressed(q,points=d['points'],source_values=d['source_values'],times=d['times'],source_times=d['times'],names=np.asarray(names),source_names=np.asarray(d['names']),valid=d['valid'],source_frame_ids=d['frames'],unlabelled_source_values=d.get('unlabelled_source_values',np.empty((len(d['times']),0))))
    if asset(q)['sha256']!=r['decoded']['sha256']:raise ValueError('Frozen decoded SHA differs: '+str(q))
    aliases.append(dict(original=r['decoded'],replacement=asset(q)))
   for member in z.namelist():
    if Path(member).name.lower()=='forcepla.cal':
     raw=z.read(member);p=OUT/'gc/plate_metadata'/c/Path(member).name;p.parent.mkdir(parents=True,exist_ok=True)
     if not p.exists():p.write_bytes(raw)
     print('plate calibration',c,member,raw[:120],flush=True)
  print('restored',c,len(expected),'all source + decoded SHAs match',flush=True)
 write(OUT/('gc/restored_regression_aliases.json' if regression else 'gc/restored_aliases.json'),aliases)
if __name__=='__main__':
 import sys
 main(regression='--regression' in sys.argv)
