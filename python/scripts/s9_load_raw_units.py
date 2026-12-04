"""Reproduce the explicit calibration force exemplars used by the unit audit."""
import argparse,io,zipfile,hashlib,re
from pathlib import Path
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,DISK,read,write,asset

def main():
 receipts=[]
 for archive in read(ROOT/'config/evalkit_osim_alignment_v1/grand_challenge_sources_v1.json')['archives']:
  c=archive[0]
  if c not in ('1','3','4','5'):continue
  path=DISK/'datasets/grand_challenge_kneeloads_v1/files'/archive;outer=zipfile.ZipFile(path)
  target={'1':'jw_2legsquat_1','3':'sc_2legsquat1','4':'jw_2legsquat1','5':'ps_2legsquat1'}[c]
  for member in outer.namelist():
   if not (member.startswith('Raw Motion') and member.endswith('.zip')):continue
   z=zipfile.ZipFile(io.BytesIO(outer.read(member)))
   for name in z.namelist():
    p=Path(name)
    if p.stem.lower()!=target or p.suffix.lower() not in ('.anc','.forces','.c3d','.csv') or '__MACOSX' in name:continue
    raw=z.read(name);dest=OUT/'gc/raw_force_audit'/c/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():assert dest.read_bytes()==raw
    else:dest.write_bytes(raw)
    receipts.append(dict(archive=str(path),chain=[member],member=name,source=asset(dest)))
 write(OUT/'gc/raw_force_source_receipts.json',receipts);print(len(receipts),'unit-source exemplars')
def check_trial_corners():
 import numpy as np
 from motiogen.evalkit.alignment.c3d_points import parameters
 from motiogen.evalkit.alignment.s8_core1_c3d import numeric
 from motiogen.evalkit.alignment.core.s9_load_metrics import require_gc
 from motiogen.evalkit.alignment.s9_load_access import verify
 source=read(OUT/'gc/source_ledger.json')['rows'];rows=[];archives=[]
 roster={c:[r['trial'] for r in source if r['competition']==c and r['paired_candidate']] for c in ('3','4','5')}
 normalize=lambda name:re.sub(r'_(\d+)$',r'\1',name.lower())
 for archive in read(ROOT/'config/evalkit_osim_alignment_v1/grand_challenge_sources_v1.json')['archives']:
  c=archive[0]
  if c not in roster:continue
  path=DISK/'datasets/grand_challenge_kneeloads_v1/files'/archive;ref=asset(path);archives.append(ref)
  prefix={'3':'SC','4':'jw','5':'PS'}[c];exemplar=OUT/'gc/raw_force_audit'/c/(prefix+'_2legsquat1.c3d')
  expected=numeric(parameters(exemplar.read_bytes(),allow_empty=True)['FORCE_PLATFORM:CORNERS'])
  found=set();outer=zipfile.ZipFile(path)
  for member in outer.namelist():
   if not (member.startswith('Raw Motion') and member.endswith('.zip')):continue
   z=zipfile.ZipFile(io.BytesIO(outer.read(member)))
   for name in z.namelist():
    p=Path(name)
    if p.suffix.lower()!='.c3d' or '__MACOSX' in name:continue
    matches=[trial for trial in roster[c] if normalize(trial)==normalize(p.stem)]
    if len(matches)!=1:continue
    trial=matches[0];require_gc(c,trial,roster);raw=z.read(name);found.add(trial)
    row=dict(competition=c,trial=trial,archive=ref,chain=[member],member=name,source_sha256=hashlib.sha256(raw).hexdigest(),exemplar=asset(exemplar))
    try:
     params=parameters(raw,allow_empty=True);corners=numeric(params['FORCE_PLATFORM:CORNERS']);units=params['POINT:UNITS'].strings()
     if units!=['mm']:raise ValueError('unregistered_plate_geometry_unit')
     error=float(np.max(abs(corners-expected)))*.001 if corners.shape==expected.shape else None
     row.update(status='identical' if error==0 else 'different',max_corner_error_m=error,corners_mm=corners.tolist())
    except (ValueError,KeyError) as e:row.update(status='unverified',reason=str(e))
    rows.append(row)
  rows.extend(dict(competition=c,trial=trial,status='native_C3D_not_available') for trial in roster[c] if trial not in found)
  verify(ref);print('Plate parameters',c,len(found),'/',len(roster[c]),flush=True)
 write(OUT/'gc/per_trial_plate_geometry.json',dict(rows=rows,archives=archives,selection_or_thresholds_changed=False,
  purpose='Read-only check of the collection-level plate geometry already used; no outcome-dependent panel replacement'))
 print('Plate geometry status', {s:sum(r['status']==s for r in rows) for s in sorted({r['status'] for r in rows})},flush=True)


def check_plate_assignment():
 import numpy as np
 from scipy.spatial import ConvexHull
 from motiogen.evalkit.alignment.c3d_points import parameters
 from motiogen.evalkit.alignment.s8_core1_c3d import numeric
 from motiogen.evalkit.alignment.s9_load_observation import B
 from motiogen.evalkit.alignment.s9_load_access import verify
 ledger={(r['competition'],r['trial']):r for r in read(OUT/'gc/observation_ledger_v2.json')['rows']};rows=[]
 def contained(corners,feet):
  plates=corners.transpose(2,1,0)*.001@B.T
  result=[]
  for plate in plates:
   h=ConvexHull(plate[:,[0,2]]);d=feet[:,:,:,[0,2]]@h.equations[:,:2].T+h.equations[:,2]
   result.append(np.all(d<=0,axis=(2,3)))
  return np.stack(result,axis=1)
 for r in read(OUT/'gc/per_trial_plate_geometry.json')['rows']:
  if 'corners_mm' not in r:continue
  ref=ledger[(r['competition'],r['trial'])]['arrays'];verify(ref);verify(r['exemplar'])
  with np.load(ref['path']) as z:feet=z['foot']
  original=numeric(parameters(Path(r['exemplar']['path']).read_bytes(),allow_empty=True)['FORCE_PLATFORM:CORNERS'])
  a=contained(original,feet);b=contained(np.asarray(r['corners_mm']),feet)
  rows.append(dict(competition=r['competition'],trial=r['trial'],frames=len(feet),foot_plate_predicates=a.size,
   changed_predicates=int((a!=b).sum()),changed_frames=int(np.any(a!=b,axis=(1,2)).sum()),max_corner_error_m=r['max_corner_error_m']))
 write(OUT/'gc/plate_assignment_consistency.json',dict(rows=rows,changed_predicates=sum(r['changed_predicates'] for r in rows),
  changed_frames=sum(r['changed_frames'] for r in rows),scope='Only the plate-geometry-dependent predicate is recomputed; all force, optical and source-support conditions stay fixed. No tolerance or new threshold.',
  source=asset(OUT/'gc/per_trial_plate_geometry.json')))
 print('Exact containment changes',sum(r['changed_predicates'] for r in rows),flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--check-trial-corners',action='store_true');p.add_argument('--check-plate-assignment',action='store_true');a=p.parse_args()
 check_trial_corners() if a.check_trial_corners else check_plate_assignment() if a.check_plate_assignment else main()
