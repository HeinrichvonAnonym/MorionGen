"""Source frame-number comparison of synchronized Tz to device Nmm moments."""
import csv
import numpy as np
from pathlib import Path
from motiogen.evalkit.alignment.s9_load_access import OUT,DISK,read,write,asset
from motiogen.evalkit.alignment.s9_load_observation import original_motion
from motiogen.evalkit.alignment.core.s9_load_metrics import numeric_csv
from motiogen.evalkit.alignment.c3d_points import parameters
from motiogen.evalkit.alignment.s8_core1_c3d import numeric


def main():
 reg=read(DISK/'outputs/20261128_grand_challenge_lowerlimb_cert_v1/registration.json');ledger=read(OUT/'gc/source_ledger.json')['rows'];aliases={x['original']['path']:x['replacement'] for x in read(OUT/'gc/restored_aliases.json')};rows=[]
 for c,prefix in [('3','SC'),('4','jw'),('5','PS')]:
  actor=next(a for a in reg['actors'] if a['competition']==c);rec=next(r for r in actor['records'] if r['family']=='2legsquat');source=next(r for r in ledger if r['competition']==c and r['trial']==rec['trial']);root=OUT/'gc/raw_force_audit'/c
  p=next(p for p in root.iterdir() if p.suffix.lower()=='.csv');lines=p.read_text().splitlines();rows0=list(csv.reader(lines));stop=next((i for i in range(5,len(rows0)) if not rows0[i]),len(rows0));raw=np.array([[float(x) if x else np.nan for x in r[:29]] for r in rows0[5:stop]])
  # Bind Device Frame to the original optical frame ID/time, not waveform lag.
  with np.load(aliases[rec['decoded']['path']]['path']) as z:ids=z['source_frame_ids'];tt=z['times'];hz=120.;origin=float(tt[0]-(ids[0]-1)/hz)
  rt=origin+(raw[:,0]-1)/hz+raw[:,1]/1200
  n,sync=numeric_csv(Path(source['GRF_sources'][0]['source']['path']).read_bytes());st=sync[:,0];okay=(st>=rt[0])&(st<=rt[-1]);st=st[okay];v=sync[okay]
  rv=np.column_stack([np.interp(st,rt,raw[:,i]) for i in range(raw.shape[1])]);params=parameters((root/(prefix+'_2legsquat1.c3d')).read_bytes(),allow_empty=True);centers=numeric(params['FORCE_PLATFORM:CORNERS']).transpose(2,1,0).mean(1)
  errors=[];force=[]
  for k in range(3):
   f=v[:,[n.index(a+str(k+1)) for a in ('Fx','Fy','Fz')]];cp=v[:,[n.index(a+str(k+1)) for a in ('COPx','COPy','COPz')]]
   # Published source ground force signs are used as declared in sync stream;
   # raw moment is plate reaction. Shift from physical plate center to COP.
   expected=(-rv[:,20+k*3+2]-((cp[:,0]-centers[k,0])*f[:,1]-(cp[:,1]-centers[k,1])*f[:,0]))*.001
   mask=f[:,2]>20
   errors.extend((expected[mask]-v[mask,n.index('Tz'+str(k+1))]).tolist())
   force.extend((abs(rv[:,11+k*3+2])-abs(f[:,2])).tolist())
  d=dict(competition=c,trial=rec['trial'],raw=asset(p),sync=source['GRF_sources'][0]['source'],raw_unit_row=rows0[4],raw_moment_unit='Nmm',sync_free_moment_unit='Nm',derivation='(-M_raw_z - cross(COP - plate_center,F_ground)_z)/1000',frame_clock_origin=origin,hz=hz,delay_fitted=False,loaded_samples=len(errors),Tz_error_rms_Nm=float(np.sqrt(np.mean(np.square(errors)))),Tz_error_max_Nm=float(np.max(abs(np.asarray(errors)))),vertical_force_rms_N=float(np.sqrt(np.mean(np.square(force)))))
  rows.append(d);print(d,flush=True)
 write(OUT/'gc/unit_frame_checks_v2.json',rows)
if __name__=='__main__':main()
