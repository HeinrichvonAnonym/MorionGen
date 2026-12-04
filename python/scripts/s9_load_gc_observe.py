"""Audit every retained knee pair before load simulation, without residual gates."""
import numpy as np
from collections import Counter
from motiogen.evalkit.alignment.s9_load_access import OUT,DISK,read,write,asset
from motiogen.evalkit.alignment.s9_load_observation import original_motion,foot_points,plate_wrenches,observe,B
from motiogen.evalkit.alignment.c3d_points import parameters
from motiogen.evalkit.alignment.s8_core1_c3d import numeric
from motiogen.evalkit.alignment.core.s8_core2a_math import interpolate_segments,runs
from motiogen.evalkit.alignment.core.s9_load_metrics import support_reasons


def main():
 reg=read(DISK/'outputs/20261128_grand_challenge_lowerlimb_cert_v1/registration.json');source=read(OUT/'gc/source_ledger.json');rows=[]
 for actor in reg['actors']:
  c=actor['competition']
  if c=='2':continue
  static=next(r for r in actor['records'] if r['role']=='calibration' and 'static' in r['trial'])
  raw=original_motion(static,actor['config']);foot=foot_points(raw);good=np.isfinite(foot).all((1,2,3));standing=np.median(foot[good,:,:,1],axis=0);corners=None
  if c in ('3','4','5'):
   prefix={'3':'SC','4':'jw','5':'PS'}[c];p=OUT/'gc/raw_force_audit'/c/(prefix+'_2legsquat1.c3d');params=parameters(p.read_bytes(),allow_empty=True);corners=numeric(params['FORCE_PLATFORM:CORNERS']).transpose(2,1,0)*.001@B.T
  for rec in actor['records']:
   src=next(r for r in source['rows'] if r['competition']==c and r['trial']==rec['trial'])
   if not src['paired_candidate']:continue
   raw=original_motion(rec,actor['config']);foot=foot_points(raw);ref=src['GRF_sources'][0]['source'];tf,p,cp=plate_wrenches(ref,c)
   tg=raw.times;p=interpolate_segments(tf,p,np.isfinite(p).all((1,2)),tg);cp=interpolate_segments(tf,cp,np.isfinite(cp).all((1,2)),tg)
   z=observe(tg,foot,standing,p,cp,plate_corners=corners)
   k=src['knee_sources'][0];overlap=(tg>=k['time_start_s'])&(tg<=k['time_end_s'])
   reasons=support_reasons(rec['trial'],grf_present=True,has_complete_foot_assignment=True)
   # Source labels do not prove seat-off or absence of dynamometer/added load.
   if src['family']=='other' and not any(x in rec['trial'] for x in ('calfrise','1legstand')):reasons.append('noncore_task_support_not_certified')
   conditional=z['complete']&overlap
   strict=z['strict_complete']&overlap
   if reasons:conditional[:]=False;strict[:]=False
   z.update(eligible=strict,conditional_eligible=conditional)
   dest=OUT/'gc/observations_v2'/c/rec['trial'];dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'observations.npz',**z)
   intervals=[dict(first=int(lo),last=int(hi-1),start_s=float(tg[lo]),end_s=float(tg[hi-1]),frames=int(hi-lo)) for lo,hi in runs(strict)]
   row=dict(competition=c,subject=src['subject'],trial=rec['trial'],family=src['family'],frames=len(tg),strict_frames=int(strict.sum()),conditional_frames=int(conditional.sum()),strict_intervals=intervals,source_support_reasons=reasons,plate_geometry='native_C3D_corners' if corners is not None else 'no_footprint_strict_only_unique_stance_plus_independent_swing_clearance; dual_contact_COP_containment_diagnostic',code_counts={str(i):int((z['contact_code']==i).sum()) for i in (-1,0,1)},shared_plate_frames=int(z['shared_plate'].sum()),cross_plate_frames=int(z['cross_plate'].sum()),unknown_plate_frames=int(z['unassigned_plate'].sum()),arrays=asset(dest/'observations.npz'),static_template=static['source'],standing_y_m=standing.tolist(),eligible_without_residual_selection=bool(strict.any()))
   rows.append(row)
  print('observed',c,len([r for r in rows if r['competition']==c]),flush=True)
 write(OUT/'gc/observation_ledger_v2.json',dict(rows=rows,paired=136,strict_records=sum(r['strict_frames']>0 for r in rows),strict_frames=sum(r['strict_frames'] for r in rows),conditional_records=sum(r['conditional_frames']>0 for r in rows),conditional_frames=sum(r['conditional_frames'] for r in rows),all_observation_gates_precede_SO=True))
 print([(c,sum(r['strict_frames']>0 for r in rows if r['competition']==c),sum(r['conditional_frames']>0 for r in rows if r['competition']==c)) for c in ('1','3','4','5','6')])
if __name__=='__main__':main()
