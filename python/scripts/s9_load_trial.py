"""X5 one trial, identical valid support for all three load chains."""
import argparse,time,traceback
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,DISK,read,write,asset,verify
from motiogen.evalkit.alignment.s9_load_observation import original_motion
from motiogen.evalkit.alignment.s9_load_native import reference_ik,so_jrf
from motiogen.evalkit.alignment.s9_load_k2 import degrade_and_fit
from motiogen.evalkit.alignment.core.s8_core2a_math import interpolate_segments,lowpass,differentiate,runs
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import key


def main(c,trial,mode="formal",prepare_only=False):
 import opensim as osim
 osim.Logger.removeFileSink();osim.Logger.setLevelString('error')
 start=time.monotonic()
 from motiogen.evalkit.alignment.core.s9_load_metrics import require_gc
 roster={}
 for x in read(OUT/'gc/observation_ledger_v2.json')['rows']:roster.setdefault(x['competition'],[]).append(x['trial'])
 require_gc(c,trial,roster)
 dest=OUT/('formal_gauge_v2' if mode=='formal' else 'pilots_gauge_v2')/c/trial;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'result.json').exists():
  done=read(dest/'result.json');verify(done['inputs']);verify(done['model']['model']);print('REUSE',c,trial,flush=True);return
 model=next(x for x in read(OUT/'models_gauge_v2/registry.json') if x['competition']==c)
 a=next(x for x in read(DISK/'outputs/20261128_grand_challenge_lowerlimb_cert_v1/registration.json')['actors'] if x['competition']==c);row=next(r for r in a['records'] if r['trial']==trial)
 raw=original_motion(row,a['config']);ob=next(r for r in read(OUT/'gc/observation_ledger_v2.json')['rows'] if r['competition']==c and r['trial']==trial);verify(ob['arrays'])
 with np.load(ob['arrays']['path']) as z:obs={k:z[k] for k in z.files}
 if not obs['eligible'].any():raise ValueError('no_strict_source_support')
 prior=OUT/'pilots_gauge_v2'/c/trial/'reference.npz'
 if mode=='formal' and prior.exists() and not (dest/'reference.npz').exists():
  (dest/'reference.npz').write_bytes(prior.read_bytes())
 source_valid=np.isfinite(raw.original_only()).all((1,2))
 if not (dest/'reference.npz').exists():
  t,n,q=reference_ik(model['model'],raw,dest/'reference_ik');np.savez_compressed(dest/'reference.npz',time=t,names=np.array(n),q=q)
 else:
  with np.load(dest/'reference.npz') as z:t=z['time'];n=z['names'].tolist();q=z['q']
 if prepare_only:
  from motiogen.evalkit.alignment.s9_load_native import read_storage
  _,nn,e=read_storage(dest/'reference_ik/reference_ik_marker_errors.sto');print(c,trial,'reference marker RMS mean/max',float(e[:,nn.index('marker_error_RMS')].mean()),float(e[:,nn.index('marker_error_RMS')].max()),flush=True);return
 if not (dest/'degraded/F_K.npz').exists():fk=degrade_and_fit(model,t,q,n,dest/'degraded',source_valid=source_valid)
 else:
  with np.load(dest/'degraded/F_K.npz') as z:fk={k:z[k] for k in z.files}
 qf=fk['q'][:,[fk['coordinate_names'].tolist().index(s) for s in n]]
 grid=np.arange(np.ceil(t[0]*250-1e-8),np.floor(t[-1]*250+1e-8)+1)/250
 finite=np.isfinite(q).all(1)&np.isfinite(qf).all(1)&source_valid
 qgrid=interpolate_segments(t,q,finite,grid);fgrid=interpolate_segments(t,qf,finite,grid)
 valid=np.isfinite(qgrid).all(1)&np.isfinite(fgrid).all(1)
 qgrid=lowpass(qgrid,valid,10)[0];fgrid=lowpass(fgrid,valid,10)[0]
 gold=interpolate_segments(obs['time'],obs['gold'],obs['eligible'],grid)
 support=valid&np.isfinite(gold).all((1,2))
 # Do not clip filtering excursions or bounded K failures.
 domain=read(model['model_contract'])['coordinates']
 for i,name in enumerate(n):
  lo,hi=domain[name]['range'];support&=(qgrid[:,i]>=lo-1e-10)&(qgrid[:,i]<=hi+1e-10)&(fgrid[:,i]>=lo-1e-10)&(fgrid[:,i]<=hi+1e-10)
 gold=lowpass(gold,support,10)[0]
 engine=NativeDemand(model['model']['path'],n);qd,qdd,edge=differentiate(fgrid,grid,valid)
 poly=np.full((len(grid),2,4,3),np.nan)
 markers=[[engine.model.getMarkerSet().get('GC_'+side+name) for name in ('heel','midfootsuperior','midfootlateral','toe')] for side in ('l','r')]
 shapes=dict(required=(6,),joint_moments=(len(engine.joints),3),joint_points=(len(engine.joints),3),COM=(3,))
 data={k:np.full((len(grid),)+s,np.nan) for k,s in shapes.items()};failures=[]
 for i in np.flatnonzero(support&np.isfinite(qdd).all(1)):
  try:
   d=engine.demand(fgrid[i],qd[i],qdd[i],grid[i],check_id=False)
   for k in data:data[k][i]=d[k]
   for foot in range(2):
    for j,m in enumerate(markers[foot]):poly[i,foot,j]=engine.vec3(m.getLocationInGround(engine.state))
  except Exception as e:failures.append(dict(frame=int(i),reason=str(e)))
 support&=np.isfinite(data['required']).all(1)
 for k in ('required','joint_moments'):data[k]=lowpass(data[k],support,10)[0]
 # F_K geometry/contact only; independent calibration heights, no dynamic optical hints.
 active=np.min(poly[:,:,:,1]-np.asarray(ob['standing_y_m']),axis=2)<=.02
 z=dict(data,time=grid,polygons=poly,optical_contact=active,optical_valid=support,evaluation_support=support,foot_subtree=engine.foot_subtree)
 predictions,diag=predict_arrays(z,model['mass'],model['height'],configurations=[('minimum_joint_moment_temporal',.0001),('legacy',0.)],mu=.8,f_floor=.005)
 J=predictions[key('minimum_joint_moment_temporal',.0001)];L=predictions[key('legacy',0.)];support&=np.isfinite(J).all((1,2))&np.isfinite(L).all((1,2))
 from motiogen.evalkit.alignment.core.s8_core2a_predict import constraint_metrics
 constraints={}
 for label,w in [('J',J),('L',L)]:
  scores=[c for i in np.flatnonzero(support) for c in constraint_metrics(w[i],poly[i],active[i],.8)]
  constraints[label]={k:max((x[k] for x in scores),default=0.) for k in ('normal_violation','friction_violation','cop_outside_m','free_moment_bound_violation','inactive_nonzero')}
 diag.update(constraints=constraints,predictor_geometry='F_K native marker locations; static calibration height; no dynamic reference contact')
 np.savez_compressed(dest/'inputs.npz',time=grid,q_reference=qgrid,q_degraded=fgrid,gold=gold,J=J,L=L,support=support,polygons=poly,active=active,**data)
 segments=[]
 for index,(lo,hi) in enumerate(runs(support)):
  if hi-lo<6:segments.append(dict(index=index,frames=int(hi-lo),reason='insufficient_SO_spline_context'));continue
  ss=dict(index=index,frames=int(hi-lo),start_s=float(grid[lo]),end_s=float(grid[hi-1]),chains={})
  for name,coord,w in [('reference_gold',qgrid,gold),('degraded_gold',fgrid,gold),('degraded_J',fgrid,J),('degraded_L',fgrid,L)]:
   folder=dest/'SO'/str(index)/name;begin=time.monotonic()
   try:health=so_jrf(model['model'],grid[lo:hi],n,coord[lo:hi],w[lo:hi],folder);ss['chains'][name]=dict(health=health,seconds=time.monotonic()-begin,folder=str(folder))
   except Exception as e:ss['chains'][name]=dict(error=str(e),traceback=traceback.format_exc(),seconds=time.monotonic()-begin,folder=str(folder))
   print(c,trial,index,name,ss['chains'][name].get('health',ss['chains'][name].get('error')),flush=True)
  segments.append(ss)
 result=dict(mode=mode,source_original_complete_frames=int(source_valid.sum()),competition=c,trial=trial,subject=ob['subject'],family=ob['family'],source_eligible_frames=ob['strict_frames'],common_grid_frames=int(support.sum()),frames=len(grid),segments=segments,native_demand_failures=failures,prediction=diag,elapsed_seconds=time.monotonic()-start,inputs=asset(dest/'inputs.npz'),model=model,qualification=False)
 write(dest/'result.json',result);print('DONE',c,trial,result['elapsed_seconds'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--competition',required=True,choices=['1','3','4','5','6']);p.add_argument('--trial',required=True);p.add_argument('--mode',choices=['pilot','formal'],default='formal');p.add_argument('--prepare-only',action='store_true');a=p.parse_args();main(a.competition,a.trial,a.mode,a.prepare_only)
