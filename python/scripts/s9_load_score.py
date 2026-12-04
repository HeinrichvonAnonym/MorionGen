"""Same-support knee comparisons and EMG timing; failed SO is never a valid force."""
import argparse
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import OUT,read,write,asset,verify
from motiogen.evalkit.alignment.s9_load_native import read_storage
from motiogen.evalkit.alignment.core.s8_core2a_math import interpolate_segments,lowpass
from motiogen.evalkit.alignment.core.s9_load_metrics import numeric_csv,knee_channels,joint_reaction,paired_metrics,so_failed_times,emg_envelope,timing_description
CHAINS=('reference_gold','degraded_gold','degraded_J','degraded_L')
EMG_MAP={'semimem':('semimem',),'bifem':('bflh','bfsh'),'vasmed':('vasmed',),'vaslat':('vaslat',),'rf':('recfem',),'medgas':('gasmed',),'latgas':('gaslat',),'tfl':('tfl',),'tibant':('tibant',),'peronl':('perlong',),'soleus':('soleus',),'addmagnus':('addmagDist','addmagIsch','addmagMid','addmagProx'),'gmax':('glmax1','glmax2','glmax3'),'gmed':('glmed1','glmed2','glmed3'),'sartorius':('sart',)}


def main(c,trial,mode='formal'):
 dest=OUT/{'formal':'formal_gauge_v2','pilot':'pilots_gauge_v2','antialias':'aa_gauge_v2'}[mode]/c/trial;r=read(dest/'result.json');src=next(x for x in read(OUT/'gc/source_ledger.json')['rows'] if x['competition']==c and x['trial']==trial);ks=src['knee_sources'][0];verify(ks['source']);names,values=numeric_csv(Path(ks['source']['path']).read_bytes());knee=knee_channels(names,values,representation=ks['representation'],units='lbf')
 verify(r['inputs'])
 with np.load(r['inputs']['path']) as z:grid=z['time'];support=z['support'];active=z['active'];context=z['score_context_valid'] if 'score_context_valid' in z.files else np.ones(len(grid),bool)
 gold={}
 for field in ('norm','axial'):
  if knee[field] is not None:
   values=interpolate_segments(knee['time'],knee[field][:,None],np.isfinite(knee[field]),grid)
   gold[field]=lowpass(values,support&np.isfinite(values).all(1),10)[0][:,0]
 ob=next(x for x in read(OUT/'gc/observation_ledger_v2.json')['rows'] if x['competition']==c and x['trial']==trial)
 verify(ob['arrays'])
 with np.load(ob['arrays']['path']) as z:source_time=z['time'];source_contact=z['contact_code']
 emg=[]
 for source in src['EMG_sources']:
  verify(source['source']);ns,x=numeric_csv(Path(source['source']['path']).read_bytes())
  try:env=emg_envelope(x[:,0],x[:,1:]);emg.append((ns[1:],x[:,0],env,source['source']))
  except ValueError as e:emg.append(dict(reason=str(e),source=source['source']))
 segments=[];emgrows=[];bw=r['model']['mass']*9.80665;side=r['model']['side'];frames=0
 for seg in r['segments']:
  row={k:seg[k] for k in ('index','frames')};row['chains']={};loads={};health={};activation={};chain_valid={};common=None
  if 'chains' not in seg:row['reason']=seg['reason'];segments.append(row);continue
  for name in CHAINS:
   ch=seg['chains'][name]
   if 'error' in ch:row['chains'][name]=dict(error=ch['error']);continue
   folder=Path(ch['folder']);tt,nn,v=read_storage(folder/'jrf/reaction_jrf_ReactionLoads.sto');jr=joint_reaction(nn,v,'walker_knee_'+side,'tibia_'+side)
   fail=so_failed_times((folder/'native.log').read_text());failed=np.any(abs(tt[:,None]-fail[None,:])<1e-6,axis=1) if len(fail) else np.zeros(len(tt),bool)
   if common is None:common=tt.copy();ok=~failed
   else:
    if not np.array_equal(tt,common):raise ValueError('chain_SO_time_grid_mismatch')
    ok&=~failed
   chain_valid[name]=~failed
   loads[name]=jr;health[name]={**ch['health'],'SO_failure_messages':len(fail),'SO_failure_fraction':float(failed.mean()),'native_output_samples':len(tt)}
   at,an,av=read_storage(folder/'so/so_so_activation.sto');activation[name]=(at,an,av)
  if len(loads)!=4:row['reason']='chain_failure_no_common_comparison';segments.append(row);continue
  # Exclude first/last two native 125 Hz samples from spline derivative context.
  edge=np.ones(len(common),bool);edge[:2]=False;edge[-2:]=False;ok&=edge
  ix=np.rint((common-grid[0])*250).astype(int)
  if np.any(ix<0) or np.any(ix>=len(grid)) or np.max(abs(common-grid[ix]))>1e-8:raise ValueError('source_native_SO_clock_mismatch')
  context_ok=context[ix];ok&=context_ok
  measured={k:interpolate_segments(grid,v[:,None],support&np.isfinite(v),common)[:,0] for k,v in gold.items()}
  finite=np.logical_and.reduce([np.isfinite(v) for v in measured.values()]);ok&=finite
  row.update(common_native_samples=len(common),common_success_samples=int(ok.sum()),SO_failed_any_chain_samples=int((~np.logical_and.reduce([~np.any(abs(common[:,None]-so_failed_times((Path(seg['chains'][n]['folder'])/'native.log').read_text())[None,:])<1e-6,axis=1) for n in CHAINS])).sum()),edge_censored_samples=int((~edge).sum()),window_kind='censored_support_window_not_complete_gait_cycle')
  row['filter_context_censored_samples']=int((~context_ok).sum())
  source_ix=np.clip(np.searchsorted(source_time,common),0,len(source_time)-1);counts=(source_contact[source_ix]==1).sum(1)
  row['single_support_samples']=int((counts==1).sum());row['double_support_samples']=int((counts==2).sum());row['dominant_support']='single' if (counts==1).sum()>(counts==2).sum() else 'double'
  frames+=int(ok.sum())
  for name in CHAINS:
   row['chains'][name]=dict(health=health[name],successful_common={},all_finite_output_diagnostic={})
   for field,y in measured.items():
    p=loads[name]['norm' if field=='norm' else 'compression']
    if ok.sum()>=3:row['chains'][name]['successful_common'][field]=paired_metrics(p[ok],y[ok],bw)
    m=edge&finite&context_ok
    if m.sum()>=3:row['chains'][name]['all_finite_output_diagnostic'][field]=paired_metrics(p[m],y[m],bw)
  for name in ('reference_gold','degraded_J','degraded_L'):
   at,an,av=activation[name]
   for entry in emg:
    if isinstance(entry,dict):continue
    ns,et,en,ref=entry
    for label,muscles in EMG_MAP.items():
     if label not in ns or any(m+'_'+side not in an for m in muscles):continue
     m=chain_valid[name]&edge&finite&context_ok&(common>=et[0])&(common<=et[-1])
     if m.sum()<3:continue
     a=np.mean(av[:,[an.index(x+'_'+side) for x in muscles]],axis=1);aa=np.interp(common[m],at,a);ee=np.interp(common[m],et,en[:,ns.index(label)])
     emgrows.append(dict(segment=seg['index'],chain=name,channel=label,denominator='own-chain successful SO samples, explicitly not common across chains',**timing_description(common[m],aa,ee)))
  segments.append(row)
 result=dict(competition=c,trial=trial,subject=r['subject'],family=r['family'],common_success_samples=frames,segments=segments,EMG=emgrows,EMG_unscorable=[x for x in emg if isinstance(x,dict)],axial_alignment='compression proxy -native tibia Y vs implant +Z; mounting rotation uncalibrated; not qualified vector alignment',norm_available='norm' in gold,not_anatomical_or_force_qualification=True,inputs=[asset(dest/'result.json'),ks['source']])
 write(dest/'scores.json',result);print('scored',c,trial,'common success',frames,'EMG',len(emgrows),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--competition',required=True);p.add_argument('--trial',required=True);p.add_argument('--mode',choices=['pilot','formal','antialias'],default='formal');a=p.parse_args();main(a.competition,a.trial,a.mode)
