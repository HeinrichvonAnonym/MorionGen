"""Source-only panel registration after the user-authorized runtime extension.

Existing two pilots occupy worker slots until completion. No error-dependent
replacement or scientific parameter change is supported.
"""
import argparse,subprocess,time,os
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,DISK,read,write,asset
from motiogen.evalkit.alignment.core.s8_core2a_math import runs

def select():
 records=sorted(read(OUT/'gc/observation_ledger_v2.json')['rows'],key=lambda r:(r['competition'],r['trial']));ledger=[];chosen=[];keys=set()
 for r in records:
  with np.load(r['arrays']['path']) as z:t=z['time'];v=z['eligible'].copy()
  obs=DISK/'outputs/20261128_grand_challenge_lowerlimb_cert_v1'/('collection_'+r['competition']+'_layout_1')/'records'/r['trial']/'observability.npz'
  with np.load(obs) as z:count=z['original_reliable_count'];bn=z['body_names'].tolist()
  expected=np.array([3 if b=='Pelvis' and r['competition']=='1' else 4 if b in ('Pelvis','LFoot','RFoot') else 3 for b in bn]);v&=(count>=expected).all(1)
  lengths=[int(np.floor(t[b-1]*250+1e-8)-np.ceil(t[a]*250-1e-8)+1) for a,b in runs(v)]
  # Seven SO samples leave >=3 after censoring two derivative-edge samples
  # at each end; static SO remains at its unchanged step=2 (125 Hz).
  usable=sum(n for n in lengths if n>=14)
  row={k:r[k] for k in ('competition','subject','trial','family','strict_frames')};row.update(source_complete_frames=int(v.sum()),numerical_context_grid_frames=usable,numerical_eligible=usable>0);ledger.append(row)
  key=(r['subject'],r['family'])
  if usable and r['family'] in ('walk','squat','chair') and key not in keys:chosen.append(row);keys.add(key)
 write(OUT/'panel_selection.json',dict(selected=chosen,source_ledger=ledger,source_observed_records=sum(r['strict_frames']>0 for r in records),numerical_eligible_records=sum(r['numerical_eligible'] for r in ledger),budget_override=asset(OUT/'runtime_scope_addendum.json'),max_workers=2,sampling='first lexical subject/core-family after source completeness and fixed spline context; no load errors used',missing_subjects=sorted(set(('JW','SC','PS','DM'))-{r['subject'] for r in chosen})))
 print(chosen,flush=True)

def run(pids):
 selected=read(OUT/'panel_selection.json')['selected'];remaining=list(selected);active={};receipts=[];begin=time.monotonic()
 def alive(pid):
  try:os.kill(pid,0);return True
  except ProcessLookupError:return False
 while remaining or active or any(alive(pid) for pid in pids):
  external=sum(alive(pid) for pid in pids)
  for key,(p,r,log,handle) in list(active.items()):
   if p.poll() is None:continue
   handle.close();result=OUT/'formal_gauge_v2'/r['competition']/r['trial']/'result.json'
   row=dict(**r,status='completed' if p.returncode==0 else 'failed',exit_code=p.returncode,log=asset(log))
   if result.exists():row['result']=asset(result)
   receipts.append(row);del active[key];print(r['competition'],r['trial'],row['status'],flush=True)
  for r in list(remaining):
   pilot=OUT/'pilots_gauge_v2'/r['competition']/r['trial']/'result.json'
   if pilot.exists():receipts.append(dict(**r,status='pilot_reused',result=asset(pilot)));remaining.remove(r)
  slots=max(0,2-external-len(active))
  for r in list(remaining):
   if not slots:break
   # Never duplicate an in-flight pilot. The same two identities are frozen.
   if external and r['competition']=='3' and r['trial'] in ('sc_bouncy_og3','sc_2legsquat1'):continue
   remaining.remove(r);key=(r['competition'],r['trial']);log=OUT/'logs'/('panel_'+r['competition']+'_'+r['trial']+'.log');handle=log.open('x')
   p=subprocess.Popen(['bash',str(ROOT/'scripts/run_s9_load.sh'),str(ROOT/'python/scripts/s9_load_trial.py'),'--competition',r['competition'],'--trial',r['trial']],stdout=handle,stderr=subprocess.STDOUT)
   active[key]=(p,r,log,handle);slots-=1;print('START',*key,flush=True)
  if remaining or active or external:time.sleep(2)
 write(OUT/'panel_execution.json',dict(rows=receipts,elapsed_seconds=time.monotonic()-begin,workers=2,budget_extension_user_authorized=True,no_sample_replacements=True))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','run']);p.add_argument('--pilot-pids',nargs='*',type=int,default=[]);a=p.parse_args();select() if a.stage=='select' else run(a.pilot_pids)
