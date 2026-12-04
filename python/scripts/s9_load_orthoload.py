"""Audit original metadata denominator; read only VBR load payloads."""
from collections import Counter,defaultdict
import re
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import DISK,OUT,read,write,verify,asset
from motiogen.evalkit.alignment.load_sources import akf_channels
from motiogen.evalkit.alignment.core.s9_load_metrics import orthoload_identity,relaxed_baseline,same_day_baseline


def main():
 root=DISK/'datasets/orthoload_v1';manifest=read(root/'motion/manifest.json');rows=[];refs=[asset(root/'motion/manifest.json'),asset(root/'index.json')]
 original=read(root/'index.json')['trials'];assert len(original)==len(manifest['trials'])==1221
 for trial in manifest['trials']:
  tid=trial['trial_id'];assert original[tid]['implant']==trial['implant']
  if trial['implant']!='Vertebral Body Replacement':
   rows.append(dict(trial_id=tid,implant=trial['implant'],included=False,reason='internal_fixator_unused',payload_read=False));continue
  patient,day=orthoload_identity(tid)
  ref=dict(path=str(root/trial['akf_path']),sha256=trial['akf_sha256']);verify(ref);refs.append(ref)
  raw=(root/trial['akf_path']).read_bytes();text=raw.decode('latin1');channels=akf_channels(raw)
  if channels['units']!=['[s]','[N]','[N]','[N]','[N]','[Nm]','[Nm]','[Nm]','[0/1]']:raise ValueError('AKF_units')
  comments=re.findall(r'Comment #[12]\s*([^\r\n]*)',text);baseline,reason=relaxed_baseline(trial['labels'],comments)
  v=channels['values'];row=dict(trial_id=tid,implant=trial['implant'],included=True,patient=patient,day=day,labels=trial['labels'],comments=comments,source=ref,payload_read=True,frames=len(v),time_start_s=float(v[0,0]),time_end_s=float(v[-1,0]),unit='N',frame='publisher_bone_reporting_frame_not_motion_capture',force_norm_consistency_max_N=float(np.max(abs(np.linalg.norm(v[:,1:4],axis=1)-v[:,4]))),baseline_qualified=baseline,baseline_rejection=reason,mean_resultant_N=float(v[:,4].mean()),peak_resultant_N=float(v[:,4].max()))
  rows.append(row)
 vbr=[r for r in rows if r['included']];baselines=[r for r in vbr if r['baseline_qualified']];days=defaultdict(list)
 for r in vbr:
  try:b=same_day_baseline(r,baselines);den=float(np.mean([x['mean_resultant_N'] for x in b]));r.update(scorable=True,baseline_ids=[x['trial_id'] for x in b],relative_mean=r['mean_resultant_N']/den,relative_peak=r['peak_resultant_N']/den)
  except ValueError:r.update(scorable=False,baseline_ids=[],unscorable='same_patient_same_day_relaxed_standing_missing')
  days[(r['patient'],r['day'])].append(r)
 day_table=[dict(patient=p,day=d,records=len(rs),scorable=sum(r['scorable'] for r in rs),activities=sorted({r['labels'][0] for r in rs if r['labels']}),relaxed_title_candidates=[r['trial_id'] for r in rs if any(x.lower().startswith('standing relaxed') for x in r['labels'])],qualified_baselines=[r['trial_id'] for r in rs if r['baseline_qualified']]) for (p,d),rs in sorted(days.items())]
 summary=dict(original_records=len(rows),VBR_records=len(vbr),patients=dict(Counter(r['patient'] for r in vbr)),fixator_unused=len(rows)-len(vbr),patient_days=len(days),qualified_baselines=len(baselines),scorable=sum(r['scorable'] for r in vbr),title_relaxed_candidates=sum(any(x.lower().startswith('standing relaxed') for x in r['labels']) for r in vbr),per_day=day_table,wording='仅为 evalkit 测得量',comparison='not_run_without_qualified_same_day_baseline' if not baselines else 'pending',absolute_L5_truth=False)
 write(OUT/'orthoload/ledger.json',dict(rows=rows,summary=summary));write(OUT/'orthoload/input_hashes.json',refs);print({k:v for k,v in summary.items() if k!='per_day'})
if __name__=='__main__':main()
