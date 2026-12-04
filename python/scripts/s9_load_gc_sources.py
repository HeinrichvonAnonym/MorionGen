"""Hash verified GC streams and authorized GRF archive members; no SO or ID."""
import io,zipfile,hashlib,re
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,DISK,read,write,asset,verify
from motiogen.evalkit.alignment.core.s9_load_metrics import require_gc,numeric_csv,knee_channels,support_reasons

CERT=DISK/'outputs/20261128_grand_challenge_lowerlimb_cert_v1'
PAIR=DISK/'outputs/20261128_grand_challenge_prescreen_v1/pairing_v2'


def main():
 reg=read(CERT/'registration.json');summary=read(CERT/'summary.json');stream_index=read(PAIR/'load_emg_streams.json')['rows']
 actors=[a for a in reg['actors'] if a['competition'] in ('1','3','4','5','6')];roster={a['competition']:a['retained_motions'] for a in actors}
 candidates={a['competition']:a['kinematic_PASS_knee_positive_overlap_trials'] for a in summary['actors'] if a['competition'] in roster}
 assert sum(map(len,roster.values()))==172 and sum(map(len,candidates.values()))==136
 refs=[asset(CERT/'registration.json'),asset(CERT/'summary.json'),asset(PAIR/'load_emg_streams.json')];grfs={};archives=read(ROOT/'config/evalkit_osim_alignment_v1/grand_challenge_sources_v1.json')['archives']
 for archive in archives:
  c=archive[0]
  if c not in roster:continue
  original=DISK/'datasets/grand_challenge_kneeloads_v1/files'/archive
  z=zipfile.ZipFile(original)
  def extract(current,chain):
   for member in current.namelist():
    if '__MACOSX' in member or not member.lower().endswith('_grf.csv'):continue
    trial=Path(member).name.lower().removesuffix('_grf.csv')
    matches=[t for t in candidates[c] if re.sub(r'_(\d+)$',r'\1',t)==re.sub(r'_(\d+)$',r'\1',trial)]
    if len(matches)!=1:continue
    trial=matches[0];require_gc(c,trial,roster);raw=current.read(member);sha=hashlib.sha256(raw).hexdigest();p=OUT/'gc/grf'/c/sha/(Path(member).name)
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():p.write_bytes(raw)
    grfs.setdefault((c,trial),[]).append(dict(source=asset(p),archive=str(original),chain=chain,member=member,header=raw.decode('utf-8-sig').splitlines()[0]))
  if c=='6':extract(z,[])
  for member in z.namelist():
   if member.startswith('Synchronized Motion') and member.endswith('.zip'):extract(zipfile.ZipFile(io.BytesIO(z.read(member))),[member])
  print('GRF collection',c,sum(k[0]==c for k in grfs),flush=True)
 rows=[]
 for a in actors:
  c=a['competition']
  for rec in a['records']:
   trial=rec['trial'];subject=require_gc(c,trial,roster);paired=trial in candidates[c]
   row=dict(competition=c,subject=subject,trial=trial,scope='lowerlimb7_layout1',paired_candidate=paired,reference=rec['source'],reference_state=str(CERT/a['unit']/'records'/trial/'states.npz'),phaseA_frames=rec['frames'])
   if not paired:row.update(eligible=False,reasons=['no_positive_knee_time_overlap']);rows.append(row);continue
   streams=[s for s in stream_index if s['competition']==c and trial in s['matched_optical_trials'] and s['preprocessing']=='synchronized' and s['match_basis'] in ('exact_normalized_source_trial_name','same_subject_action_index_separator_alias')]
   knee={s['source']['sha256']:s for s in streams if s['kind']=='measured_implant_load'}
   row['knee_sources']=[];row['EMG_sources']=[]
   for s in knee.values():
    verify(s['source']);refs.append(s['source']);raw=Path(s['source']['path']).read_bytes();names,data=numeric_csv(raw)
    representation='four_axial_cells' if ('Sensor1' in names or all(k in names for k in ('PM','AM','AL','PL'))) else 'etibia_six_axis'
    x=knee_channels(names,data,representation=representation,units='lbf')
    row['knee_sources'].append(dict(source=s['source'],member=s['member'],representation=representation,units='lbf_to_N',axial_axis=x['axial_axis'],norm_available=x['norm'] is not None,frames=len(data),time_start_s=float(x['time'][0]),time_end_s=float(x['time'][-1]),dt_median_s=float(np.median(np.diff(x['time']))),source_nonfinite=int((~np.isfinite(data)).sum())))
   for s in {s['source']['sha256']:s for s in streams if s['kind']=='EMG'}.values():
    verify(s['source']);refs.append(s['source']);row['EMG_sources'].append(dict(source=s['source'],member=s['member'],metadata=s['metadata']))
   gg=list({r['source']['sha256']:r for r in grfs.get((c,trial),[])}.values());row['GRF_sources']=gg
   reasons=support_reasons(trial,grf_present=bool(gg));reasons+=['ambiguous_knee_stream'] if len(knee)!=1 else []
   if len(gg)>1:reasons+=['multiple_distinct_sync_GRF_representations']
   row.update(eligible=False,reasons=reasons,source_clock_policy='original timestamps; no lag fit; publisher synchronization accuracy unverified',upper_strategy='fixed neutral upper body, not measured truth',family='walk' if any(k in trial for k in ('gait','crouch','bouncy','smooth','trunksway','medialthrust')) else 'squat' if 'squat' in trial else 'chair' if 'chair' in trial else 'other')
   rows.append(row)
 write(OUT/'gc/source_ledger.json',dict(rows=rows,original_members=1159,quarantined_members=54,competition2='FAIL_not_reinstated',retained=len(rows),paired=sum(r['paired_candidate'] for r in rows),GRF_found=sum(bool(r.get('GRF_sources')) for r in rows),source_only=True))
 write(OUT/'gc/source_input_hashes.json',list({r['path']:r for r in refs}.values()))
 for c in roster:
  rr=[r for r in rows if r['competition']==c and r['paired_candidate']];print(c,'paired',len(rr),'GRF',sum(bool(r['GRF_sources']) for r in rr),'first_header',next((r['GRF_sources'][0]['header'] for r in rr if r['GRF_sources']),None),flush=True)
if __name__=='__main__':main()
