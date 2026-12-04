"""Read-only first-frame/first-large-error check, before any v3.3 solve."""
from pathlib import Path
import sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset,write_new
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.projection_sources_v3_2 import ContinuitySource
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_s6_v3_3_blackout_break_refresh')
PRIOR=OUT.parent/'20261128_s6_v3_2_root_break_refresh'

def main():
    start=time.time()
    install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v3_2.json')),OUT/'preflight_denied.jsonl')
    reg=read(asset(PRIOR/'registration.json'))
    reg['source_access_registration']=write_new(OUT/'preflight_source_registration.json',read(reg['source_access_registration']))
    rr=write_new(OUT/'preflight_registration.json',reg)
    actor='andy/5521';p=PRIOR/'andy__5521';source=ContinuitySource(rr,actor,OUT/'preflight_access.jsonl')
    source.enable_evaluation(read(asset(p/'selected_freeze_v3_2.json')))
    audit=read(read(asset(p/'selected_audit.json')));rows=[]
    for ref in audit['records']:
        rec=read(ref)
        if rec['motion_id'] not in ('S3T1','S4T1'):continue
        r=source.load(rec['motion_id'],features=False)
        verify_asset(rec['states']);verify_asset(rec['errors'])
        with np.load(rec['states']['path'],allow_pickle=False) as z:ledger={k:z[k] for k in ('solver_status','source_break','source_break_reasons','warm_start')}
        with np.load(rec['errors']['path'],allow_pickle=False) as z:e=z['position_error_mm'][:,CANONICAL_BODIES.index('LUpperArm')].copy()
        def row(i):
            return dict(frame=int(i),time=float(r['time'][i]),LUpperArm_error_mm=float(e[i]) if np.isfinite(e[i]) else None,
                status=int(ledger['solver_status'][i]),source_break=bool(ledger['source_break'][i]),reasons=int(ledger['source_break_reasons'][i]),warm=bool(ledger['warm_start'][i]),
                position_valid=r['position_valid'][i].tolist(),rotation_valid=r['rotation_valid'][i].tolist())
        first={str(th):int(np.flatnonzero(e>th)[0]) if np.any(e>th) else None for th in (100,200,250)}
        indices=sorted({0,1,2,*[j for i in first.values() if i is not None for j in range(max(0,i-2),min(len(e),i+3))]})
        rows.append(dict(motion=rec['motion_id'],role=rec['role'],frames=len(e),v3_2_record=ref,body_names=CANONICAL_BODIES,first_error_exceeding_mm=first,
            first_source_break_frame=int(np.flatnonzero(ledger['source_break'])[0]) if np.any(ledger['source_break']) else None,windows=[row(i) for i in indices]))
    source.verify_inputs();assert len(rows)==2
    ref=write_new(OUT/'preflight_5521.json',dict(actor_id=actor,seconds=time.time()-start,diagnostic_thresholds_only_mm=[100,200,250],no_solver_or_initialization_change=True,rows=rows))
    reasons=[]
    for aid in ('andy/5521','andy/3327','andy/8410'):
        audit=read(read(asset(PRIOR/aid.replace('/','__')/'selected_audit.json')));counts={}
        for record_ref in audit['records']:
            for key,n in read(record_ref)['source_audit']['reasons'].items():counts[key]=counts.get(key,0)+n
        reasons.append(dict(actor=aid,counts=counts))
    write_new(OUT/'preflight_mask_reasons.json',dict(rows=reasons,
        mask_events=sum(r['counts']['root_or_whole_person_mask_change'] for r in reasons),
        kinematic_events=sum(n for r in reasons for key,n in r['counts'].items() if key!='root_or_whole_person_mask_change')))
    print(ref)
    for r in rows:print(r['motion'],r['first_error_exceeding_mm'],r['first_source_break_frame'],r['windows'][0])

if __name__=='__main__':main()
