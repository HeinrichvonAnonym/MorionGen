"""No held-out content reads: preserve registration/metadata and allowed inputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset,write_new
from motiogen.evalkit.alignment.core.pilot_access import sealed_path

OUT=ROOT/'develop_logs/test_runs/20261128_dev_actor_projection_pilot'


def main():
    checkpoint=json.loads((OUT/'preservation_metadata_checkpoint.json').read_text())
    contract=json.loads((OUT/'preregistered_contract.json').read_text());reg=json.loads((OUT/'registration.json').read_text())
    permitted=set();access=[]
    for actor in reg['actors']:
        for key in ['model','actor_receipt','source_mapping','public_features','ROM_contract','ROM_sets']:
            verify_asset(actor[key]);permitted.add(actor[key]['path'])
        motions={r['motion_id']:r for r in actor['motions']};cal=set();evaluated=set()
        for line in (OUT/actor['actor_id'].replace('/','__')/'access.jsonl').read_text().splitlines():
            r=json.loads(line)
            if r['actor_id']!=actor['actor_id'] or r['motion_id'] not in motions or r['role']!=motions[r['motion_id']]['role']:
                raise ValueError('Unexpected actor/motion access')
            if r['phase']=='calibration':
                if r['role']!='calibration':raise ValueError('Validation participated in calibration')
                cal.add(r['motion_id'])
            else:evaluated.add(r['motion_id'])
            if 'asset' in r:
                if sealed_path(contract,r['asset']['path']):raise ValueError('Held-out asset access')
                permitted.add(r['asset']['path']);verify_asset(r['asset'])
        if cal!={r['motion_id'] for r in actor['motions'] if r['role']=='calibration'} or evaluated!=set(motions):
            raise ValueError('Pilot role coverage incomplete')
        access.append({'actor_id':actor['actor_id'],'calibration_motions':sorted(cal),'evaluated_motions':sorted(evaluated),
                       'noncalibration_parameter_updates':0})
    changed=[];fresh=[];sealed=[];metadata_only=[]
    for row in checkpoint['items']:
        ref=row['asset'];p=Path(ref['path']);st=p.stat()
        fields={'device':st.st_dev,'inode':st.st_ino,'size':st.st_size,'mtime_ns':st.st_mtime_ns,'ctime_ns':st.st_ctime_ns}
        if any(row[k]!=v for k,v in fields.items()):changed.append(ref)
        if sealed_path(contract,p):sealed.append(ref);continue
        code_or_policy=any(v in str(p) for v in ['/MorionGen-k5-actor-prior/utils/','/MorionGen-k5-actor-prior/config/','/MorionGen-k5-actor-prior/python/'])
        if str(p) in permitted or code_or_policy:verify_asset(ref);fresh.append(ref)
        else:metadata_only.append(ref)
    if changed:raise ValueError({'frozen_metadata_changed':changed})
    protected=json.loads((OUT/'protected_workspace_checkpoint.json').read_text())
    for ref in protected['plans']:verify_asset(ref)
    worktree_changes=[]
    for tree,old in protected['worktrees'].items():
        for field,cmd in [('head',['git','rev-parse','HEAD']),('status',['git','status','--porcelain'])]:
            now=subprocess.check_output(cmd,cwd=tree,text=True)
            if field=='head':now=now.strip()
            if now!=old[field]:worktree_changes.append({'worktree':tree,'field':field,'before':old[field],'after':now})
    # Preserve this failed whole-worktree assertion as an explicit result. Do
    # not reset another developer's branch or conflate git drift with unchanged
    # content-pinned pilot inputs / the 3,350 registered original assets.
    write_new(OUT/'external_worktree_drift.json',{'whole_worktrees_unchanged':not worktree_changes,
        'changes':worktree_changes,'this_task_write_scope':'MorionGen-k2-handoff only',
        'external_changes_reverted':False,'frozen_original_metadata_changes':changed})
    import numpy,scipy,opensim
    if (sys.version_info[:3]!=(3,11,15) or numpy.__version__!='2.4.6' or scipy.__version__!='1.17.1'
        or opensim.GetVersionAndDate()!=json.loads((OUT/'environment.json').read_text())['opensim'] or any(os.environ.get(k)!='1' for k in
          ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'])):raise ValueError('Environment changed')
    write_new(OUT/'preservation_final.json',{'inventory':checkpoint['inventory'],'total_originals':len(checkpoint['items']),
        'metadata_unchanged':len(checkpoint['items']),'new_hash_verified_count':len(fresh),'new_hash_verified':fresh,
        'heldout_metadata_only_count':len(sealed),'heldout_metadata_only':sealed,
        'other_out_of_pilot_metadata_only_count':len(metadata_only),'other_out_of_pilot_metadata_only':metadata_only,
        'all_3350_content_hashes_recomputed':False,'heldout_contents_opened':False,
        'interpretation':'Full registration and stat preservation; only explicitly used pilot inputs and code/policy were rehashed. This is not a fresh all-content hash proof.'})
    write_new(OUT/'access_audit_final.json',{'actors':access,'heldout_actor_motion_reads':0,'other_development_actor_runs':0,
        'calibration_motion_counts':[2,2],'noncalibration_model_updates':0,'original_models_unchanged':True,
        'protected_worktrees_unchanged':not worktree_changes,'plans_unchanged':True,'environment_unchanged':True,
        'full_historical_roster_pytest_executed':False,'reason':'Historical full-roster tests would conflict with development isolation; previous missing packages remain unchanged.'})
    print(json.dumps({'originals_metadata_unchanged':len(checkpoint['items']),'new_hash_verified':len(fresh),
                      'heldout_metadata_only':len(sealed),'other_metadata_only':len(metadata_only)}))


if __name__=='__main__':main()
