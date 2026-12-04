"""Ledger B: explicit development rows only, no generation or K fitting."""
import json
import os
from pathlib import Path
import sys
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset,write_new
from motiogen.evalkit.alignment.core.task_domain import geometric_screen,clip_counts,aggregate_clips
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.task_domain_sources import select_development,select_manifest,DevelopmentTrajectoryReader

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_pilot_subtalar_and_task_domain')
MANIFEST=OUT.parents[1]/'batch_runs/20261110_batch_main/evalkit/manifest_development.json'


def family(row,task):
    m=row['method'];tier=task['tier']
    if m in ('motionlcm','omnicontrol'):return 'reach/'+row['target_zone']
    if m=='primal':return 'continuation/family_'+str(task['family'])+'/'+tier
    return {'ardy':'streaming_root_path','chois':'official_OMOMO_window','closd':'native_root_goal_change','dart':'native_goal_reaching'}[m]+'/'+tier


def main():
    os.chdir(OUT);dest=OUT/'task_domain';dest.mkdir(exist_ok=False)
    denied=install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v2.json')),dest/'denied.jsonl')
    rows,specs,selection=select_development(ROOT/'config/inference_tasks_20261109.json',ROOT/'config/inference_registration_20261109.json')
    selected,manifest_audit=select_manifest(MANIFEST,rows)
    write_new(dest/'registration.json',dict(selection=selection,manifest=manifest_audit,
        scope='Only explicit development rows in both original frozen table and independent development manifest; no held-out row payload decode.',
        thresholds=dict(knee_geometric_deg=140,hip_flexion_proxy_deg=[-30,120]),
        hip_proxy='Position-derived pelvis up (pelvis to registered spine), orthogonal right-hip minus left-hip lateral, forward=up cross right. Not exact Rajagopal coordinates.',
        point_channels='Canonical native point output; DART independent point channel; HumanML decoded position channels. No parameter-FK substitution or full-SE3 claim.',
        grouping='method x registered task family/target zone, with legacy/added tier retained for non-reach methods; PRIMAL family retained.',
        clip_definition='Each registered output trajectory, including each PRIMAL switch output; original generation-row counts reported separately.',
        no_baseline_fits=True,kimodo='deck_recheck is not an explicit development label; not admitted.'))
    reader=DevelopmentTrajectoryReader(selected);records=[];chunks=defaultdict(list);offsets=defaultdict(lambda:[0]);groups=defaultdict(list)
    for i,row in enumerate(selected):
        m=row['method'];task=specs[m]['tasks'][row['task_id']];fam=family(row,task)
        record=dict(id=row['id'],method=m,task_family=fam,task_id=row['task_id'],condition=row['condition'],split='development')
        try:
            data=reader.open(row);values=geometric_screen(data['joints'],data['joint_names']);counts=clip_counts(values);n=len(data['joints'])
            record.update(status='readable',frames=n,counts=counts,source=reader.opened[-1],fps=float(data['fps']),
                angle_array_interval=[offsets[m][-1],offsets[m][-1]+n])
            offsets[m].append(offsets[m][-1]+n);chunks[m].append(values)
        except (OSError,ValueError,KeyError) as e:
            record.update(status='unavailable',frames=None,reason=type(e).__name__+': '+str(e))
        records.append(record);groups[m,fam].append(record)
        if (i+1)%100==0:print(json.dumps(dict(processed_development_clips=i+1,total=len(selected))),flush=True)
    array_refs={}
    for m,parts in chunks.items():
        p=dest/(m+'_geometric_angles.npz');np.savez_compressed(p,clip_offsets=offsets[m],**{k:np.concatenate([r[k] for r in parts]) for k in parts[0]});array_refs[m]=asset(p)
    for r in reader.opened:verify_asset(dict(path=r['resolved'],sha256=r['sha256']))
    result=dict(groups=[dict(method=m,task_family=fam,**aggregate_clips(rs)) for (m,fam),rs in sorted(groups.items())],
        unavailable_methods=[dict(method='kimodo',reason='No explicit development rows; frozen registration assigns deck_recheck, which is not admitted.',
            registered_development_clips=0,readable_clips=None,frames=None,knee_fraction=None,hip_fraction=None)],
        generation_rows={m:sum(r['method']==m for r in rows) for m in specs},
        registered_output_clips={m:sum(r['method']==m for r in selected) for m in specs},
        records=write_new(dest/'clip_results.json',records),arrays=array_refs,
        access_audit=write_new(dest/'trajectory_access.json',reader.opened),selection=selection,manifest=manifest_audit,
        heldout_payload_decodes=0,heldout_trajectory_opens=0,actor_heldout_denials=denied,no_cross_family_pooled_average=True,
        all_known_exceedance_fractions_use_original_clip_frame_denominators=True,missing_or_unavailable_is_not_zero=True)
    write_new(dest/'result.json',result)
    print(json.dumps(dict(groups=len(groups),development_output_clips=len(selected),opened=len(reader.opened),unavailable=sum(r['status']!='readable' for r in records))),flush=True)


if __name__=='__main__':main()
