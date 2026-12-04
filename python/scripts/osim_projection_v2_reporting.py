"""V2 geometry-domain screens and publication; never generates baseline clips."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from motiogen.evalkit.alignment.core._io import read,write_new,asset,verify_asset
from motiogen.evalkit.alignment.core.actor_projection_v2 import bend,unit,ProjectorV2
from motiogen.evalkit.alignment.core.actor_projection import IDS,Projector
from motiogen.evalkit.alignment.core.certification import distribution
from motiogen.evalkit.alignment.core.handoff_contract import FLAGS,CACHE_FIELDS,request_actor,HandoffRejected,target_fingerprint
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.projection_sources_v2 import FrozenPilotSourceV2,arrays

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_dev_actor_projection_pilot_v2')
CFG=ROOT/'config/evalkit_osim_alignment_v1'
ACTORS=('bvh/AirplaneRiveting/S01','andy/2274')


def axis_check():
    """Read-only ankle-circle compatibility, never an alternate calibration."""
    dest=OUT/'foot_axis_check_v2';dest.mkdir(exist_ok=False);reg=read(asset(OUT/'registration_v2.json'));result={}
    for actor in ACTORS:
        folder=OUT/actor.replace('/','__');source=FrozenPilotSourceV2(asset(OUT/'registration_v2.json'),actor,dest/(actor.replace('/','__')+'_access.jsonl'))
        freeze=read(asset(folder/'selected_freeze_v2.json'));source.enable_evaluation(freeze)
        projectors={'v1':Projector(source.actor['v1_freeze'],read(reg['v1_registration'])),'v2':ProjectorV2(freeze,reg)}
        circles={};data={};roles=[]
        for version,p in projectors.items():
            circles[version]={}
            for side,label in [('l','L'),('r','R')]:
                joint=next(j for j in p.fk.joints if j['name']=='ankle_'+side)
                moving=[a for a in joint['axes'] if a[2]=='ankle_angle_'+side and len(a[3])>1]
                assert len(moving)==1 and moving[0][0] and len(moving[0][3])==2
                x=np.tile([p.fk.defaults[p.fk.index[n]] for n in p.fk.free],(401,1));j=p.fk.fi['ankle_angle_'+side]
                x[:,j]=np.linspace(p.fk.lo[j],p.fk.hi[j],401)
                R,P=p.fk.canonical(x,p.segments);names=list(p.segments);j,f=names.index(label+'Shank'),names.index(label+'Foot')
                u=P[:,j]-P[:,f];w=np.einsum('nji,nj->ni',R[:,f],unit(u))
                axis=unit(np.cross(w[200]-w[0],w[400]-w[0]));axis*=1 if axis[2]>=0 else -1
                c=float(w[0]@axis);err=float(np.max(abs(w@axis-c)));assert err<1e-12
                circles[version][side]=dict(axis=axis.tolist(),projection=c,curve_plane_max=err,shank_length_m=float(np.linalg.norm(u[0])))
        for row in source.actor['motions']:
            r,old=source.load(row['motion_id']);A=r['frames'];roles.extend([row['role']]*len(A))
            for side,label in [('l','L'),('r','R')]:
                j,f=IDS[label+'Shank'],IDS[label+'Foot'];wa=np.einsum('nji,nj->ni',A[:,f,:3,:3],unit(A[:,j,:3,3]-A[:,f,:3,3]))
                valid=r['position_valid'][:,j]&r['position_valid'][:,f]&r['rotation_valid'][:,f]
                fk=projectors['v1'].fk
                standing=(old['q'][:,fk.index['knee_angle_'+side]]<=np.deg2rad(15))&(abs(old['q'][:,fk.index['hip_flexion_'+side]])<=np.deg2rad(15))
                data.setdefault(side+'_standing',[]).append(standing)
                for version in projectors:
                    c=circles[version][side];gap=np.arcsin(np.clip(wa@c['axis'],-1,1))-np.arcsin(c['projection'])
                    for metric,v in [('latitude_gap_deg',np.degrees(abs(gap))),('conditional_endpoint_chord_mm',2*np.sin(abs(gap)/2)*c['shank_length_m']*1000)]:
                        data.setdefault(version+'_'+side+'_'+metric,[]).append(np.where(valid,v,np.nan))
        data={k:np.concatenate(v) for k,v in data.items()};roles=np.array(roles)
        path=dest/(actor.replace('/','__')+'.npz');np.savez_compressed(path,roles=roles,**data)
        scopes={role:{version:{side:{group:{metric:distribution(data[version+'_'+side+'_'+metric][(roles==role)&mask])
            for metric in ('latitude_gap_deg','conditional_endpoint_chord_mm')} for group,mask in [('all',np.ones(len(roles),bool)),('v1_standing',data[side+'_standing'])]}
            for side in ('l','r')} for version in projectors} for role in ('calibration','validation')}
        source.verify_inputs();result[actor]=dict(circles=circles,scopes=scopes,arrays=asset(path))
    write_new(dest/'result.json',dict(actors=result,no_new_pose_solves=True,no_model_or_frame_updates=True,
        interpretation='Necessary compatibility for simultaneously holding A foot orientation and shank direction; includes frame conventions, not a bound on multi-objective endpoint fit error.'))


def screen_stats(values,valid,lo,hi):
    ok=valid&np.isfinite(values);outside=ok&((values<lo)|(values>hi))
    return dict(frames=len(values),valid_frames=int(ok.sum()),unobservable_frames=int((~ok).sum()),
                outside_frames=int(outside.sum()),fraction_all_frames=float(outside.mean()),
                fraction_valid_frames=float(outside[ok].mean()) if ok.any() else None,
                lower=lo,upper=hi),outside,ok


def gold_screen():
    dest=OUT/'gold_domain_screen_v2';dest.mkdir(exist_ok=False);reg=read(asset(OUT/'registration_v2.json'));actors={}
    for actor in ACTORS:
        folder=OUT/actor.replace('/','__');source=FrozenPilotSourceV2(asset(OUT/'registration_v2.json'),actor,dest/(actor.replace('/','__')+'_access.jsonl'))
        source.enable_evaluation(read(asset(folder/'selected_freeze_v2.json')));rows=[]
        for i,row in enumerate(source.actor['motions']):
            r,_=source.load(row['motion_id']);T=r['frames'];P=T[...,:3,3];channels={};flags={};valids={}
            for side,label in [('l','L'),('r','R')]:
                h,k,a=[IDS[label+n] for n in ('Thigh','Shank','Foot')]
                v=bend(P[:,h],P[:,k],P[:,a]);ok=r['position_valid'][:,[h,k,a]].all(1)
                channels['knee_'+side],flags['knee_'+side],valids['knee_'+side]=screen_stats(v,ok,0.,140.)
                long=np.einsum('nji,nj->ni',T[:,0,:3,:3],P[:,k]-P[:,h]);flex=np.degrees(np.arctan2(long[:,0],-long[:,1]))
                ok=r['position_valid'][:,[h,k]].all(1)&r['rotation_valid'][:,0]&(np.linalg.norm(long[:,:2],axis=1)>1e-10)
                channels['hip_flexion_proxy_'+side],flags['hip_flexion_proxy_'+side],valids['hip_flexion_proxy_'+side]=screen_stats(flex,ok,-30.,120.)
            unions={}
            for label,keys in [('knee_either',['knee_l','knee_r']),('hip_flexion_proxy_either',['hip_flexion_proxy_l','hip_flexion_proxy_r']),('any_screen',list(flags))]:
                hit=np.any([flags[k] for k in keys],axis=0);known=np.all([valids[k] for k in keys],axis=0)
                unions[label]=dict(outside_frames=int(hit.sum()),fraction_all_frames=float(hit.mean()),affected_clip=bool(hit.any()),
                    fully_observable_frames=int(known.sum()),unknown_frames=int((~known&~hit).sum()))
            path=dest/(actor.replace('/','__')+f'_{i:02d}.npz');np.savez_compressed(path,time=r['time'],**flags,**{k+'_valid':v for k,v in valids.items()})
            rows.append(dict(motion_id=row['motion_id'],role=row['role'],frames=len(P),channels=channels,unions=unions,flags=asset(path)))
        totals={}
        for role in ('all','calibration','validation'):
            selected=[r for r in rows if role=='all' or r['role']==role];n=sum(r['frames'] for r in selected)
            totals[role]=dict(frames=n,clips=len(selected),unions={key:dict(outside_frames=sum(r['unions'][key]['outside_frames'] for r in selected),
                fraction_all_frames=sum(r['unions'][key]['outside_frames'] for r in selected)/n,
                affected_clips=sum(r['unions'][key]['affected_clip'] for r in selected),affected_clip_fraction=sum(r['unions'][key]['affected_clip'] for r in selected)/len(selected)) for key in rows[0]['unions']})
        source.verify_inputs();actors[actor]=dict(records=rows,scopes=totals)
    write_new(dest/'result.json',dict(schema='gold-geometric-domain-screen-v2',actors=actors,
        scope='two development pilots only; per-motion frame and affected-clip denominators',
        qualification='geometric threshold screen, not equality between A long-axis angles and Rajagopal coordinates',
        unobservable_axial_hip_rotation_scored=False,heldout_reads=0,other_development_actors_read=0,task_side_not_pooled=True))


def compact_scope(s):
    return {k:s[k] for k in ('frames','convergence_fraction','fit_unresolved_frames','target_not_met_frames','target_met_fraction','pooled_position_mm','pooled_relative_rotation_deg','geometry','geometric_channels','boundary_frames')}


def task_unavailable():
    """Registration metadata only; no receipt/clip/text/seed is opened."""
    cfg=read(asset(CFG/'baseline_public_bindings_v1.json'));reg=read(cfg['world_registration']);rows=[]
    for obj in reg['objects']:
        if obj['method'] not in ('ardy','chois','closd','dart','kimodo','primal'):continue
        refs=[r for r in obj['fixtures'] if 'osim_actual_recordings/' in r['path']]
        if len(refs)!=1 or obj.get('partition')=='development':raise ValueError('Re-review the task registration before extending the screen')
        rows.append(dict(method=obj['method'],task_family=None,status='unable_to_statistically_evaluate',reason='no_explicit_development_partition_on_registered_fixture',
            registered_fixture_count=1,eligible_development_fixture_count=0,clips=None,frames=None,knee_over_140_frames=None,knee_over_140_fraction=None,
            affected_clips=None,affected_clip_fraction=None,unopened_fixture_registration=refs[0],task_text_seed_positions_opened=False))
    doc=dict(schema='task-domain-screen-v2',source_registration=cfg['world_registration'],
        user_scope_decision='Only explicitly development-registered samples; all others must be marked unavailable.',
        rows=rows,actual_task_files_read=0,global_development_corpus_searched=False,
        interpretation='Each row is method x unavailable task-family; missing authorization metadata is not a zero-exceedance result. No gold/task pooled average.')
    path=OUT/'task_domain_screen_v2.json'
    if path.exists():
        if read(asset(path))!=doc:raise ValueError('Task scope ledger changed')
    else:write_new(path,doc)


def publish():
    regref=asset(OUT/'registration_v2.json');reg=read(regref);old=read(asset(CFG/'a_to_k_skeleton_contract_v1.json'))
    contract=copy.deepcopy(old);registry=copy.deepcopy(read(old['target_registry']));actors={}
    for row in registry['actors']:
        row.update(version='v2',receipt=None,state='heldout_test_sealed' if row['partition']=='heldout_test' else 'target_not_ready')
    for actor in reg['actors']:
        aid=actor['actor_id'];folder=OUT/aid.replace('/','__');freeze_ref=read(asset(folder/'selected_freeze_v2.json'));freeze=read(freeze_ref)
        audit_ref=asset(folder/'audit_v2/result.json');audit=read(audit_ref);native=read(audit['native_audit'])
        if audit['all_original_frames']!=read(actor['v1_evaluation'])['all_original_frames']:raise ValueError('Changed original denominator')
        if max(native[k] for k in ('native_export_position_max_m','native_export_matrix_max','canonical_position_max_m','canonical_matrix_max'))>1e-10:raise ValueError('Native audit failed')
        if len(native['records'])!=2*len(actor['motions']):raise ValueError('Both budgets require complete native audit')
        if any(r['constraint_satisfaction_fraction']!=1 or any(r['locked_coordinate_movement_rad'].values()) or r['coupling_max_error_rad']>1e-12 for r in native['records']):raise ValueError('Model domain or lock audit failed')
        evidence=[audit_ref,audit['native_audit']]
        for ref in audit['records']:
            m=read(ref);solved=read(m['source_solve']);evidence += [ref,m['states'],m['source_solve'],solved['checkpoints']['24'],solved['checkpoints']['120']]
        for ref in evidence+freeze['immutable_assets']:verify_asset(ref)
        display=copy.deepcopy(audit['scopes'])
        for role in display:display[role]['motions']=sum(r['role']==role for r in actor['motions'])
        summary=dict(actor_id=aid,version='v2',scopes=display,records=audit['records'],model_hashes_unchanged=True,
            native_audit=audit['native_audit'],full_ablation=audit_ref,
            domain_rows={role:{kind:compact_scope(audit['ablations']['v2_frames_120'][role][kind]) for kind in ('all','In-Domain','domain_bound_limited')} for role in ('calibration','validation')},
            ablation_summary={stage:{role:compact_scope(audit['ablations'][stage][role]['all']) for role in ('calibration','validation')} for stage in audit['ablations']})
        summary_ref=write_new(folder/'publication_summary_v2.json',summary)
        receipt=write_new(folder/'frozen_actor_receipt_v2.json',dict(schema='a-to-k-frozen-actor-v1',source_id=actor['source_id'],actor_id=aid,
            partition='development',version='v2',target_family=contract['target_family'],base_model=contract['base_model'],model_contract=contract['model_contract'],
            actor_certificate=actor['certificate'],m_a_native=actor['model'],m_k_actor=freeze['model'],head_neck_attachment=freeze['attachment'],mapping=freeze['mapping'],
            calibration_only=True,frozen=True,fixed_configuration_sha256=target_fingerprint(freeze['model']['path']),
            calibration_evidence=[regref,freeze_ref,*freeze['immutable_assets']],independent_validation=[summary_ref,*evidence],
            target_ready_scope='immutable v2 readout conventions and independent all-frame native audit; not universal pose accuracy',
            public_ROM_contract=actor['ROM_contract'],public_ROM_sets=actor['ROM_sets'],**FLAGS))
        next(e for e in registry['actors'] if e['actor_id']==aid).update(receipt=receipt,state='target_ready')
        actors[aid]=dict(receipt=receipt,evaluation=summary_ref,audit=audit_ref,freeze=freeze_ref)
    registry.update(version='v2',state='two_development_pilots_ready',v1_unchanged=asset(CFG/'k_actor_registry_v1.json'))
    registry_ref=write_new(CFG/'k_actor_registry_v2.json',registry)
    index=write_new(OUT/'handoff_index_v2.json',dict(schema='development-projection-pilot-index-v2',actors=actors,registration=regref,
        development_count=16,heldout_sealed_count=9,target_ready_count=2,global_A_qualified=False,other_development_runs=0,baseline_degradation_fits=0,dynamics_runs=0))
    contract.update(target_registry=registry_ref,active_actor_version='v2',v2_run_root=str(OUT),v1_contract=asset(CFG/'a_to_k_skeleton_contract_v1.json'))
    contract['v2_public_readout_channels']=dict(
        geometric={name+'_'+side+suffix:dict(units='degrees',requires_full_proximal_SO3=False,
            observable_when=('all three original joint positions valid and both long axes nondegenerate' if name!='ankle' else
                'shank and ankle positions valid; registered native foot-line valid (Andy: original reliable heel/toe eligibility; BVH: native foot direction); nondegenerate shank direction'),
            formula=('atan2(norm(cross(u,v)), dot(u,v)); unsigned bend' if name!='ankle' else 'asin(shank_up dot registered_foot_line_unit); geometric pitch from frozen native A geometry'))
            for side in ('l','r') for name,suffix in [('knee','_geometric_bend_deg'),('elbow','_geometric_bend_deg'),('ankle','_geometric_pitch_deg')]},
        signed_and_SO3='Original feature policy and proximal full-rotation masks unchanged; geometric channels confer no sparse axial rotation.',
        invalid_values='NaN with explicit finite-value denominators; never zero error',
        interpretation='Additional geometric readouts; not a claim of anatomical axes, exact target-coordinate equivalence or ROM pass.')
    contract['error_accounts']['projection_background'].update(status='two_development_v2_ablations_measured',pilot_index=index)
    cref=write_new(CFG/'a_to_k_skeleton_contract_v2.json',contract);gate=[]
    for row in contract['allowlist']:
        try:
            target=request_actor(cref,row['source_id'],row['actor_id'],row['motions'][0],actor_version='v2',solver_config=regref)
            hashes=dict(zip(CACHE_FIELDS,[target.admission.actor_certificate.sha256,target.admission.m_a_native.sha256,target.model.sha256,
                target.attachment.sha256,target.mapping.sha256,cref['sha256'],regref['sha256']]))
            gate.append(dict(actor_id=row['actor_id'],partition=row['partition'],state='target_ready',cache_key=target.cache_identity,cache_fields=hashes))
        except HandoffRejected as e:
            expected='heldout_test_sealed' if row['partition']=='heldout_test' else 'target_not_ready'
            if row['actor_id'] in ACTORS or e.reason!=expected:raise
            gate.append(dict(actor_id=row['actor_id'],partition=row['partition'],state=e.reason))
    write_new(OUT/'two_layer_gate_v2.json',dict(contract=cref,actors=gate,target_ready=2,heldout_sealed=9,development_unready=14))
    cfg=read(asset(CFG/'dashboard_closure_v1.json'))
    cfg['handoff'].update(contract=cref,solver_identity=regref,actor_version='v2',external_run_root=str(OUT),run_relative='__external_pilot_v2__')
    cfg['development_pilot']=dict(index=index,historical_roster_reader_disabled=True)
    pending=CFG/'dashboard_closure_v1.pending';pending.write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n');pending.replace(CFG/'dashboard_closure_v1.json')
    write_new(OUT/'publication_v2.json',dict(contract=cref,registry=registry_ref,index=index,dashboard=asset(CFG/'dashboard_closure_v1.json')))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['gold-screen','axis-check','task-unavailable','publish']);args=parser.parse_args()
    os.chdir(OUT);assert OUT.stat().st_dev!=ROOT.stat().st_dev
    contract=read(asset(CFG/'a_to_k_skeleton_contract_v1.json'));denied=install_heldout_read_seal(contract,OUT/'denied_reporting.jsonl')
    if args.phase=='gold-screen':gold_screen()
    elif args.phase=='axis-check':axis_check()
    elif args.phase=='task-unavailable':task_unavailable()
    else:publish()
    for ref in read(asset(OUT/'registration_v2.json'))['protected_v1_assets']:verify_asset(ref)
    write_new(OUT/('completed_'+args.phase+'.json'),dict(denied_heldout=denied,v1_unchanged=True))


if __name__=='__main__':main()
