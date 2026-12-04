"""Read-only S6 attribution; new diagnostics never update a frozen actor.

The source-only segmentation below is a REVIEW DRAFT, not a production policy.
It sees only adjacent upstream observations, never K residuals or future frames.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'utils'))
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,verify_asset,write_new
from motiogen.evalkit.alignment.core.development_projection_v3 import DEV_ACTORS
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.core.pilot_access import install_heldout_read_seal
from motiogen.evalkit.alignment.core.actor_projection import Projector,IDS
from motiogen.evalkit.alignment.core.causal_projection import CausalProjector
from motiogen.evalkit.alignment.core.actor_projection_v2 import bend
from motiogen.evalkit.alignment.core.temporal_audit import rotation_steps

DISK=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs')
S6=DISK/'20261128_s6_16dev_actor_projection';OUT=DISK/'20261128_s6_outlier_forensics'
FOCUS={'bvh/SlikWeaving/S01':['LUpperArm','RForearm'],
       'bvh/MasticCultivation/S02':['LForearm','RForearm'],
       'bvh/MasticCultivation/S01':['Pelvis','LThigh','RThigh','RUpperArm'],
       'bvh/LAB/S5':['RHand']}
BONES=[(s+a,s+b) for s in ('L','R') for a,b in [('Thigh','Shank'),('Shank','Foot'),('UpperArm','Forearm'),('Forearm','Hand')]]
ANCHORS=[('Pelvis','Thorax'),('Pelvis','LThigh'),('Pelvis','RThigh'),('Thorax','LUpperArm'),('Thorax','RUpperArm')]
DRAFT=dict(root_step_m=.5,root_speed_m_s=15.,pelvis_step_deg=60.,pelvis_speed_deg_s=1000.,
           body_step_deg=90.,body_speed_deg_s=2000.,coherent_body_count=3,
           rationale='Conservative engineering discontinuity candidates, NOT validated physiological impossibility limits. Absolute step AND rate; fixed before this audit scan. Review false positives using upstream data only.')


def distribution(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    if not len(x):return dict(n=0,rms=None,p50=None,p95=None,p99=None,p999=None,max=None)
    return dict(n=len(x),rms=float(np.sqrt(np.mean(x*x))),**dict(zip(('p50','p95','p99','p999'),map(float,np.percentile(x,[50,95,99,99.9])))),max=float(x.max()))


def scoped(actor):
    if actor not in DEV_ACTORS:raise PermissionError('Only the sixteen registered development actors')
    return S6/actor.replace('/','__')


def source_edges(source):
    """Each returned row is edge i -> i+1; absent endpoints stay NaN."""
    t=source['time'];dt=np.diff(t)
    if not np.isfinite(t).all() or np.any(dt<=0):raise ValueError('Invalid source clock')
    T=source['frames'];pv=source['position_valid'];rv=source['rotation_valid'];n=len(dt)
    root=np.linalg.norm(np.diff(T[:,0,:3,3],axis=0),axis=1);root[~(pv[:-1,0]&pv[1:,0])]=np.nan
    rot=np.full((n,len(CANONICAL_BODIES)),np.nan)
    for j in range(rot.shape[1]):
        good=rv[:-1,j]&rv[1:,j]
        if good.any():rot[good,j]=np.degrees(Rotation.from_matrix(T[:-1,j,:3,:3][good].transpose(0,2,1)@T[1:,j,:3,:3][good]).magnitude())
    changed=np.any(pv[:-1]!=pv[1:],1)|np.any(rv[:-1]!=rv[1:],1)
    any_obs=pv.any(1)|rv.any(1)
    return dict(dt=dt,root_step_m=root,root_speed_m_s=root/dt,body_step_deg=rot,body_speed_deg_s=rot/dt[:,None],
        mask_change=changed,any_observation=any_obs,position_valid=pv,rotation_valid=rv)


def source_cut_reasons(edges,policy=DRAFT):
    """No K values and no threshold fitted to the alarm ledger."""
    e=edges
    root=(e['root_step_m']>policy['root_step_m'])&(e['root_speed_m_s']>policy['root_speed_m_s'])
    pelvis=(e['body_step_deg'][:,0]>policy['pelvis_step_deg'])&(e['body_speed_deg_s'][:,0]>policy['pelvis_speed_deg_s'])
    bodies=((e['body_step_deg']>policy['body_step_deg'])&(e['body_speed_deg_s']>policy['body_speed_deg_s'])).sum(1)>=policy['coherent_body_count']
    reasons=dict(mask_change=e['mask_change'],large_root_step=root,large_pelvis_step=pelvis,coherent_large_body_step=bodies)
    reasons['cut']=np.logical_or.reduce(list(reasons.values()))
    return reasons


def segmented_derivatives(q,t,cut,observed):
    """Offline draft. Keep every frame; no differentiation across invalid data.

    Three or more observed frames are needed for two derivatives. Endpoints
    use one-sided differences inside their segment. Invalid rows are NaN.
    """
    n=len(t);start=np.r_[True,cut|(~observed[:-1])|(~observed[1:])];labels=np.cumsum(start)-1
    qd=np.full_like(q,np.nan);qdd=np.full_like(q,np.nan)
    starts=np.flatnonzero(start)
    for lo,hi in zip(starts,np.r_[starts[1:],n]):
        if hi-lo<3 or not observed[lo:hi].all():continue
        ids=np.arange(lo,hi)
        qd[ids]=np.gradient(q[ids],t[ids],axis=0);qdd[ids]=np.gradient(qd[ids],t[ids],axis=0)
    return qd,qdd,labels


class Evidence:
    def __init__(self):
        self.refs={};self.start=time.monotonic()
        summary=self.doc(asset(ROOT/'develop_logs/notes/20261128_s6_16dev_actor_projection.summary.json'))
        self.inventory={r['path']:r for r in self.doc(summary['artifact_index'])['artifacts']}
        self.reg=self.doc(summary['registration']);assert [a['actor_id'] for a in self.reg['actors']]==list(DEV_ACTORS)
        self.policy=self.doc(self.reg['protocol']);self.domain=self.doc(self.reg['model_contract'])
    def check(self,ref):
        verify_asset(ref);self.refs[ref['path']]=ref
    def doc(self,ref):
        self.check(ref);return read(ref)
    def ref(self,path):
        path=str(path);ref=self.inventory[path];self.check(ref);return ref
    def file(self,path):return self.doc(self.ref(path))
    def arrays(self,ref,keys=None):
        self.check(ref)
        with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in (keys or z.files)}
    def records(self,actor):
        folder=scoped(actor);row=next(a for a in self.reg['actors'] if a['actor_id']==actor)
        audit=self.file(folder/'audit/result.json');assert len(audit['records'])==len(row['motions'])
        for i,ref in enumerate(audit['records']):
            r=self.doc(ref);m=row['motions'][i];s=self.file(folder/f'source/record_{i:03d}.json')
            assert r['motion_id']==m['motion_id']==s['motion_id'] and r['role']==m['role']==s['role']
            if actor=='andy/5319':assert r['motion_id']!='S2T2'
            yield i,r,s
    def finish(self,phase):
        for ref in self.refs.values():verify_asset(ref)
        return write_new(OUT/(phase+'_preservation.json'),dict(assets=list(self.refs.values()),all_read_hashes_unchanged=True,heldout_payload_reads=0,
            original_v3_writes=0,elapsed_seconds=time.monotonic()-self.start))


def boundaries(q,names,domain):
    free=[n for n in names if not domain['coordinates'][n]['locked'] and not n.endswith('_beta')]
    hit={};masks={}
    for n in free:
        c=domain['coordinates'][n];v=q[:,names.index(n)];lo=abs(v-c['range'][0])<=1e-8;hi=abs(v-c['range'][1])<=1e-8
        hit[n]=dict(lower=int(lo.sum()),upper=int(hi.sum()),frames=len(q),lower_fraction=float(lo.mean()),upper_fraction=float(hi.mean()))
        masks[n]=lo|hi
    knee=np.logical_or.reduce([abs(q[:,names.index('knee_angle_'+s)]-domain['coordinates']['knee_angle_'+s]['range'][1])<=1e-8 for s in ('l','r')])
    upper=np.logical_or.reduce([v for n,v in masks.items() if n.startswith(('arm_','elbow_','pro_sup_','wrist_'))])
    torso=np.logical_or.reduce([v for n,v in masks.items() if n.startswith('lumbar_')])
    return hit,dict(knee_upper=knee,upper_limb=upper,lumbar=torso)


def geometry_values(s):
    T=s['frames'];pv=s['position_valid'];rv=s['rotation_valid'];result={}
    for a,b in BONES:
        i,j=IDS[a],IDS[b];v=np.linalg.norm(T[:,j,:3,3]-T[:,i,:3,3],axis=1);v[~(pv[:,i]&pv[:,j])]=np.nan;result[a+'->'+b]=v[:,None]
    for a,b in ANCHORS:
        i,j=IDS[a],IDS[b];v=np.einsum('nji,nj->ni',T[:,i,:3,:3],T[:,j,:3,3]-T[:,i,:3,3]);v[~(pv[:,i]&pv[:,j]&rv[:,i])]=np.nan;result[a+'->'+b]=v
    return result


def scan():
    ev=Evidence();allrows=[];alarmrows=[];calibration=[];speed={};geometries={};focus_records={};pool={}
    for actor in DEV_ACTORS:
        local=[];gparts={};calmeans={};calwithout={};actorpool={};selected=[]
        for index,r,sref in ev.records(actor):
            s=ev.arrays(sref['arrays']);z=ev.arrays(r['states'],['time','q','coordinate_names','solver_status','warm_start','target_transforms'])
            assert np.array_equal(z['time'],s['time']);t=z['time'];e=source_edges(s);cuts=source_cut_reasons(e);names=z['coordinate_names'].tolist()
            hit,groups=boundaries(z['q'],names,ev.domain);err=ev.arrays(r['errors'],['position_error_mm','relative_rotation_error_deg']);pe=err['position_error_mm']
            body={b:distribution(pe[:,j]) for j,b in enumerate(CANONICAL_BODIES)}
            knee_src=np.stack([bend(*(s['frames'][:,IDS[side+n],:3,3] for n in ('Thigh','Shank','Foot'))) for side in ('L','R')],axis=1)
            row=dict(actor_id=actor,index=index,motion_id=r['motion_id'],role=r['role'],frames=len(t),duration_s=float(t[-1]-t[0]),positions_mm=body,
                first_root_step_mm=float(e['root_step_m'][0]*1000) if np.isfinite(e['root_step_m'][0]) else None,
                first_pelvis_step_deg=float(e['body_step_deg'][0,0]) if np.isfinite(e['body_step_deg'][0,0]) else None,
                first_body_step_deg={b:float(e['body_step_deg'][0,j]) if np.isfinite(e['body_step_deg'][0,j]) else None for j,b in enumerate(CANONICAL_BODIES)},
                coordinate_saturation=hit,boundary_fractions={k:float(v.mean()) for k,v in groups.items()},
                source_geometric_knee_over_140_fraction=float((knee_src>140).any(1).mean()) if actor.startswith('bvh/') else None,
                status_counts={str(v):int((z['solver_status']==v).sum()) for v in (-1,0,1)},source_cut_candidates={k:int(v.sum()) for k,v in cuts.items()},
                body_rotation_valid_fraction=s['rotation_valid'].mean(0).tolist())
            local.append(row);allrows.append(row)
            if actor.startswith('bvh/'):
                vals=geometry_values(s)
                for k,v in vals.items():
                    gparts.setdefault((r['role'],k),[]).append(v)
                    if r['role']=='calibration':calmeans.setdefault(k,[]).append(np.nanmean(v,0));calwithout.setdefault(k,[]).append(np.nanmean(v[1:],0))
                if r['role']=='calibration':calibration.append(row)
            n=len(t)-1;first=np.arange(n)==0;change=e['mask_change']
            cohorts={'first_pair':first,'interior_stable_mask':~first&~change,'interior_mask_change':~first&change}
            vals={'root_speed_m_s':e['root_speed_m_s'],'pelvis_speed_deg_s':e['body_speed_deg_s'][:,0],
                **{b+'_speed_deg_s':e['body_speed_deg_s'][:,j] for j,b in enumerate(CANONICAL_BODIES)}}
            for co,m in cohorts.items():
                for key,v in vals.items():
                    actorpool.setdefault((co,key),[]).append(v[m]);pool.setdefault((actor.split('/')[0],co,key),[]).append(v[m])
            path=OUT/actor.replace('/','__');path.mkdir(exist_ok=True)
            np.savez_compressed(path/f'edges_{index:03d}.npz',time=t[1:],**e,**{'draft_'+k:v for k,v in cuts.items()})
            dyn=ev.arrays(r['dynamics']['arrays']);linear=[names.index(n) for n in ('pelvis_tx','pelvis_ty','pelvis_tz')]
            force=abs(dyn['raw_ID'][:,linear]).max(1);alarm=force>=10000
            if alarm.any():
                peak=int(dyn['indices'][np.argmax(force)]);j=int(np.argmax(force));windows=[]
                interior=(dyn['time']>t[0]+.1)&alarm
                for center in sorted(set([peak,*dyn['indices'][interior].tolist()])):
                    for k in range(max(0,center-2),min(len(t)-1,center+2)):
                        if any(w['pair']==k for w in windows):continue
                        valid=e['body_step_deg'][k];windows.append(dict(pair=k,dt_s=float(e['dt'][k]),source_root_step_mm=float(e['root_step_m'][k]*1000) if np.isfinite(e['root_step_m'][k]) else None,
                            source_body_step_deg={b:float(valid[h]) if np.isfinite(valid[h]) else None for h,b in enumerate(CANONICAL_BODIES)},
                            pv=s['position_valid'][k:k+2].tolist(),rv=s['rotation_valid'][k:k+2].tolist(),any_observation=e['any_observation'][k:k+2].tolist(),
                            status=z['solver_status'][k:k+2].tolist(),warm=z['warm_start'][k:k+2].tolist(),
                            target_max_coordinate_step_deg=float(abs(np.degrees(np.diff(z['q'][k:k+2,[i for i,n in enumerate(names) if n not in ('pelvis_tx','pelvis_ty','pelvis_tz')]],axis=0))).max()),
                            target_root_step_mm=float(np.linalg.norm(np.diff(z['target_transforms'][k:k+2,0,:3,3],axis=0))*1000),
                            draft_cut_reasons=[name for name,v in cuts.items() if name!='cut' and v[k]]))
                alarmrows.append(dict(actor_id=actor,motion_id=r['motion_id'],role=r['role'],peak_frame=peak,peak_time_s=float(t[peak]-t[0]),peak_N=float(force[j]),
                    peak_first100ms=bool(t[peak]-t[0]<=.1),sampled_mid_alarm_count=int(interior.sum()),mid_peak_N=float(force[dyn['time']>t[0]+.1].max()) if np.any(dyn['time']>t[0]+.1) else None,
                    sampled_alarm_frames=dyn['indices'][alarm].tolist(),windows=windows))
        speed[actor]={co:{key:distribution(np.concatenate(v)) for (c,key),v in actorpool.items() if c==co} for co in ('first_pair','interior_stable_mask','interior_mask_change')}
        if actor.startswith('bvh/'):
            geometry={}
            for key in calmeans:
                mean=np.mean(calmeans[key],0);without=np.mean(calwithout[key],0);item=dict(calibration_equal_motion_mean_m=mean.tolist(),calibration_without_first_mean_m=without.tolist(),first_frame_influence_mm=float(np.linalg.norm(mean-without)*1000),scopes={})
                for role in ('calibration','validation'):
                    v=np.concatenate(gparts[(role,key)]);item['scopes'][role]=dict(mean_m=np.nanmean(v,0).tolist(),deviation_from_frozen_calibration_mm=distribution(np.linalg.norm(v-mean,axis=1)*1000),
                        component_min_m=np.nanmin(v,0).tolist(),component_max_m=np.nanmax(v,0).tolist())
                geometry[key]=item
            geometries[actor]=geometry
        if actor in FOCUS:
            chosen=[r for r in local if r['role']=='calibration']
            val=sorted([r for r in local if r['role']=='validation'],key=lambda r:(-max(r['positions_mm'][b]['p95'] for b in FOCUS[actor]),r['motion_id']))[:2]
            focus_records[actor]=[dict(index=r['index'],motion_id=r['motion_id'],role=r['role'],score_bodies=FOCUS[actor]) for r in chosen+val]
        write_new(OUT/(actor.replace('/','__')+'_records.json'),local)
        print(json.dumps(dict(event='scanned',actor=actor,records=len(local),frames=sum(r['frames'] for r in local))),flush=True)
    overall={family:{co:{key:distribution(np.concatenate(v)) for (f,c,key),v in pool.items() if f==family and c==co} for co in ('first_pair','interior_stable_mask','interior_mask_change')} for family in ('bvh','andy')}
    write_new(OUT/'source_speed_distributions.json',dict(actors=speed,source_families=overall,normal_human_ground_truth_labels_available=False))
    write_new(OUT/'calibration_22_records.json',calibration);write_new(OUT/'geometry_consistency.json',geometries)
    write_new(OUT/'alarm_ledger.json',dict(alarms=len(alarmrows),peak_first100ms=sum(r['peak_first100ms'] for r in alarmrows),any_sampled_mid_alarm=sum(r['sampled_mid_alarm_count']>0 for r in alarmrows),records=alarmrows))
    write_new(OUT/'probe_selection.json',dict(selection='Both calibration motions plus top two validation motions by specified-body P95; diagnostic samples, not unbiased dataset estimates',actors=focus_records))
    ev.finish('scan')


def subset(s,ids):return {k:s[k][ids] for k in ('time','frames','position_valid','rotation_valid')}


def probe():
    ev=Evidence();selection=read(asset(OUT/'probe_selection.json'));rows=[];windows=[]
    for actor,chosen in selection['actors'].items():
        p=Projector(ev.file(scoped(actor)/'selected_freeze_v3.json'),ev.reg)
        conventions=ev.file(scoped(actor)/'target_v3/local_frame_conventions.json')
        for pick in chosen:
            i=pick['index'];r=ev.file(scoped(actor)/f'audit/record_{i:03d}.json');s=ev.arrays(ev.file(scoped(actor)/f'source/record_{i:03d}.json')['arrays']);z=ev.arrays(r['states'])
            pe=np.linalg.norm(z['target_transforms'][...,:3,3]-s['frames'][...,:3,3],axis=2)*1000
            score=np.max(pe[:,[IDS[b] for b in FOCUS[actor]]],axis=1)
            ids=np.unique(np.r_[0,1,np.linspace(2,len(score)-1,min(24,len(score)-2),dtype=int),np.argsort(-score,kind='stable')[:8]])
            src=subset(s,ids);cold=CausalProjector(p,ev.policy['causal_protocol'],'g1_locked_causal').step([f'cold_{j}' for j in ids],src)
            x0=z['q'][ids][:,[p.fk.index[n] for n in p.fk.free]];x1=cold['q'][:,[p.fk.index[n] for n in p.fk.free]]
            coldpe=np.linalg.norm(cold['target_transforms'][...,:3,3]-src['frames'][...,:3,3],axis=2)*1000
            data0=np.sum(p.residual(x0,src)**2,axis=1);data1=cold['data_objective'];_,J=p.residual(x1,src,True);e=p.residual(x1,src);g=np.einsum('nki,nk->ni',J,e)
            outward=((x1<=p.fk.lo+1e-8)&(g>0))|((x1>=p.fk.hi-1e-8)&(g<0))
            _,nativep,nativer=p.verify_native(x1)
            row=dict(actor_id=actor,motion_id=r['motion_id'],role=r['role'],index=i,sample_frames=ids.tolist(),n=len(ids),candidate_count=1,iterations=120,
                g1_status_counts={str(k):int((z['solver_status'][ids]==k).sum()) for k in (-1,0,1)},cold_status_counts={str(k):int((cold['solver_status']==k).sum()) for k in (-1,0,1)},
                data_objective_g1=distribution(data0),data_objective_cold=distribution(data1),cold_better_frames=int((data1<data0-1e-12).sum()),
                position_mm={b:dict(g1=distribution(pe[ids,j]),cold=distribution(coldpe[:,j])) for j,b in enumerate(CANONICAL_BODIES)},
                outward_bound_gradient={n:dict(frames=int(outward[:,j].sum()),absolute_gradient=distribution(abs(g[outward[:,j],j]))) for j,n in enumerate(p.fk.free)},
                local_frame_offset_deg={b:float(np.degrees(Rotation.from_matrix(v['rotation']).magnitude())) for b,v in conventions['segments'].items()},native_position_max_m=nativep,native_matrix_max=nativer)
            rows.append(row);dest=OUT/actor.replace('/','__')
            np.savez_compressed(dest/f'probe_{i:03d}.npz',indices=ids,time=src['time'],g1_q=z['q'][ids],cold_q=cold['q'],g1_position_mm=pe[ids],cold_position_mm=coldpe,data_objective_g1=data0,data_objective_cold=data1,gradient_cold=g,outward=outward)
            # Only one fixed 256-frame prefix per actor. Reset at frame 1;
            # following frames use the unmodified G1 state machine.
            if pick is chosen[0]:
                solver=CausalProjector(p,ev.policy['causal_protocol'],'g1_locked_causal');seq=[];limit=min(257,len(s['time']))
                for k in range(1,limit):seq.append(solver.step(['prefix'],subset(s,[k])))
                ledger={k:np.concatenate([v[k] for v in seq]) for k in seq[0]};ix=np.arange(1,limit)
                other=np.linalg.norm(ledger['target_transforms'][...,:3,3]-s['frames'][ix,...,:3,3],axis=2)*1000
                windows.append(dict(actor_id=actor,motion_id=r['motion_id'],start=1,stop=limit,frames=len(ix),source_first_edge=source_cut_reasons(source_edges(s))['cut'][0].item(),
                    position_mm={b:dict(g1=distribution(pe[ix,j]),reset_at_one=distribution(other[:,j])) for j,b in enumerate(CANONICAL_BODIES)},
                    g1_final_position_mm=pe[limit-1].tolist(),reset_final_position_mm=other[-1].tolist(),reset_unresolved=int((ledger['solver_status']!=1).sum())))
                np.savez_compressed(dest/'prefix_reset_probe.npz',indices=ix,**ledger)
            print(json.dumps(dict(event='probe',actor=actor,motion=r['motion_id'],frames=len(ids))),flush=True)
    write_new(OUT/'cold_probe_results.json',rows);write_new(OUT/'prefix_reset_results.json',windows);ev.finish('probe')


def prepare():
    import opensim,scipy
    ev=Evidence();expected=ev.doc(ev.reg['environment'])
    actual=dict(python=sys.executable,python_version=sys.version,opensim=opensim.GetVersionAndDate(),numpy=np.__version__,scipy=scipy.__version__,
        threads={k:os.environ[k] for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')})
    assert actual==expected
    write_new(OUT/'audit_registration.json',dict(baseline='47f0f230bcebbd52885b5778ad1e23bf361f1afb',actors=list(DEV_ACTORS),focus=FOCUS,environment=actual,
        draft_source_rule=DRAFT,rule_is_not_production=True,source_statistics='Every adjacent pair of 929 frozen native-A caches, valid endpoints only; first edges and mask transitions separate',
        cold_probe='Both calibrations + two highest specified-body P95 validation clips per focus actor, 24 uniform plus 8 largest-error frames and first two; single deterministic cold candidate120, same frozen model/domain/objective without temporal term',
        prefix_probe='Exactly first calibration motion per focus actor: frame1 through256, G1 begins at1; only history boundary changes; no retuning, no model or frame convention changes',
        scope='Read-only attribution; no complete motion refit, no calibration, no output-selected segmentation rule',inputs=list(ev.refs.values())))


def raw_calibration():
    """Only the 22 admitted BVH calibration members, via the legal adapter."""
    import zipfile
    from motiogen.evalkit.alignment import bvh_source
    ev=Evidence();rows=[]
    for a in ev.reg['actors']:
        if not a['actor_id'].startswith('bvh/'):continue
        scoped(a['actor_id']);motions=[r for r in a['motions'] if r['role']=='calibration'];assert len(motions)==2
        with zipfile.ZipFile(a['archive']) as archive:
            for m in motions:
                payload=archive.read(m['motion_id']);assert hashlib.sha256(payload).hexdigest()==m['payload_sha256']
                s=bvh_source.read(payload,m['motion_id']);r=s['reference']
                rot0=np.degrees(Rotation.from_matrix(r[0,:,:3,:3]).magnitude());rot1=np.degrees(Rotation.from_matrix(r[1,:,:3,:3]).magnitude())
                rows.append(dict(actor_id=a['actor_id'],motion_id=m['motion_id'],payload_sha256=m['payload_sha256'],frames=len(s['times']),
                    adapter_preserves_raw_frame_count=True,first_world_identity_rotation_nodes=int((rot0<1e-8).sum()),second_world_identity_rotation_nodes=int((rot1<1e-8).sum()),nodes=len(rot0),
                    first_local_angles_max_abs_deg=float(abs(np.degrees(s['angles_rad'][0])).max()),second_local_angles_max_abs_deg=float(abs(np.degrees(s['angles_rad'][1])).max()),
                    first_root_m=s['root_translation_m'][0].tolist(),second_root_m=s['root_translation_m'][1].tolist(),
                    local_length_temporal_range_max_mm=float(np.ptp(np.linalg.norm(s['local_positions_m'][:,1:],axis=2),axis=0).max()*1000),
                    first_nonroot_local_header_difference_max_mm=float(abs(s['local_positions_m'][0,1:]-s['header_offsets_m'][1:]).max()*1000),
                    external_generator_insertion_provenance_proved=False))
    write_new(OUT/'raw_calibration_source_check.json',rows);ev.finish('raw_calibration')


def prefix_followup():
    """Adaptive diagnostic selection, no parameter selection or full refit."""
    selected={
        'bvh/SlikWeaving/S01':'SlikWeaving/Beam_preparation/G01/SWPBS01G01R03.bvh',
        'bvh/LAB/S5':'EAWS/S5/S5P05R2.bvh',
        'bvh/MasticCultivation/S01':'MasticCultivation/Sweeping/S01/MCSWS01G01R06.bvh'}
    write_new(OUT/'followup_registration.json',dict(selected=selected,frames_per_motion=256,
        rationale='After cold probes, test the named high-error calibration/validation clips instead of only first-calibration negative controls. Same G1 and same frozen models. No tuning or production update.'))
    ev=Evidence();rows=[];geometry=[]
    for actor in DEV_ACTORS:
        if not actor.startswith('bvh/'):continue
        cal=[]
        for i,r,sref in ev.records(actor):
            if r['role']=='calibration':cal.append(ev.arrays(sref['arrays']))
        equal=len(cal[0]['time'])==len(cal[1]['time']) and np.array_equal(cal[0]['frames'],cal[1]['frames'])
        geometry.append(dict(actor_id=actor,calibration_pose_arrays_exactly_equal=equal,calibration_lengths=[len(s['time']) for s in cal],
            calibration_rotation_orthogonality_max=max(float(abs(s['frames'][...,:3,:3].transpose(0,1,3,2)@s['frames'][...,:3,:3]-np.eye(3)).max()) for s in cal),
            calibration_rotation_determinant_min=min(float(np.linalg.det(s['frames'][...,:3,:3]).min()) for s in cal)))
    for actor,motion in selected.items():
        p=Projector(ev.file(scoped(actor)/'selected_freeze_v3.json'),ev.reg)
        i,r,sref=next(row for row in ev.records(actor) if row[1]['motion_id']==motion);s=ev.arrays(sref['arrays']);z=ev.arrays(r['states'])
        solver=CausalProjector(p,ev.policy['causal_protocol'],'g1_locked_causal');seq=[];limit=min(257,len(s['time']))
        for k in range(1,limit):seq.append(solver.step(['prefix'],subset(s,[k])))
        ledger={k:np.concatenate([v[k] for v in seq]) for k in seq[0]};ix=np.arange(1,limit)
        before=np.linalg.norm(z['target_transforms'][ix,...,:3,3]-s['frames'][ix,...,:3,3],axis=2)*1000
        after=np.linalg.norm(ledger['target_transforms'][...,:3,3]-s['frames'][ix,...,:3,3],axis=2)*1000
        rows.append(dict(actor_id=actor,motion_id=motion,frames=len(ix),first_source_cut=source_cut_reasons(source_edges(s))['cut'][0].item(),
            position_mm={b:dict(g1=distribution(before[:,j]),reset_at_one=distribution(after[:,j]),g1_last64=distribution(before[-64:,j]),reset_last64=distribution(after[-64:,j])) for j,b in enumerate(CANONICAL_BODIES)},
            unresolved=int((ledger['solver_status']!=1).sum())))
        np.savez_compressed(OUT/actor.replace('/','__')/'followup_prefix.npz',indices=ix,**ledger)
        print(json.dumps(dict(event='followup_prefix',actor=actor,frames=len(ix))),flush=True)
    write_new(OUT/'followup_prefix_results.json',rows);write_new(OUT/'source_calibration_integrity.json',geometry);ev.finish('prefix_followup')


def true_runs(mask):
    edges=np.diff(np.r_[False,mask,False].astype(int));return list(zip(np.flatnonzero(edges==1).tolist(),np.flatnonzero(edges==-1).tolist()))


def attribution():
    ev=Evidence();selection=read(asset(OUT/'probe_selection.json'))['actors'];rows=[];geometry=[]
    measured=read(asset(OUT/'geometry_consistency.json'))
    for actor,chosen in selection.items():
        p=Projector(ev.file(scoped(actor)/'selected_freeze_v3.json'),ev.reg)
        geometry_source=ev.doc(ev.file(scoped(actor)/'target_v3/parameter_sources.json')['geometry_source'])
        params=ev.doc(geometry_source['provenance'])['parameters']
        lengths=[dict(parameter=x['parameter'],length_m=x['length_m'],scale=x['value'],
            recomputed_mean_m=measured[actor][x['source'].replace(' ','')]['calibration_equal_motion_mean_m'][0]) for x in params if 'length_m' in x]
        geometry.append(dict(actor_id=actor,lengths=lengths,max_parameter_length_difference_m=max(abs(x['length_m']-x['recomputed_mean_m']) for x in lengths)))
        for c in chosen:
            i=c['index'];r=ev.file(scoped(actor)/f'audit/record_{i:03d}.json');z=ev.arrays(r['states']);s=ev.arrays(ev.file(scoped(actor)/f'source/record_{i:03d}.json')['arrays'])
            pe=ev.arrays(r['errors'],['position_error_mm'])['position_error_mm'];score=np.max(pe[:,[IDS[b] for b in FOCUS[actor]]],axis=1);high=score>100
            runs=true_runs(high);longest=max(runs,key=lambda ab:ab[1]-ab[0],default=None);q=z['q'];names=z['coordinate_names'].tolist()
            bounds={}
            for scope,mask in [('all',np.ones(len(q),bool)),('error_over_100mm',high),('error_at_most_100mm',~high)]:
                h,_=boundaries(q[mask],names,ev.domain) if mask.any() else ({},{});bounds[scope]=h
            angles={}
            for b in ('Pelvis','Thorax',*FOCUS[actor]):
                j=IDS[b];angles[b]=distribution(np.degrees(Rotation.from_matrix(z['target_transforms'][:,j,:3,:3].transpose(0,2,1)@s['frames'][:,j,:3,:3]).magnitude()))
            rows.append(dict(actor_id=actor,motion_id=r['motion_id'],role=r['role'],frames=len(q),specified_bodies=FOCUS[actor],
                over_100mm_frames=int(high.sum()),over_100mm_fraction=float(high.mean()),longest_over_100mm_run=longest,
                longest_run_duration_s=float(s['time'][longest[1]-1]-s['time'][longest[0]]) if longest else 0.,
                over_100mm_converged_frames=int((high&(z['solver_status']==1)).sum()),coordinate_saturation=bounds,world_rotation_error_deg=angles))
    write_new(OUT/'outlier_attribution.json',dict(records=rows,geometry_parameters=geometry));ev.finish('attribution')


def calibration_sensitivity():
    """Leave-first-frame-out arithmetic on existing calibration templates.

    Never creates an OSIM/mapping, never reruns calibration fits, and never
    supplies a changed convention to a pose solver.
    """
    from motiogen.evalkit.alignment.core.actor_projection_v2 import proper_rotation
    ev=Evidence();rows=[]
    for actor in FOCUS:
        pairs=[]
        for i,r,sref in ev.records(actor):
            if r['role']!='calibration':continue
            s=ev.arrays(sref['arrays']);k=ev.arrays(ev.ref(scoped(actor)/f'calibration_template_{len(pairs)}.npz'))
            assert np.array_equal(s['time'],k['time']);pairs.append((s,k))
        frozen=ev.file(scoped(actor)/'target_v3/local_frame_conventions.json');bybody={}
        for j,b in enumerate(CANONICAL_BODIES):
            if b in ('Head','LFoot','RFoot'):continue
            mats=[]
            for start in (0,1):
                H=np.zeros((3,3))
                for s,k in pairs:
                    valid=s['rotation_valid'][:,j].copy();valid[:start]=False
                    H+=(k['target_transforms'][valid,j,:3,:3].transpose(0,2,1)@s['frames'][valid,j,:3,:3]).mean(0)/2
                mats.append(proper_rotation(H)[0])
            C=np.array(frozen['segments'][b]['rotation']);assert np.max(abs(C-mats[0]))<1e-12
            bybody[b]=dict(without_first_rotation_change_deg=float(np.degrees(Rotation.from_matrix(C.T@mats[1]).magnitude())),
                frozen_offset_deg=float(np.degrees(Rotation.from_matrix(C).magnitude())))
        rows.append(dict(actor_id=actor,segments=bybody,no_modified_frame_applied=True,validation_frames_used=0))
    write_new(OUT/'calibration_first_frame_sensitivity.json',rows);ev.finish('calibration_sensitivity')


def source_extremes():
    groups={}
    for actor in DEV_ACTORS:
        for row in read(asset(OUT/(actor.replace('/','__')+'_records.json'))):
            with np.load(OUT/actor.replace('/','__')/f"edges_{row['index']:03d}.npz",allow_pickle=False) as z:e={k:z[k] for k in z.files}
            body=np.where(np.isfinite(e['body_speed_deg_s']),e['body_speed_deg_s'],-np.inf);bm=np.argmax(body,1)
            values={'root_m_s':e['root_speed_m_s'],'pelvis_deg_s':e['body_speed_deg_s'][:,0],'maximum_body_deg_s':body[np.arange(len(bm)),bm]}
            for kind,v in values.items():
                for co,ids in [('first_pair',np.array([0])),('interior',np.arange(1,len(v)))]:
                    ids=ids[np.isfinite(v[ids])]
                    if not len(ids):continue
                    k=int(ids[np.argmax(v[ids])]);key=actor.split('/')[0]+'/'+co+'/'+kind
                    d=dict(actor_id=actor,motion_id=row['motion_id'],pair=k,dt_s=float(e['dt'][k]),value=float(v[k]),
                        body=CANONICAL_BODIES[int(bm[k])] if kind=='maximum_body_deg_s' else 'Pelvis',
                        root_step_m=float(e['root_step_m'][k]) if np.isfinite(e['root_step_m'][k]) else None,
                        body_step_deg=float(e['body_step_deg'][k,bm[k]]) if kind=='maximum_body_deg_s' else None,
                        mask_change=bool(e['mask_change'][k]),draft_cut=bool(e['draft_cut'][k]))
                    groups.setdefault(key,[]).append(d);groups[key]=sorted(groups[key],key=lambda x:-x['value'])[:5]
    write_new(OUT/'source_extreme_edges.json',groups)


def summarize():
    """Compact evidence only; a human-readable report is written separately."""
    calibration=read(asset(OUT/'calibration_22_records.json'));alarm=read(asset(OUT/'alarm_ledger.json'))
    probes=read(asset(OUT/'cold_probe_results.json'));prefix=read(asset(OUT/'prefix_reset_results.json'));follow=read(asset(OUT/'followup_prefix_results.json'))
    attribution=read(asset(OUT/'outlier_attribution.json'));speed=read(asset(OUT/'source_speed_distributions.json'));records=[]
    for actor in DEV_ACTORS:records.extend(read(asset(OUT/(actor.replace('/','__')+'_records.json'))))
    totals={};coverage=[];maxpools={}
    for r in records:
        folder=OUT/r['actor_id'].replace('/','__')
        with np.load(folder/f"edges_{r['index']:03d}.npz",allow_pickle=False) as z:e={k:z[k] for k in z.files}
        family=r['actor_id'].split('/')[0];d=totals.setdefault(family,dict(motions=0,frames=0,edges=0,first_edge_cuts=0,interior_cuts=0,mask_changes=0,undefined_derivative_frames=0))
        cut=e['draft_cut'];obs=e['any_observation'];d['motions']+=1;d['frames']+=r['frames'];d['edges']+=len(cut);d['first_edge_cuts']+=int(cut[0]);d['interior_cuts']+=int(cut[1:].sum());d['mask_changes']+=int(e['mask_change'].sum())
        start=np.r_[True,cut|(~obs[:-1])|(~obs[1:])];labels=np.cumsum(start)-1;counts=np.bincount(labels,weights=obs.astype(int));eligible=obs&(counts[labels]>=3)
        d['undefined_derivative_frames']+=int((~eligible).sum())
        mx=np.max(np.where(np.isfinite(e['body_speed_deg_s']),e['body_speed_deg_s'],-np.inf),axis=1);mx[~np.isfinite(mx)]=np.nan;first=np.arange(len(cut))==0
        for co,mask in [('first_pair',first),('interior_stable_mask',~first&~e['mask_change']),('interior_mask_change',~first&e['mask_change'])]:maxpools.setdefault((family,co),[]).append(mx[mask])
        a=next((a for a in alarm['records'] if a['actor_id']==r['actor_id'] and a['motion_id']==r['motion_id']),None)
        if a:
            k=a['peak_frame'];lo=max(0,k-2);hi=min(len(cut),k+2)
            coverage.append(dict(actor_id=r['actor_id'],motion_id=r['motion_id'],peak_frame=k,peak_first100ms=a['peak_first100ms'],first_edge_cut=bool(cut[0]),
                source_cut_in_peak_derivative_stencil=bool(cut[lo:hi].any()),peak_derivative_eligible=bool(eligible[k]),
                interpretation='Only source segmentation bookkeeping on frozen q. No new inverse dynamics or whole-motion solve performed; coverage is NOT proof of force-peak removal.'))
    compactcal=[{k:r[k] for k in ('actor_id','motion_id','frames','duration_s','first_root_step_mm','first_pelvis_step_deg','boundary_fractions','source_geometric_knee_over_140_fraction')} for r in calibration]
    compactprobe=[{**{k:r[k] for k in ('actor_id','motion_id','role','n','sample_frames','data_objective_g1','data_objective_cold','cold_better_frames','cold_status_counts','local_frame_offset_deg')},
        'position_mm':{b:r['position_mm'][b] for b in FOCUS[r['actor_id']]}} for r in probes]
    mid=[r for r in alarm['records'] if not r['peak_first100ms']]
    full={name:asset(OUT/name) for name in ('audit_registration.json','calibration_22_records.json','geometry_consistency.json','source_speed_distributions.json','alarm_ledger.json',
        'cold_probe_results.json','prefix_reset_results.json','followup_registration.json','followup_prefix_results.json','source_calibration_integrity.json','raw_calibration_source_check.json','outlier_attribution.json')}
    value=dict(schema='s6-outlier-readonly-summary-v1',baseline='47f0f230',actors=16,motions=len(records),frames=sum(r['frames'] for r in records),
        all_783_alarm_motions_accounted=alarm['alarms']==783,primary_peak_first100ms=alarm['peak_first100ms'],any_sampled_mid_alarm=alarm['any_sampled_mid_alarm'],
        diagnostic_cold_frames=sum(r['n'] for r in probes),diagnostic_causal_prefix_frames=sum(r['frames'] for r in prefix+follow),
        calibration_22=compactcal,cold_probe=compactprobe,prefix_probe=prefix+follow,source_family_speeds=speed['source_families'],
        maximum_observable_body_speed_deg_s={f:{co:distribution(np.concatenate(v)) for (family,co),v in maxpools.items() if family==f} for f in totals},
        draft_source_cut_policy=DRAFT,draft_cut_bookkeeping=totals,alarm_coverage=coverage,primary_mid_alarms=mid,
        secondary_mid_alarms=[dict(actor_id=r['actor_id'],motion_id=r['motion_id'],mid_peak_N=r['mid_peak_N']) for r in alarm['records'] if r['peak_first100ms'] and r['sampled_mid_alarm_count']],
        source_calibration_integrity=read(full['source_calibration_integrity.json']),geometry_parameters=attribution['geometry_parameters'],full_evidence=full,
        no_v3_model_or_registry_or_dashboard_changes=True,no_heldout_payload_reads=True,no_full_actor_refit=True,no_additive_causal_percentage_claim=True,no_dynamics_qualification=True)
    encoded=json.dumps(value,separators=(',',':'),ensure_ascii=False)+'\n'
    assert len(encoded.encode())<500000
    (OUT/'compact_summary.json').write_text(encoded)
    # Rehash the complete existing S6 artifact index: Dev-only frozen evidence.
    ev=Evidence()
    for ref in ev.inventory.values():verify_asset(ref)
    phases=['scan','probe','raw_calibration','prefix_followup','attribution']
    for phase in phases:
        for ref in read(asset(OUT/(phase+'_preservation.json')))['assets']:verify_asset(ref)
    frozen=['config/evalkit_osim_alignment_v1/'+n for n in ('k_actor_registry_v3.json','a_to_k_skeleton_contract_v3.json','s6_projection_v3.json','causal_temporal_pilot_v1.json','dashboard_closure_v1.json')]
    frozen+=['utils/motiogen/evalkit/alignment/dashboard_closure.py','utils/motiogen/evalkit/alignment/dashboard.html','python/tests/test_alignment_dashboard_refresh.cjs']
    import subprocess
    for name in frozen:
        original=subprocess.check_output(['git','show','47f0f230:'+name],cwd=ROOT);assert original==(ROOT/name).read_bytes()
    write_new(OUT/'final_preservation.json',dict(s6_artifact_count=len(ev.inventory),all_s6_indexed_hashes_unchanged=True,
        read_input_hashes_rechecked=True,frozen_tracked_files=[asset(ROOT/n) for n in frozen],heldout_payload_reads=0,
        full_historical_3350_rehash_performed=False,model_refits=0,all_runtime_outputs_external=True))


def report():
    value=read(asset(OUT/'compact_summary.json'));sensitivity=read(asset(OUT/'calibration_first_frame_sensitivity.json'))
    geometry=read(asset(OUT/'geometry_consistency.json'));preserve=read(asset(OUT/'final_preservation.json'))
    value['calibration_first_frame_sensitivity']=sensitivity
    value['additional_evidence']={n:asset(OUT/n) for n in ('source_extreme_edges.json','calibration_first_frame_sensitivity.json','final_preservation.json','pytest_results_final.xml')}
    encoded=json.dumps(value,separators=(',',':'),ensure_ascii=False)+'\n';assert len(encoded.encode())<500000
    (OUT/'published_summary.json').write_text(encoded)
    table=['| 演员／动作 | 体段 | 原 G1 P50 mm | 仅第1帧重置 P50 mm |','|---|---|---:|---:|']
    selections=[('bvh/SlikWeaving/S01','SWPBS01G01R03',['LUpperArm','RForearm']),('bvh/MasticCultivation/S02','MCCWS02G01R02',['LForearm','RForearm']),
        ('bvh/MasticCultivation/S01','MCSWS01G01R06',['Pelvis','RUpperArm']),('bvh/LAB/S5','S5P05R2',['RHand'])]
    for actor,tag,bodies in selections:
        row=next(r for r in value['prefix_probe'] if r['actor_id']==actor and tag in r['motion_id'])
        for b in bodies:
            d=row['position_mm'][b];table.append(f"| {actor} / {tag} | {b} | {d['g1']['p50']:.2f} | {d['reset_at_one']['p50']:.2f} |")
    cal=['| 演员 | 校准动作（完整成员路径） | 帧数 | 首跃 mm / ° | 膝140° / 上肢 / 腰触边 % |','|---|---|---:|---:|---:|']
    for r in value['calibration_22']:
        b=r['boundary_fractions'];cal.append(f"| {r['actor_id']} | {r['motion_id']} | {r['frames']} | {r['first_root_step_mm']:.1f} / {r['first_pelvis_step_deg']:.1f} | {b['knee_upper']*100:.2f} / {b['upper_limb']*100:.2f} / {b['lumbar']*100:.2f} |")
    speeds=['| 来源／相邻帧群 | 根速度 P50 / P99 / Max m/s | 骨盆角速度 P50 / P99 / Max °/s | 可观测体段最大角速度 P99 / Max °/s |','|---|---:|---:|---:|']
    for family in ('bvh','andy'):
        for cohort in ('first_pair','interior_stable_mask','interior_mask_change'):
            d=value['source_family_speeds'][family][cohort];p=d['root_speed_m_s'];r=d['pelvis_speed_deg_s'];b=value['maximum_observable_body_speed_deg_s'][family][cohort]
            if not p['n']:continue
            speeds.append(f"| {family} / {cohort} | {p['p50']:.2f} / {p['p99']:.2f} / {p['max']:.2f} | {r['p50']:.2f} / {r['p99']:.2f} / {r['max']:.2f} | {b['p99']:.2f} / {b['max']:.2f} |")
    firstimpact=max(v['first_frame_influence_mm'] for a in FOCUS for v in geometry[a].values())
    bone=max(v['scopes'][role]['deviation_from_frozen_calibration_mm']['max'] for a in FOCUS for k,v in geometry[a].items() if k in [x+'->'+y for x,y in BONES] for role in ('calibration','validation'))
    angle=max(v['without_first_rotation_change_deg'] for a in sensitivity for v in a['segments'].values())
    root=str(OUT);note=ROOT/'develop_logs/notes/20261128_s6_outlier_forensics'
    text=f'''# S6 异常只读归因：先修连续段边界，保留 v3 几何

本轮检查“数百毫米误差是否来自模型标歪或原生域上限”，并核对残余力告警能否由纯源断链解释。**四位异常演员的主要大误差有明确的求解路径证据：同一冻结模型、局部架、ROM 和120步预算，仅在首跃后重启一次，所查体段P50由约228–429mm降至5–30mm；无需扩域或重标定。** 这推翻了“这些大误差就是不可避免的肌骨模型族上限”，并不证明全部剩余误差都可消除。

**告警须纠正为两套账：783条告警中779条主峰在前100ms（99.49%）；但有8条动作检出中段告警，并非仅4条。纯源断链不能包办全部问题：至少一条在源几何连续时，由未收敛后的初始化回退触发大跳变。** 建议先审阅一次保持几何不变的v3.1连续段修复，再合流S7；本轮没有刷新生产协议、模型、注册表或看板。

本次完整读取16 Dev的929条冻结A缓存做源统计，未重跑全量投影。仅计算521个独立单帧冷启动样本与7个256帧前缀（1,792帧）。单帧选样为两条校准动作及两条指定体段P95最高验证动作中的24个均匀点、8个最高误差点与前两帧；它是定向诊断，不是总体无偏估计。先完成首条校准前缀对照，再追加三个已定位异常前缀，追加选样另有登记，未调任何数值参数。所有对照均单候选，未挑优替换旧结果。

**一、四类因素的证据与边界**

下表是同一第1–256帧、同一v3模型的配对P50。实验只不继承第0帧历史；后续照常使用原G1。两组没有改骨长、局部架、锁定、域或权重。

{chr(10).join(table)}

(a) 首跃后的错误分支是已证实的重要因素。Slik的G01R03原解从第1帧起连续5,136帧（57.06秒）超过指定体段100mm误差，且这些帧全部status=1；其另一验证动作同类分支持续128.02秒。LAB/S5的P05R2、Mastic/S02的CleanWind R02分别持续11.31秒、3.58秒。**数值收敛不等于落在合适的解分支。** 521帧冷启动对照同样大幅降低坏片段数据项，而原本低误差校准对照基本不变。短前缀证明一次边界重置可持续改善约2.84秒；没有外推为整条动作已修复。

(b) 没有发现骨长被首帧或短片段标歪的证据。四人的8组源段长在校准／验证相对校准常量的最大差仅{bone:.3g}mm，冻结参数与重算校准均值完全相同；去掉每条校准首帧做只读敏感性算术，固定锚点均值最大改变{firstimpact:.3f}mm，非足局部架最大改变{angle:.3f}°。这些变动未写入模型，也未用于任何求解。Mastic/S02校准确实只有324/307帧，但同一几何冷启动能得到毫米至厘米级误差；“短片段导致本次约280mm误差”不受对照支持。

Mastic/S01两条不同名称校准记录的**15段公共姿态缓存逐元素相同**（各1,223帧；原BVH字节哈希不同）。登记条数仍为2，独立姿态覆盖却不能当成两份。这需要后续标定覆盖度规则披露，但目前不应为修复错误分支而重选校准或重标定。Slik第二校准5137帧占校准分母83.56%，其坏分支主导校准P50，解释了校准大误差与验证总体P50仅9.1mm并存。

(c) 触边是重要伴随现象，不能直接当成误差必然来源。LAB/S5坏片段的右肩三坐标与右肘几乎100%触边；Mastic/S02坏校准的双肩add/rot也约99–100%触边。冷启动仍在完全相同原生域内，却把相关位置误差显著降低，说明这些触边可属于坏分支。冷启动后部分旋前/旋后、髋和膝边界仍有向域外的目标梯度压力，存在剩余域／表示限制线索；未通过放宽域去测其因果增益。22条校准中源几何屈膝>140°与目标膝上限触边均为0，不能把本次校准异常归因于深屈膝。完整逐自由坐标上下边界计数、分高／低误差帧表保留在外挂盘。

(d) 源首跃是真实输入异常，不能当作模型骨段比例变化。原始22条BVH校准成员经合法适配器检查，帧数保留；跳变不是本轮G1新增。是否由采集端导出器合成首帧，没有生成端来源证据，本报告只称“原文件已有首跃”。源校准旋转矩阵保持正交且det≈+1，未发现数学反射。已有局部架仍可能含约定偏置，但在它完全不变的条件下已消除主要位置异常。粗段锚点另有真实姿态依赖：例如LAB/S5的Pelvis→Thorax在验证中相对校准固定锚点的偏差P95约193.59mm、Mastic/S01约132.63mm，与将多级活动脊柱／肩链压缩成固定粗链接的结构差异一致。这是剩余误差线索，不是经过证明的不可消除下界。

以上四类不互斥，不能把触边率、分位数差或短样本收益拼成相加为100%的因果贡献。

**二、783条告警与四条中段主峰**

| 演员／动作 | 峰值帧／kN | 源与状态证据 |
|---|---:|---|
| Mastic/S01 Sweeping MCSWS01G01R06 | 305 / 1190.73 | 相邻根点约0.70–0.75mm、骨盆0.22–0.27°、最大体段约1.1–1.5°；掩码不变。status 1→0→1，回退后坐标跳249.06°。纯源断链不应误报此处。 |
| Andy/3327 S4T2 | 10735 / 16.88 | 根点约5.8–6.0mm，最大可观测体段约1.7–1.8°；RForearm及RUpperArm位置掩码在附近变化，状态仍为1。目标集合变化与跳变同步，未证明实际遮挡成因。 |
| Andy/5319 S2T1 | 2501 / 1505.48 | 2499→2500失去最后可观测段（RFoot）；1→-1→-1，随后冷初始化。根点/骨盆不可观测，其缓存值变化不能记成真实5.7m位移。 |
| Andy/5521 S6T3 | 4090 / 12.98 | LForearm完整旋转掩码短暂切换；根点约37mm、骨盆约11.7°的两步突变，状态均1。源可观测性／架的瞬态异常，不是已证明的真实人体运动。 |

另外4条有次级中段告警：Mastic/S02 `ShiftingA/MCSAS02G01R02` 12.32kN；LAB/S10 `S10P16R3` 13.23kN；LAB/S6 `S6P27R1` 43.17kN；Mastic/S01 `EmbroideryAxe/MCEXS01G01R02` 23.76kN。783条主峰与全部已抽样中段告警均保留掩码、原始时钟、源步长和状态窗口。这里沿用S6抽样ID，**“未检出”不代表未抽样帧绝无尖峰**；本轮没有重算ID或把断链后的尖峰消失当成已验证结果。

**三、纯源速度分布与断链草案**

仅双端可观测的通道进入速度分布，缺失为NaN；未伪造Andy手／前臂轴向旋转。`first_pair`为第0→1帧，`interior_stable_mask`为后续掩码未变，`interior_mask_change`为后续掩码变化；后两者不是人工确认的“正常动作”标签。表中体段列先取每条边可观测体段的最大值；完整16演员、逐体段分布另附。

{chr(10).join(speeds)}

BVH后续稳定掩码群的根速度P99约0.42m/s、骨盆角速度P99约55.58°/s，与首跃量级明显分离；但该群仍含218.08m/s根速度异常。Andy也存在单个体段超过21,000°/s的源架跳变，不能因掩码不变就认证为正常高速动作。极值定位表保留具体演员、动作、帧和体段。

建议审阅后预登记下列**源驱动工程候选规则**，本轮仅做账本演算。阈值在本轮扫描前固定，未按K误差或告警数调低；它们不是经过验证的普适生理极限：

1. 每个动作独立，t只读t与t−1。可观测通道集合发生丢失／重入，或根点同时满足步长>0.5m且速度>15m/s，或骨盆同时满足步长>60°且速度>1000°/s，或至少3个可观测体段同时满足步长>90°且速度>2000°/s，标记源连续段断口。永久不可观测通道不因持续缺失而每帧重置；缺失端点不能参与速度阈值。
2. 断口帧保留原时间戳与原始帧，在新连续段关闭热启动、令E_temporal=0，以当前有效源信息作唯一确定性初始化；后续仍沿用120步单候选G1。当前初始化函数未逐通道检查掩码，因此v3.1需同时约束初始化：只用有效位置／完整旋转生成对应初值，缺失分量用预登记模型默认值作数值种子，不能读取被掩码否定的缓存姿态并冒充观察。完全无观测时不冷初始化：只可保留上一可行q作为明确无观测的数值占位，status=-1，不当作真值；重入时重新初始化。这一缺测处理需独立测试，尚未在生产求解器实现。
3. 离线差分只在源连续段内计算，不跨断口／无观测区。短于3个有效帧的段记qd/qdd/ID未定义，边界有足够样本时用段内单边差分；所有帧仍留在账本并单列未定义分母，绝不填零、删帧或按K残差过滤。
4. 来源连续、但status=0后回退导致的跳变是独立问题。建议下一轮单独比较“前帧仍有限且可行时保留单一因果初值”与现行硬冷启动；保持120步与原域，并如实保留未收敛标志。不能给它伪造源断口，也不能依据残余力事后切段。

草案在855条BVH上标记775条首边、16条内部边；在74条Andy上标记17,058次掩码变化（约1.67%的相邻边）。它覆盖779条起始主峰中的774条首边，仍漏5条；不为补齐告警而调阈值。若直接按此切差分，BVH/Andy分别有791/6,005帧因短段或无观测而未定义，必须显式披露。单个体段的源架跳变可能未达到“三体段”条件，建议先加只读质量告警，不自动把所有单肢高速动作重置。**本轮证明的是边界干预在四个短窗口有效，没有证明这个草案已在全部929条上改善精度、收敛或力峰。**

最小改动建议：v3.1继续复用16套模型、头颈附着与局部架；只新增源连续段事件、因果状态机边界与分段差分，并保留旧v3全帧结果作对照。先验收上述四个异常窗口、四个中段主峰及四个次级中段告警，再决定刷新范围；校准去重／覆盖度另记后续问题，不与本次连续性修复混为一个变量。不建议拿当前被坏分支主导的结果直接合流S7。

**附：11位BVH、22条字典序校准动作**

首跃为源根点位移／骨盆SO(3)步长；触边为原G1全帧比例，上肢包含肩、肘、旋前旋后、腕。触边统计不是“该自由度已造成全部误差”的证明。

{chr(10).join(cal)}

保全与验证：20项紧凑测试通过，覆盖源阈值因果性、掩码缺失／重入、SO(3)角度跨±180°、段内差分、不填零及拒入。S6索引内{preserve['s6_artifact_count']}项资产和已读输入哈希复核一致；旧v3注册表、协议及4个活态文件与47f0f230逐字节一致，9位Held-Out零读取。环境仍为登记Python3.11.15/OpenSim4.6/NumPy2.4.6/SciPy1.17.1、数值库单线程。没有新包、全量重跑、模型重标定、8基线拟合或生产看板更新。

证据：[紧凑摘要]({note}.summary.json)；[完整外挂盘目录]({OUT})；[783条告警账本]({OUT}/alarm_ledger.json)、[全部校准记录]({OUT}/calibration_22_records.json)、[冷启动对照]({OUT}/cold_probe_results.json)、[追加前缀对照]({OUT}/followup_prefix_results.json)、[逐自由坐标／长时间锁定]({OUT}/outlier_attribution.json)、[源速度分布]({OUT}/source_speed_distributions.json)、[源极值定位]({OUT}/source_extreme_edges.json)、[首帧标定敏感性]({OUT}/calibration_first_frame_sensitivity.json)、[保全]({OUT}/final_preservation.json)。逐帧边统计位于各演员子目录的 `edges_*.npz`，仅存外挂盘。
'''
    (OUT/'report.md').write_text(text)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','scan','probe','raw_calibration','prefix_followup','attribution','calibration_sensitivity','source_extremes','summarize','report']);args=ap.parse_args();OUT.mkdir(exist_ok=True);os.chdir(OUT)
    assert OUT.stat().st_dev!=ROOT.stat().st_dev
    denied=install_heldout_read_seal(read(asset(ROOT/'config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v3.json')),OUT/(args.phase+'_heldout_denied.jsonl'))
    def output_guard(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        mode,flags=args[1],args[2] or 0;writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
        if writing and not Path(os.fsdecode(args[0])).resolve().is_relative_to(OUT):raise PermissionError('forensics_external_output_only')
    sys.addaudithook(output_guard)
    {'prepare':prepare,'scan':scan,'probe':probe,'raw_calibration':raw_calibration,'prefix_followup':prefix_followup,'attribution':attribution,'calibration_sensitivity':calibration_sensitivity,'source_extremes':source_extremes,'summarize':summarize,'report':report}[args.phase]();assert not denied


if __name__=='__main__':main()
