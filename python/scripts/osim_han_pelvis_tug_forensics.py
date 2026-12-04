#!/usr/bin/env python
"""Read-only independent-body and fixed-pivot diagnostics; NEVER articulated IK.

The six-parameter pivot oracle is conditional on independently fitted poses
and frozen B attachments. It is not an anatomical truth or a replacement model.
"""
from pathlib import Path
import argparse, ast, csv, gzip, json, shutil, sys, time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
import osim_optical_pilot_support as u
from motiogen.evalkit.alignment import native_optical_tracking as native
from motiogen.evalkit.alignment.core import certification as cert

OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_pelvis_tug_of_war_forensics')
PREVIOUS=u.OUT/'han_pilot/run_v1'
BASE='36724dbfc1d7e70a644e39691ca49d75a221c9fc'
BODIES=('Pelvis','Thorax','LThigh','RThigh')
DENIALS=dict(u.DENIALS,full_body_IK_runs=0,model_changes=False,source_disposition_changes=False,
            repaired_points_used=0,diagnostic_independent_body_pose_fits=True)
INPUTS={}


def asset(path):
    r=u.asset(path);INPUTS[r['path']]=r['sha256'];return r


def read(path):
    if isinstance(path,dict):
        assert u.sha(path['path'])==path['sha256'];INPUTS[path['path']]=path['sha256']
    else:asset(path)
    return u.read(path)


def write(path,value):
    path=Path(path);assert path.is_relative_to(OUT)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    return u.asset(path)


def table(path,rows):
    assert Path(path).is_relative_to(OUT)
    with Path(path).open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def proper_fit(sites,points):
    """Batched proper Procrustes with original missing points, rank >= 2 required."""
    valid=np.isfinite(points).all(-1);count=valid.sum(1);den=np.maximum(count,1)[:,None]
    x=np.broadcast_to(sites,points.shape);cx=np.where(valid[...,None],x,0).sum(1)/den
    cy=np.where(valid[...,None],points,0).sum(1)/den
    X=np.where(valid[...,None],x-cx[:,None],0);Y=np.where(valid[...,None],points-cy[:,None],0)
    H=X.swapaxes(1,2)@Y;U,s,Vt=np.linalg.svd(H)
    sign=np.where(np.linalg.det(Vt.swapaxes(1,2)@U.swapaxes(1,2))<0,-1.,1.)
    V=Vt.swapaxes(1,2).copy();V[:,:,2]*=sign[:,None]
    R=V@U.swapaxes(1,2);t=cy-np.einsum('nij,nj->ni',R,cx)
    # Numerical observability only, not a new source or acceptance threshold.
    sx=np.linalg.svd(X,compute_uv=False);sy=np.linalg.svd(Y,compute_uv=False)
    good=(count>=3)&(sx[:,1]>1e-10)&(sy[:,1]>1e-10)
    pred=np.einsum('nij,mj->nmi',R,sites)+t[:,None]
    err=np.linalg.norm(pred-points,axis=2);err[~good]=np.nan
    scalar=(X*X).sum((1,2))+(Y*Y).sum((1,2))-2*(s[:,0]+s[:,1]+sign*s[:,2])
    assert np.max(abs(np.nansum(err[good]**2,axis=1)-scalar[good]),initial=0)<1e-9
    assert np.max(abs(np.linalg.det(R[good])-1),initial=0)<1e-12
    R[~good]=np.nan;t[~good]=np.nan
    rms=np.sqrt(np.nansum(err**2,axis=1)/np.maximum(count,1));rms[~good]=np.nan
    return dict(R=R,t=t,valid=good,count=count,error=err,frame_rms=rms)


def design(parent,child):
    good=parent['valid']&child['valid']
    A=np.concatenate([parent['R'][good],-child['R'][good]],axis=2).reshape(-1,6)
    y=(child['t'][good]-parent['t'][good]).reshape(-1)
    return good,A,y


def fit_pivot(parent,child,selection,child_zero=False):
    good=parent['valid']&child['valid']&selection
    p={k:v[good] for k,v in parent.items() if k in ('R','t','valid')}
    c={k:v[good] for k,v in child.items() if k in ('R','t','valid')}
    _,A,y=design(p,c)
    if child_zero:A=A[:,:3]
    x,_,rank,s=np.linalg.lstsq(A,y,rcond=None)
    gap=(A@x-y).reshape(-1,3);n=int(good.sum());normalized=s/np.sqrt(n)
    _,_,Vt=np.linalg.svd(A.T@A)
    return dict(parent_m=x[:3].tolist(),child_m=([0.,0,0] if child_zero else x[3:].tolist()),
        frames=n,linear_rank=int(rank),design_singular_values=s.tolist(),
        design_singular_values_per_sqrt_frame=normalized.tolist(),
        normal_6x6_singular_values_per_frame=(normalized**2).tolist() if not child_zero else None,
        design_condition=float(s[0]/s[-1]) if s[-1]>1e-12 else None,
        normal_condition=float((s[0]/s[-1])**2) if s[-1]>1e-12 else None,
        weakest_parameter_direction=Vt[-1].tolist(),fit_gap=cert.distribution(np.linalg.norm(gap,axis=1)),
        objective='Equal weight for every jointly observable original frame, all three world components',
        child_origin_constrained_to_zero=child_zero)


def pivot_gap(parent,child,pivot):
    return (np.einsum('nij,j->ni',parent['R'],pivot['parent_m'])+parent['t']-
            np.einsum('nij,j->ni',child['R'],pivot['child_m'])-child['t'])


def correlations(x,y):
    good=np.isfinite(x)&np.isfinite(y);a=x[good];b=y[good]
    if len(a)<3 or np.std(a)==0 or np.std(b)==0:return dict(n=int(good.sum()),pearson=None,spearman=None)
    return dict(n=int(good.sum()),pearson=float(np.corrcoef(a,b)[0,1]),spearman=float(spearmanr(a,b).statistic))


def self_test():
    rng=np.random.default_rng(97);sites=rng.normal(size=(8,3))*.1
    R=Rotation.from_rotvec(rng.normal(size=(80,3))).as_matrix();t=rng.normal(size=(80,3))
    p=np.einsum('nij,mj->nmi',R,sites)+t[:,None];p[0,0]=np.nan;p[1,2:]=np.nan
    result=proper_fit(sites,p);good=result['valid']
    assert not good[1] and good.sum()==79
    assert np.max(abs(result['R'][good]-R[good]))<1e-12 and np.nanmax(result['error'])<1e-12
    mirror=p.copy();mirror[:,:,0]*=-1;assert cert.distribution(proper_fit(sites,mirror)['error'])['rms']>.001
    Rc=Rotation.from_rotvec(rng.normal(size=(80,3))).as_matrix();pp=np.array([.1,.2,.3]);pc=np.array([-.15,.2,.01])
    tc=t+np.einsum('nij,j->ni',R,pp)-np.einsum('nij,j->ni',Rc,pc)
    parent=dict(R=R,t=t,valid=np.ones(80,bool));child=dict(R=Rc,t=tc,valid=np.ones(80,bool))
    fit=fit_pivot(parent,child,np.ones(80,bool));assert fit['linear_rank']==6
    assert np.max(abs(np.r_[fit['parent_m'],fit['child_m']]-np.r_[pp,pc]))<1e-12
    bad=fit_pivot(parent,dict(R=R,t=t,valid=np.ones(80,bool)),np.ones(80,bool))
    assert bad['linear_rank']==3
    # A rigid body's local-origin redefinition cannot change optimal gaps.
    shift=np.array([.3,-.4,.1]);shifted=dict(child,t=tc+np.einsum('nij,j->ni',Rc,shift))
    gauge=fit_pivot(parent,shifted,np.ones(80,bool))
    assert np.max(abs(np.array(gauge['child_m'])+shift-pc))<1e-12
    # Noisy training-only fit cannot beat the global oracle on its full objective.
    noisy=dict(child,t=tc+rng.normal(0,.015,tc.shape));cal=np.arange(80)<10
    c=fit_pivot(parent,noisy,cal);o=fit_pivot(parent,noisy,np.ones(80,bool))
    assert np.sum(pivot_gap(parent,noisy,o)**2)<=np.sum(pivot_gap(parent,noisy,c)**2)+1e-12
    return dict(proper_pose_recovery_missing_and_mirror=True,known_pivot_recovery=True,
        unexcited_rank_deficiency=True,local_origin_gauge_invariance=True,oracle_least_squares_control=True)


def analyze(run):
    start=time.monotonic();u.environment();assert read(OUT/'protection_before.json')['baseline']==BASE
    for node in ast.walk(ast.parse(Path(__file__).read_text())):
        if isinstance(node,ast.Call):
            name=getattr(node.func,'attr',getattr(node.func,'id',''))
            assert name not in {'solve','calibrate','compile_model','NativeOSIM','run_ik'},name
    run.mkdir(exist_ok=False);shutil.copyfile(__file__,run/'implementation.py')
    reg=read(PREVIOUS/'registration.json');cfg=reg['config'];names=list(cfg['markers']);summaries=[];allmotions=[]
    policy=dict(baseline=BASE,environment=u.environment(),scope='Only frozen B s001 and s006',
        proper_rotation=True,body_sizes=dict(zip(BODIES,[9,5,9,9])),original_reliable_only=True,
        fit_observability='at least 3 original reliable noncollinear points in both local template and source; numerical second singular value > 1e-10 m',
        pivots='Six-parameter unconstrained parent and child fixed points; optional child=0 control',
        oracle_is_not_calibration=True,oracle_bound_is_conditional_on_independent_poses=True,
        center_definition='World position of the fixed full-marker template centroid, not changing observed-point subsets',
        design_and_normal_condition_numbers_separately_reported=True,
        self_tests=self_test(),implementation=asset(run/'implementation.py'),dependencies=u.dependencies(__file__),**DENIALS)
    write(run/'registration.json',policy)
    for actor in reg['actors']:
        aid=actor['actor_id'];tag=aid.split('/')[-1];folder=run/tag;folder.mkdir()
        prep=read(PREVIOUS/'B'/aid.replace('/','_')/'prepared.json');cal=read(prep['calibration']);read(cal['actor_receipt'])
        assert u.sha(cal['model']['path'])==cal['model']['sha256'];asset(cal['model']['path'])
        groups={b:[n for n in cal['primary_names'] if cfg['markers'][n]['body']==b] for b in BODIES}
        assert [len(groups[b]) for b in BODIES]==[9,5,9,9]
        sites={b:np.array([cal['local_sites_m'][n] for n in groups[b]]) for b in BODIES}
        poses={b:[] for b in BODIES};entries=[];frozen_errors={b:[] for b in BODIES};cursor=0
        for entry in actor['records']:
            row=read(PREVIOUS/'B'/aid.replace('/','_')/'records'/entry['motion']/'result.json')
            read(entry['prescreen_evidence']);raw=native.load_motion(entry,cfg)
            for ref in [row['states'],row['source'],row['source_mask'],raw.metadata['decoded']]:
                if isinstance(ref,dict) and 'path' in ref:
                    assert u.sha(ref['path'])==ref['sha256'];INPUTS[ref['path']]=ref['sha256']
            with np.load(row['states']['path']) as z:
                assert z['all_marker_names'].tolist()==names and np.array_equal(z['time'],raw.times)
                frozen=z['all_marker_residual_m'];assert np.array_equal(np.isfinite(frozen),raw.reasons==0)
            p=raw.original_only();ind={};n=len(raw.times)
            for b in BODIES:
                ids=[names.index(x) for x in groups[b]];fit=proper_fit(sites[b],p[:,ids]);poses[b].append(fit)
                F=frozen[:,ids];frozen_errors[b].append(F)
                assert np.all(np.nansum(fit['error']**2,axis=1)[fit['valid']]<=np.nansum(F**2,axis=1)[fit['valid']]+1e-9)
                ind[b]=dict(errors=cert.distribution(fit['error']),valid_frames=int(fit['valid'].sum()),
                            uncheckable_frames=int((~fit['valid']).sum()),original_observations=int(np.isfinite(p[:,ids]).all(-1).sum()))
            entries.append(dict(motion=entry['motion'],action=entry['motion'].split('_',2)[-1],role=entry['role'],frames=n,
                start=cursor,stop=cursor+n,time=raw.times,independent=ind,frozen_regions=row['regions_m'],source=entry['source'],frozen_result=asset(PREVIOUS/'B'/aid.replace('/','_')/'records'/entry['motion']/'result.json')))
            cursor+=n
        assert len(entries)==(66 if tag=='s001' else 69) and cursor==(268354 if tag=='s001' else 270139)
        poses={b:{k:np.concatenate([d[k] for d in data]) for k in data[0]} for b,data in poses.items()}
        frozen_errors={b:np.concatenate(v) for b,v in frozen_errors.items()}
        selection=np.concatenate([np.full(r['frames'],r['role']=='calibration') for r in entries]);assert sum(r['role']=='calibration' for r in entries)==2
        joint={};gaps={};center=np.linalg.norm(
            np.einsum('nij,j->ni',poses['Thorax']['R'],sites['Thorax'].mean(0))+poses['Thorax']['t']-
            np.einsum('nij,j->ni',poses['Pelvis']['R'],sites['Pelvis'].mean(0))-poses['Pelvis']['t'],axis=1)
        for b in BODIES[1:]:
            parent=poses['Pelvis'];child=poses[b];off=cal['geometry']['offsets_m'][cfg['names'].index(b)]
            fits=dict(frozen=dict(parent_m=off,child_m=[0.,0,0]))
            for label,sel in [('calibration',selection),('oracle',np.ones(cursor,bool))]:
                fits[label]=fit_pivot(parent,child,sel);fits[label+'_child0']=fit_pivot(parent,child,sel,child_zero=True)
            values={label:pivot_gap(parent,child,piv) for label,piv in fits.items()}
            gaps[b]={label:np.linalg.norm(v,axis=1) for label,v in values.items()}
            assert np.nansum(gaps[b]['oracle']**2)<=np.nansum(gaps[b]['calibration']**2)+1e-8
            assert np.nansum(gaps[b]['oracle']**2)<=np.nansum(gaps[b]['oracle_child0']**2)+1e-8
            for label,piv in fits.items():
                piv.update(all_gap=cert.distribution(gaps[b][label]),noncalibration_gap=cert.distribution(gaps[b][label][~selection]),
                    calibration_gap=cert.distribution(gaps[b][label][selection]),
                    parent_delta_from_frozen_mm=float(np.linalg.norm(np.array(piv['parent_m'])-off)*1000),
                    child_delta_from_frozen_mm=float(np.linalg.norm(piv['child_m'])*1000))
            good=parent['valid']&child['valid'];rel=parent['R'][good].swapaxes(1,2)@child['R'][good]
            reference=rel[np.flatnonzero(selection[good])[0]];rv=Rotation.from_matrix(reference.T@rel).as_rotvec()
            angle=np.linalg.norm(rv,axis=1)*180/np.pi
            joint[b]=dict(fits=fits,total_frames=cursor,jointly_observable_frames=int(good.sum()),uncheckable_frames=int((~good).sum()),
                calibration_to_oracle_parent_delta_mm=float(np.linalg.norm(np.array(fits['calibration']['parent_m'])-fits['oracle']['parent_m'])*1000),
                calibration_to_oracle_child_delta_mm=float(np.linalg.norm(np.array(fits['calibration']['child_m'])-fits['oracle']['child_m'])*1000),
                relative_geodesic_excursion_degrees=dict(calibration=cert.distribution(angle[selection[good]]),all=cert.distribution(angle),
                interpretation='Relative rotation from first observable original calibration frame; not anatomical flexion or a sagittal-only measure'))
        frozen_pelvis_rms=np.sqrt(np.nanmean(frozen_errors['Pelvis']**2,axis=1))
        motion_rows=[]
        for r in entries:
            sl=slice(r['start'],r['stop']);d={k:v for k,v in r.items() if k not in ('time','start','stop')}
            d['actor']=aid;d['center_distance']=cert.distribution(center[sl]);d['pivot_gap']={b:{label:cert.distribution(v[sl]) for label,v in g.items()} for b,g in gaps.items()}
            motion_rows.append(d)
        correlations_out={}
        for b,g in gaps.items():
            correlations_out[b]={label:dict(frames=correlations(frozen_pelvis_rms,v),
                motions=correlations(np.array([r['frozen_regions']['Pelvis']['rms'] for r in motion_rows]),
                                    np.array([r['pivot_gap'][b][label]['rms'] for r in motion_rows]))) for label,v in g.items()}
        # Numerical directional opposition is descriptive geometry, never a force measurement.
        opposition={}
        for b,c in [('Thorax','LThigh'),('Thorax','RThigh'),('LThigh','RThigh')]:
            v=pivot_gap(poses['Pelvis'],poses[b],joint[b]['fits']['frozen']);w=pivot_gap(poses['Pelvis'],poses[c],joint[c]['fits']['frozen'])
            norm=np.linalg.norm(v,axis=1)*np.linalg.norm(w,axis=1);good=np.isfinite(norm)&(norm>1e-18)
            cosine=(v[good]*w[good]).sum(1)/norm[good]
            opposition[b+'__'+c]=dict(n=int(good.sum()),median_cosine=float(np.median(cosine)),opposed_fraction=float(np.mean(cosine<0)))
        independent={b:dict(errors=cert.distribution(poses[b]['error']),frozen_errors_on_same_valid_frames=cert.distribution(frozen_errors[b][poses[b]['valid']]),
            valid_frames=int(poses[b]['valid'].sum()),uncheckable_frames=int((~poses[b]['valid']).sum()),marker_names=groups[b]) for b in BODIES}
        medians=[r['center_distance']['p50'] for r in motion_rows if r['center_distance']['p50'] is not None]
        summary=dict(actor=aid,records=len(entries),frames=cursor,calibration_motions=actor['calibration_motions'],model=cal['model'],
            calibration=prep['calibration'],independent=independent,joints=joint,correlations=correlations_out,directional_opposition=opposition,
            center_distance_all=cert.distribution(center),motion_median_center_distance_span_m=max(medians)-min(medians),
            worst10=[r['motion'] for r in sorted(motion_rows,key=lambda r:-r['frozen_regions']['Pelvis']['rms'])[:10]],
            best5=[r['motion'] for r in sorted(motion_rows,key=lambda r:r['frozen_regions']['Pelvis']['rms'])[:5]],**DENIALS)
        write(folder/'summary.json',summary);write(folder/'motions.json',motion_rows)
        flat=[]
        for r in motion_rows:
            row={k:r[k] for k in ['actor','motion','action','role','frames']}
            for b in BODIES:
                for k in ['rms','p50','p95','max']:
                    row[b+'_B_'+k+'_m']=r['frozen_regions'][b][k];row[b+'_independent_'+k+'_m']=r['independent'][b]['errors'][k]
                row[b+'_uncheckable_frames']=r['independent'][b]['uncheckable_frames']
            for b,g in r['pivot_gap'].items():
                for label,d in g.items():
                    for k in ['n','rms','p50','p95','max']:row[b+'_'+label+'_gap_'+k]=d[k]
            for k,v in r['center_distance'].items():row['center_distance_'+k]=v
            flat.append(row)
        table(folder/'motion_diagnostics.csv',flat)
        with (folder/'independent_poses.npz').open('xb') as f:
            np.savez_compressed(f,**{b+'_'+k:poses[b][k] for b in BODIES for k in ['R','t','valid','count']})
        columns=['motion','frame','time_s','pelvis_B_RMS_m','pelvis_thorax_centroid_distance_m']+[b+'_independent_RMS_m' for b in BODIES]+[b+'_'+method+'_gap_m' for b in BODIES[1:] for method in ('frozen','calibration','oracle','oracle_child0')]
        with gzip.open(folder/'frame_diagnostics.csv.gz','xt',newline='') as f:
            w=csv.writer(f);w.writerow(columns)
            for r in entries:
                for i,t in enumerate(r['time']):
                    j=r['start']+i;values=[t,frozen_pelvis_rms[j],center[j]]+[poses[b]['frame_rms'][j] for b in BODIES]+[gaps[b][method][j] for b in BODIES[1:] for method in ('frozen','calibration','oracle','oracle_child0')]
                    w.writerow([r['motion'],i,*['' if not np.isfinite(x) else format(x,'.10g') for x in values]])
        summaries.append(summary);allmotions.extend(motion_rows)
        print(json.dumps(dict(actor=aid,records=len(entries),elapsed_s=time.monotonic()-start,joints={b:{k:[v['all_gap']['rms']*1000,v['all_gap']['p95']*1000] for k,v in d['fits'].items()} for b,d in joint.items()})),flush=True)
    write(run/'summary.json',dict(actors=summaries,records=135,frames=538493,**DENIALS))
    for p,s in INPUTS.items():assert u.sha(p)==s,p
    write(run/'audit.json',dict(passed=True,source_clocks_masks_and_denominators_verified=True,independent_SSE_bounded_by_frozen_B=True,
        oracle_SSE_bounded_by_calibration_and_child_zero_fits=True,inputs=[dict(path=p,sha256=s) for p,s in sorted(INPUTS.items())],
        dependencies=u.dependencies(__file__),self_tests=policy['self_tests'],elapsed_s=time.monotonic()-start,**DENIALS))
    print(json.dumps(dict(completed=True,elapsed_s=time.monotonic()-start)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--run',default='run_v1');args=p.parse_args()
    u.environment()
    if args.self_test:print(json.dumps(self_test()))
    else:analyze(OUT/args.run)
