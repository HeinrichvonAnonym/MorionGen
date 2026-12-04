#!/usr/bin/env python
"""Read-only single-interchange review of Han candidates, worst five and calibration.

This is finite distance-hypothesis enumeration, not a pose/model/IK fit. Every
hypothesis remains separate from the original labels and frozen residuals.
"""
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import ast,json,shutil,sys
import numpy as np
import osim_han_opencap_fail_forensics as f


def review(points,labels,references):
    n=len(labels);perms=[list(range(n))];swaps=[[]]
    for a,b in combinations(range(n),2):
        p=list(range(n));p[a],p[b]=p[b],p[a];perms.append(p);swaps.append([labels[a],labels[b]])
    perms=np.array(perms);pairs=list(combinations(range(n),2));left=np.array([i for i,j in pairs]);right=np.array([j for i,j in pairs])
    complete=np.isfinite(points).all((1,2));ids=np.flatnonzero(complete)
    if not len(ids):return {'uncheckable':True,'complete_frames':0}
    D=f.pair_matrix(points[ids]);hyp=D[:,perms[:,left],perms[:,right]]
    results=[]
    for reference in [np.mean(references,axis=0),*references]:
        cost=np.sqrt(np.mean((hyp-reference[None,None,:])**2,axis=2))
        med=np.median(cost,axis=0);rank=np.argsort(med,kind='stable');winner=np.argmin(cost,axis=1)
        rows=[{'rank':position+1,'interchange':swaps[k],'median_frame_pair_RMS_m':float(med[k]),
               'winning_frames':int((winner==k).sum()),'winning_fraction':float(np.mean(winner==k))}
              for position,k in enumerate(rank)]
        results.append({'identity_median_pair_RMS_m':float(med[0]),'identity_rank':int(np.flatnonzero(rank==0)[0]+1),
                        'best':rows[0],'runner_up':rows[1],'all_hypotheses':rows})
    return {'complete_frames':len(ids),'total_frames':len(points),'labels':labels,
        'hypotheses_tested':len(perms),'combined_calibration':results[0],
        'separate_calibrations':[{k:v for k,v in x.items() if k!='all_hypotheses'} for x in results[1:]],
        'global_best_agrees_between_two_calibration_references':results[1]['best']['interchange']==results[2]['best']['interchange'],
        'cannot_exclude_multi_label_permutations_or_unobserved_physical_causes':True}


def main():
    f.environment();out=f.OUT/'han_correspondence_review';out.mkdir(exist_ok=False,parents=True)
    for node in ast.walk(ast.parse(Path(__file__).read_text())):
        if isinstance(node,ast.Call):
            name=node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else ''
            assert name not in {'solve','calibrate','compile_model','NativeOSIM'},name
    shutil.copyfile(__file__,out/'implementation.py')
    run=f.RUNS/'20261128_han_optical_certificates/run_v3';reg=f.read(run/'registration.json');cfg=reg['config'];names=list(cfg['markers']);groups=f.model_groups(cfg)
    old=f.read(f.PRIOR/'run_v1/han/layout_candidates.json')
    candidates={(r['actor'],r['motion'],r['body']) for r in old if r['view']=='source_valid'}
    previous=f.read(f.PRIOR/'single_interchange_review/results.json')
    old_lookup={(r['actor'],r['motion'],r['body']):r for r in previous if r['source']=='han'}
    f.write(out/'registration.json',{'baseline':f.BASELINE,'implementation':f.asset(out/'implementation.py'),
        'scope':'Every retained source-valid historical candidate segment plus all six major regions in each actor worst five RMS records and both original calibrations',
        'hypotheses':'Identity plus every single transposition in each original bound marker group; no exhaustive 10! thigh inference',
        'references':'Original two calibration source-valid pair medians, jointly and separately',
        'new_acceptance_threshold':False,'no_model_or_pose_optimization':True,**f.DENIALS})
    results=[];compared=0
    for actor in reg['actors']:
        aid=actor['actor_id'];source_rows={r['motion']:r for r in actor['records']}
        records={m:f.read(run/aid.replace('/','_')/'records'/m/'result.json') for m in source_rows}
        worst={r['motion'] for r in sorted(records.values(),key=lambda r:-r['fit_errors_m']['rms'])[:5]}
        work=defaultdict(set)
        for a,m,b in candidates:
            if a==aid and m in source_rows:work[m].add(b)
        for m in worst|set(actor['calibration_motions']):
            work[m].update(['Pelvis','LUpperArm','RUpperArm','Thorax','LThigh','RThigh'])
        cal_data=[f.raw_record(source_rows[m],names)[0] for m in actor['calibration_motions']]
        for motion in sorted(work):
            row=source_rows[motion];p,t,reasons,e=f.raw_record(row,names)
            for body in sorted(work[motion]):
                labels=groups[body];ids=[names.index(n) for n in labels]
                references=[np.nanmedian(f.pair_distances(cp[:,ids])[1],axis=0) for cp in cal_data]
                result=review(p[:,ids],labels,references)
                result.update(actor=aid,motion=motion,role=row['role'],body=body,
                    historical_candidate_segment=(aid,motion,body) in candidates,actor_worst5_motion=motion in worst,
                    calibration_motions=actor['calibration_motions'],source_evidence=row['prescreen_evidence'],**f.DENIALS)
                previous=old_lookup.get((aid,motion,body))
                if previous and previous['labels']==labels and not result.get('uncheckable'):
                    a=result['combined_calibration'];assert abs(a['identity_median_pair_RMS_m']-previous['identity_RMS_median_m'])<1e-12
                    assert abs(a['best']['median_frame_pair_RMS_m']-previous['best_RMS_median_m'])<1e-12;compared+=1
                results.append(result)
            print(aid,motion,len(work[motion]),flush=True)
    f.write_gz(out/'all_hypotheses.json.gz',results)
    rows=[]
    for r in results:
        if r.get('uncheckable'):continue
        a=r['combined_calibration'];b=a['best'];c=a['runner_up']
        rows.append({k:r[k] for k in ['actor','motion','role','body','historical_candidate_segment','actor_worst5_motion','complete_frames','total_frames']}|
            {'identity_RMS_m':a['identity_median_pair_RMS_m'],'identity_rank':a['identity_rank'],'best_single_interchange':b['interchange'],
             'best_RMS_m':b['median_frame_pair_RMS_m'],'runner_up_RMS_m':c['median_frame_pair_RMS_m'],
             'best_winning_fraction':b['winning_fraction'],'agrees_between_calibration_references':r['global_best_agrees_between_two_calibration_references'],
             'calibration_1_best':r['separate_calibrations'][0]['best']['interchange'],
             'calibration_2_best':r['separate_calibrations'][1]['best']['interchange']})
    f.table(out/'summary.csv',rows)
    f.write(out/'audit.json',{'completed':True,'segment_records':len(results),'prior_hypotheses_reproduced':compared,
        'input_assets':[{'path':p,'sha256':s} for p,s in sorted(f.INPUTS.items())],
        'dependencies':f.dependencies(),**f.DENIALS})
    print(json.dumps({'completed':True,'segment_records':len(results),'prior_hypotheses_reproduced':compared}),flush=True)


def scalar_shape_minimum(points,sites,valid):
    """Closed-form minimum proper-rigid SSE; return scalars, never R/T or poses.

    Centered cross-covariance singular values suffice for the exact scalar
    relaxation. Bodies are independent for this bound: no tree is solved and
    the result is not a feasible articulated trajectory or replacement score.
    """
    count=valid.sum(1);Y=np.where(valid[...,None],points,0.)
    X=np.broadcast_to(np.asarray(sites),Y.shape)
    cx=np.where(valid[...,None],X,0.).sum(1)/np.maximum(count,1)[:,None]
    cy=Y.sum(1)/np.maximum(count,1)[:,None]
    X=np.where(valid[...,None],X-cx[:,None],0.);Y=np.where(valid[...,None],Y-cy[:,None],0.)
    H=X.swapaxes(1,2)@Y
    singular=np.linalg.svd(H,compute_uv=False)
    sign=np.where(np.linalg.det(H)<0,-1.,1.)
    nuclear=singular[:,0]+singular[:,1]+sign*singular[:,2]
    minimum=(X*X).sum((1,2))+(Y*Y).sum((1,2))-2*nuclear
    assert np.min(minimum)>-1e-10
    return np.maximum(minimum,0.),count


def shape_bound():
    f.environment();out=f.OUT/'shape_floor_review';out.mkdir(exist_ok=False,parents=True)
    shutil.copyfile(__file__,out/'implementation.py')
    p=np.array([[0,0,0],[.1,.02,0],[.03,.12,.01],[.09,.08,.07],[.15,-.31,.06]])
    q=np.broadcast_to(p,(3,5,3)).copy()+[1.2,.4,-3.]
    mask=np.ones((3,5),bool);mask[1,1:]=False;mask[2,2:]=False
    minimum,count=scalar_shape_minimum(q,p,mask);assert max(minimum)<1e-12 and count.tolist()==[5,1,2]
    mirror=q.copy();mirror[:,:,0]*=-1
    reflected,_=scalar_shape_minimum(mirror,p,np.ones((3,5),bool));assert min(reflected)>1e-5
    f.write(out/'registration.json',{'baseline':f.BASELINE,'implementation':f.asset(out/'implementation.py'),
        'method':'Analytical proper-rigid least-squares scalar via covariance singular values only; no singular vectors, rotations, translations, poses or model parameters are generated',
        'scope':'Same frozen local attachments and original reliable points; independent-body relaxation is not a valid tree trajectory',
        'interpretation':'Gap to frozen SSE includes tree constraints, joint anchors and existing solution choice. It does not isolate these causes or prove an attainable tree error.',
        'self_tests':{'known_rigid_and_missing_point_controls':True,'improper_reflection_not_silently_allowed':True},**f.DENIALS})
    rows=[];actors=[]
    for source,path in [('han','20261128_han_optical_certificates/run_v3'),('opencap','20261128_opencap_optical_certificates/run_v1')]:
        run=f.RUNS/path;reg=f.read(run/'registration.json');cfg=reg['config'];names=list(cfg['markers']);groups=f.model_groups(cfg)
        for actor in reg['actors']:
            aid=actor['actor_id']
            if source=='opencap' and aid not in ['opencap/subject2','opencap/subject11']:continue
            prep=f.read(run/aid.replace('/','_')/'prepared.json');cal=f.read(prep['calibration'])
            totals=defaultdict(lambda:{'n':0,'scalar_minimum_SSE_m2':0.,'frozen_SSE_m2':0.})
            for row in actor['records']:
                p,t,reasons,e=f.raw_record(row,names)
                result=f.read(run/aid.replace('/','_')/'records'/row['motion']/'result.json');f.verify(result['states'])
                with np.load(result['states']['path']) as z:err=z['marker_residual_m']
                assert np.array_equal(np.isfinite(err),reasons==0)
                for body,labels in groups.items():
                    ids=[names.index(n) for n in labels];sites=np.array([cal['local_sites_m'][n] for n in labels]);valid=np.isfinite(err[:,ids])
                    minimum,count=scalar_shape_minimum(p[:,ids],sites,valid)
                    actual=np.nansum(err[:,ids]**2,axis=1);assert np.all(minimum<=actual+1e-9),(aid,row['motion'],body)
                    r={'actor':aid,'motion':row['motion'],'role':row['role'],'body':body,'n':int(count.sum()),
                        'scalar_minimum_SSE_m2':float(minimum.sum()),'frozen_SSE_m2':float(actual.sum())}
                    r['scalar_minimum_RMS_m']=float(np.sqrt(r['scalar_minimum_SSE_m2']/r['n'])) if r['n'] else None
                    r['frozen_RMS_m']=float(np.sqrt(r['frozen_SSE_m2']/r['n'])) if r['n'] else None
                    rows.append(r)
                    for k in ['n','scalar_minimum_SSE_m2','frozen_SSE_m2']:totals[body][k]+=r[k]
                print(aid,row['motion'],flush=True)
            whole={k:sum(r[k] for r in totals.values()) for k in ['n','scalar_minimum_SSE_m2','frozen_SSE_m2']}
            for r in [whole,*totals.values()]:
                r['scalar_minimum_RMS_m']=float(np.sqrt(r['scalar_minimum_SSE_m2']/r['n']))
                r['frozen_RMS_m']=float(np.sqrt(r['frozen_SSE_m2']/r['n']))
                r['frozen_SSE_above_independent_body_floor_fraction']=1-r['scalar_minimum_SSE_m2']/r['frozen_SSE_m2']
            actors.append({'actor':aid,'whole':whole,'bodies':dict(totals)})
    f.table(out/'all_motion_region_scalar_bounds.csv',rows)
    f.write(out/'summary.json',{'actors':actors,'no_pose_estimates_generated':True,**f.DENIALS})
    f.write(out/'audit.json',{'completed':True,'all_scalar_minima_bounded_by_original_SSE':True,
        'input_assets':[{'path':p,'sha256':s} for p,s in sorted(f.INPUTS.items())],**f.DENIALS})
    print(json.dumps({'completed':True,'records':437,'region_rows':len(rows)}),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--shape-bound']:shape_bound()
    else:main()
