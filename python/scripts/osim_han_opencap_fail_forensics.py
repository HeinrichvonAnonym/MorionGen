#!/usr/bin/env python
"""Read-only frozen-residual/source-distance forensics; NEVER run IK or fit poses.

Large outputs are restricted to the approved external volume. The only repo
deliverables are this script, the review note, and a small summary JSON.
"""
from pathlib import Path
from itertools import combinations, permutations
from collections import defaultdict, Counter
import argparse, ast, csv, gzip, hashlib, importlib.util, json, os, shutil, subprocess, sys, time
import numpy as np
import scipy

ROOT=Path('/home/heinrich/MorionGen-k5-actor-prior')
OUT=Path('/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261128_han_opencap_fail_forensics')
RUNS=ROOT/'develop_logs/test_runs'
PRIOR=RUNS/'20261127_han_opencap_prescreen'
BASELINE='ea58b3a54e52fae882937e3e5a2147bc56be86ae'
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.core import certification as cert

DENIALS={'A_qualified':False,'k2_0_allowed':False,'IK_runs':0,'pose_fits':0,
         'model_changes':False,'source_disposition_changes':False,'labels_changed':False,
         'acceptance_threshold_changes':False,'repaired_points_used':0}
INPUTS={}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def asset(path):
    p=Path(path).absolute();return {'path':str(p),'sha256':sha(p)}


def verify(ref):
    p=ref['path']
    if p not in INPUTS:
        assert sha(p)==ref['sha256'],p;INPUTS[p]=ref['sha256']
    else:assert INPUTS[p]==ref['sha256'],p


def read(path):
    if isinstance(path,dict):verify(path);path=path['path']
    else:
        p=Path(path).absolute()
        if str(p) not in INPUTS:INPUTS[str(p)]=sha(p)
    return json.loads(Path(path).read_text())


def destination(path):
    p=Path(path).absolute()
    assert p.is_relative_to(OUT) and p!=OUT,p
    p.parent.mkdir(parents=True,exist_ok=True)
    return p


def write(path,value):
    p=destination(path)
    with p.open('x') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    return asset(p)


def write_gz(path,value):
    p=destination(path)
    with gzip.open(p,'xt') as f:json.dump(value,f,separators=(',',':'),ensure_ascii=False,allow_nan=False)
    return asset(p)


def table(path,rows):
    if not rows:return None
    p=destination(path)
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
    return asset(p)


def stats(values):
    v=np.asarray(values);v=v[np.isfinite(v)]
    d=cert.distribution(v);d['SSE_m2']=float(np.dot(v,v));return d


def environment():
    expected=read(RUNS/'20261127_k5_core_consolidation/environment.json')
    assert sys.version==expected['python_version'] and np.__version__==expected['numpy'] and scipy.__version__==expected['scipy']
    assert Path(sys.executable).resolve()==Path(expected['python']).resolve()
    assert all(os.environ.get(k)=='1' for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'])
    import opensim
    assert opensim.GetVersionAndDate()==expected['opensim']
    return expected


def dependencies():
    classes={r['path']:r['class'] for r in read(ROOT/'config/evalkit_osim_alignment_v1/active_architecture_v1.json')['entries']}
    queue=[Path(__file__)];seen=set()
    while queue:
        p=queue.pop().resolve()
        if p in seen:continue
        seen.add(p);relative=str(p.relative_to(ROOT));assert classes.get(relative)!='frozen_historical',relative
        package='' if p==Path(__file__).resolve() else '.'.join(p.relative_to(ROOT/'utils').with_suffix('').parts[:-1])
        for node in ast.walk(ast.parse(p.read_text())):
            names=[]
            if isinstance(node,ast.ImportFrom):
                name=importlib.util.resolve_name('.'*node.level+(node.module or ''),package) if node.level else node.module
                if name:names=[name]+[name+'.'+x.name for x in node.names]
            elif isinstance(node,ast.Import):names=[x.name for x in node.names]
            for name in names:
                if name.startswith('motiogen.'):
                    q=(ROOT/'utils').joinpath(*name.split('.'))
                    queue.extend(x for x in [q.with_suffix('.py'),q/'__init__.py'] if x.exists())
    calls=[]
    for node in ast.walk(ast.parse(Path(__file__).read_text())):
        if isinstance(node,ast.Call):
            name=node.func.attr if isinstance(node.func,ast.Attribute) else node.func.id if isinstance(node.func,ast.Name) else ''
            assert name not in {'solve','calibrate','compile_model','NativeOSIM','evaluate_one','prepare_one','run_ik'},name
            calls.append(name)
    loaded=[]
    for name,module in list(sys.modules.items()):
        f=getattr(module,'__file__',None)
        if name.startswith('motiogen.') and f:
            relative=str(Path(f).resolve().relative_to(ROOT));assert classes.get(relative)!='frozen_historical';loaded.append(relative)
    return {'static_graph':[asset(p) for p in sorted(seen)],'loaded_modules':sorted(loaded),
            'forbidden_execution_calls_present':False,'frozen_historical_imports':[]}


def fingerprint(path):
    p=Path(path)
    return {'link':os.readlink(p)} if p.is_symlink() else {'sha256':sha(p)}


def main_tree():
    root=Path('/home/heinrich/MorionGen');data={}
    for base,dirs,files in os.walk(root,followlinks=False):
        if Path(base)==root:dirs[:]=[d for d in dirs if d!='.git']
        for name in dirs+files:
            p=Path(base)/name
            if p.is_symlink() or p.is_file():data[str(p.relative_to(root))]=fingerprint(p)
    return data


def protect(mode):
    OUT.mkdir(exist_ok=True,parents=True)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==BASELINE
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='codex/k5-actor-prior'
    frozen=read(RUNS/'20261127_k5_core_consolidation/frozen_inputs.json')['assets'];assert len(frozen)==3350
    for ref in frozen:assert sha(ref['path'])==ref['sha256'],ref['path']
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')[:-1]
    state={p:fingerprint(ROOT/p) for p in tracked};main=main_tree()
    master=subprocess.check_output(['git','rev-parse','master'],cwd=ROOT,text=True).strip()
    if mode=='before':
        assert not subprocess.check_output(['git','diff','--name-only',BASELINE],cwd=ROOT,text=True).strip()
        write_gz(OUT/'tracked_before.json.gz',state);write_gz(OUT/'main_before.json.gz',main)
        result={'baseline':BASELINE,'master':master,'tracked_files_and_links':len(state),'main_files_and_links':len(main),'frozen_count':3350}
    else:
        with gzip.open(OUT/'tracked_before.json.gz','rt') as f:old=json.load(f)
        with gzip.open(OUT/'main_before.json.gz','rt') as f:old_main=json.load(f)
        base=read(OUT/'protection_before.json')
        # New tracked deliverables may be added only after this audit.
        changed=[p for p in old if state.get(p)!=old[p]]
        main_changed=[p for p in set(main)|set(old_main) if main.get(p)!=old_main.get(p)]
        assert not changed and not main_changed and master==base['master'],(changed,main_changed)
        assert not (ROOT/'plans').exists()
        result={'passed':True,'baseline':BASELINE,'frozen_assets_unchanged':3350,
            'all_previous_tracked_files_and_links_unchanged':len(old),'main_files_and_links_unchanged':len(main),
            'master_unchanged':True,'plans_unchanged':True,'old_models_trajectories_certificates_dispositions_unchanged':True,
            'dashboard_a_to_k_and_core_unchanged':True}
    write(OUT/('protection_'+mode+'.json'),result);print(json.dumps(result),flush=True)


def raw_record(row,names):
    evidence=read(row['prescreen_evidence']);meta=evidence['source_metadata'];verify(meta['decoded']);verify(evidence['masks'])
    with np.load(meta['decoded']['path'],allow_pickle=False) as z:
        ix=[z['names'].tolist().index(n) for n in names];p=z['points'][:,ix].copy();t=z['times'].copy();valid=z['valid'][:,ix].copy()
    with np.load(evidence['masks']['path'],allow_pickle=False) as z:
        ix=[z['names'].tolist().index(n) for n in names]
        old=z['original_reasons'][:,ix];reasons=z['reasons'][:,ix]
        assert np.array_equal(t,z['times'])
    assert np.array_equal(valid,(old==0)&np.isfinite(p).all(-1))
    p[(old!=0)|~valid]=np.nan
    return p,t,reasons,evidence


def pair_matrix(p):
    return np.linalg.norm(p[:,:,None,:]-p[:,None,:,:],axis=-1)


def pair_distances(p):
    pairs=list(combinations(range(p.shape[1]),2))
    return pairs,np.stack([np.linalg.norm(p[:,i]-p[:,j],axis=-1) for i,j in pairs],1)


def permutation_diagnostics(points,reference,labels,bounds=None):
    perms=np.array(list(permutations(range(len(labels)))),int);pairs=list(combinations(range(len(labels)),2))
    left=np.array([p[0] for p in pairs]);right=np.array([p[1] for p in pairs])
    complete=np.isfinite(points).all((1,2));ix=np.flatnonzero(complete)
    if not len(ix):return {'uncheckable':True,'complete_frames':0},None
    D=pair_matrix(points[ix]);hyp=D[:,perms[:,left],perms[:,right]]
    cost=np.sqrt(np.mean((hyp-reference[None,None,:])**2,axis=2))
    med=np.median(cost,axis=0);rank=np.argsort(med,kind='stable');best=int(rank[0]);winners=np.argmin(cost,axis=1)
    median_pair_distances=np.median(hyp,axis=0)
    rows=[]
    for position,k in enumerate(rank,1):
        r={'rank':position,'permutation_id':int(k),'canonical_to_observed':dict(zip(labels,[labels[j] for j in perms[k]])),
            'permutation':perms[k].tolist(),'median_frame_pair_RMS_m':float(med[k]),
            'P95_frame_pair_RMS_m':float(np.percentile(cost[:,k],95)),
            'RMS_of_pair_medians_m':float(np.sqrt(np.mean((median_pair_distances[k]-reference)**2))),
            'winning_frames':int((winners==k).sum()),'winning_fraction':float(np.mean(winners==k))}
        if bounds is not None:r['pairs_outside_frozen_median_envelope']=int((abs(median_pair_distances[k]-reference)>bounds).sum())
        rows.append(r)
    result={'complete_frames':len(ix),'total_frames':len(points),'labels':labels,'permutations_tested':len(perms),
        'identity_median_pair_RMS_m':float(med[0]),'identity_rank':int(np.flatnonzero(rank==0)[0]+1),
        'best':rows[0],'runner_up':rows[1],'all_hypotheses':rows,
        'comparison_is_distance_only':True,'labels_applied':False}
    traces={'frame_index':ix,'identity_pair_RMS_m':cost[:,0],'best_pair_RMS_m':cost[:,best],
            'winner_permutation_id':winners,'all_permutations':perms,
            'raw_pair_distances_m':D[:,left,right],
            'best_hypothetical_pair_distances_m':hyp[:,best,:]}
    return result,traces


def self_test(folder):
    checks=[]
    p=np.array([[0,0,0],[.1,.02,0],[.03,.12,.01],[.09,.08,.07],[.15,-.31,.06]])
    frames=np.broadcast_to(p,(20,5,3)).copy();pairs,d=pair_distances(frames);ref=d[0]
    perm=np.array([1,2,0,3,4]);result,_=permutation_diagnostics(frames[:,perm]+[1.2,-.3,4.5],ref,list('abcde'))
    assert result['best']['permutation']==np.argsort(perm).tolist() and result['best']['median_frame_pair_RMS_m']<1e-12
    checks.append('Full 5! enumeration recovers a three-cycle absent from single-interchange search')
    result,_=permutation_diagnostics(frames,ref,list('abcde'));assert result['best']['permutation']==list(range(5))
    checks.append('Normal rigid translation and identity control preserve correspondence')
    bad=frames.copy();bad[:,0,0]+=.035;result,_=permutation_diagnostics(bad,ref,list('abcde'))
    assert result['best']['median_frame_pair_RMS_m']>1e-3
    checks.append('A physical point-distance deformation cannot be explained away by permutation')
    rng=np.random.default_rng(6);obs=frames+rng.normal(size=frames.shape)*.01
    err=np.linalg.norm(obs-frames,axis=-1);_,dd=pair_distances(obs)
    bound=((dd-ref)**2).sum(1)/(2*(5-1))
    assert np.all(bound<=(err**2).sum(1)+1e-14)
    checks.append('Triangle-inequality rigid-distance SSE lower bound')
    v=err.copy();before=sha_array(v);stats(v[:,:3]);assert sha_array(v)==before
    checks.append('Subset sensitivity reads unchanged frozen residuals')
    return write(folder/'self_tests.json',{'passed':True,'checks':checks,**DENIALS})


def sha_array(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


def distance_stats(d):
    v=np.asarray(d);v=v[np.isfinite(v)]
    if not len(v):return dict(n=0,median_m=None,mean_m=None,within_P95_m=None,p05_m=None,p95_m=None,variance_m2=None)
    med=float(np.median(v))
    return {'n':len(v),'median_m':med,'mean_m':float(np.mean(v)),
        'within_P95_m':float(np.percentile(abs(v-med),95)),
        'p05_m':float(np.percentile(v,5)),'p95_m':float(np.percentile(v,95)),
        'variance_m2':float(np.var(v))}


def score_columns(E,names,owners,total):
    rows=[]
    for i,n in enumerate(names):
        d=stats(E[:,i]);rows.append(dict(marker=n,body=owners[n],**d,SSE_fraction=d['SSE_m2']/total))
    rows.sort(key=lambda r:-r['SSE_m2'])
    return [dict(rank=i+1,**r) for i,r in enumerate(rows)]


def model_groups(cfg):
    return {b:[n for n in cfg['markers'] if cfg['markers'][n]['body']==b] for b in cfg['names']}


def calibration_pairs(actor,cfg,cal):
    names=list(cfg['markers']);groups=model_groups(cfg);motions=[r for r in actor['records'] if r['role']=='calibration']
    assert len(motions)==2
    refs={};cache={}
    for row in motions:
        p,t,reasons,e=raw_record(row,names);cache[row['motion']]=(p,t,reasons)
        for body,labels in groups.items():
            ids=[names.index(n) for n in labels]
            if len(ids)<2:continue
            pairs,d=pair_distances(p[:,ids])
            for k,(i,j) in enumerate(pairs):
                key=(body,labels[i],labels[j]);refs.setdefault(key,[]).append(distance_stats(d[:,k]))
    return refs,cache


def analyze_source(source,run,folder):
    reg=read(run/'registration.json');cfg=reg['config'];names=list(cfg['markers']);groups=model_groups(cfg)
    actors=[a for a in reg['actors'] if source=='han' or a['actor_id'] in ['opencap/subject2','opencap/subject11']]
    expected=403 if source=='han' else 34
    assert sum(len(a['records']) for a in actors)==expected
    historical=read(PRIOR/'run_v1'/source/'layout_candidates.json')
    candidates={(x['actor'],x['motion']) for x in historical if x['view']=='source_valid'}
    frame_count=sum(r['frames'] for a in actors for r in a['records'])
    E=np.full((frame_count,len(names)),np.nan);is_candidate=np.zeros(frame_count,bool);is_cal=np.zeros(frame_count,bool)
    offsets={};records=[];rankings={};profiles=[];source_bounds=[];cal_tables=[];worst=[];actor_summaries=[];permutation_results=[]
    owners={n:cfg['markers'][n]['body'] for n in names};pos=0
    pair_path=destination(folder/(source+'_all_pair_contrasts.csv'));pair_file=pair_path.open('x',newline='');pair_writer=None
    all_selected_pairs=[];all_hypotheses=[]
    for actor in actors:
        aid=actor['actor_id'];short=aid.split('/')[-1];afolder=folder/source/short;afolder.mkdir(parents=True,exist_ok=False)
        prep=read(run/aid.replace('/','_')/'prepared.json');cal=read(prep['calibration']);verify(cal['model'])
        assert len(cal['local_sites_m'])==len(names)
        sources=actor['records'];refs,cal_cache=calibration_pairs(actor,cfg,cal)
        detector=read(PRIOR/'run_v1'/source/'detectors'/(short+'.json'))['long']
        det={frozenset(x['markers']):x for x in detector['pairs'] if x['qualified']}
        raw_results={r['motion']:read(run/aid.replace('/','_')/'records'/r['motion']/'result.json') for r in sources}
        selected=set(r['motion'] for r in sorted(raw_results.values(),key=lambda r:-r['fit_errors_m']['rms'])[:5])
        selected|={r['motion'] for r in sources if r['role']=='calibration'}
        if source=='opencap':selected={r['motion'] for r in sources}
        accum={};body_bounds=defaultdict(lambda:dict(n=0,actual_SSE=0.,frozen_SSE_bound=0.,within_motion_SSE_bound=0.))
        start=pos;actor_rows=[];perms_for_actor=[]
        for row in sources:
            motion=row['motion'];result=raw_results[motion];verify(result['states'])
            p,t,reasons,evidence=raw_record(row,names)
            with np.load(result['states']['path'],allow_pickle=False) as z:
                err=z['marker_residual_m'];status=z['solver_status'];assert z['marker_names'].tolist()==names
                assert np.array_equal(z['time'],t) and np.array_equal(np.isfinite(err),reasons==0)
            n=len(t);E[pos:pos+n]=err;flag=(aid,motion) in candidates
            is_candidate[pos:pos+n]=flag;is_cal[pos:pos+n]=row['role']=='calibration';pos+=n
            whole=stats(err);assert whole['n']==result['original_reliable_points']
            assert np.isclose(whole['rms'],result['fit_errors_m']['rms'],rtol=1e-12,atol=1e-14)
            info={'actor':aid,'motion':motion,'role':row['role'],'frames':n,'historical_layout_candidate':flag,
                  'whole':whole,'regions':{},'unconverged_frames':int((status<=0).sum()),
                  'unconverged_SSE_m2':stats(err[status<=0])['SSE_m2'],'source_evidence':row['prescreen_evidence'],
                  'states':result['states'],'pair_evidence_top':{},'model_distance_bounds':{}}
            for body,labels in groups.items():
                ids=[names.index(x) for x in labels];err_body=err[:,ids];info['regions'][body]=stats(err_body)
                nobs=np.isfinite(err_body).sum(1);nb=int(nobs.sum());bs=body_bounds[body];bs['n']+=nb;bs['actual_SSE']+=info['regions'][body]['SSE_m2']
                if len(ids)<2:continue
                pairs,d=pair_distances(p[:,ids]);good=np.isfinite(err_body)
                dmodel=np.array([np.linalg.norm(np.array(cal['local_sites_m'][labels[i]])-cal['local_sites_m'][labels[j]]) for i,j in pairs])
                bound_frame=np.zeros(n);within_bound=0.;rows_body=[]
                w=np.divide(1.,2*(nobs-1),out=np.zeros(n),where=nobs>1)
                for k,(i,j) in enumerate(pairs):
                    left,right=labels[i],labels[j];raw_s=distance_stats(d[:,k]);valid=good[:,i]&good[:,j]
                    rd=np.where(valid,d[:,k],np.nan);reliable_s=distance_stats(rd);c1,c2=refs[(body,left,right)]
                    cm=(c1['median_m']+c2['median_m'])/2 if c1['median_m'] is not None and c2['median_m'] is not None else None
                    frozen=det.get(frozenset([left,right]));delta=np.where(valid,d[:,k]-dmodel[k],0.)
                    bound_frame+=w*delta**2
                    weights=w[valid];v=d[valid,k];W=float(weights.sum());D=float(np.dot(weights,v));D2=float(np.dot(weights,v*v))
                    intrinsic=max(0.,D2-D*D/W) if W else 0.;within_bound+=intrinsic
                    key=(body,left,right)
                    if key not in accum:
                        accum[key]=dict(N=0,S=0.,Q=0.,motion_mean_Q=0.,within_SS=0.,W=0.,WD=0.,WD2=0.,
                            within_bound=0.,model_m=float(dmodel[k]),medians=[],within_P95=[],
                            cal_medians=[c1['median_m'],c2['median_m']],observations=[])
                    ac=accum[key];nv=reliable_s['n'];ac['W']+=W;ac['WD']+=D;ac['WD2']+=D2;ac['within_bound']+=intrinsic
                    if nv:
                        mu=reliable_s['mean_m'];var=reliable_s['variance_m2']
                        ac['N']+=nv;ac['S']+=nv*mu;ac['Q']+=nv*(var+mu*mu);ac['motion_mean_Q']+=nv*mu*mu;ac['within_SS']+=nv*var
                    if raw_s['median_m'] is not None:
                        ac['medians'].append(raw_s['median_m']);ac['within_P95'].append(raw_s['within_P95_m'])
                        ac['observations'].append({'motion':motion,'median_m':raw_s['median_m'],'within_P95_m':raw_s['within_P95_m']})
                    pair_row={'actor':aid,'motion':motion,'role':row['role'],'body':body,'left':left,'right':right,
                        **{'raw_'+k:v for k,v in raw_s.items()},**{'reliable_'+k:v for k,v in reliable_s.items()},
                        'calibration_1':actor['calibration_motions'][0],'calibration_2':actor['calibration_motions'][1],
                        'calibration_1_median_m':c1['median_m'],'calibration_2_median_m':c2['median_m'],
                        'calibration_1_within_P95_m':c1['within_P95_m'],'calibration_2_within_P95_m':c2['within_P95_m'],
                        'calibration_median_difference_m':abs(c1['median_m']-c2['median_m']) if cm is not None else None,
                        'equal_action_calibration_reference_m':cm,'frozen_model_pair_distance_m':float(dmodel[k]),
                        'motion_median_delta_from_calibration_m':raw_s['median_m']-cm if cm is not None and raw_s['median_m'] is not None else None,
                        'prior_frozen_detection_bound_m':frozen['absolute_deviation_bound_m'] if frozen else None}
                    if pair_writer is None:pair_writer=csv.DictWriter(pair_file,fieldnames=list(pair_row));pair_writer.writeheader()
                    pair_writer.writerow(pair_row);rows_body.append(pair_row)
                    # Cross-check every recomputed source-valid pair against 9f32ed2.
                    original=evidence['raw_layout']['groups'][body]['pairs']
                    previous=original.get(left+'/'+right,original.get(right+'/'+left))
                    assert previous is not None
                    if raw_s['median_m'] is not None:
                        assert abs(raw_s['median_m']-previous['median_m'])<1e-12,(aid,motion,left,right)
                        assert abs(raw_s['within_P95_m']-previous['absolute_deviation_P95_m'])<1e-12
                assert np.all(bound_frame<=(np.nansum(err_body**2,axis=1)+1e-10)),(aid,motion,body)
                fixed_bound=float(bound_frame.sum());bs['frozen_SSE_bound']+=fixed_bound;bs['within_motion_SSE_bound']+=within_bound
                info['model_distance_bounds'][body]={'reliable_points':nb,
                    'frozen_attachment_RMS_lower_bound_m':float(np.sqrt(fixed_bound/nb)) if nb else None,
                    'any_per_motion_rigid_shape_RMS_lower_bound_m':float(np.sqrt(within_bound/nb)) if nb else None}
                rows_body.sort(key=lambda r:-abs(r['motion_median_delta_from_calibration_m'] or 0.))
                if motion in selected:
                    info['pair_evidence_top'][body]=rows_body[:3];all_selected_pairs.extend(rows_body[:3])
                    # All selected traces retain original clocks. No file-order acquisition claims.
                    if body in ['Pelvis','LUpperArm','RUpperArm','Thorax','LThigh','RThigh']:
                        path=destination(afolder/'traces'/motion/(body+'.npz'))
                        with path.open('xb') as f:np.savez_compressed(f,time=t,pairs=np.array([[labels[i],labels[j]] for i,j in pairs]),
                            raw_distances_m=d,reliable_pairs=np.stack([good[:,i]&good[:,j] for i,j in pairs],1),
                            frozen_model_pair_distance_m=dmodel,
                            calibration_median_m=np.array([[refs[(body,labels[i],labels[j])][a]['median_m'] for i,j in pairs] for a in range(2)]),
                            frozen_marker_residual_m=err_body,marker_names=labels)
            if source=='opencap':
                labels=['L_thigh1','L_thigh2','L_thigh3','L_thigh4','L_knee'];ids=[names.index(x) for x in labels]
                pairs=list(combinations(range(5),2));calrefs=[]
                for cmotion in actor['calibration_motions']:
                    cp=cal_cache[cmotion][0][:,ids];_,cd=pair_distances(cp);calrefs.append(np.nanmedian(cd,axis=0))
                ref=np.mean(calrefs,axis=0);bounds=np.array([det[frozenset([labels[i],labels[j]])]['absolute_deviation_bound_m'] for i,j in pairs])
                diagnostics,traces=permutation_diagnostics(p[:,ids],ref,labels,bounds)
                separate=[]
                for cmotion,cref in zip(actor['calibration_motions'],calrefs):
                    separate_result,_=permutation_diagnostics(p[:,ids],cref,labels)
                    separate.append({'reference_calibration':cmotion,'identity_median_pair_RMS_m':separate_result['identity_median_pair_RMS_m'],
                        'best':separate_result['best'],'runner_up':separate_result['runner_up']})
                for h in diagnostics['all_hypotheses']:all_hypotheses.append(dict(actor=aid,motion=motion,**h))
                # Signed tetrahedra add orientation evidence; near-zero volumes remain ambiguous.
                tetra=[]
                for quad in combinations(range(5),4):
                    def volume(q):
                        a,b,c,d=[q[:,j] for j in quad];return np.einsum('ti,ti->t',b-a,np.cross(c-a,d-a))/6
                    v=volume(p[:,ids]);bp=diagnostics['best']['permutation'];vb=volume(p[:,ids][:,bp])
                    cv=[volume(cal_cache[m][0][:,ids]) for m in actor['calibration_motions']]
                    quant=lambda x:np.nanpercentile(x,[5,50,95]).tolist()
                    tetra.append({'markers':[labels[j] for j in quad],'source_volume_p05_p50_p95_m3':quant(v),
                        'best_hypothesis_volume_p05_p50_p95_m3':quant(vb),'calibration_volume_bands_m3':[quant(x) for x in cv]})
                diagnostics.update(actor=aid,motion=motion,role=row['role'],calibration_motions=actor['calibration_motions'],
                    calibration_pair_medians_m=np.array(calrefs).tolist(),separate_calibration_references=separate,
                    signed_tetrahedra=tetra,source_evidence=row['prescreen_evidence'],**DENIALS)
                permutations_ref=write_gz(afolder/'permutations'/(motion+'.json.gz'),diagnostics)
                traces['time']=t[traces['frame_index']]
                trace_path=destination(afolder/'permutation_traces'/(motion+'.npz'))
                with trace_path.open('xb') as f:np.savez_compressed(f,**traces)
                small={k:v for k,v in diagnostics.items() if k not in ['all_hypotheses','signed_tetrahedra']}
                small['full_evidence']=permutations_ref;perms_for_actor.append(small);permutation_results.append(small)
            actor_rows.append(info);records.append(info)
            print(json.dumps({'source':source,'actor':aid,'motion':motion,'processed_frames':pos,'total_frames':frame_count}),flush=True)
        stop=pos;offsets[aid]=(start,stop);err=E[start:stop];total=stats(err)
        # Full actor statistics must equal the frozen engineering evaluation.
        evaluation=read(run/aid.replace('/','_')/'evaluation.json');old=evaluation['scopes']['retained_all']['fit_errors_m']
        for key in ['rms','p50','p95','p99']:assert np.isclose(total[key],old[key],rtol=1e-12,atol=1e-14),(aid,key)
        ranking=score_columns(err,names,owners,total['SSE_m2']);rankings[aid]=ranking
        table(afolder/'all_marker_ranking.csv',ranking);table(afolder/'top20_markers.csv',ranking[:20])
        actor_profiles=[]
        for (body,left,right),ac in accum.items():
            N=ac['N'];mean=ac['S']/N if N else 0.;between=max(0.,ac['motion_mean_Q']-N*mean*mean)
            bias=N*(mean-ac['model_m'])**2;within=ac['within_SS'];totalss=within+between+bias
            free_bound=max(0.,ac['WD2']-ac['WD']**2/ac['W']) if ac['W'] else 0.
            profile={'actor':aid,'body':body,'left':left,'right':right,'reliable_pair_samples':N,
                'model_distance_m':ac['model_m'],'calibration_medians_m':ac['cal_medians'],
                'raw_motion_median_span_m':max(ac['medians'])-min(ac['medians']) if ac['medians'] else None,
                'raw_within_motion_P95_median_m':float(np.median(ac['within_P95'])) if ac['within_P95'] else None,
                'raw_largest_within_motion':max(ac['observations'],key=lambda r:r['within_P95_m']) if ac['observations'] else None,
                'within_motion_distance_SS_m2':within,'between_motion_mean_distance_SS_m2':between,
                'constant_frozen_model_distance_bias_SS_m2':bias,'total_distance_SS_m2':totalss,
                'within_motion_fraction':within/totalss if totalss else None,
                'between_motion_fraction':between/totalss if totalss else None,'model_bias_fraction':bias/totalss if totalss else None,
                'any_shared_rigid_shape_SSE_lower_bound_m2':free_bound,
                'any_per_motion_rigid_shape_SSE_lower_bound_m2':ac['within_bound']}
            actor_profiles.append(profile);profiles.append(profile)
        bounds=[]
        for body,bs in body_bounds.items():
            relaxed=sum(r['any_shared_rigid_shape_SSE_lower_bound_m2'] for r in actor_profiles if r['body']==body)
            def rms(x):return float(np.sqrt(max(x,0)/bs['n'])) if bs['n'] else None
            bound={'actor':aid,'body':body,'reliable_points':bs['n'],'observed_frozen_RMS_m':rms(bs['actual_SSE']),
                'frozen_attachment_RMS_lower_bound_m':rms(bs['frozen_SSE_bound']),
                'any_shared_rigid_shape_RMS_lower_bound_m':rms(relaxed),
                'any_per_motion_rigid_shape_RMS_lower_bound_m':rms(bs['within_motion_SSE_bound'])}
            bounds.append(bound);source_bounds.append(bound)
        table(afolder/'pair_profiles.csv',actor_profiles);table(afolder/'rigid_distance_bounds.csv',bounds)
        worst_rows=sorted(actor_rows,key=lambda r:-r['whole']['rms'])[:5]
        worst.extend(worst_rows);cal_tables.extend(r for r in actor_rows if r['role']=='calibration')
        write_gz(afolder/'motion_and_pair_evidence.json.gz',actor_rows)
        if perms_for_actor:write(afolder/'permutation_summary.json',perms_for_actor)
        actor_summaries.append({'actor':aid,'motions':len(actor_rows),'frames':stop-start,'whole':total,
            'historical_candidate_motions':sum(r['historical_layout_candidate'] for r in actor_rows),
            'candidate_SSE_fraction':sum(r['whole']['SSE_m2'] for r in actor_rows if r['historical_layout_candidate'])/total['SSE_m2'],
            'unconverged_frames':sum(r['unconverged_frames'] for r in actor_rows),
            'unconverged_SSE_fraction':sum(r['unconverged_SSE_m2'] for r in actor_rows)/total['SSE_m2'],
            'regions':{b:stats(err[:,[names.index(n) for n in labels]]) for b,labels in groups.items()},
            'top20_markers':ranking[:20],'rigid_distance_bounds':bounds})
    pair_file.close();assert pos==frame_count
    total=stats(E);pooled=score_columns(E,names,owners,total['SSE_m2'])
    table(folder/(source+'_pooled_95_markers.csv' if source=='han' else source+'_pooled_47_markers.csv'),pooled)
    table(folder/(source+'_pooled_top20.csv'),pooled[:20]);table(folder/(source+'_rigid_distance_bounds.csv'),source_bounds)
    table(folder/(source+'_selected_pair_contrasts.csv'),all_selected_pairs)
    def flat(row):
        out={k:row[k] for k in ['actor','motion','role','frames','historical_layout_candidate','unconverged_frames','unconverged_SSE_m2']}
        for body,metric in [('whole',row['whole']),*row['regions'].items()]:
            for k in ['n','rms','p50','p95','p99','SSE_m2']:out[body+'_'+k]=metric[k]
        return out
    table(folder/(source+'_all_motion_metrics.csv'),[flat(r) for r in records]);table(folder/(source+'_calibration_metrics.csv'),[flat(r) for r in cal_tables])
    table(folder/(source+'_worst5_per_actor.csv'),[flat(r) for r in worst]);write_gz(folder/(source+'_worst5_with_pair_evidence.json.gz'),worst)
    cohorts={}
    for label,mask in [('historical_candidates',is_candidate),('not_flagged_controls',~is_candidate),
                        ('not_flagged_noncalibration_controls',~is_candidate&~is_cal),('original_calibration',is_cal)]:
        d=stats(E[mask]);cohorts[label]={'frames':int(mask.sum()),'statistics':d,'SSE_fraction':d['SSE_m2']/total['SSE_m2']}
    sensitivity=[];families={}
    if source=='han':
        shoulders=[s+'_sho_'+x for s in ['l','r'] for x in ['ant','post']];hips=['l_hip_grtr','r_hip_grtr'];thumbs=['l_thmb','r_thmb']
        scenarios={'all_95':[],'without_4_shoulder_surface_points':shoulders,'without_2_hip_grtr':hips,
            'without_shoulder4_and_hip2':shoulders+hips,'without_shoulder4_hip2_thumb2':shoulders+hips+thumbs,
            'without_pooled_top10_posthoc':[r['marker'] for r in pooled[:10]],
            'without_pooled_top20_posthoc':[r['marker'] for r in pooled[:20]]}
        for aid,limits in [('pooled',(0,len(E))),*offsets.items()]:
            a,b=limits
            masks={'retained_all':np.ones(b-a,bool),'retained_noncalibration':~is_cal[a:b]}
            originals={scope:stats(E[a:b][mask]) for scope,mask in masks.items()}
            for label,removed in scenarios.items():
                keep=[i for i,n in enumerate(names) if n not in removed]
                for scope,mask in masks.items():
                    original_scope=originals[scope]
                    d=stats(E[a:b][mask][:,keep]) if removed else original_scope
                    sensitivity.append({'actor':aid,'scenario':label,'scope':scope,'removed_markers':removed,
                        'remaining_marker_count':len(keep),**d,'SSE_fraction_removed':1-d['SSE_m2']/original_scope['SSE_m2'],
                        'diagnostic_only_not_reoptimized_not_a_gate':True})
        definitions={'shoulder_surface_4':shoulders,'upperarm_elbow_4':[s+'_elb_'+x for s in ['l','r'] for x in ['lat','med']],
            'upperarm_bicep_tricep_4':[s+'_'+x for s in ['l','r'] for x in ['bicep','tricep']],
            'hip_grtr_2':hips,'thumb_2':thumbs,'hand_surface_2':['l_hand','r_hand']}
        for b,labels in groups.items():definitions[b]=labels
        for label,labels in definitions.items():
            d=stats(E[:,[names.index(n) for n in labels]]);families[label]=dict(d,SSE_fraction=d['SSE_m2']/total['SSE_m2'],markers=labels)
        table(folder/'han_subset_sensitivity.csv',sensitivity)
    else:table(folder/'opencap_all_120_permutation_scores.csv',all_hypotheses)
    retained={(a['actor_id'],r['motion']) for a in actors for r in a['records']}
    summary={'source':source,'scope':'all 7 Han retained actors' if source=='han' else 'two FAIL actors only; other five unchanged',
        'motions':expected,'frames':frame_count,'markers':len(names),'whole':total,'actors':actor_summaries,
        'pooled_top20':pooled[:20],'historical_candidates_original_prescreen':len(candidates),
        'historical_candidates_in_current_scope':len(candidates&retained),
        'prior_candidates_outside_current_scope':[{'actor':a,'motion':m} for a,m in sorted(candidates-retained)],
        'cohorts':cohorts,'marker_families':families,'subset_sensitivity':sensitivity,
        'permutation_summary':permutation_results,'source_pair_table':asset(pair_path),
        'original_denom':read(reg['source_disposition']),**DENIALS}
    write_gz(folder/(source+'_full_summary.json.gz'),summary)
    # Remove large original roster from the compact in-memory summary used by figures/reports.
    summary.pop('original_denom');return summary,records,profiles


def plots(folder,summaries,records):
    os.environ['MPLCONFIGDIR']=str(destination(folder/'mpl_config/config_anchor').parent)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    h=summaries['han'];r=h['pooled_top20'];fig,ax=plt.subplots(figsize=(10,7))
    colors=['#be5135' if 'sho_' in x['marker'] else '#357c9c' if 'hip_grtr' in x['marker'] else '#66737c' for x in r]
    ax.barh([x['marker'] for x in r],[x['SSE_fraction']*100 for x in r],color=colors);ax.invert_yaxis()
    ax.set(xlabel='Share of all frozen squared error (%)',title='Han: top 20 of 95 markers; 403 retained records')
    fig.tight_layout();fig.savefig(destination(folder/'han_top20_SSE.png'),dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained')
    for ax,aid in zip(axes,['opencap/subject2','opencap/subject11']):
        rows=[r for r in records['opencap'] if r['actor']==aid]
        rows=sorted(rows,key=lambda r:-r['regions']['LThigh']['rms'])
        ax.bar([r['motion'] for r in rows],[r['regions']['LThigh']['rms']*1000 for r in rows],label='LThigh RMS',color='#bf6545')
        ax.plot([r['motion'] for r in rows],[r['whole']['rms']*1000 for r in rows],'o-',label='Whole-body RMS',color='#237491')
        ax.set(ylabel='Frozen error (mm)',title=aid+' — RMS ranking, not acquisition order');ax.tick_params(axis='x',labelrotation=45);ax.legend()
    fig.savefig(destination(folder/'opencap_all34_motion_RMS.png'),dpi=160);plt.close(fig)
    for source in ['han','opencap']:
        selected=[]
        if source=='opencap':
            selected=[('subject2',m,'LThigh') for m in ['DJAsym4','DJAsym5','walkingTS1']]+[('subject11','squatsAsym1','LThigh')]
        else:
            for actor in summaries[source]['actors']:
                aid=actor['actor'];worst=max((r for r in records[source] if r['actor']==aid),key=lambda r:r['whole']['rms'])
                selected.append((aid.split('/')[-1],worst['motion'],'LUpperArm'))
        for aid,motion,body in selected:
            path=folder/source/aid/'traces'/motion/(body+'.npz')
            if not path.exists():continue
            with np.load(path) as z:
                time=z['time'];d=z['raw_distances_m'];pairs=z['pairs'];c=z['calibration_median_m'];model=z['frozen_model_pair_distance_m']
                dev=abs(np.nanmedian(d,axis=0)-c.mean(0));order=np.argsort(-dev)[:3]
                fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,layout='constrained')
                for ax,k in zip(axes,order):
                    ax.plot(time,d[:,k]*1000,lw=.9,color='#3a708d',label='original source distance')
                    for j,color in enumerate(['#b95a44','#77954c']):ax.axhline(c[j,k]*1000,color=color,ls='--',label='calibration '+str(j+1)+' median')
                    ax.axhline(model[k]*1000,color='black',ls=':',label='frozen attachment distance')
                    ax.set(ylabel='mm',title='/'.join(pairs[k]));ax.grid(alpha=.2)
                axes[0].legend(fontsize=8);axes[-1].set_xlabel('Original source clock (s); absolute acquisition time unknown')
                fig.suptitle(source+'/'+aid+'/'+motion+' — '+body)
                fig.savefig(destination(folder/'figures'/(source+'_'+aid+'_'+motion+'_'+body+'.png')),dpi=150);plt.close(fig)


def analyze(folder):
    assert read(OUT/'protection_before.json')['baseline']==BASELINE
    folder.mkdir(parents=True,exist_ok=False);implementation=folder/'implementation.py';shutil.copyfile(__file__,implementation)
    policy={'source_data':'content-bound existing original decoded coordinates and frozen residuals; no raw source decoder rerun',
        'Han':'all 403 retained records, all 95 markers; original 415 retained in prior disposition',
        'OpenCap':'all 17 records for each of subject2 and subject11; original 170 and other actor decisions unchanged',
        'ranking':'pooled original reliable observation SSE; percentiles computed from observations, never averaged',
        'source_views':'unmodified source-valid coordinates for layout, original reliable masks for scoring and rigid bounds',
        'permutations':'all 5!=120 canonical-to-observed assignments of L_thigh1..4/L_knee; primary equal-action medians and both separate calibrations',
        'diagnostic_thresholds':'No new admission or A threshold. Prior frozen pair envelopes only provide context. 10% is record fraction.',
        'rigid_bound':'Triangle inequality: sum_pairs (d_ij-c_ij)^2 <= 2*(m-1)*sum_i error_i^2. Minimized pair-constant weighted variances give relaxed analytic bounds, not fitted models.',
        'variance_partition':'Reliable distance SS about frozen attachment = within-motion SS + between-motion mean SS + constant model bias SS; these are geometric components, not unique physical causes.',
        'clock':'original per-record time only; no acquisition order inferred from names or ZIP timestamps',
        'sensitivity':'frozen residual columns only, no reoptimization or altered qualification',**DENIALS}
    write(folder/'registration.json',{'environment':environment(),'implementation':asset(implementation),
        'baseline':BASELINE,'dependencies':dependencies(),'policy':policy})
    self_test(folder);summaries={};records={};profiles={}
    for source,path in [('han',RUNS/'20261128_han_optical_certificates/run_v3'),
                        ('opencap',RUNS/'20261128_opencap_optical_certificates/run_v1')]:
        summaries[source],records[source],profiles[source]=analyze_source(source,path,folder)
    plots(folder,summaries,records)
    write_gz(folder/'combined_summary.json.gz',summaries)
    write_gz(folder/'all_pair_profiles.json.gz',profiles)
    write_gz(folder/'all_motion_evidence.json.gz',records)
    write(folder/'execution_audit.json',{'completed':True,'input_assets_verified':[{'path':p,'sha256':h} for p,h in sorted(INPUTS.items())],
        'source_pair_medians_and_within_P95_reproduced_from_9f32ed2':True,'frozen_pooled_acceptance_statistics_reproduced':True,
        'all_residual_domains_match_frozen_source_masks':True,'all_triangle_bounds_checked_against_frozen_errors':True,
        'record_counts':{k:v['motions'] for k,v in summaries.items()},'frame_counts':{k:v['frames'] for k,v in summaries.items()},
        'final_dependencies':dependencies(),**DENIALS})
    print(json.dumps({'completed':str(folder),'Han_records':403,'OpenCap_records':34,**DENIALS}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['before','after','analyze'])
    p.add_argument('--run',default='run_v1');args=p.parse_args()
    environment()
    if args.phase in ['before','after']:protect(args.phase)
    else:analyze(OUT/args.run)


if __name__=='__main__':main()
