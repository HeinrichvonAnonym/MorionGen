"""Controls for frozen PiG diagnostics: final geometry, coverage and raw tails.

All transforms are derived algebraically from the existing model and sites.
There is no parameter estimation, pose optimization, source filtering or gate.
"""
import re
import numpy as np
from scipy.spatial.transform import Rotation
from .artifacts import asset, verify_asset, write_new
from .optical_pipeline import read
from .optical_sources import load_reliable_original
from .pig_tracking import tracking_frames
from .fixed_tree_ik import FixedTreeIK, forward
from .articulated import FixedSkeleton
from .optical_pig_diagnostics import stats, rms, correlation, pair_distances, pairs_for, raw_pose_features, json_safe


def source_anchor_bindings(skeleton, source_frames, source_origins, body_origins):
    """Express the final tree's anchors in its marker-defined source frames."""
    shift = source_origins-body_origins
    result = {}
    for parent, child in [(0, 1), (1, 2)]:
        result[skeleton.names[child]] = {
            'parent_source_local_anchor_m': (source_frames[parent].T @ (skeleton.offsets_m[child]-shift[parent])).tolist(),
            'child_source_local_anchor_m': (source_frames[child].T @ -shift[child]).tolist()}
    return result


def frozen_bindings(cal, cfg):
    sk = FixedSkeleton.from_dict(cal['geometry']); names = list(cfg['markers'])
    owners = [sk.names.index(cfg['markers'][n]['body']) for n in names]
    sites = np.array([cal['local_sites_m'][n] for n in names]); ik = FixedTreeIK(sk, owners, sites)
    rest = np.tile(np.eye(3), (1, len(sk.names), 1, 1)); root = np.zeros((1, 3))
    points = ik.evaluate(rest, root)
    _, body_origins = forward(sk, rest, root)
    R, _, S = tracking_frames(points, names, cal['anthropometry'], cal['inter_ASIS_calibrated_m'], cfg)
    bindings = source_anchor_bindings(sk, R[0], S[0], body_origins[0])
    # Known-state control: nontrivial full-chain rotations, no solver call.
    rng = np.random.default_rng(2274)
    q = Rotation.from_rotvec(rng.normal(0, .4, (32*len(sk.names), 3))).as_matrix().reshape(32, len(sk.names), 3, 3)
    points = ik.evaluate(q, rng.normal(size=(32, 3)))
    R, _, S = tracking_frames(points, names, cal['anthropometry'], cal['inter_ASIS_calibrated_m'], cfg)
    f = raw_pose_features(R, S, {'functional_anchor_initialization': bindings})
    control = {k: stats(f[k]) for k in ('pelvis_thorax_anchor_gap', 'thorax_head_anchor_gap')}
    if max(v['max'] for v in control.values()) > 1e-12:
        raise AssertionError('Final-model source-anchor closure identity failed')
    return bindings, control


def summarize_group(f, mask):
    return {'frames': int(mask.sum()), **{k: stats(f[k][mask]) for k in (
        'Head_errors', 'Thorax_errors', 'pelvis_thorax_origin_distance', 'thorax_head_origin_distance',
        'pelvis_thorax_anchor_gap', 'thorax_head_anchor_gap')}}


def event_half_height(distance, times, frame, centre):
    """Descriptive width of a selected excursion, never a bad-point decision."""
    a = abs(distance-centre); half = a[frame]/2; left = right = frame
    while left > 0 and np.isfinite(a[left-1]) and a[left-1] >= half:left -= 1
    while right+1 < len(a) and np.isfinite(a[right+1]) and a[right+1] >= half:right += 1
    return {'baseline_calibration_median_m': float(centre), 'half_height_m': float(half),
            'first_last_zero_based': [left, right], 'duration_s': float(times[right]-times[left]),
            'width_is_not_a_quality_threshold': True}


def run(run_dir, scan_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    scan_registration = read(asset(scan_dir/'registration.json'))
    frozen = scan_registration['frozen_assets']
    # Preserve every scan output too, including the original diagnostic method.
    frozen += [asset(p) for p in sorted(scan_dir.rglob('*')) if p.is_file()]
    frozen += [scan_registration['analysis_implementation']]
    for ref in frozen:verify_asset(ref)
    write_new(output/'registration.json', {'implementation': asset(__file__), 'inputs': frozen,
        'optimizer_called': False, 'model_or_mask_modified': False,
        'final_geometry_control': 'Algebraic source frames from frozen local sites and offsets; no least-squares refit',
        'sampling': 'All original frozen 2274 motions; two calibration records only supply descriptive pair-distance baselines',
        'new_acceptance_threshold': False})
    index = read(asset(run_dir/'index.json')); reg = read(index['registration']); cfg = reg['config']
    actor = read(index['actors'][0]['result']); cal = read(actor['calibration'])
    names = list(cfg['markers']); bindings, control = frozen_bindings(cal, cfg)
    pair_spec = {b: pairs_for([n for n,v in cfg['markers'].items() if v['body']==b]) for b in cfg['names']}
    source_by_motion = {}; cal_pairs = {}
    for row in actor['records']:
        r = read(row['result']); record,p,t,cols,raw,reasons = load_reliable_original({'result':r['raw_source']})
        seq, trial = re.search(r'Seq_(\d+)_Trial_(\d+)', row['member']).groups(); key = f'S{seq}T{trial}'
        source_by_motion[key] = (row,r,record,p,t,cols,raw,reasons)
        if row['role']=='calibration':
            for pairs in pair_spec.values():
                for pair in pairs:
                    cal_pairs.setdefault(pair,[]).append(stats(pair_distances(p,cols,[pair])[:,0]))
    scan_result = read(asset(scan_dir/'result.json')); features=[]; rows=[]; enriched=[]
    pooled = {body:[] for body in ('Head','Thorax')}
    for m in scan_result['motions']:
        with np.load(scan_dir/(m['motion']+'_features.npz')) as z:
            for body in pooled:pooled[body].append(z[body+'_errors'].ravel())
    published_p95 = {body:float(np.nanquantile(np.concatenate(values),.95)) for body,values in pooled.items()}
    cases = read(asset(scan_dir/'case_ledger.json'))
    for key,(row,r,record,p,t,cols,raw,reasons) in source_by_motion.items():
        if row['role']=='calibration':continue
        with np.load(scan_dir/(key+'_features.npz')) as z:f={k:z[k] for k in z.files}
        with np.load(r['states']['path']) as z:e=z['marker_residual_m']
        world = p[:,[cols.index(n) for n in names]] @ np.asarray(cfg['source_to_OSIM_world']).T
        R, _, S = tracking_frames(world,names,cal['anthropometry'],cal['inter_ASIS_calibrated_m'],cfg)
        final = raw_pose_features(R,S,{'functional_anchor_initialization': bindings})
        f.update({k:v for k,v in final.items() if 'anchor_gap' in k})
        backline = world[:,names.index('C7')]-world[:,names.index('T10')]
        f['raw_backline_tilt'] = np.degrees(np.arccos(np.clip(backline[:,1]/np.linalg.norm(backline,axis=1),-1,1)))
        f['head_world_tilt'] = np.degrees(np.arccos(np.clip(R[:,2,1,1],-1,1)))
        f['Head_frame_available'] = np.isfinite(R[:,2]).all((1,2))
        f['Thorax_frame_available'] = np.isfinite(R[:,1]).all((1,2))
        # Coverage of the already published body P95 tails, not a new gate.
        body_rows = {}
        for body in ('Head','Thorax'):
            js=[i for i,n in enumerate(names) if cfg['markers'][n]['body']==body]
            mask=f[body+'_frame_available']; berror=e[:,js]
            threshold=published_p95[body];tail=np.any(berror>threshold,axis=1)
            body_rows[body]={'raw_frame_available':int(mask.sum()),'raw_frame_unavailable':int((~mask).sum()),
                'errors_when_frame_available':stats(berror[mask]),'errors_when_frame_unavailable':stats(berror[~mask]),
                'published_p95_for_descriptive_tail_m':float(threshold),'tail_frames':int(tail.sum()),
                'tail_frames_with_frame_available':int((tail&mask).sum()),
                'tail_frames_with_complete_axial_frames':int((tail&f['complete_axial_frames']).sum()),
                'marker_errors':{names[j]:stats(e[:,j]) for j in js}}
        groups={'thorax_upright_0_15':f['thorax_tilt']<=15,
                'thorax_forward_15_30':(f['thorax_tilt']>15)&(f['thorax_tilt']<=30),
                'thorax_forward_30_60':(f['thorax_tilt']>30)&(f['thorax_tilt']<60),
                'thorax_deep_60_plus':f['thorax_tilt']>=60,
                'head_relative_down_30_plus':f['head_relative_pitch']>=30,
                'large_relative_twist_45_plus':abs(f['thorax_twist'])>=45,
                'backline_upright_0_15':f['raw_backline_tilt']<=15,
                'backline_30_60':(f['raw_backline_tilt']>=30)&(f['raw_backline_tilt']<60),
                'backline_60_plus':f['raw_backline_tilt']>=60}
        correlations={}
        for body, gap in [('Head','thorax_head_anchor_gap'),('Thorax','pelvis_thorax_anchor_gap')]:
            correlations[body]={k:correlation(f[body+'_frame_rms'],f[k]) for k in
                [gap,'thorax_tilt','raw_backline_tilt',body+'_layout_rms',body+'_within_motion_layout_rms']}
        rows.append({'motion':key,'frames':len(t),'coverage':body_rows,'groups':{k:summarize_group(f,v) for k,v in groups.items()},
            'raw_backline_tilt':stats(f['raw_backline_tilt']),
            'backline_minus_thorax_tilt_deg':stats(f['raw_backline_tilt']-f['thorax_tilt']),
            'final_frozen_anchor_gaps':{k:stats(f[k]) for k in ('pelvis_thorax_anchor_gap','thorax_head_anchor_gap')},
            'source_axes_correlations':correlations})
        for c in [x for x in cases if x['motion']==key]:
            i=c['frame_zero_based']; marker=c['worst_marker']; j=cols.index(marker); same=[]
            for pair in pair_spec[c['owner']]:
                if marker not in pair:continue
                peer=pair[1] if pair[0]==marker else pair[0]; k=cols.index(peer)
                ds=np.linalg.norm(raw[:,j]-raw[:,k],axis=-1); baseline=cal_pairs[pair]
                centre=np.mean([v['p50'] for v in baseline]);sites=cal['local_sites_m']
                samples=[]
                for dt in [-1.,-.5,-.1,0,.1,.5,1.]:
                    m=int(np.argmin(abs(t-(t[i]+dt))))
                    samples.append({'offset_s':float(t[m]-t[i]),'distance_m':float(ds[m]),'source_reasons':[int(reasons[m,j]),int(reasons[m,k])]})
                same.append({'pair':list(pair),'current_distance_m':float(ds[i]),'frozen_model_distance_m':float(np.linalg.norm(np.array(sites[marker])-sites[peer])),
                    'calibration_motion_stats':baseline,'pair_quality_reasons':[int(reasons[i,j]),int(reasons[i,k])],
                    'descriptive_half_height':event_half_height(ds,t,i,centre),'one_second_context':samples})
            neighbour=[]
            for m in range(max(0,i-1),min(len(t),i+2)):
                neighbour.append({'frame_zero_based':m,'raw_point_m':raw[m,j].tolist(),'reason':int(reasons[m,j])})
            enriched.append({**c,'same_body_raw_pairs':same,'immediate_source_neighbours':neighbour})
        np.savez_compressed(output/(key+'_controls.npz'),**{k:f[k] for k in (
            'pelvis_thorax_anchor_gap','thorax_head_anchor_gap','raw_backline_tilt','head_world_tilt',
            'Head_frame_available','Thorax_frame_available')})
        features.append((f,groups))
    allf={k:np.concatenate([f[k] for f,_ in features]) for k in features[0][0]}
    allg={k:np.concatenate([g[k] for _,g in features]) for k in features[0][1]}
    result={'schema':'andy-PiG-readonly-controls-v1','final_model_source_anchor_bindings':bindings,
        'known_state_final_anchor_closure':control,
        'initial_anchor_receipt_warning':'analysis_v1 anchor gaps use the frozen functional initialization, not final calibrated geometry; this result additionally derives final-model bindings algebraically',
        'frames':len(allf['status']),'motions':rows,'groups':{k:summarize_group(allf,v) for k,v in allg.items()},
        'raw_frame_coverage':{k:int(np.isfinite(allf[k]).sum()) for k in ('thorax_tilt','head_relative_pitch','thorax_twist','raw_backline_tilt')},
        'raw_backline_is_two_point_direction_not_independent_frame':True,
        'source_only_pairs_have_no_bad_frame_decision':True,'optimizer_called':False}
    write_new(output/'result.json',json_safe(result));write_new(output/'case_ledger_enriched.json',json_safe(enriched))
    for ref in frozen:verify_asset(ref)
    write_new(output/'preservation_check.json',{'all_unchanged':True,'verified_assets':len(frozen),'optimizer_called':False})
