"""Read-only adapters for Step 1.5 frozen regression, not a production pipeline.

No IK/calibration or historical runner imports. Source-specific fixture names
live here, never in the reusable core. All newly written evidence uses run_dir.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import shutil
import zipfile
import numpy as np
from motiogen.evalkit.alignment.core import certification as cert, optical_prescreen as pre, osim_compiler as compiler
from motiogen.evalkit.alignment.core._io import read, asset, verify_asset, write_new
from motiogen.evalkit.alignment.articulated import FixedSkeleton
from motiogen.evalkit.alignment import bvh_source

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'develop_logs/test_runs/20261127_k5_core_consolidation'
CLOSURE=ROOT/'develop_logs/test_runs/20261127_andy_bvh_closure'
STEP1B=ROOT/'develop_logs/test_runs/20261127_andy_optical_certificates'
CFG=ROOT/'config/evalkit_osim_alignment_v1'


def doc(path):return read(asset(path))


def assert_same(a,b,tolerance=1e-12):
    if isinstance(a,dict):
        assert set(a)==set(b),(set(a)-set(b),set(b)-set(a))
        for key in a:assert_same(a[key],b[key],tolerance)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):assert_same(x,y,tolerance)
    elif isinstance(a,(float,int)) and not isinstance(a,bool):
        assert abs(a-b)<=tolerance,(a,b)
    else:assert a==b,(a,b)


def register(run_dir):
    sources=[*ROOT.joinpath('utils/motiogen/evalkit/alignment/core').glob('*.py'),
        ROOT/'python/tests/alignment_core_fixtures.py',ROOT/'python/tests/test_alignment_core_frozen.py',
        CFG/'active_architecture_v1.json']
    snapshots=[]
    for p in sources:
        target=run_dir/'implementation_snapshot'/p.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        snapshots.append({'run_reference':asset(p),'snapshot':asset(target)})
    snapshot_ref=write_new(run_dir/'implementation_snapshot.json',{'files':snapshots})
    return write_new(run_dir/'registration.json',{'schema':'alignment-core-equivalence-run-v1',
        'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'implementation':[asset(p) for p in sources],'implementation_snapshot':snapshot_ref,'frozen_inputs':asset(OUT/'frozen_inputs.json'),
        'sources':['existing Andy raw observations','existing BVH declared source'],
        'new_source_execution':False,'IK_called':False,'recalibration':False,
        'A_qualified':False,'k2_0_allowed':False})


def raw_motion(r,meta=None):
    src=read(r['source']);mask=read(r['source_mask'])
    verify_asset(src['decoded']);verify_asset(mask['mask'])
    assert mask['IK_used_for_mask'] is False and mask['raw_values_changed'] is False
    with np.load(src['decoded']['path']) as z:p,t,names=z['points'],z['times'],tuple(z['names'].tolist())
    with np.load(mask['mask']['path']) as z:
        assert tuple(z['names'].tolist())==names
        reasons=z['reasons'];imputed=z['imputed']
    assert not (imputed & (reasons==0)).any()
    metadata={'source':r['source'],'raw':src['decoded'],'source_mask':r['source_mask'],
        'date_UTC':datetime.fromtimestamp(float(t[0]),timezone.utc).date().isoformat(),
        'sequence':int(r['motion'].split('T')[0][1:]),**(meta or {})}
    return pre.RawMotion(r['actor_id'],r['motion'],r['role'],names,p,t,reasons,metadata)


def check_andy(actor,run_dir,registration):
    old=doc(STEP1B/actor.replace('/','_')/'evaluation.json');binding=dict(old['binding'])
    binding['implementation_registration']=registration
    source=read(binding['source_validation']);records=[read(r) for r in source['retained_records']]
    prepared=read(source['frozen_prepared']);cal=read(prepared['calibration'])
    index=doc(CLOSURE/'andy_full_v3/index.json');cfg=read(index['registration'])['config']
    names=list(cfg['markers']);bodies=cfg['names'];owners=[bodies.index(cfg['markers'][n]['body']) for n in names]
    for r in records:r['original_reliable_points']=r['counts']['new_42_retained']
    scopes=cert.optical_scopes(records,names,bodies,owners)
    for name,scope in scopes.items():assert_same(scope,old['scopes'][name])
    probes,coverage=cert.validate_binding(binding);assert_same(probes,read(old['feature_probes']))
    numerical={**old['numerical'],'formula_max_error_deg':probes['formula_max_error_deg'],
        'world_invariance_max_deg':probes['world_invariance_max_deg'],
        'known_state_native_FK_max_m':probes['native_FK_position_max_m'],
        'native_FK_max_m':max(r['native_FK_max_m'] for r in records),
        'native_matrix_max':max(r['native_matrix_max'] for r in records),
        'all_frame_native_FK_count':sum(r['frames'] for r in records)}
    assert_same(numerical,old['numerical'])
    obs=read(binding['observability'])
    assert cal['body_observability']==obs['body_capabilities'] and obs['repaired_samples_used']==0
    source_ok=source['source_model_and_mask_identity_passed'] and all(r['model']==binding['model']
        and r['public_features']==binding['public_features'] and r['repaired_samples_used']==0 for r in records)
    # Recheck raw-mask/rank identities for every retained record, not just totals.
    for r,m in zip(records,obs['records']):
        raw=raw_motion(r);order=[raw.names.index(n) for n in names];valid=raw.reasons[:,order]==0
        with np.load(r['states']['path']) as z:
            assert np.array_equal(valid,np.isfinite(z['marker_residual_m']))
            assert np.array_equal(raw.times,z['time'])
        verify_asset(m['mask'])
        with np.load(m['mask']['path']) as z:
            for j,b in enumerate(bodies):
                sel=np.flatnonzero(np.asarray(owners)==j);v=valid[:,sel];p=raw.points[:,order][:,sel];counts=v.sum(1)
                centre=np.where(v[...,None],p,0).sum(1)/np.maximum(counts,1)[:,None]
                sv=np.linalg.svd(np.where(v[...,None],p-centre[:,None],0),compute_uv=False)
                rank=(sv>(sv[:,0]*max(3,len(sel))*np.finfo(float).eps)[:,None]).sum(1)
                np.testing.assert_array_equal(counts,z['original_reliable_count'][:,j])
                np.testing.assert_array_equal(rank,z['original_point_affine_rank'][:,j])
    checks,failures=cert.optical_checks(binding,scopes,probes,numerical,source_ok=source_ok,
        observability_ok=coverage,disclosures=old['disclosures'])
    assert_same(checks,old['check_statuses']);assert failures==old['failures']
    assert_same(cert.disclosure_triggers(scopes,read(binding['acceptance_contract'])),old['disclosures']['threshold_triggers'])
    folder=run_dir/actor.replace('/','_');probe_ref=write_new(folder/'feature_probes.json',probes)
    # Fresh native readback of ONE entire registered action; pooled all-frame
    # evidence for all retained actions is reused by verified hash above.
    chosen=records[0];verify_asset(chosen['states'])
    with np.load(chosen['states']['path']) as z:q=z['rotations_rad'];root=z['root_translation_m']
    result=compiler.check_native_fk(read(binding['actor_receipt']),q,root)
    assert result['status']=='passed'
    assert abs(result['native_FK_position_max_m']-chosen['native_FK_max_m'])<=1e-12
    assert abs(result['native_FK_matrix_max']-chosen['native_matrix_max'])<=1e-12
    fk=write_new(folder/'native_readback.json',{**result,'motion':chosen['motion'],'frozen_record':asset(source['retained_records'][0]['path']),
        'frozen_position_max_m':chosen['native_FK_max_m'],'frozen_matrix_max':chosen['native_matrix_max']})
    evidence={n:[binding['source_validation'],probe_ref,binding['observability'],old['attribution']] for n in checks}
    output=cert.issue(folder,binding,checks=checks,failures=failures,evidence_refs=evidence,
        evaluation_fields={'scopes':scopes,'numerical':numerical,'feature_probes':probe_ref,
            'disclosures':old['disclosures'],'retained_motions':old['retained_motions'],
            'quarantined_motions':old['quarantined_motions'],'reference_evaluation':asset(STEP1B/actor.replace('/','_')/'evaluation.json')})
    assert output['passed']==(old['status']=='PASS')
    assert_same(read(output['gate'])['issues'],doc(STEP1B/actor.replace('/','_')/'gate.json')['issues'])
    return {'actor':actor,**output,'native_readback':fk,'exact_scopes_equal':True,'probe_values_equal':True,
        'disclosures_equal':True,'full_original_mask_rank_recheck':True}


def check_bvh(run_dir,registration):
    index=doc(CLOSURE/'bvh_certificates_v1/index.json');entry=index['actors'][0]
    old=read(entry['certificate']);binding=dict(old['binding']);binding['implementation_registration']=registration
    receipt=read(binding['actor_receipt']);sk=FixedSkeleton.from_dict(receipt['geometry'])
    probes,coverage=cert.validate_binding(binding);assert_same(probes,read(entry['feature_probes']))
    source=read(binding['source_validation']);equiv=read(binding['version_equivalence'])
    checks={'model_and_mapping_equivalence':equiv['model_content_equal'] and equiv['mapping_semantics_equal_except_model_path'],
        'all_native_parts_and_source_geometry':cert.bvh_source_ok(source,sk),
        'signed_axes_zero_known_states_and_perturbations':probes['status']=='passed',
        'approved_ROM_asset_and_coverage':coverage}
    folder=run_dir/'bvh_AirplaneRiveting_S01';probe_ref=write_new(folder/'feature_probes.json',probes)
    original=source['recordings'][0];cfg=doc(CFG/'articulated_bvh_v2.json')
    with zipfile.ZipFile(Path(cfg['archive_root'])/'AirplaneRiveting.zip') as z:payload=z.read(original['member'])
    assert hashlib.sha256(payload).hexdigest()==original['sha256']
    source_motion=bvh_source.read(payload,original['member']);mapped=bvh_source.reexpress_coordinates(source_motion,sk.names,sk.parents,sk.orders)
    ix=np.asarray(original['sampled_frame_indices']);result=compiler.check_native_fk(receipt,mapped['angles_rad'][ix],mapped['root_translation_m'][ix])
    assert result['status']=='passed'
    assert abs(result['native_FK_position_max_m']-original['translation_max_m'])<=1e-12
    fk=write_new(folder/'native_readback.json',{**result,'native_samples_only':True,'source_frames':original['all_source_frames'],
        'sample_indices':ix.tolist(),'source_member':original['member'],'frozen_position_max_m':original['translation_max_m']})
    output=cert.issue(folder,binding,checks=checks,failures=[],evidence_refs={n:[binding['source_validation'],probe_ref,binding['version_equivalence']] for n in checks},
        evaluation_fields={'feature_probes':probe_ref,'numerical':{k:probes[k] for k in ('formula_max_error_deg','world_invariance_max_deg','native_FK_position_max_m','native_FK_matrix_max')},
            'reference_certificate':entry['certificate'],'scopes':'BVH source geometry all frames, native FK samples; no optical IK scope'})
    assert output['passed']==entry['passed']
    return {'actor':binding['actor_id'],**output,'native_readback':fk,'probe_values_equal':True}


def screen_existing_roster(run_dir):
    cfg=doc(CFG/'andy_optical_layout_screen_v1.json');groups=cfg['groups']
    groups={**groups,**{s+'Thigh':{'markers':[s+'THI',s+'KNE'],'interpretation':'surface pair; layout evidence, not bone length'} for s in ('L','R')}}
    bilateral={'posterior_vs_anterior': [('LPSI','RPSI'),('LASI','RASI')],
        'anterior_vs_knees':[('LASI','RASI'),('LKNE','RKNE')],
        'posterior_vs_knees':[('LPSI','RPSI'),('LKNE','RKNE')]}
    index=doc(CLOSURE/'andy_full_v3/index.json');records=[]
    metadata={}
    old_index=doc(ROOT/'develop_logs/test_runs/20261127_andy_pig_closure/layout_screen_v1/index.json')
    for a in old_index['actors']:
        for r in read(a['result'])['records']:
            metadata[(a['actor_id'],r['motion'])]={k:r[k] for k in ('seq','date','qtm_calibration_references','qtm_metadata')}
    for a in index['actors']:
        records.extend(read(r['result']) for r in read(a['result'])['records'])
    ref=pre.scan_dataset((raw_motion(r,metadata[(r['actor_id'],r['motion'])]) for r in records),
        expected=[(r['actor_id'],r['motion'],r['role']) for r in records],groups=groups,bilateral=bilateral,
        output=run_dir/'raw_prescreen_all_13.json')
    scanned=read(ref)
    # Same original masks as source_diagnosis scan_v2. Compare actual raw
    # medians and within-motion P95, not copied detector flags or IK residuals.
    for aid,actor in scanned['actors'].items():
        prior=doc(ROOT/'develop_logs/test_runs/20261127_andy_source_diagnosis/scan_v2'/(aid.replace('/','_')+'.json'))
        old={r['motion']:r for r in prior['motions']}
        for r in actor['motions']:
            for group in ('LThigh','RThigh','Pelvis'):
                for pair,s in r['groups'][group]['pairs'].items():
                    p=old[r['motion']]['source_pairs'][pair]
                    assert_same(s['median_m'],p['distance_m']['p50'])
                    assert_same(s['absolute_deviation_P95_m'],p['absolute_deviation_from_motion_median_m']['p95'])
            for name,v in r['bilateral'].items():
                assert v['negative_frames']==old[r['motion']]['pelvis_lateral'][name]['negative_frames']
                assert v['valid_frames']==old[r['motion']]['pelvis_lateral'][name]['valid_frames']
    return ref


def check_source_mask_replay(actor,motion,run_dir):
    source=doc(STEP1B/actor.replace('/','_')/'source_validation.json')
    r=next(row for row in (read(ref) for ref in source['records']) if row['motion']==motion)
    raw=raw_motion(r);src=read(r['source']);mask=read(r['source_mask'])
    verify_asset(src['quality'])
    with np.load(src['quality']['path']) as z:old_reasons=z['reasons']
    old=pre.RawMotion(raw.actor,raw.motion,raw.role,raw.names,raw.points,raw.times,old_reasons,raw.metadata)
    screened,result=pre.mask_motion(old,{'short':read(src['detector']),'long':read(mask['detector'])})
    np.testing.assert_array_equal(screened.reasons,raw.reasons)
    with np.load(mask['mask']['path']) as z:
        np.testing.assert_array_equal(result['repair']['imputed'],z['imputed'])
        np.testing.assert_array_equal(result['long_protected'],z['long_protected'])
    repaired=pre.continuity_positions(screened,long_protected=result['long_protected'])
    np.testing.assert_array_equal(repaired['imputed'],result['repair']['imputed'])
    np.testing.assert_array_equal(repaired['points'],result['repair']['points'])
    return write_new(run_dir/(actor.replace('/','_')+'_'+motion+'_source_mask_replay.json'),
        {'source':r['source'],'source_mask':r['source_mask'],'frames':len(raw.times),
         'original_reliable_points':int((screened.reasons==0).sum()),'mask_exactly_equal':True,
         'repair_exactly_equal':True,'optimizer_called':False,'repaired_points_in_fitting_or_scoring':0})
