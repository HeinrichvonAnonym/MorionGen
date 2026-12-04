"""Content-addressed handoff for completed optical and scoped BVH closure."""
import json
import subprocess
from pathlib import Path
from .artifacts import asset,verify_asset,write_new
from .optical_pipeline import read
from .scoped_bvh_certificates import scoped_issues
from .fixed_skeleton_features import DENIALS


def run(root,base,report,output):
    optical=base/'andy_full_v3/index.json';bvh=base/'bvh_certificates_v1/index.json';stats=base/'andy_distributions_v3/index.json'
    oi=read(asset(optical));bi=read(asset(bvh));si=read(asset(stats))
    if len(oi['actors'])!=13 or len(bi['actors'])!=16 or not bi['passed']:raise ValueError('Closure incomplete')
    if oi['k2_0_allowed'] is not False or si['A_qualified'] is not False:raise ValueError('Unauthorized promotion')
    all_files=[asset(p) for p in sorted(base.rglob('*')) if p.is_file() and p.resolve()!=output.resolve()]
    inputs={};certificates=[];models=[]
    for registration in (oi['registration'],bi['registration']):
        for ref in read(registration)['identities']:
            verify_asset(ref);inputs[ref['path']]=ref
    for row in bi['actors']:
        cert=read(row['certificate']);issues=scoped_issues(cert['binding'],cert)
        if issues:raise ValueError((row['actor_id'],issues))
        certificates.append({'actor_id':row['actor_id'],'certificate':row['certificate'],'gate':row['gate'],'passed':True})
        for key in ('model','actor_receipt','source_mapping','source_validation','version_equivalence','public_features','ROM_contract','ROM_sets','feature_policy','acceptance_contract'):
            ref=cert['binding'][key];verify_asset(ref);inputs[ref['path']]=ref
        equivalent=read(cert['binding']['version_equivalence'])
        for key in ('validated_model_v4','validated_mapping_v4'):
            ref=equivalent[key];verify_asset(ref);inputs[ref['path']]=ref
    for actor in oi['actors']:
        a=read(actor['result']);p=read(a['prepared']);c=read(p['calibration'])
        for ref in (p['calibration'],c['model'],c['actor_receipt'],p['public_features']):
            verify_asset(ref);inputs[ref['path']]=ref
        models.append({'actor_id':actor['actor_id'],'model':c['model'],'calibration':p['calibration'],
            'public_features':p['public_features'],'feature_probes':p['feature_probes'],'calibration_mode':p['calibration_mode']})
    # Every task-owned tracked file is indexed. Historical sources are preserved
    # at their registered hashes; this does not re-label prior exposure as blind.
    changed=subprocess.check_output(['git','diff','--name-only','ec3b481','HEAD'],cwd=root,text=True).splitlines()
    code=[asset(root/p) for p in changed if (root/p).is_file()]
    for p in changed:
        if p.startswith('plans/'):raise ValueError('Read-only plans changed')
    history=subprocess.check_output(['git','log','--format=%h %s','ec3b481..HEAD'],cwd=root,text=True).splitlines()
    value={'schema':'andy-bvh-closure-handoff-v1','base_commit':'ec3b481',
        'implementation_and_report_commits':history,'indexed_HEAD':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        'summary_report':asset(report),'Andy_run':asset(optical),'Andy_distributions':asset(stats),
        'BVH_certificates':asset(bvh),'Andy_models':models,'BVH_actor_gates':certificates,
        'all_output_files':all_files,'frozen_input_and_dependency_assets':list(inputs.values()),'task_owned_tracked_files':code,
        'coverage':{'actors_Andy':13,'motions_Andy':195,'frames_Andy':2621445,'actors_BVH':16},
        'all_registered_current_dependencies_verified':True,'model_and_input_hashes_preserved':True,
        'historical_failure_directories_included':True,'optical_engineering_threshold':None,
        'optical_pass_certificate_issued':False,'global_A_qualified':False,'A_qualified':False,**DENIALS}
    return write_new(output,value)
