"""Verify selected frozen inputs and actual fit-worker file access, without held-out payload reads."""
import json
import re
import subprocess
import argparse
from pathlib import Path
from motiogen.evalkit.alignment.core._io import read,asset,write_new,verify_asset
ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def refs_in(value):
    if isinstance(value,dict):
        if 'path' in value and 'sha256' in value:yield {k:value[k] for k in ('path','sha256')}
        else:
            for v in value.values():yield from refs_in(v)
    elif isinstance(value,list):
        for v in value:yield from refs_in(v)


def protected_path(path):
    s=str(path)
    if 'Television_AssemblyPackaging' in s:return True
    if re.search(r'(?:andy[/_]|Participant_)(?:541|5535|9266|9875|5124|909|2193|8524)(?:[^0-9]|$)',s):return True
    if '5319' in s and 'S2T2' in s:return True
    if path.suffix not in ('.py','.pyc') and not path.is_relative_to(ROOT/'config') and re.search(r'(?:han[/_].*|/)(?:s003|s005|s007)(?:[/_.]|$)',s,re.I):return True
    return False


def successful_reads(trace,cwd):
    for line in trace.read_text(errors='replace').splitlines():
        if '= -1' in line or 'O_WRONLY' in line or 'O_RDWR' in line:continue
        m=re.search(r'\b(?:openat|open)\([^\n]*?"([^"\\]*(?:\\.[^"\\]*)*)",\s*O_',line)
        if not m:continue
        name=bytes(m[1],'utf8').decode('unicode_escape');p=Path(name)
        yield (p if p.is_absolute() else cwd/p).resolve()


def main(final=False):
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);panel=read(asset(CFG/'s7_development_panel_v1.json'))
    refs={r['path']:r for r in refs_in(panel)}
    for actor in panel['actors']:
        frozen=read(actor['freeze'])
        for key in ('model','mapping','attachment'):refs[frozen[key]['path']]=frozen[key]
    for ref in refs_in(cfg):refs[ref['path']]=ref
    for ref in refs.values():
        if protected_path(Path(ref['path']).resolve()):raise PermissionError('Protected actor unexpectedly entered preregistered panel')
        verify_asset(ref)
    truth={Path(w[k]['path']).resolve() for w in panel['windows'] for k in ('source','reference_k')}
    truth.update(Path(a['source_model']['path']).resolve() for a in panel['actors'])
    traces=[];all_reads=set();violations=[]
    plans=[(out/'fit_execution_plan_runtime2.json',out/'fit_logs_runtime2',ROOT),
        (out/'verified_B/fit_execution_plan.json',out/'verified_B/fit_logs',ROOT),
        (out/'codec_fits/fit_execution_plan.json',out/'codec_fits/fit_logs',ROOT),
        (out/'rig_fits/fit_execution_plan.json',out/'rig_fits/fit_logs',out/'rig_fits')]
    for planpath,logs,cwd in plans:
        plan=read(asset(planpath))
        for group in plan['groups']:
            jobs=[read(j) for j in group['jobs']]
            allowed={Path(j['D']['path']).resolve() for j in jobs}
            outputs={Path(j['output']).resolve()/'trajectory.npz' for j in jobs}
            name=group['actor_id'].replace('/','__')+'_'+group['arm'];trace=logs/(name+'.opens.log');opened=set(successful_reads(trace,cwd));all_reads|=opened
            bad=[str(p) for p in opened if p in truth or protected_path(p) or (p.suffix in ('.npz','.npy','.c3d','.bvh','.trc','.mot','.sto') and p not in allowed|outputs)]
            for job in jobs:
                receipt=read(asset(Path(job['output'])/'result.json'))
                assert {Path(p).resolve() for p in receipt['source_files_read']}==allowed
            violations+=bad;traces.append(dict(group=name,plan=str(planpath),trace=asset(trace),read_paths=len(opened),
                D_payloads_during_solve=len(allowed),own_output_files_hashed_after_solve=len(opened&outputs),unexpected_payload_reads=bad))
    assert not violations,violations
    protected_git=['plans','config/evalkit_osim_alignment_v1/dashboard_closure_v1.json',
        'config/evalkit_osim_alignment_v1/k_actor_registry_v3_3.json','config/evalkit_osim_alignment_v1/a_to_k_skeleton_contract_v3_3.json',
        'utils/motiogen/evalkit/k/k4_fitting.py','utils/motiogen/evalkit/k/fitting.py','python/scripts/evalkit_k4_run.py','python/scripts/evalkit_k.py']
    diff=subprocess.check_output(['git','diff','a0a8aba9','--',*protected_git],cwd=ROOT)
    assert not diff
    write_new(out/('preservation_and_access_final.json' if final else 'preservation_and_access.json'),dict(selected_prior_assets_verified=len(refs),prior_assets=list(refs.values()),
        fit_process_traces=traces,unexpected_R_or_sealed_payload_reads=violations,fit_guard_scope='Actual open/openat traces plus Python D-only allowlist; metadata/static frozen target assets allowed',
        all_3350_rehashed=False,sealed_asset_policy='No actor payload opened or rehashed; old sealed identities retained, no claim of full reread',
        protected_git_paths_unchanged=protected_git,main_master_changed_by_task=False,reference_tree_changed_by_task=False,
        benchmark_source_scan=read(asset(out/'preregistration.json'))['structural_scan'],
        historical_K4_reruns=0,geometry_recalibrations=0,final_panel_roles=['validation'],
        evidence_scope='Only explicit selected Dev assets verified; does not claim OS sandboxing of the whole interactive session'))
    print(dict(verified_prior_assets=len(refs),worker_traces=len(traces),unexpected_payload_reads=0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');main(p.parse_args().final)
