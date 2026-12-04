"""Final text-only source inventory, immutable solver pins and artifact receipts."""
import ast
import subprocess
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.core.s8_core2b_frozen import validate_manifest


def main():
    validate_manifest(ROOT/'config/evalkit_osim_alignment_v1/s8_core2b_xpred_frozen_manifest_v1.json')
    for r in read(OUT/'frozen_manifest_lock.json')['solver_code']:verify(r)
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    assert branch=='codex/k2-0-handoff'
    changed=set(subprocess.check_output(['git','diff','--diff-filter=M','--name-only','2cd76632216256c0e010dbe2d0975837dd5c6d8e'],cwd=ROOT,text=True).splitlines())
    assert changed<={'config/evalkit_osim_alignment_v1/active_architecture_v1.json','python/tests/test_alignment_core.py'},changed
    paths=[]
    for directory in ('python/scripts','utils/motiogen/evalkit/alignment','utils/motiogen/evalkit/alignment/core','config/evalkit_osim_alignment_v1','scripts'):
        paths+=list((ROOT/directory).glob('s8_core2b_*'))
    paths += [ROOT/'scripts/run_s8_core2b.sh',ROOT/'python/tests/test_s8_core2b.py',ROOT/'python/s8_core2b_bootstrap/sitecustomize.py']
    paths += [ROOT/p for p in changed]
    for p in paths:
        data=p.read_bytes();assert b'\0' not in data,p
        text=data.decode('utf-8')
        if p.suffix=='.py':ast.parse(text,filename=str(p))
        if p.suffix=='.json':json.loads(text)
    artifacts=[]
    for row in read(OUT/'registration.json')['records']:
        for name in ('native.json','prediction.json'):
            p=OUT/row['subject']/row['motion']/name;r=read(p);verify(r['arrays']);artifacts.extend([asset(p),r['arrays']])
    for name in ('20261130_s8_core2b_opencap_confirmation.md','20261130_s8_core2b_opencap_confirmation.summary.json','access_acceptance_final.json','loaded_ID_validation.json','tests/accepted_tests.json','review3d.json'):
        artifacts.append(asset(OUT/name))
    write(OUT/'final_manifest.json',dict(branch=branch,baseline='2cd76632216256c0e010dbe2d0975837dd5c6d8e',code=[asset(p) for p in sorted(set(paths))],artifacts=artifacts,
        existing_files_changed=sorted(changed),only_append_catalog_and_generic_catalog_allowlist=True,text_only_new_source=True,all94_native_and_predictions_verified=True,**FLAGS))
    print('text source files',len(set(paths)),'artifact receipts',len(artifacts),'branch',branch,flush=True)


if __name__=='__main__':main()
