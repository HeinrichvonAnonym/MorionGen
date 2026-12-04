"""Collect existing pinned receipts; never discover data under a common source root."""
import argparse,hashlib,subprocess
from pathlib import Path
from motiogen.evalkit.alignment.s9_load_access import ROOT,OUT,DISK,read,write,asset,verify

def main():
 refs=[]
 for p in ('gc/source_input_hashes.json','orthoload/input_hashes.json'):
  refs.extend(read(OUT/p));refs.append(asset(OUT/p))
 for r in read(OUT/'gc/restored_aliases.json')+read(OUT/'gc/restored_regression_aliases.json'):refs.append(r['replacement'])
 for r in read(OUT/'docs/index.json'):refs.append(r['asset'])
 for r in read(OUT/'gc/observation_ledger.json')['rows']+read(OUT/'gc/observation_ledger_v2.json')['rows']:refs.append(r['arrays'])
 for r in read(OUT/'gc/source_ledger.json')['rows']:
  refs.extend(x['source'] for x in r.get('GRF_sources',[]))
 for r in read(OUT/'models/registry.json')+read(OUT/'models_gauge_v2/registry.json'):
  refs.extend(r[k] for k in ('freeze','model','model_contract','provenance'))
  proof=read(r['provenance']);refs.extend(proof[k] for k in ('source','source_geometry','model_contract'))
 for p in ('protocol/preregistration.json','models/registry.json','gc/source_ledger.json','gc/observation_ledger.json','pilot_selection.json','runtime_scope_addendum.json','panel_selection.json','models_gauge_v2/registry.json','gc/observation_ledger_v2.json','gc/raw_force_source_receipts.json','orthoload/ledger.json','gc/unit_frame_checks_v2.json'):refs.append(asset(OUT/p))
 refs.append(read(OUT/'protocol/preregistration.json'))
 for folder in ('gc/raw_force_audit','gc/plate_metadata'):
  refs.extend(asset(p) for p in (OUT/folder).rglob('*') if p.is_file())
 # Compare every reused frozen implementation to the accepted parent commit.
 frozen=[]
 for rel in ('utils/motiogen/biomech.py','utils/motiogen/evalkit/muscle.py','utils/motiogen/evalkit/alignment/core/k2_fixed_actor.py','utils/motiogen/evalkit/alignment/core/s8_core2a_v3_predict.py','utils/motiogen/evalkit/alignment/core/s8_core2a_predict.py','utils/motiogen/evalkit/alignment/core/s8_core2a_native.py','config/evalkit_osim_alignment_v1/s6_projection_v3_3.json'):
  ref=asset(ROOT/rel);old=subprocess.check_output(['git','show','7d816ebeb2207e50c26b17cb1407fcd70054ad01:'+rel],cwd=ROOT)
  if hashlib.sha256(old).hexdigest()!=ref['sha256']:raise ValueError('frozen_code_modified:'+rel)
  refs.append(ref);frozen.append(ref)
 refs=list({r['path']:r for r in refs}.values())
 for r in refs:verify(r)
 write(OUT/'input_manifest_v2.json',dict(assets=refs,frozen_implementation=frozen,source_refs_preexist_reads=True,old_artifacts_modified=False));print('pinned',len(refs))
def results():
 refs=[]
 execution=read(OUT/'panel_execution_aa.json')
 for row in execution['rows']:
  if 'result' not in row:continue
  r=read(row['result']);verify(r['inputs']);verify(r['model']['model'])
  folder=Path(row['result']['path']).parent
  refs.extend(asset(p) for p in folder.rglob('*') if p.is_file())
  old_folder=Path(r['source_result']['path']).parent
  refs.extend(asset(p) for p in old_folder.rglob('*') if p.is_file())
  for ref in r.get('reused_native_files',[]):verify(ref);refs.append(ref)
 code=[ROOT/'config/evalkit_osim_alignment_v1/s9_load_protocol_v1.json',ROOT/'scripts/run_s9_load.sh',ROOT/'scripts/s9_load_node_guard.cjs',ROOT/'python/s9_load_bootstrap/sitecustomize.py',ROOT/'python/tests/test_s9_load.py']
 code+=list((ROOT/'python/scripts').glob('s9_load*.py'))+list((ROOT/'utils/motiogen/evalkit/alignment').glob('s9_load*.py'))+[ROOT/'utils/motiogen/evalkit/alignment/core/s9_load_metrics.py']
 code+=[ROOT/'utils/motiogen/evalkit/alignment/core/s9_load_resampling.py',ROOT/'config/evalkit_osim_alignment_v1/s9_load_antialias_protocol_v1.json']
 write(OUT/'result_manifest.json',dict(assets=list({r['path']:r for r in refs}.values()),implementation_at_acceptance=[asset(p) for p in sorted(code)],
  frozen_implementation=read(OUT/'input_manifest_v2.json')['frozen_implementation'],
  implementation_note='Acceptance snapshot includes later reporting/access fixes. Original gauge-v2 results are preserved. Native antialias correction was registered separately before corrected SO; original q, demand and J/L are reused.'))
 print('Result assets',len(refs),flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--results',action='store_true');a=p.parse_args()
 results() if a.results else main()
